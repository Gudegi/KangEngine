#pragma once

#include "../base/cuda_image_utils.hpp"
#include <dawn/native/VulkanBackend.h>
#include <cstring>
#include <unistd.h>

namespace KE::Backend {

// Dawn exposes its Vulkan instance, but owns its logical device and queues.
// Use a temporary allocation-only device on the matching GPU. Both importers
// retain the dedicated allocation after the exporter closes its handles.
class VulkanImageExport {
  public:
    explicit VulkanImageExport(const wgpu::Device& dawn) : _dawn(dawn.Get()) {}
    VulkanImageExport(const VulkanImageExport&) = delete;
    VulkanImageExport& operator=(const VulkanImageExport&) = delete;
    ~VulkanImageExport() {
        if (signalFd >= 0)
            close(signalFd);
        if (fd >= 0)
            close(fd);
        if (_image)
            _destroyImage(_device, _image, nullptr);
        if (_memory)
            _freeMemory(_device, _memory, nullptr);
        if (_device)
            _destroyDevice(_device, nullptr);
    }

    VkPhysicalDevice findAdapter(int deviceId, const wgpu::Adapter& adapter) const {
        wgpu::AdapterInfo selected;
        adapter.GetInfo(&selected);
        const auto instance = dawn::native::vulkan::GetInstance(_dawn);
        const auto enumerate = proc<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
        const auto properties = proc<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2");
        uint32_t count = 0;
        check(enumerate(instance, &count, nullptr));
        std::vector<VkPhysicalDevice> adapters(count);
        check(enumerate(instance, &count, adapters.data()));
        cudaDeviceProp cuda{};
        checkCudaInterop(cudaGetDeviceProperties(&cuda, deviceId), "shared image CUDA device");
        VkPhysicalDevice gpu = VK_NULL_HANDLE;
        uint32_t matchingAdapters = 0;
        for (auto candidate : adapters) {
            VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
            properties(candidate, &info);
            if (info.properties.vendorID != selected.vendorID || info.properties.deviceID != selected.deviceID)
                continue;
            ++matchingAdapters;
            if (!std::memcmp(cuda.uuid.bytes, id.deviceUUID, VK_UUID_SIZE))
                gpu = candidate;
        }
        // Dawn exposes the product ID but cannot disambiguate identical boards.
        return matchingAdapters == 1 ? gpu : VK_NULL_HANDLE;
    }

    void allocate(VkPhysicalDevice gpu, uint32_t width, uint32_t height, bool upload) {
        if (!gpu)
            throw std::invalid_argument("CUDA and WebGPU require one matching Vulkan GPU");

        const float priority = 1;
        VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue.queueCount = 1;
        queue.pQueuePriorities = &priority;
        const char* extensions[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
                                    VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
        VkDeviceCreateInfo device{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        device.queueCreateInfoCount = 1;
        device.pQueueCreateInfos = &queue;
        device.enabledExtensionCount = upload ? 2 : 1;
        device.ppEnabledExtensionNames = extensions;
        _destroyDevice = proc<PFN_vkDestroyDevice>("vkDestroyDevice");
        _destroyImage = proc<PFN_vkDestroyImage>("vkDestroyImage");
        _freeMemory = proc<PFN_vkFreeMemory>("vkFreeMemory");
        check(proc<PFN_vkCreateDevice>("vkCreateDevice")(gpu, &device, nullptr, &_device));

        _external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        info.pNext = &_external;
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = VK_FORMAT_R8G8B8A8_UNORM;
        info.extent = {width, height, 1};
        info.mipLevels = info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (upload)
            info.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        check(proc<PFN_vkCreateImage>("vkCreateImage")(_device, &info, nullptr, &_image));

        VkMemoryRequirements req;
        proc<PFN_vkGetImageMemoryRequirements>("vkGetImageMemoryRequirements")(_device, _image, &req);
        VkPhysicalDeviceMemoryProperties memory;
        proc<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties")(gpu, &memory);
        while (type < memory.memoryTypeCount &&
               (!(req.memoryTypeBits & (1u << type)) ||
                !(memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            ++type;
        if (type == memory.memoryTypeCount)
            throw std::runtime_error("No device-local memory for image sharing");
        size = req.size;
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.image = _image;
        VkExportMemoryAllocateInfo external{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &dedicated};
        external.handleTypes = _external.handleTypes;
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &external, size, type};
        check(proc<PFN_vkAllocateMemory>("vkAllocateMemory")(_device, &allocation, nullptr, &_memory));
        check(proc<PFN_vkBindImageMemory>("vkBindImageMemory")(_device, _image, _memory, 0));

        auto getProc = proc<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
        const auto getFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(getProc(_device, "vkGetMemoryFdKHR"));
        if (!getFd)
            throw std::runtime_error("Vulkan memory export is unavailable");
        VkMemoryGetFdInfoKHR exportInfo{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        exportInfo.memory = _memory;
        exportInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        check(getFd(_device, &exportInfo, &fd));
        if (upload)
            signalFd = exportSignal();
    }

    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    uint32_t type = 0;
    VkDeviceSize size = 0;
    int fd = -1;
    int signalFd = -1;

  private:
    int exportSignal() {
        VkExportSemaphoreCreateInfo ext{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkSemaphoreCreateInfo create{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ext};
        auto lookup = proc<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
        auto exportFd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(lookup(_device, "vkGetSemaphoreFdKHR"));
        if (!exportFd)
            throw std::runtime_error("No Vulkan semaphore export");
        auto destroy = proc<PFN_vkDestroySemaphore>("vkDestroySemaphore");
        VkSemaphore sem{};
        check(proc<PFN_vkCreateSemaphore>("vkCreateSemaphore")(_device, &create, nullptr, &sem));
        VkSemaphoreGetFdInfoKHR query{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
        query.semaphore = sem;
        query.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        int signal = -1;
        auto status = exportFd(_device, &query, &signal);
        destroy(_device, sem, nullptr);
        check(status);
        return signal;
    }

    template<class T> T proc(const char* name) const {
        auto fn = dawn::native::vulkan::GetInstanceProcAddr(_dawn, name);
        if (!fn)
            throw std::runtime_error(std::string("Missing Vulkan function ") + name);
        return reinterpret_cast<T>(fn);
    }
    static void check(VkResult status) {
        if (status != VK_SUCCESS)
            throw std::runtime_error("Vulkan image export failed (" +
                                     std::to_string(status) + ")");
    }
    WGPUDevice _dawn;
    VkDevice _device = VK_NULL_HANDLE;
    VkImage _image = VK_NULL_HANDLE;
    VkDeviceMemory _memory = VK_NULL_HANDLE;
    VkExternalMemoryImageCreateInfo _external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    PFN_vkDestroyDevice _destroyDevice = nullptr;
    PFN_vkDestroyImage _destroyImage = nullptr;
    PFN_vkFreeMemory _freeMemory = nullptr;
};

// Both directions share the allocation, Vulkan layouts and Dawn -> CUDA fence.
class VulkanCudaSharedImage {
  public:
    VulkanCudaSharedImage() = default;
    VulkanCudaSharedImage(const VulkanCudaSharedImage&) = delete;
    VulkanCudaSharedImage& operator=(const VulkanCudaSharedImage&) = delete;

    wgpu::Texture texture;

  protected:
    ~VulkanCudaSharedImage() {
        if (_array)
            cudaFreeMipmappedArray(_array);
        if (_memory)
            cudaDestroyExternalMemory(_memory);
    }

    void importImage(const wgpu::Device& device, VulkanImageExport& image) {
        wgpu::SharedTextureMemoryOpaqueFDDescriptor opaque{};
        opaque.vkImageCreateInfo = &image.info;
        opaque.memoryFD = image.fd;
        opaque.memoryTypeIndex = image.type;
        opaque.allocationSize = image.size;
        opaque.dedicatedAllocation = true;
        wgpu::SharedTextureMemoryDescriptor desc{};
        desc.nextInChain = &opaque;
        _shared = device.ImportSharedTextureMemory(&desc);
        texture = _shared.CreateTexture();

        cudaExternalMemoryHandleDesc handle{};
        handle.type = cudaExternalMemoryHandleTypeOpaqueFd;
        handle.handle.fd = image.fd;
        handle.flags = cudaExternalMemoryDedicated;
        handle.size = image.size;
        checkCudaInterop(cudaImportExternalMemory(&_memory, &handle), "import shared Vulkan memory");
        image.fd = -1; // CUDA owns the fd after a successful import.
        cudaExternalMemoryMipmappedArrayDesc mapped{};
        mapped.extent = {image.info.extent.width, image.info.extent.height, 0};
        mapped.formatDesc = {8, 8, 8, 8, cudaChannelFormatKindUnsigned};
        mapped.numLevels = 1;
        checkCudaInterop(cudaExternalMemoryGetMappedMipmappedArray(&_array, _memory, &mapped),
                         "map shared Vulkan image");
        checkCudaInterop(cudaGetMipmappedArrayLevel(&_level, _array, 0),
                         "shared Vulkan mip level");
    }

    static cudaExternalSemaphore_t importSemaphore(int fd) {
        cudaExternalSemaphoreHandleDesc handle{};
        handle.type = cudaExternalSemaphoreHandleTypeOpaqueFd;
        handle.handle.fd = dup(fd);
        if (handle.handle.fd < 0)
            throw std::runtime_error("Could not duplicate semaphore");
        cudaExternalSemaphore_t semaphore{};
        auto result = cudaImportExternalSemaphore(&semaphore, &handle);
        if (result != cudaSuccess) {
            close(handle.handle.fd);
            checkCudaInterop(result, "import semaphore");
        }
        return semaphore;
    }

    void acquire(const wgpu::SharedFence* ready = nullptr) {
        const uint64_t value = 1;
        wgpu::SharedTextureMemoryBeginAccessDescriptor access{};
        access.nextInChain = &_layout;
        access.initialized = _initialized;
        if (ready) {
            access.fenceCount = 1;
            access.fences = ready;
            access.signaledValues = &value;
        }
        if (_shared.BeginAccess(texture, &access) != wgpu::Status::Success)
            throw std::runtime_error("Could not acquire shared Vulkan image");
    }

    cudaExternalSemaphore_t releaseToCuda() {
        wgpu::SharedTextureMemoryVkImageLayoutEndState layout{};
        wgpu::SharedTextureMemoryEndAccessState end{};
        end.nextInChain = &layout;
        if (_shared.EndAccess(texture, &end) != wgpu::Status::Success || end.fenceCount != 1)
            throw std::runtime_error("Could not release shared image");
        _layout.oldLayout = layout.oldLayout;
        _layout.newLayout = layout.newLayout;
        _initialized = true;
        wgpu::SharedFenceVkSemaphoreOpaqueFDExportInfo opaque{};
        wgpu::SharedFenceExportInfo info{};
        info.nextInChain = &opaque;
        end.fences[0].ExportInfo(&info);
        if (info.type != wgpu::SharedFenceType::VkSemaphoreOpaqueFD)
            throw std::runtime_error("Expected an opaque semaphore");
        return importSemaphore(opaque.handle);
    }

    cudaArray_t _level = nullptr;

  private:
    wgpu::SharedTextureMemory _shared;
    wgpu::SharedTextureMemoryVkImageLayoutBeginState _layout{};
    bool _initialized = false;
    cudaExternalMemory_t _memory = nullptr;
    cudaMipmappedArray_t _array = nullptr;
};

// One reusable WebGPU copy destination and CUDA texture, with exclusive access.
// Dawn signals a binary semaphore per release. CUDA only reads the image,
// and a completion event protects its next overwrite, resize and destruction.
class VulkanCudaImage final : public VulkanCudaSharedImage {
  public:
    VulkanCudaImage() = default;
    VulkanCudaImage(const VulkanCudaImage&) = delete;
    VulkanCudaImage& operator=(const VulkanCudaImage&) = delete;
    ~VulkanCudaImage() {
        if (_ready)
            cudaEventSynchronize(_ready);
        if (_wait)
            cudaDestroyExternalSemaphore(_wait);
        if (_ready)
            cudaEventDestroy(_ready);
        if (_reader)
            cudaDestroyTextureObject(_reader);
    }

    void initialize(const wgpu::Device& device, const wgpu::Adapter& adapter,
                    int deviceId, uint32_t width, uint32_t height) {
        VulkanImageExport image(device);
        image.allocate(image.findAdapter(deviceId, adapter), width, height, false);
        importImage(device, image);
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = _level;
        cudaTextureDesc sampling{};
        sampling.addressMode[0] = sampling.addressMode[1] = cudaAddressModeClamp;
        sampling.readMode = cudaReadModeElementType;
        checkCudaInterop(cudaCreateTextureObject(&_reader, &resource, &sampling, nullptr),
                         "camera CUDA texture");
        checkCudaInterop(cudaEventCreateWithFlags(&_ready, cudaEventDisableTiming),
                         "camera CUDA completion event");
    }

    void begin() {
        if (_wait) {
            checkCudaInterop(cudaEventSynchronize(_ready), "reuse shared camera image");
            checkCudaInterop(cudaDestroyExternalSemaphore(_wait), "release camera semaphore");
            _wait = nullptr;
        }
        acquire();
    }

    void finish(const CudaImageBatch& batch, size_t first, size_t count, int columns) {
        _wait = releaseToCuda();
        const auto stream = reinterpret_cast<cudaStream_t>(batch.stream);
        cudaExternalSemaphoreWaitParams wait{};
        checkCudaInterop(cudaWaitExternalSemaphoresAsync(&_wait, &wait, 1, stream),
                         "wait for WebGPU camera images");
        try {
            unpackCudaImages(batch, first, count, _reader, columns);
            checkCudaInterop(cudaEventRecord(_ready, stream), "record camera CUDA completion");
        } catch (...) {
            cudaStreamSynchronize(stream);
            throw;
        }
    }

  private:
    cudaTextureObject_t _reader = 0;
    cudaEvent_t _ready = nullptr;
    cudaExternalSemaphore_t _wait = nullptr;
};

} // namespace KE::Backend
