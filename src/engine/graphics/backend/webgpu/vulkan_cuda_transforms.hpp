#pragma once

// CUDA -> shared Vulkan texture -> WebGPU instance buffers.
#include "../base/graphics_device.hpp"
#include "vulkan_cuda_image.hpp"
#include <array>
#include <numeric>

namespace KE::Backend {

// The first destination owns the reusable allocation for a mapped batch.
// Each part starts on a row boundary. RGBA8 carries raw bytes.
class VulkanCudaTransforms final : private VulkanCudaSharedImage {
  public:
    static constexpr uint32_t RowBytes = 4096;
    static constexpr uint32_t Width = RowBytes / 4;
    static size_t rows(size_t bytes) {
        return (bytes + RowBytes - 1) / RowBytes;
    }

    struct Part {
        size_t bytes;
        size_t firstRow;
    };

    explicit VulkanCudaTransforms(int deviceId) : deviceId(deviceId) {}
    ~VulkanCudaTransforms() {
        CudaInteropDevice device(deviceId);
        for (auto& slot : _waits) {
            if (slot.completed)
                cudaEventSynchronize(slot.completed);
            if (slot.semaphore)
                cudaDestroyExternalSemaphore(slot.semaphore);
            if (slot.completed)
                cudaEventDestroy(slot.completed);
        }
        if (_signal)
            cudaDestroyExternalSemaphore(_signal);
        if (_data)
            cudaFree(_data);
    }

    void initialize(const wgpu::Device& device, const wgpu::Adapter& adapter,
                    const wgpu::Queue& queue, uint32_t height,
                    cudaStream_t stream) {
        VulkanImageExport image(device);
        image.allocate(image.findAdapter(deviceId, adapter), Width, height,
                       true);
        importImage(device, image);
        checkCudaInterop(cudaMalloc(reinterpret_cast<void**>(&_data),
                                    size_t(height) * RowBytes),
                         "allocate CUDA transforms");

        wgpu::SharedFenceVkSemaphoreOpaqueFDDescriptor semaphore{};
        semaphore.handle = image.signalFd;
        wgpu::SharedFenceDescriptor fence{};
        fence.nextInChain = &semaphore;
        _ready = device.ImportSharedFence(&fence);
        _signal = importSemaphore(image.signalFd);

        // Establish Dawn's initial image layout before the first CUDA write.
        acquire();
        wgpu::TexelCopyTextureInfo dst{};
        dst.texture = texture;
        wgpu::TexelCopyBufferLayout layout{};
        wgpu::Extent3D pixel{1, 1, 1};
        const uint32_t zero = 0;
        queue.WriteTexture(&dst, &zero, sizeof(zero), &layout, &pixel);
        queue.Submit(0, nullptr);
        waitForRelease(stream);
    }

    uint32_t capacity() const { return texture.GetHeight(); }
    size_t payloadBytes() const {
        return std::accumulate(
            _parts.begin(), _parts.end(), size_t{0},
            [](size_t sum, const Part& part) { return sum + part.bytes; });
    }

    void map(const std::vector<Buffer*>& buffers,
             std::vector<Sim::GpuArrayView>& views, std::vector<Part>& parts,
             uint32_t height, cudaStream_t stream) {
        // A new producer stream must also wait for the previous WebGPU read.
        if (_stream != stream)
            checkCudaInterop(cudaStreamWaitEvent(stream, _lastRelease, 0),
                             "switch transform stream");

        _destinations = buffers;
        _parts.swap(parts);
        _height = height;
        for (size_t i = 0; i < views.size(); ++i) {
            auto& view = views[i];
            view.data = _data + _parts[i].firstRow * RowBytes;
            view.deviceId = deviceId;
            view.streamHandle = reinterpret_cast<uint64_t>(stream);
            view.memoryType = Sim::SimMemoryType::CUDADevice;
        }
        _stream = stream;
    }

    bool matches(const std::vector<Buffer*>& buffers, int id,
                 cudaStream_t stream) const {
        return deviceId == id && _stream == stream && _destinations == buffers;
    }

    template <class GetBuffer>
    void unmap(const wgpu::Device& device, const wgpu::Queue& queue,
               GetBuffer getBuffer) {
        checkCudaInterop(cudaMemcpy2DToArrayAsync(
                             _level, 0, 0, _data, RowBytes, RowBytes, _height,
                             cudaMemcpyDeviceToDevice, _stream),
                         "copy CUDA transforms to Vulkan image");
        cudaExternalSemaphoreSignalParams signal{};
        checkCudaInterop(
            cudaSignalExternalSemaphoresAsync(&_signal, &signal, 1, _stream),
            "signal CUDA transforms");

        acquire(&_ready);
        auto encoder = device.CreateCommandEncoder();
        wgpu::TexelCopyTextureInfo src{};
        src.texture = texture;
        wgpu::TexelCopyBufferInfo dst{};
        dst.layout.bytesPerRow = RowBytes;
        for (size_t i = 0; i < _parts.size(); ++i) {
            dst.buffer = getBuffer(_destinations[i]);
            dst.layout.offset = 0;
            src.origin.y = _parts[i].firstRow;
            const uint32_t full = _parts[i].bytes / RowBytes;
            const uint32_t tail = _parts[i].bytes % RowBytes;
            if (full) {
                wgpu::Extent3D extent{Width, full, 1};
                encoder.CopyTextureToBuffer(&src, &dst, &extent);
                src.origin.y += full;
            }
            // Never copy row padding past the end of a vertex buffer.
            if (tail) {
                dst.layout.offset = size_t(full) * RowBytes;
                wgpu::Extent3D extent{tail / 4, 1, 1};
                encoder.CopyTextureToBuffer(&src, &dst, &extent);
            }
        }
        auto commands = encoder.Finish();
        queue.Submit(1, &commands);
        waitForRelease(_stream);
        _destinations.clear();
    }

    const int deviceId;

  private:
    // Dawn exports a new semaphore per release. Retire it only after CUDA
    // consumes the wait, without synchronizing the current frame on the host.
    void waitForRelease(cudaStream_t stream) {
        auto& slot = _waits[_next++ % _waits.size()];
        if (slot.semaphore) {
            checkCudaInterop(cudaEventSynchronize(slot.completed),
                             "retire CUDA transform wait");
            checkCudaInterop(cudaDestroyExternalSemaphore(slot.semaphore),
                             "release transform fence");
            slot.semaphore = nullptr;
        } else {
            checkCudaInterop(cudaEventCreateWithFlags(&slot.completed,
                                                      cudaEventDisableTiming),
                             "create transform release event");
        }
        slot.semaphore = releaseToCuda();
        cudaExternalSemaphoreWaitParams wait{};
        checkCudaInterop(
            cudaWaitExternalSemaphoresAsync(&slot.semaphore, &wait, 1, stream),
            "wait for WebGPU transform reads");
        try {
            checkCudaInterop(cudaEventRecord(slot.completed, stream),
                             "record transform release");
        } catch (...) {
            cudaStreamSynchronize(stream);
            throw;
        }
        _lastRelease = slot.completed;
        _stream = stream;
    }

    struct Wait {
        cudaExternalSemaphore_t semaphore = nullptr;
        cudaEvent_t completed = nullptr;
    };

    std::array<Wait, 8> _waits{};
    size_t _next = 0;
    cudaEvent_t _lastRelease = nullptr;
    cudaExternalSemaphore_t _signal = nullptr;
    cudaStream_t _stream = nullptr;
    wgpu::SharedFence _ready;
    unsigned char* _data = nullptr;
    uint32_t _height = 0;
    std::vector<Part> _parts;
    std::vector<Buffer*> _destinations;
};

} // namespace KE::Backend
