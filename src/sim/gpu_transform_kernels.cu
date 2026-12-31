#include "sim/gpu_transform_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace KE {
namespace Sim {
namespace {

constexpr int kMaxMappedArticulationLinks = 128;

struct MappedTransformPointers {
    float* links[kMaxMappedArticulationLinks];
};

struct LocalTransform {
    float values[16];
};

void checkCUDA(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(result));
}

__device__ void quatToMat3(float x, float y, float z, float w, float* m) {
    const float xx = x * x;
    const float yy = y * y;
    const float zz = z * z;
    const float xy = x * y;
    const float xz = x * z;
    const float yz = y * z;
    const float wx = w * x;
    const float wy = w * y;
    const float wz = w * z;

    m[0] = 1.0f - 2.0f * (yy + zz);
    m[1] = 2.0f * (xy + wz);
    m[2] = 2.0f * (xz - wy);

    m[4] = 2.0f * (xy - wz);
    m[5] = 1.0f - 2.0f * (xx + zz);
    m[6] = 2.0f * (yz + wx);

    m[8] = 2.0f * (xz + wy);
    m[9] = 2.0f * (yz - wx);
    m[10] = 1.0f - 2.0f * (xx + yy);
}

__global__ void rigidStateToMat4Kernel(const float* rigidState, float* out,
                                       int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const float* row = rigidState + static_cast<size_t>(i) * 13;
    float* m = out + static_cast<size_t>(i) * 16;

    quatToMat3(row[3], row[4], row[5], row[6], m);
    m[3] = 0.0f;
    m[7] = 0.0f;
    m[11] = 0.0f;
    m[12] = row[0];
    m[13] = row[1];
    m[14] = row[2];
    m[15] = 1.0f;
}

__global__ void indexedRigidStateToMat4Kernel(const float* rigidState,
                                              const int* rigidRows,
                                              float* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const int rowIndex = rigidRows[i];
    const float* row = rigidState + static_cast<size_t>(rowIndex) * 13;
    float* m = out + static_cast<size_t>(i) * 16;

    quatToMat3(row[3], row[4], row[5], row[6], m);
    m[3] = 0.0f;
    m[7] = 0.0f;
    m[11] = 0.0f;
    m[12] = row[0];
    m[13] = row[1];
    m[14] = row[2];
    m[15] = 1.0f;
}

__global__ void rigidStateToMappedMat4Kernel(
    const float* rigidState, const int* rigidRows, LocalTransform local,
    float* out, int count, int stateCount) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;

    const int rowIndex = rigidRows[index];
    // Invalid metadata must fail before it can address another GPU allocation.
    if (rowIndex < 0 || rowIndex >= stateCount) {
        __trap();
        return;
    }
    const float* row = rigidState + static_cast<size_t>(rowIndex) * 13;
    float rotation[16];
    quatToMat3(row[3], row[4], row[5], row[6], rotation);
    float* matrix = out + static_cast<size_t>(index) * 16;

    // Actor pose * local matrix preserves local translation, rotation, and scale.
    for (int col = 0; col < 4; ++col) {
        const float* source = local.values + col * 4;
        for (int axis = 0; axis < 3; ++axis)
            matrix[col * 4 + axis] = rotation[axis] * source[0] +
                rotation[4 + axis] * source[1] +
                rotation[8 + axis] * source[2] + row[axis] * source[3];
        matrix[col * 4 + 3] = source[3];
    }
}

template <typename Output>
__global__ void articulationLinkStateToMat4Kernel(
    const float* linkState, const int* articulationRows,
    const int* linkIndices, Output out, int envCount, int partCount,
    int articulationCount, int maxLinks) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= envCount * partCount)
        return;

    // Several material parts can reference the same physical link.
    const int part = index / envCount;
    const int env = index % envCount;
    const int articulation = articulationRows[env];
    const int link = linkIndices[part];
    if (articulation < 0 || articulation >= articulationCount ||
        link < 0 || link >= maxLinks) {
        __trap();
        return;
    }
    const size_t stateRow = static_cast<size_t>(articulation) * maxLinks + link;
    const float* row = linkState + stateRow * 13;
    float* m;
    if constexpr (std::is_pointer_v<Output>)
        m = out + static_cast<size_t>(index) * 16;
    else
        m = out.links[part] + static_cast<size_t>(env) * 16;

    quatToMat3(row[3], row[4], row[5], row[6], m);
    m[3] = 0.0f;
    m[7] = 0.0f;
    m[11] = 0.0f;
    m[12] = row[0];
    m[13] = row[1];
    m[14] = row[2];
    m[15] = 1.0f;
}

void validateMat4Output(const GpuArrayView& transforms, int count) {
    const bool cudaAccessible =
        transforms.memoryType == SimMemoryType::CUDADevice ||
        transforms.memoryType == SimMemoryType::OpenGLBuffer;
    if (!cudaAccessible || transforms.dtype != SimDType::Float32 ||
        !transforms.data)
        throw std::runtime_error(
            "transform output must be a non-null CUDA float32 view");
    if (transforms.shape.size() != 3 || transforms.shape[0] < count ||
        transforms.shape[1] != 4 || transforms.shape[2] != 4)
        throw std::runtime_error(
            "transform output must have shape [N, 4, 4]");
}

void validateIndexView(const GpuArrayView& indices, int count,
                       int deviceId) {
    if (!indices.isCUDA() || indices.dtype != SimDType::Int32 ||
        !indices.data)
        throw std::runtime_error(
            "GPU transform indices must be a non-null CUDA int32 view");
    if (indices.shape.size() != 1 || indices.shape[0] != count)
        throw std::runtime_error(
            "GPU transform indices must have shape [N]");
    if (deviceId >= 0 && indices.deviceId >= 0 &&
        indices.deviceId != deviceId)
        throw std::runtime_error(
            "GPU transform indices and state must use the same CUDA device");
}

cudaStream_t transformStream(const GpuArrayView& state,
                             const GpuArrayView& transforms) {
    auto stream = reinterpret_cast<cudaStream_t>(transforms.streamHandle);
    if (state.readyEventHandle != 0) {
        auto event = reinterpret_cast<cudaEvent_t>(state.readyEventHandle);
        checkCUDA(cudaStreamWaitEvent(stream, event, 0),
                  "cudaStreamWaitEvent(state to mat4)");
    }
    return stream;
}

void validateContiguous(const GpuArrayView& view,
                        std::initializer_list<int64_t> strides,
                        const char* name) {
    if (!view.strides.empty() &&
        !std::equal(view.strides.begin(), view.strides.end(), strides.begin(),
                    strides.end()))
        throw std::runtime_error(std::string(name) + " must be contiguous");
}

void validateInputStream(const GpuArrayView& view, uint64_t outputStream,
                         const char* name) {
    if (view.streamHandle != outputStream && view.readyEventHandle == 0)
        throw std::runtime_error(std::string(name) +
            " requires a ready event when produced on another CUDA stream");
}

void waitForInput(const GpuArrayView& view, cudaStream_t stream) {
    if (view.readyEventHandle != 0)
        checkCUDA(cudaStreamWaitEvent(
                      stream, reinterpret_cast<cudaEvent_t>(view.readyEventHandle), 0),
                  "cudaStreamWaitEvent(mapped rigid transforms)");
}

int validateArticulationGather(const GpuArrayView& state,
                               const GpuArrayView& rows,
                               const GpuArrayView& links, int partCount) {
    constexpr int limit = std::numeric_limits<int>::max();
    if (!state.isCUDA() || state.dtype != SimDType::Float32 || !state.data ||
        state.shape.size() != 3 || state.shape[2] != 13 ||
        state.shape[0] <= 0 || state.shape[0] > limit ||
        state.shape[1] <= 0 || state.shape[1] > limit)
        throw std::runtime_error(
            "articulation link state must be a non-null CUDA float32 [A, L, 13] view");
    if (partCount < 0 || rows.shape.size() != 1 || rows.shape[0] < 0 ||
        rows.shape[0] > limit / std::max(1, partCount))
        throw std::runtime_error("invalid articulation transform dimensions");

    const int envCount = static_cast<int>(rows.shape[0]);
    validateIndexView(rows, envCount, state.deviceId);
    validateIndexView(links, partCount, state.deviceId);
    return envCount;
}

template <typename Output>
void gatherArticulationTransforms(const GpuArrayView& state,
                                  const GpuArrayView& rows,
                                  const GpuArrayView& links,
                                  const GpuArrayView& destination,
                                  const Output& output, int envCount,
                                  int partCount, int firstPart = 0) {
    if (envCount == 0 || partCount == 0)
        return;
    if (state.deviceId >= 0)
        checkCUDA(cudaSetDevice(state.deviceId), "cudaSetDevice");
    auto stream = transformStream(state, destination);
    constexpr int blockSize = 256;
    const int gridSize = (envCount * partCount - 1) / blockSize + 1;
    articulationLinkStateToMat4Kernel<<<gridSize, blockSize, 0, stream>>>(
        static_cast<const float*>(state.data),
        static_cast<const int*>(rows.data),
        static_cast<const int*>(links.data) + firstPart, output, envCount,
        partCount, static_cast<int>(state.shape[0]),
        static_cast<int>(state.shape[1]));
    checkCUDA(cudaGetLastError(), "articulationLinkStateToMat4Kernel");
}

} // namespace


CUDAExternalTransformBuffer::CUDAExternalTransformBuffer(
    int count, int deviceId, std::string name) {
    allocate(count, deviceId, std::move(name));
}

CUDAExternalTransformBuffer::~CUDAExternalTransformBuffer() { release(); }

void CUDAExternalTransformBuffer::allocate(int count, int deviceId,
                                             std::string name) {
    if (count < 0)
        throw std::runtime_error(
            "CUDAExternalTransformBuffer count cannot be negative");
    release();
    if (count == 0)
        return;

    checkCUDA(cudaSetDevice(deviceId),
              "cudaSetDevice(CUDAExternalTransformBuffer)");
    void* data = nullptr;
    checkCUDA(cudaMalloc(&data, sizeof(float) * static_cast<size_t>(count) * 16),
              "cudaMalloc(CUDAExternalTransformBuffer)");

    _count = count;
    _view.data = data;
    _view.memoryType = SimMemoryType::CUDADevice;
    _view.dtype = SimDType::Float32;
    _view.lifetime = SimLifetimePolicy::ExternalOwner;
    _view.deviceId = deviceId;
    _view.shape = {count, 4, 4};
    _view.strides = {16, 4, 1};
    _view.name = std::move(name);
}

void CUDAExternalTransformBuffer::release() {
    if (_view.data)
        cudaFree(_view.data);
    _count = 0;
    _view = {};
}

uint64_t CUDAExternalTransformBuffer::incrementVersion() {
    return ++_view.version;
}

// Convert PhysX rigid state rows into renderer Mat4 transforms.
void launchRigidStateToMat4CUDA(const GpuArrayView& rigidState,
                                GpuArrayView& transforms, int count) {
    if (!rigidState.isCUDA() || !transforms.isCUDA())
        throw std::runtime_error(
            "launchRigidStateToMat4CUDA requires CUDADevice views");
    if (rigidState.dtype != SimDType::Float32 ||
        transforms.dtype != SimDType::Float32)
        throw std::runtime_error(
            "launchRigidStateToMat4CUDA requires float32 views");
    if (!rigidState.data || !transforms.data)
        throw std::runtime_error(
            "launchRigidStateToMat4CUDA requires non-null buffers");
    if (rigidState.shape.size() != 2 || rigidState.shape[1] != 13)
        throw std::runtime_error(
            "rigid state view must have shape [N, 13]");
    if (transforms.shape.size() != 3 || transforms.shape[1] != 4 ||
        transforms.shape[2] != 4)
        throw std::runtime_error(
            "transform view must have shape [N, 4, 4]");
    if (count < 0 || rigidState.shape[0] < count || transforms.shape[0] < count)
        throw std::runtime_error(
            "launchRigidStateToMat4CUDA count exceeds view shape");

    if (rigidState.deviceId >= 0)
        checkCUDA(cudaSetDevice(rigidState.deviceId), "cudaSetDevice");

    auto stream = reinterpret_cast<cudaStream_t>(rigidState.streamHandle);
    if (rigidState.readyEventHandle != 0) {
        auto event = reinterpret_cast<cudaEvent_t>(rigidState.readyEventHandle);
        checkCUDA(cudaStreamWaitEvent(stream, event, 0),
                  "cudaStreamWaitEvent(rigid state to mat4)");
    }

    const int blockSize = 256;
    const int gridSize = (count + blockSize - 1) / blockSize;
    rigidStateToMat4Kernel<<<gridSize, blockSize, 0, stream>>>(
        static_cast<const float*>(rigidState.data),
        static_cast<float*>(transforms.data), count);
    checkCUDA(cudaGetLastError(), "rigidStateToMat4Kernel");
}

void launchIndexedRigidStateToMat4CUDA(const GpuArrayView& rigidState,
                                       const GpuArrayView& rigidRows,
                                       GpuArrayView& transforms) {
    if (!rigidState.isCUDA() || rigidState.dtype != SimDType::Float32 ||
        !rigidState.data || rigidState.shape.size() != 2 ||
        rigidState.shape[1] != 13)
        throw std::runtime_error(
            "rigid state must be a non-null CUDA float32 [N, 13] view");
    const int count = static_cast<int>(rigidRows.shape.empty()
                                           ? 0
                                           : rigidRows.shape[0]);
    validateIndexView(rigidRows, count, rigidState.deviceId);
    validateMat4Output(transforms, count);
    if (rigidState.deviceId >= 0 && transforms.deviceId >= 0 &&
        rigidState.deviceId != transforms.deviceId)
        throw std::runtime_error(
            "rigid state and transform output must use the same CUDA device");
    if (count == 0)
        return;

    if (rigidState.deviceId >= 0)
        checkCUDA(cudaSetDevice(rigidState.deviceId), "cudaSetDevice");
    auto stream = transformStream(rigidState, transforms);
    const int blockSize = 256;
    const int gridSize = (count + blockSize - 1) / blockSize;
    indexedRigidStateToMat4Kernel<<<gridSize, blockSize, 0, stream>>>(
        static_cast<const float*>(rigidState.data),
        static_cast<const int*>(rigidRows.data),
        static_cast<float*>(transforms.data), count);
    checkCUDA(cudaGetLastError(), "indexedRigidStateToMat4Kernel");
}

void launchRigidStateToMappedMat4CUDA(
    const GpuArrayView& rigidState, const GpuArrayView& rigidRows,
    const std::vector<std::array<float, 16>>& localTransforms,
    const std::vector<GpuArrayView>& mappedTransforms) {
    if (localTransforms.size() != mappedTransforms.size())
        throw std::runtime_error(
            "each rigid local transform requires one mapped output buffer");
    if (mappedTransforms.empty())
        return;

    // Validate metadata before scheduling writes into CUDA-accessible memory.
    if (!rigidState.isCUDA() || rigidState.dtype != SimDType::Float32 ||
        !rigidState.data || rigidState.shape.size() != 2 ||
        rigidState.shape[1] != 13 || rigidState.shape[0] <= 0 ||
        rigidState.shape[0] > std::numeric_limits<int>::max())
        throw std::runtime_error(
            "rigid state must be a non-null CUDA float32 [R, 13] view");
    if (rigidState.deviceId < 0)
        throw std::runtime_error("rigid state requires an explicit CUDA device");
    if (rigidRows.shape.size() != 1 || rigidRows.shape[0] < 0 ||
        rigidRows.shape[0] > std::numeric_limits<int>::max())
        throw std::runtime_error("rigid rows must have shape [N]");
    const int count = static_cast<int>(rigidRows.shape[0]);
    validateIndexView(rigidRows, count, rigidState.deviceId);
    if (rigidRows.deviceId != rigidState.deviceId)
        throw std::runtime_error(
            "rigid rows and state must use the same CUDA device");
    validateContiguous(rigidState, {13, 1}, "rigid state");
    validateContiguous(rigidRows, {1}, "rigid rows");

    const uint64_t streamHandle = mappedTransforms.front().streamHandle;
    for (size_t part = 0; part < mappedTransforms.size(); ++part) {
        const auto& output = mappedTransforms[part];
        validateMat4Output(output, count);
        validateContiguous(output, {16, 4, 1}, "mapped rigid output");
        if (output.deviceId != rigidState.deviceId ||
            output.streamHandle != streamHandle)
            throw std::runtime_error(
                "mapped rigid outputs must use the state device and one CUDA stream");
        for (float value : localTransforms[part])
            if (!std::isfinite(value))
                throw std::runtime_error("rigid local transforms must be finite");
    }
    validateInputStream(rigidState, streamHandle, "rigid state");
    validateInputStream(rigidRows, streamHandle, "rigid rows");
    if (count == 0)
        return;

    // Both state and cached row indices can have independent producer streams.
    checkCUDA(cudaSetDevice(rigidState.deviceId), "cudaSetDevice");
    auto stream = reinterpret_cast<cudaStream_t>(streamHandle);
    waitForInput(rigidState, stream);
    waitForInput(rigidRows, stream);

    const int blockSize = 256;
    const int gridSize = (count - 1) / blockSize + 1;
    for (size_t part = 0; part < mappedTransforms.size(); ++part) {
        LocalTransform local;
        std::copy(localTransforms[part].begin(), localTransforms[part].end(),
                  local.values);
        rigidStateToMappedMat4Kernel<<<gridSize, blockSize, 0, stream>>>(
            static_cast<const float*>(rigidState.data),
            static_cast<const int*>(rigidRows.data), local,
            static_cast<float*>(mappedTransforms[part].data), count,
            static_cast<int>(rigidState.shape[0]));
        checkCUDA(cudaGetLastError(), "rigidStateToMappedMat4Kernel");
    }
}

void launchArticulationLinkStateToMat4CUDA(
    const GpuArrayView& articulationLinkState,
    const GpuArrayView& articulationRows, const GpuArrayView& linkIndices,
    GpuArrayView& transforms, int linkCount) {
    const int envCount = validateArticulationGather(
        articulationLinkState, articulationRows, linkIndices, linkCount);
    if (!transforms.isCUDA() || transforms.dtype != SimDType::Float32 ||
        !transforms.data || transforms.shape.size() != 4 ||
        transforms.shape[0] < linkCount ||
        transforms.shape[1] != envCount || transforms.shape[2] != 4 ||
        transforms.shape[3] != 4)
        throw std::runtime_error(
            "articulation transform output must have shape [L, N, 4, 4]");
    if (articulationLinkState.deviceId >= 0 && transforms.deviceId >= 0 &&
        articulationLinkState.deviceId != transforms.deviceId)
        throw std::runtime_error(
            "articulation state and transforms must use the same CUDA device");
    gatherArticulationTransforms(
        articulationLinkState, articulationRows, linkIndices, transforms,
        static_cast<float*>(transforms.data), envCount, linkCount);
}

void launchArticulationLinkStateToMappedMat4CUDA(
    const GpuArrayView& articulationLinkState,
    const GpuArrayView& articulationRows, const GpuArrayView& linkIndices,
    const std::vector<GpuArrayView>& mappedTransforms) {
    if (mappedTransforms.empty())
        return;
    if (mappedTransforms.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("too many mapped articulation parts");
    const int linkCount = static_cast<int>(mappedTransforms.size());
    const int envCount = validateArticulationGather(
        articulationLinkState, articulationRows, linkIndices, linkCount);

    const uint64_t streamHandle = mappedTransforms.front().streamHandle;
    for (int link = 0; link < linkCount; ++link) {
        const auto& output = mappedTransforms[static_cast<size_t>(link)];
        validateMat4Output(output, envCount);
        validateContiguous(output, {16, 4, 1}, "mapped articulation output");
        if (output.deviceId != articulationLinkState.deviceId)
            throw std::runtime_error(
                "mapped articulation outputs must use the state device");
        if (output.streamHandle != streamHandle)
            throw std::runtime_error(
                "mapped articulation outputs must use one CUDA stream");
    }

    // Split multi-material robots to fit the kernel's pointer array.
    for (int first = 0; first < linkCount;) {
        const int count =
            std::min(linkCount - first, kMaxMappedArticulationLinks);
        MappedTransformPointers outputs{};
        for (int i = 0; i < count; ++i)
            outputs.links[i] =
                static_cast<float*>(mappedTransforms[first + i].data);
        gatherArticulationTransforms(articulationLinkState, articulationRows,
                                     linkIndices, mappedTransforms.front(),
                                     outputs, envCount, count, first);
        first += count;
    }
}

} // namespace Sim
} // namespace KE
