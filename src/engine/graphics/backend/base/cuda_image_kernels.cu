#include <cuda_runtime.h>
#include "cuda_image_utils.hpp"
#include "surface_normal.hpp"

namespace KE::Backend {

void validateCudaImages(const CudaImageBatch& batch, int deviceId) {
    auto stream = reinterpret_cast<cudaStream_t>(batch.stream);
    cudaStreamCaptureStatus capture;
    checkCudaInterop(cudaStreamIsCapturing(stream, &capture), "camera CUDA stream");
    if (capture != cudaStreamCaptureStatusNone)
        throw std::runtime_error("Render camera batches outside CUDA graph capture");

    const void* pointers[] = {batch.color, batch.depth, batch.normals, batch.labels};
    for (auto* pointer : pointers) {
        if (!pointer)
            continue;
        cudaPointerAttributes info{};
        checkCudaInterop(cudaPointerGetAttributes(&info, pointer), "camera CUDA destination");
        if (info.type != cudaMemoryTypeDevice || info.device != deviceId)
            throw std::invalid_argument("Camera outputs must be on the same CUDA device");
    }
}

namespace {

struct BottomUpBuffer {
    const uint32_t* pixels;
    __device__ uint32_t load(int plane, int x, int y, int width, int height) const {
        return pixels[(size_t(plane) * height + height - 1 - y) * width + x];
    }
};

struct TopDownTexture {
    cudaTextureObject_t texture;
    int columns;
    __device__ uint32_t load(int plane, int x, int y, int width, int height) const {
        const auto v = tex2D<uchar4>(texture, (plane % columns) * width + x + 0.5f,
                                   (plane / columns) * height + y + 0.5f);
        return uint32_t(v.x) | (uint32_t(v.y) << 8) | (uint32_t(v.z) << 16) |
               (uint32_t(v.w) << 24);
    }
};

template <class Source>
__global__ void unpack(CudaImageBatch out, size_t first, int planes, Source source) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out.width || y >= out.height)
        return;
    size_t idx = (first + blockIdx.z) * out.height * out.width;
    if (out.tileWidth && out.tileWidth < out.width) {
        const int tileY = y / out.tileHeight;
        const int tileX = x / out.tileWidth;
        idx += tileY * out.tileHeight * out.width +
               (tileX * out.tileHeight + y % out.tileHeight) * out.tileWidth +
               x % out.tileWidth;
    } else {
        idx += y * out.width + x;
    }
    if (idx >= out.pixelCount)
        return;
    int plane = blockIdx.z * planes;
    auto read = [&] { return source.load(plane++, x, y, out.width, out.height); };
    if (out.color) {
        const uint32_t rgba = read();
        auto* pixel = out.color + idx * (out.withAlpha ? 4 : 3);
        pixel[0] = rgba;
        pixel[1] = rgba >> 8;
        pixel[2] = rgba >> 16;
        if (out.withAlpha)
            pixel[3] = rgba >> 24;
    }
    if (out.depth)
        out.depth[idx] = __uint_as_float(read());
    if (out.normals) {
        const auto n = decodeSurfaceNormal(read());
        out.normals[3 * idx] = n.x;
        out.normals[3 * idx + 1] = n.y;
        out.normals[3 * idx + 2] = n.z;
    }
    if (out.labels)
        out.labels[idx] = int32_t(read());
}

template <class Source>
void launch(const CudaImageBatch& batch, size_t first, size_t count, Source source) {
    dim3 grid((batch.width + 31) / 32, (batch.height + 7) / 8, count);
    unpack<<<grid, dim3(32, 8), 0, reinterpret_cast<cudaStream_t>(batch.stream)>>>(
        batch, first, batch.planes(), source);
    checkCudaInterop(cudaGetLastError(), "unpack camera images");
}
} // namespace

void unpackCudaImages(const CudaImageBatch& batch, size_t first, size_t count,
                      const void* packed) {
    launch(batch, first, count, BottomUpBuffer{static_cast<const uint32_t*>(packed)});
}

void unpackCudaImages(const CudaImageBatch& batch, size_t first, size_t count,
                      cudaTextureObject_t texture, int columns) {
    launch(batch, first, count, TopDownTexture{texture, columns});
}

} // namespace KE::Backend
