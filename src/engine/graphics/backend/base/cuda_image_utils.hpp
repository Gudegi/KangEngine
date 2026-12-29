#pragma once

#include "cuda_image_batch.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace KE::Backend {

inline void checkCudaInterop(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

class CudaInteropDevice {
  public:
    explicit CudaInteropDevice(int id) noexcept {
        int current;
        status = cudaGetDevice(&current);
        if (status == cudaSuccess && id >= 0 && current != id) {
            status = cudaSetDevice(id);
            if (status == cudaSuccess)
                _previous = current;
        }
    }
    ~CudaInteropDevice() {
        if (_previous >= 0)
            cudaSetDevice(_previous);
    }

    cudaError_t status;

  private:
    int _previous = -1;
};

// Keep staging bounded even when policy buffers contain thousands of images.
inline size_t cudaImageCapacity(const CudaImageBatch& batch) {
    const size_t bytes = size_t(batch.width) * batch.height * 4 * batch.planes();
    const size_t budget = 16 * 1024 * 1024;
    return std::min({batch.count, size_t(65535), std::max(size_t(1), budget / bytes)});
}

void validateCudaImages(const CudaImageBatch& batch, int deviceId);
void unpackCudaImages(const CudaImageBatch& batch, size_t first, size_t count,
                      const void* packed);
void unpackCudaImages(const CudaImageBatch& batch, size_t first, size_t count,
                      cudaTextureObject_t texture, int columns);

} // namespace KE::Backend
