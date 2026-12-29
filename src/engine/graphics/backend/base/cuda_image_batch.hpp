#pragma once

#include <cstddef>
#include <cstdint>

namespace KE::Backend {

class CommandEncoder;
class Framebuffer;
class RenderTarget;

// All destinations belong to the caller and use a single CUDA device and stream.
// The graphics side packs active planes in color, depth, normal, ID order.
struct CudaImageBatch {
    int width, height;
    size_t count;
    // The final strip can have fewer rows than the shared texture.
    size_t pixelCount;
    uint8_t* color;
    bool withAlpha;
    float* depth;
    float* normals;
    int32_t* labels;
    uint64_t stream;
    int tileWidth = 0, tileHeight = 0;

    int planes() const {
        return int(color != nullptr) + int(depth != nullptr) +
               int(normals != nullptr) + int(labels != nullptr);
    }
};

class CudaImageOutput {
  public:
    explicit CudaImageOutput(int device) : deviceId(device) {}
    virtual ~CudaImageOutput() = default;
    const int deviceId;
    // WebGPU can append the copy to a camera encoder and submit it here.
    virtual void capture(const CudaImageBatch& batch, size_t view, Framebuffer* color,
                         RenderTarget* surfaces, CommandEncoder* shared) = 0;
};

} // namespace KE::Backend
