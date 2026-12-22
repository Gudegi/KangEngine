#pragma once

// CPU capture data and CUDA image handles for external renderers such as ovrtx.

#include <cstdint>
#include <vector>

namespace KE {

// GPU output from backends such as ovrtx, borrowed for window presentation.
// Display-encoded RGBA8 with top-down rows. Valid until
// the next frame, resize, readback, or backend release; wait before reading.
struct CudaRenderImage {
    int width = 0, height = 0;
    int device = 0;
    uintptr_t array = 0;
    uintptr_t readyEvent = 0;
};

struct RenderImage {
    int width = 0;
    int height = 0;
    // Packed RGB8 or straight-alpha RGBA8 after tone mapping and gamma.
    std::vector<uint8_t> pixels;
    int channels = 3;

    bool hasPackedPixels() const {
        return width > 0 && height > 0 && (channels == 3 || channels == 4) &&
               pixels.size() == std::size_t(width) * height * channels;
    }
};

struct RenderImageCapture {
    uint64_t requestId = 0;
    RenderImage image;
};

} // namespace KE
