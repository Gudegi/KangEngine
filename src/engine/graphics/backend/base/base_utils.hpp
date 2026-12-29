#ifndef _BASE_UTILS_HPP_
#define _BASE_UTILS_HPP_

#include "graphics_device.hpp"

namespace KE {
namespace Backend {

TextureDesc loadImage(const std::string path, bool flip=false, bool srgb=false);

// Packed rows already have the requested output channels in RGB(A) order.
enum class ReadbackLayout { Packed, RGBA, BGRA };

void copyColorRows(const uint8_t* source, uint8_t* destination, int width,
                   int height, size_t pitch, size_t count, bool reverseRows,
                   ReadbackLayout layout, bool withAlpha, int lastHeight = 0);

} // namespace Backend
} // namespace KE

#endif
