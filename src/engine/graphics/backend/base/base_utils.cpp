#include "base_utils.hpp"
#include "graphics_device.hpp"
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace KE {
namespace Backend {

static ColorReadback colorChunk(Texture* texture, uint8_t* pixels, size_t bytes,
                                bool flipY, bool withAlpha, size_t imageIdx,
                                size_t count, int lastHeight) {
    if (!texture || !pixels || imageIdx >= count)
        throw std::invalid_argument("Invalid framebuffer color destination");
    const size_t width = texture->getWidth(), height = texture->getHeight();
    const size_t channels = colorChannels(withAlpha);
    if (!width || !height || width > (SIZE_MAX - 255) / 4 ||
        width > SIZE_MAX / channels / height)
        throw std::invalid_argument("Invalid framebuffer color dimensions");
    const size_t imageBytes = width * height * channels;
    if (lastHeight < 0 || size_t(lastHeight) > height)
        throw std::invalid_argument("Invalid final image height");
    const size_t padding = lastHeight ? (height - lastHeight) * width * channels : 0;
    if (count > SIZE_MAX / imageBytes || bytes != count * imageBytes - padding)
        throw std::invalid_argument("Invalid framebuffer color destination size");
    if (count == 1)
        return {pixels, flipY, withAlpha, 0, 1, lastHeight};

    // Limit staging to 16 MiB or one image, allowing for WebGPU's padded rows.
    constexpr size_t budget = 16 * 1024 * 1024;
    const size_t pitch = (width * 4 + 255) & ~size_t(255);
    const size_t capacity = std::max<size_t>(1, budget / pitch / height);
    const size_t first = imageIdx / capacity * capacity;
    return {pixels + first * imageBytes, flipY, withAlpha,
            imageIdx - first, std::min(count - first, capacity),
            imageIdx + 1 == count ? lastHeight : 0};
}

void Framebuffer::readColorPixelsInto(uint8_t* pixels, size_t bytes, bool flipY,
                                      bool withAlpha, size_t imageIdx, size_t count,
                                      int lastHeight) {
    readColorChunk(colorChunk(getColorTexture(), pixels, bytes, flipY,
                              withAlpha, imageIdx, count, lastHeight));
}

void RenderTarget::readRgba8Into(uint32_t attachment, uint8_t* pixels, size_t bytes,
                                 size_t imageIdx, size_t count, int lastHeight) {
    const auto* view = getDesc().colorAttachments.at(attachment).view;
    if (!view || getSampleCount() != 1 || view->getDesc().baseMipLevel ||
        view->getDesc().baseArrayLayer || getColorFormat(attachment) != TextureFormat::RGBA8Unorm)
        throw std::invalid_argument("Expected a single-sample RGBA8 attachment at mip/layer zero");
    readAttachment(attachment, colorChunk(view->getTexture(), pixels, bytes,
                                          true, true, imageIdx, count, lastHeight));
}

void copyColorRows(const uint8_t* source, uint8_t* destination, int width,
                   int height, size_t pitch, size_t count, bool reverseRows,
                   ReadbackLayout layout, bool withAlpha, int lastHeight) {
    const int channels = colorChannels(withAlpha);
    const size_t stride = size_t(width) * channels;
    for (size_t i = 0; i < count; ++i, source += pitch * height) {
        const int rows = lastHeight && i + 1 == count ? lastHeight : height;
        for (int y = 0; y < rows; ++y, destination += stride) {
            const auto* row = source + (reverseRows ? height - 1 - y : y) * pitch;
            auto* output = destination;
            if (layout == ReadbackLayout::Packed ||
                (layout == ReadbackLayout::RGBA && withAlpha)) {
                std::memcpy(output, row, stride);
                continue;
            }
            if (layout == ReadbackLayout::RGBA) {
                // One unaligned word per pixel. The next RGB overwrites alpha,
                // except on the last pixel where we must stay inside the row.
                for (int x = 1; x < width; ++x, row += 4, output += 3)
                    std::memcpy(output, row, 4);
                std::memcpy(output, row, 3);
                continue;
            }
            for (int x = 0; x < width; ++x, row += 4, output += channels) {
                output[0] = row[2];
                output[1] = row[1];
                output[2] = row[0];
                if (withAlpha)
                    output[3] = row[3];
            }
        }
    }
}

TextureDesc loadImage(const std::string path, bool flip, bool srgb) {
    TextureDesc desc{};
    desc.name = path;
    desc.srgb = srgb;

    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
        std::fopen(path.c_str(), "rb"), std::fclose);
    if (!file)
        return desc;

    // Keep scalar data as R8. Decode all other files directly into the
    // portable RGBA8 layout so both devices budget the actual row pitch.
    int channels = 0;
    if (!srgb && !stbi_info_from_file(file.get(), nullptr, nullptr, &channels))
        return desc;
    desc.channels = channels == 1 ? STBI_grey : STBI_rgb_alpha;
    stbi_set_flip_vertically_on_load_thread(flip);
    desc.data = stbi_load_from_file(file.get(), &desc.width, &desc.height,
                                    &channels, desc.channels);
    stbi_set_flip_vertically_on_load_thread(false);
    if (!desc.data) {
        std::cerr << "Failed to load texture '" << path << "': "
                  << stbi_failure_reason() << std::endl;
        return {};
    }
    return desc;
}

} // namespace Backend
} // namespace KE

