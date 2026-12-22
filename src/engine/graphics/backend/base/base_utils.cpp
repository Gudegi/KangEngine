#include "base_utils.hpp"
#include "graphics_device.hpp"
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include <cstdio>
#include <iostream>
#include <memory>

namespace KE {
namespace Backend {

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

