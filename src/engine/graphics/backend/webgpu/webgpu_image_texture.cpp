#include "webgpu_device.hpp"

#ifdef KANGENGINE_USE_WEBGPU
#include "engine/graphics/backend/base/base_utils.hpp"
#include <stb_image.h>
#include <algorithm>

namespace KE::Backend {
namespace {
std::unique_ptr<Texture> uploadCube(WebGPUDevice& device, int side,
                                    const std::vector<uint8_t>& pixels) {
    TextureResourceDesc desc;
    desc.extent = {static_cast<uint32_t>(side), static_cast<uint32_t>(side), 6};
    desc.format = TextureFormat::RGBA8Unorm;
    desc.usage = TextureUsage::TextureBinding | TextureUsage::CopyDst;
    desc.label = "skybox_cube";
    TextureInitialData data{pixels.data(), pixels.size(), size_t(side) * 4};
    return device.createTexture(desc, &data);
}
} // namespace

std::unique_ptr<Texture>
WebGPUDevice::createCubemapTexture(const std::string& path) {
    // Force RGBA decoding; the existing skybox contract samples unorm, not
    // sRGB.
    const auto image = loadImage(path, false, true);
    std::unique_ptr<void, decltype(&stbi_image_free)> owner(
        const_cast<void*>(image.data), stbi_image_free);
    if (!owner)
        throw std::runtime_error("Failed to decode cubemap: " + path);
    const bool horizontal = image.width % 4 == 0 && image.height % 3 == 0 &&
                            image.width / 4 == image.height / 3;
    const bool vertical = image.width % 3 == 0 && image.height % 4 == 0 &&
                          image.width / 3 == image.height / 4;
    if (!horizontal && !vertical)
        throw std::invalid_argument(
            "Cubemap requires a 4x3 or 3x4 cross of square faces");
    const int side = image.width / (horizontal ? 4 : 3);
    const int columns[] = {2, 0, 1, 1, 1, horizontal ? 3 : 1};
    const int rows[] = {1, 1, 0, 2, 1, horizontal ? 1 : 3};
    std::vector<uint8_t> pixels(size_t(side) * side * 6 * 4);
    const auto* bytes = static_cast<const uint8_t*>(image.data);
    for (int face = 0; face < 6; ++face)
        for (int row = 0; row < side; ++row)
            std::copy_n(bytes + (size_t(rows[face] * side + row) * image.width +
                                 columns[face] * side) *
                                    4,
                        size_t(side) * 4,
                        pixels.data() + (size_t(face) * side + row) * side * 4);
    return uploadCube(*this, side, pixels);
}

std::unique_ptr<Texture>
WebGPUDevice::createCubemapTexture(const std::vector<std::string>& paths) {
    if (paths.size() != 6)
        throw std::invalid_argument(
            "Cubemap requires six faces in +X,-X,+Y,-Y,+Z,-Z order");
    int side = 0;
    std::vector<uint8_t> pixels;
    for (size_t face = 0; face < paths.size(); ++face) {
        const auto image = loadImage(paths[face], false, true);
        std::unique_ptr<void, decltype(&stbi_image_free)> owner(
            const_cast<void*>(image.data), stbi_image_free);
        if (!owner)
            throw std::runtime_error("Failed to decode cubemap face: " +
                                     paths[face]);
        if (image.width != image.height || (face && image.width != side))
            throw std::invalid_argument(
                "Cubemap faces must be square and equally sized");
        side = image.width;
        const auto* bytes = static_cast<const uint8_t*>(image.data);
        pixels.insert(pixels.end(), bytes, bytes + size_t(side) * side * 4);
    }
    return uploadCube(*this, side, pixels);
}

std::unique_ptr<Texture> WebGPUDevice::createTexture(const TextureDesc& input) {
    if (input.width <= 0 || input.height <= 0 || input.channels < 1 ||
        input.channels > 4)
        throw std::invalid_argument(
            "image upload requires positive dimensions and 1-4 channels");
    const auto count = size_t(input.width) * input.height;
    TextureResourceDesc desc;
    desc.extent = {static_cast<uint32_t>(input.width),
                   static_cast<uint32_t>(input.height), 1};
    desc.usage = TextureUsage::TextureBinding | TextureUsage::CopyDst |
                 TextureUsage::RenderAttachment;
    for (int size = std::max(input.width, input.height); size > 1; size /= 2)
        ++desc.mipLevelCount;
    desc.label = input.name;
    desc.format = input.channels == 1 ? TextureFormat::R8Unorm
                  : input.srgb        ? TextureFormat::RGBA8UnormSrgb
                                      : TextureFormat::RGBA8Unorm;
    if (!input.data)
        return createTexture(desc, nullptr);
    // Scalar data textures keep the existing R8 sampling contract: (r,0,0,1).
    if (input.channels == 1) {
        TextureInitialData data{input.data, count};
        auto texture = createTexture(desc, &data);
        generateMipmaps(texture.get());
        return texture;
    }
    const auto* bytes = static_cast<const uint8_t*>(input.data);
    std::vector<uint8_t> rgba;
    if (input.channels != 4) {
        rgba.resize(count * 4);
        for (size_t i = 0; i < count; ++i) {
            rgba[i * 4] = bytes[i * input.channels];
            rgba[i * 4 + 1] = input.channels < 3
                                  ? rgba[i * 4]
                                  : bytes[i * input.channels + 1];
            rgba[i * 4 + 2] = input.channels < 3
                                  ? rgba[i * 4]
                                  : bytes[i * input.channels + 2];
            rgba[i * 4 + 3] =
                input.channels == 2 ? bytes[(i + 1) * input.channels - 1] : 255;
        }
        bytes = rgba.data();
    }
    TextureInitialData data{bytes, count * 4};
    auto texture = createTexture(desc, &data);
    generateMipmaps(texture.get());
    return texture;
}

std::unique_ptr<Texture> WebGPUDevice::createTexture(const std::string path,
                                                     bool flip) {
    return createTexture(path, flip, SamplerDesc{}, false);
}

std::unique_ptr<Texture>
WebGPUDevice::createTexture(const TextureDesc& desc,
                            const SamplerDesc& sampler) {
    const SamplerDesc defaults;
    if (sampler.wrapU != defaults.wrapU || sampler.wrapV != defaults.wrapV ||
        sampler.minFilter != defaults.minFilter ||
        sampler.magFilter != defaults.magFilter)
        throw std::invalid_argument(
            "WebGPU image uploads do not support sampler overrides; "
            "create an RHI sampler and bind it explicitly");
    return createTexture(desc);
}

std::unique_ptr<Texture> WebGPUDevice::createTexture(const std::string path,
                                                     bool flip,
                                                     const SamplerDesc& sampler,
                                                     bool srgb) {
    const auto desc = loadImage(path, flip, srgb);
    std::unique_ptr<void, decltype(&stbi_image_free)> pixels(
        const_cast<void*>(desc.data), stbi_image_free);
    if (!pixels)
        throw std::runtime_error("Failed to decode texture: " + path);
    return createTexture(desc, sampler);
}
} // namespace KE::Backend
#endif
