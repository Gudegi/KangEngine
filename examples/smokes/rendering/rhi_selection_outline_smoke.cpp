#include "engine/core/window/window.hpp"
#include "engine/graphics/backend/opengl/opengl_device.hpp"
#include "engine/graphics/backend/graphics_factory.hpp"
#include "engine/graphics/renderer/selection_outline_processor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace KE;
using namespace KE::Backend;

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

std::unique_ptr<Texture> makeScene(GraphicsDevice& device, uint32_t width,
                                   uint32_t height) {
    TextureResourceDesc desc;
    desc.extent = {width, height, 1};
    desc.format = TextureFormat::RGBA16Float;
    desc.usage = TextureUsage::RenderAttachment | TextureUsage::TextureBinding |
                 TextureUsage::CopySrc;
    desc.label = "selection_smoke_scene";
    auto texture = device.createTexture(desc);
    TextureViewDesc viewDesc;
    viewDesc.format = desc.format;
    auto view = device.createTextureView(texture.get(), viewDesc);
    RenderPassDesc passDesc;
    passDesc.label = "selection_smoke_scene_clear";
    passDesc.colorAttachments = {
        {view.get(), nullptr, LoadOp::Clear, StoreOp::Store,
         {0.2f, 0.3f, 0.4f, 1.0f}}};
    auto target = device.createRenderTarget(passDesc);
    auto encoder = device.createCommandEncoder();
    auto pass = encoder->beginRenderPass(target.get());
    pass->end();
    auto commands = encoder->finish();
    device.submit(*commands);
    return texture;
}

std::unique_ptr<Texture> makeMask(GraphicsDevice& device, uint32_t width,
                                  uint32_t height) {
    std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 4, 0);
    // A single texel at the boundary exercises both filtering and clamping.
    pixels[0] = pixels[3] = 255;
    const uint32_t cx = width / 2;
    const uint32_t cy = height / 2;
    for (uint32_t y = cy; y < std::min(height, cy + 2); ++y) {
        for (uint32_t x = cx; x < std::min(width, cx + 2); ++x) {
            const size_t offset = (static_cast<size_t>(y) * width + x) * 4;
            pixels[offset] = 255;
            pixels[offset + 3] = 255;
        }
    }
    TextureResourceDesc desc;
    desc.extent = {width, height, 1};
    desc.format = TextureFormat::RGBA8Unorm;
    desc.usage = TextureUsage::TextureBinding | TextureUsage::CopySrc |
                 TextureUsage::CopyDst;
    desc.label = "selection_smoke_mask";
    TextureInitialData initial;
    initial.data = pixels.data();
    initial.size = pixels.size();
    initial.bytesPerRow = static_cast<size_t>(width) * 4;
    return device.createTexture(desc, &initial);
}

void verifyOutput(GraphicsDevice& device, SelectionOutlineProcessor& outline,
                  uint32_t width, uint32_t height, bool cornerOnly = false) {
    TextureViewDesc outputDesc;
    outputDesc.format = TextureFormat::RGBA16Float;
    auto outputView =
        device.createTextureView(outline.getResult(), outputDesc);
    const TextureReadback readback = device.readTexture(outputView.get());
    require(readback.width == width && readback.height == height,
            "selection output extent mismatch");
    require(readback.values.size() == width * height * 4, "incomplete selection readback");
    const uint32_t radius = static_cast<uint32_t>(std::ceil(outline.config().radius));
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            auto inside = [&](uint32_t margin) {
                return (x <= margin && y <= margin) ||
                       (!cornerOnly &&
                        x + margin >= width / 2 && x <= width / 2 + 1 + margin &&
                        y + margin >= height / 2 && y <= height / 2 + 1 + margin);
            };
            const size_t i = (static_cast<size_t>(y) * width + x) * 4;
            const float r = readback.values[i];
            const float g = readback.values[i + 1];
            const float b = readback.values[i + 2];
            if (inside(radius) && !inside(0))
                require(r > 0.8f && g < 0.1f && b < 0.1f, "missing outline pixel");
            else
                require(std::abs(r - 0.2f) < 0.02f && std::abs(g - 0.3f) < 0.02f &&
                            std::abs(b - 0.4f) < 0.02f,
                        "selection composite changed a scene pixel");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const auto backend = argc > 1 && std::string(argv[1]) == "--webgpu"
                             ? BackendType::WebGPU
                             : BackendType::OpenGL;
    Window window;
    window.init(32, 32, true, backend);
    require(window.getGlfwWindow() != nullptr, "hidden window creation failed");
    auto ownedDevice = GraphicsFactory::createDevice(backend);
    auto& device = *ownedDevice;
    device.initialize();
    device.setValidationEnabled(true);

    SelectionOutlineProcessor outline;
    outline.init(&device, 8, 8);
    outline.setOutlineColor({1.0f, 0.0f, 0.0f, 1.0f});
    outline.setOutlineRadius(1.0f);
    auto scene = makeScene(device, 8, 8);
    auto mask = makeMask(device, 8, 8);
    outline.renderOutlineCompositePass(scene.get(), mask.get());
    verifyOutput(device, outline, 8, 8);

    outline.resize(11, 7);
    scene = makeScene(device, 11, 7);
    mask = makeMask(device, 11, 7);
    outline.renderOutlineCompositePass(scene.get(), mask.get());
    verifyOutput(device, outline, 11, 7);
    outline.resize(31, 25);
    scene = makeScene(device, 31, 25);
    mask = makeMask(device, 31, 25);
    for (float radius : {2.0f, 3.2f, 8.0f}) {
        outline.setOutlineRadius(radius);
        outline.renderOutlineCompositePass(scene.get(), mask.get());
        verifyOutput(device, outline, 31, 25);
    }
    // Limit the search to the single corner texel. The center block is a
    // decoy that would gain an outline if the shader scanned the full mask.
    outline.setOutlineRadius(2.0f);
    const float dy = 1.0f / 25;
    const bool top = backend == BackendType::WebGPU;
    const glm::vec4 corner{0, top ? 1 - dy : 0, 1.0f / 31, top ? 1 : dy};
    outline.renderOutlineCompositePass(scene.get(), mask.get(), corner);
    verifyOutput(device, outline, 31, 25, true);
    outline.resize(0, 0);
    outline.renderOutlineCompositePass(scene.get(), mask.get());

    std::cout << "PASS: production selection outline uses RHI fullscreen pass, "
                 "bindings, resize, and zero-size skip"
              << std::endl;
    return 0;
}
