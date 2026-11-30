#include "engine/core/ui/imgui_rhi_renderer.hpp"
#include "engine/core/window/window.hpp"
#include "engine/graphics/backend/graphics_factory.hpp"
#include <cmath>
#include <iostream>

using namespace KE;
using namespace KE::Backend;

namespace {
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
int callbacks = 0;
void callback(const ImDrawList*, const ImDrawCmd*) { ++callbacks; }
std::unique_ptr<Texture> image(GraphicsDevice& device,
                               std::array<uint8_t, 4> rgba) {
    TextureResourceDesc desc;
    desc.extent = {1, 1, 1};
    desc.format = TextureFormat::RGBA8Unorm;
    desc.usage = TextureUsage::TextureBinding | TextureUsage::CopyDst;
    TextureInitialData data{rgba.data(), rgba.size(), 4};
    return device.createTexture(desc, &data);
}
void checkPixel(const TextureReadback& pixels, bool webgpu, int x, int y,
                float red, float green, float blue) {
    // Compare in screen coordinates; GL readback exposes bottom-up rows.
    const int row = webgpu ? y : int(pixels.height) - 1 - y;
    const size_t start = (size_t(row) * pixels.width + x) * 4;
    const float expected[] = {red, green, blue};
    for (int channel = 0; channel < 3; ++channel)
        if (std::abs(pixels.values[start + channel] - expected[channel]) >
            .025f)
            throw std::runtime_error("UI pixel mismatch at " +
                                     std::to_string(x) + "," +
                                     std::to_string(y));
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool webgpu = argc > 1 && std::string(argv[1]) == "--webgpu";
        const auto backend = webgpu ? BackendType::WebGPU : BackendType::OpenGL;
        Window window;
        window.init(128, 128, true, backend);
        {
            auto offscreenDevice = GraphicsFactory::createDevice(backend);
            offscreenDevice->initialize();
            offscreenDevice->beginFrame();
            require(!offscreenDevice->createPresentationTarget(),
                    "device without a presentation window returned a target");
            offscreenDevice->endFrame();
        }
        auto device = GraphicsFactory::createDevice(backend);
        device->initialize(window.getGlfwWindow());
        device->setValidationEnabled(true);
        ImGui::CreateContext();
        {
            ImGuiRhiRenderer ui(*device);
            ImGui::GetIO().IniFilename = nullptr;
            auto green = image(*device, {0, 255, 0, 255});
            auto blue = image(*device, {0, 0, 255, 255});
            TextureResourceDesc depthDesc;
            depthDesc.extent = {4, 4, 1};
            depthDesc.format = TextureFormat::Depth32Float;
            depthDesc.usage =
                TextureUsage::RenderAttachment | TextureUsage::TextureBinding;
            auto depth = device->createTexture(depthDesc);
            auto depthView = device->createTextureView(depth.get());
            RenderPassDesc depthPass;
            depthPass.depthStencilAttachment = DepthStencilAttachmentDesc{
                depthView.get(), LoadOp::Clear, StoreOp::Store, .25f};
            auto depthTarget = device->createRenderTarget(depthPass);
            auto clearEncoder = device->createCommandEncoder();
            auto clearPass = clearEncoder->beginRenderPass(depthTarget.get());
            clearPass->end();
            auto clearCommands = clearEncoder->finish();
            device->submit(*clearCommands);

            ImTextureID previousFontId = 0;
            for (int frame = 0; frame < 3; ++frame) {
                auto& io = ImGui::GetIO();
                io.DisplaySize = frame ? ImVec2(96, 48) : ImVec2(64, 64);
                io.DisplayFramebufferScale = ImVec2(2, 2);
                io.DeltaTime = 1.0f / 60;
                if (frame == 1) {
                    // Replace a borrowed source and the font atlas between
                    // frames.
                    green = image(*device, {0, 255, 0, 255});
                    ui.invalidateFontAtlas();
                }
                ui.newFrame();
                const auto fontId = io.Fonts->TexID;
                require(fontId != 0, "font atlas has no texture ID");
                if (frame == 1)
                    require(fontId != previousFontId,
                            "font atlas replacement retained its old ID");
                if (frame == 2)
                    require(fontId == previousFontId,
                            "unchanged font atlas binding was recreated");
                previousFontId = fontId;
                ImGui::NewFrame();
                auto* list = ImGui::GetBackgroundDrawList();
                list->PushClipRect({2, 2}, {12, 8});
                list->AddRectFilled({0, 0}, {20, 20}, IM_COL32(255, 0, 0, 255));
                list->PopClipRect();
                const auto greenId = ui.textureId(green.get());
                require(greenId == ui.textureId(green.get()),
                        "same-frame texture registration was duplicated");
                list->AddImage(greenId, {16, 2}, {24, 10});
                list->AddImage(ui.textureId(blue.get()), {32, 2}, {40, 10},
                               {0, 0}, {1, 1}, IM_COL32(255, 255, 255, 128));
                list->AddImage(ui.textureId(depth.get()), {48, 2}, {56, 10});
                list->AddText({2, 16}, IM_COL32_WHITE, "RHI");
                auto* foreground = ImGui::GetForegroundDrawList();
                for (int i = 0; i < 20000; ++i)
                    foreground->AddRectFilled({-20, -20}, {-10, -10},
                                              IM_COL32_WHITE);
                foreground->AddCallback(callback, nullptr);
                foreground->AddCallback(ImDrawCallback_ResetRenderState,
                                        nullptr);
                foreground->AddRectFilled({16, 20}, {24, 28},
                                          IM_COL32(255, 0, 255, 255));
                ImGui::Render();
                auto* data = ImGui::GetDrawData();
                require(data->TotalVtxCount > 65535 && data->CmdListsCount >= 2,
                        "large multi-list draw fixture was not generated");
                bool offset = false;
                const ImVec2 origin(11, 17);
                data->DisplayPos = origin;
                for (auto* drawList : data->CmdLists) {
                    for (auto& vertex : drawList->VtxBuffer) {
                        vertex.pos.x += origin.x;
                        vertex.pos.y += origin.y;
                    }
                    for (auto& command : drawList->CmdBuffer) {
                        offset |= command.VtxOffset > 0;
                        command.ClipRect.x += origin.x;
                        command.ClipRect.z += origin.x;
                        command.ClipRect.y += origin.y;
                        command.ClipRect.w += origin.y;
                    }
                }
                require(sizeof(ImDrawIdx) != 2 || offset,
                        "16-bit vertex offset was not exercised");
                TextureResourceDesc outputDesc;
                outputDesc.extent = {uint32_t(io.DisplaySize.x * 2),
                                     uint32_t(io.DisplaySize.y * 2), 1};
                outputDesc.format = TextureFormat::RGBA8Unorm;
                outputDesc.usage =
                    TextureUsage::RenderAttachment | TextureUsage::CopySrc;
                auto output = device->createTexture(outputDesc);
                auto outputView = device->createTextureView(output.get());
                RenderPassDesc passDesc;
                passDesc.colorAttachments = {{outputView.get(),
                                              nullptr,
                                              LoadOp::Clear,
                                              StoreOp::Store,
                                              {.2f, .2f, .2f, 1}}};
                auto target = device->createRenderTarget(passDesc);
                if (frame == 0) {
                    data->FramebufferScale.x *= 0.5f;
                    bool rejected = false;
                    try {
                        ui.render(data, target.get());
                    } catch (const std::invalid_argument&) {
                        rejected = true;
                    }
                    data->FramebufferScale.x *= 2.0f;
                    require(rejected,
                            "explicit UI target mismatch was accepted");
                }
                ui.render(data, target.get());
                const auto pixels = device->readTexture(outputView.get());
                checkPixel(pixels, webgpu, 10, 10, 1, 0, 0);
                checkPixel(pixels, webgpu, 10, 22, .2f, .2f, .2f);
                checkPixel(pixels, webgpu, 38, 10, 0, 1, 0);
                checkPixel(pixels, webgpu, 70, 10, .1f, .1f, .6f);
                checkPixel(pixels, webgpu, 102, 10, .25f, .25f, .25f);
                checkPixel(pixels, webgpu, 38, 46, 1, 0, 1);
                bool hasText = false;
                for (int y = 32; y < 58; ++y)
                    for (int x = 4; x < 30; ++x) {
                        const int row = webgpu ? y : int(pixels.height) - 1 - y;
                        hasText |=
                            pixels
                                .values[(size_t(row) * pixels.width + x) * 4] >
                            .5f;
                    }
                require(hasText, "font atlas did not render");
                device->checkError();
            }
            require(callbacks == 3, "draw callbacks were not executed");

            // Exercise the acquired window image, including GL framebuffer 0.
            int width, height;
            glfwGetFramebufferSize(window.getGlfwWindow(), &width, &height);
            auto& io = ImGui::GetIO();
            // Simulate UI data captured before the window reached its new size.
            io.DisplaySize = ImVec2(float(width) / 2, float(height) / 2);
            io.DisplayFramebufferScale = ImVec2(1, 1);
            device->beginFrame();
            auto presentation =
                device->createPresentationTarget(LoadOp::Clear, {0, 0, 1, 1});
            require(presentation != nullptr, "presentation image unavailable");
            require(presentation->getWidth() == width &&
                        presentation->getHeight() == height,
                    "presentation target did not use the drawable dimensions");
            auto encoder = device->createCommandEncoder();
            auto pass = encoder->beginRenderPass(presentation.get());
            pass->end();
            auto commands = encoder->finish();
            device->submit(*commands);
            ui.newFrame();
            ImGui::NewFrame();
            ImGui::GetBackgroundDrawList()->AddRectFilled(
                {io.DisplaySize.x / 4, io.DisplaySize.y / 4},
                {io.DisplaySize.x * 3 / 4, io.DisplaySize.y * 3 / 4},
                IM_COL32(0, 255, 0, 255));
            ImGui::Render();
            ui.render(ImGui::GetDrawData());
            if (!webgpu) {
                glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
                glReadBuffer(GL_BACK);
                std::array<uint8_t, 4> pixel{};
                glReadPixels(width / 2, height / 2, 1, 1, GL_RGBA,
                             GL_UNSIGNED_BYTE, pixel.data());
                require(pixel[0] == 0 && pixel[1] == 255 && pixel[2] == 0,
                        "UI did not reach the GL presentation image");
                glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE,
                             pixel.data());
                require(pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 255,
                        "presentation clear was lost by the UI load pass");
            }
            device->endFrame();
            device->checkError();
        }
        ImGui::DestroyContext();
        std::cout << "imgui_rhi_renderer_smoke: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "imgui_rhi_renderer_smoke: " << error.what() << '\n';
        return 1;
    }
}
