#include "engine/core/app/app.hpp"
#include "engine/graphics/material/material.hpp"
#include "engine/scene/native/prim.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/resource_component.hpp"
#include <iostream>
#include <stdexcept>

using namespace KE;

namespace {
class PreviewApp : public App {
  public:
    void setWireframe(bool enabled) { _renderWireframe = enabled; }
    void openCameraPanel() {
        _panelManager.setPanelOpen(PanelManager::PANEL_CAMERA_VIEW, true);
    }
};
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
} // namespace

int main(int argc, char** argv) {
    try {
        bool windowed = false;
        auto backend = Backend::BackendType::WebGPU;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--windowed")
                windowed = true;
            else if (arg == "--gl")
                backend = Backend::BackendType::OpenGL;
            else
                throw std::invalid_argument("unknown argument: " + arg);
        }
        PreviewApp app;
        app.setVSync(false);
        app.initialize(320, 240, false, UpAxis::Y, backend,
                       Scene::BackendType::Native, !windowed);
        auto* shaderFolder =
            app.getScene()->getPrimAtPath("/.Resources/ShaderSources");
        require(shaderFolder && shaderFolder->getChildren().size() >= 24,
                "builtin shader inspector resources are missing");
        for (auto* prim : shaderFolder->getChildren()) {
            const auto* source = app.getSceneResourceManager().shaderSource(
                prim->getResourceComponent()->handle());
            const bool wgsl = backend == Backend::BackendType::WebGPU;
            require(source && !source->source.empty(),
                    "empty inspector shader");
            require(source->language == (wgsl ? Scene::ShaderLanguage::WGSL
                                              : Scene::ShaderLanguage::GLSL),
                    "inspector registered the wrong shader language");
            require(source->entryPoint ==
                        (wgsl ? (source->stage == Backend::ShaderType::Vertex
                                     ? "vs"
                                     : "fs")
                              : "main"),
                    "inspector entry point is incorrect");
            require(source->source.find("#import") == std::string::npos &&
                        (!wgsl ||
                         source->source.find("#ifdef") == std::string::npos),
                    "inspector WGSL is not specialized");
        }
        require(glfwGetWindowAttrib(app.getWindow(), GLFW_CLIENT_API) ==
                    (backend == Backend::BackendType::WebGPU ? GLFW_NO_API
                                                             : GLFW_OPENGL_API),
                "App created the wrong window context");
        require(std::string(ImGui::GetIO().BackendRendererName)
                        .find("kangengine_rhi") != std::string::npos,
                "App did not use the shared RHI UI renderer");
        app.setUILayoutMode(UILayoutMode::Overlay);
        app.getCamera().setCameraPos({0, 0, 4});
        app.getCamera().setTargetPos({0, 0, 0});
        auto& settings = app.getRenderer().settings();
        settings.gamma = 1.0f;
        settings.toneMapMode = ToneMapMode::None;
        settings.bloom.enabled = false;
        settings.background.backgroundColor = {0, 0, 0, 1};
        auto mesh =
            std::make_shared<Scene::MeshData>(Scene::Prim::createCubeData(1));
        const auto meshId =
            app.getSceneResourceManager().registerMesh("webgpu_cube", mesh);
        auto* prim = app.getScene()->definePrim("/cube", Scene::PrimType::Mesh);
        prim->setMeshData(mesh);
        prim->getMeshComponent()->setResourceHandle(meshId);
        prim->setDisplayColorAlpha({0, 1, 0, 1});
        auto* material = app.rememberMaterial(
            std::make_unique<ColorMaterial>(ColorStyle::Unlit));
        app.addRenderable(material, prim);

        for (int frame = 0; frame < (windowed ? 120 : 12); ++frame) {
            app.setVSync(frame % 2 == 0);
            if (frame % 2 == 0)
                require(app.getVSync(), "VSync enable was not applied");
            if (backend == Backend::BackendType::WebGPU) {
                const auto& metadata =
                    app.getGraphicsDevice()->profileContext()->deviceMetadata();
                require((metadata.at("present_mode") == "fifo") ==
                            app.getVSync(),
                        "VSync differs from the selected surface mode");
            }
            if (frame == 2) {
                prim->setDisplayColorAlpha({0, 0, 1, 1});
                glfwSetWindowSize(app.getWindow(), 240, 180);
            }
            if (frame == 4) {
                app.setUILayoutMode(UILayoutMode::Editor);
                auto* camera = app.getScene()->definePrim(
                    "/camera", Scene::PrimType::Camera);
                camera->setLocalTranslation({0, 0, 4});
                camera->addCameraComponent();
                require(app.setActiveSceneCamera(camera),
                        "camera activation failed");
                app.openCameraPanel();
            }
            if (frame >= 6 && frame <= 10 && frame % 2 == 0)
                glfwSetWindowSize(app.getWindow(), 240 + frame * 8,
                                  180 + frame * 4);
            app.processEvents();
            app.drawFrame();
            app.checkError();
            if (frame < 4) {
                auto image = app.getRenderer().readImage(true);
                const size_t center =
                    (size_t(image.height / 2) * image.width + image.width / 2) *
                    3;
                const int channel = frame < 2 ? 1 : 2;
                require(image.pixels[center + channel] > 200,
                        "scene color/material did not reach render output");
                require(image.pixels[center] < 10, "unexpected scene color");
                const auto resized = app.readRgbPixelsResized(31, 23);
                require(resized.size() == 31 * 23 * 3,
                        "resized capture size mismatch");
            }
            if (frame == 0) {
                const auto filled = app.getRenderer().readImage(true);
                app.setWireframe(true);
                app.drawFrame();
                app.checkError();
                const auto wire = app.getRenderer().readImage(true);
                const auto coverage = [](const RenderImage& image) {
                    size_t count = 0;
                    for (size_t idx = 1; idx < image.pixels.size(); idx += 3)
                        count += image.pixels[idx] > 100;
                    return count;
                };
                require(coverage(wire) > 20 &&
                            coverage(wire) < coverage(filled) / 2,
                        "wireframe did not replace filled faces with edges");
                app.setWireframe(false);
                app.drawFrame();
                require(app.getRenderer().readImage(true).pixels ==
                            filled.pixels,
                        "wireframe toggle did not restore filled rendering");
            }
        }
        app.close();
        std::cout << "PASS: RHI App scene, HDR resolve, tone map, ImGui, "
                     "editor viewport, capture and resize\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
