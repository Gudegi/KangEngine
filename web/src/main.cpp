#include "engine/graphics/backend/webgpu/webgpu_device.hpp"
#include "scene_input.hpp"
#include "asset_input.hpp"
#include "viewer_panels.hpp"
#include "scene_playback.hpp"
#ifdef KANGENGINE_USE_PHYSX
#include "physics_runtime.hpp"
#else
#include "viewer_content.hpp"
#endif
#include "engine/graphics/renderer/renderer.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_system.hpp"
#include "engine/scene/render/render_scene_data.hpp"
#include "engine/scene/types/camera.hpp"

#include <emscripten.h>
#include <emscripten/html5.h>
#include <webgpu/webgpu_cpp.h>
#include <glm/gtc/matrix_transform.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace {
KE::Backend::WebGPUDevice device;
KE::Renderer renderer;
KE::Web::SceneInput sceneInput;
std::unique_ptr<KE::Web::ViewerPanels> panels;
std::unique_ptr<KE::Web::ScenePlayback> playback;
#ifdef KANGENGINE_USE_PHYSX
std::unique_ptr<KE::Web::PhysicsRuntime> physics;
#else
std::unique_ptr<KE::Web::ViewerContent> content;
#endif
KE::RenderBackend* renderBackend = nullptr;
KE::Camera camera({3.5f, 2.5f, 5.0f}, {0.0f, 0.0f, 0.0f}, KE::UpAxis::Y);
wgpu::Instance instance;
wgpu::Adapter adapter;
wgpu::Surface surface;
bool stopped = false;
bool ready = false;
int width = 0, height = 0;
unsigned frames = 0;
double lastFrame = 0;
double pixelRatio = 0;
float orbitScale = 1;
KE::InputController input;

void setOrbit(float azimuth, float elevation, float distance) {
    distance *= orbitScale;
    const float horizontal = distance * std::cos(elevation);
    glm::vec3 offset(horizontal * std::sin(azimuth),
                     distance * std::sin(elevation),
                     horizontal * std::cos(azimuth));
    if (camera.getUpAxis() == KE::UpAxis::Z)
        offset = {offset.x, -offset.z, offset.y};
    camera.setCameraPos(camera.getTargetPos() + offset);
}

// New scenes and imported assets start in the viewer's Y-up frame.
void resetOrbit(glm::vec3 target, float scale = 1.f) {
    orbitScale = scale;
    camera.init(target + glm::vec3(0, 0, scale), target, KE::UpAxis::Y);
    camera.setNearPlane(0.01f * scale);
    camera.setFarPlane(100.f * scale);
    camera.updateProjMatrix(width, height);
    setOrbit(0.61f, 0.39f, 6.6f);
}
KE::Web::SceneInput::PickContext pickContext;

void fail(const std::string& message) {
    stopped = true;
    std::fprintf(stderr, "%s\n", message.c_str());
    EM_ASM({ window.viewer.fail(UTF8ToString($0)); }, message.c_str());
}

std::string messageOf(wgpu::StringView text) {
    if (!text.data)
        return {};
    return text.length == WGPU_STRLEN ? std::string(text.data)
                                      : std::string(text.data, text.length);
}

EM_BOOL frame(double now, void*) {
    if (stopped)
        return EM_FALSE;
    try {
        // Moving between displays can change DPR without a CSS resize or
        // media query event. Use the same scale for the canvas and ImGui.
        const double scale = emscripten_get_device_pixel_ratio();
        if (scale != pixelRatio) {
            pixelRatio = scale;
            EM_ASM({ resizeCanvas(); });
        }
        int nextWidth, nextHeight;
        if (emscripten_get_canvas_element_size("#canvas", &nextWidth,
                                               &nextHeight) !=
            EMSCRIPTEN_RESULT_SUCCESS)
            throw std::runtime_error("Canvas size is unavailable");
        // A hidden or collapsed host does not allocate zero-sized attachments.
        if (nextWidth <= 0 || nextHeight <= 0)
            return EM_TRUE;
        if (width != nextWidth || height != nextHeight) {
            width = nextWidth;
            height = nextHeight;
            renderer.resizeFrame(width, height);
            camera.updateProjMatrix(width, height);
        }
        auto profileFrame =
            renderer.profiler().frame(frames, device.getBackendType());
        const double delta = lastFrame ? (now - lastFrame) / 1000 : 0;

        // Replace resources between frames, after ImGui has submitted its
        // images.
        if (panels->takeNewSceneRequest()) {
            playback->clear();
            auto editor = std::make_unique<KE::Web::SceneEditor>();
            auto empty = editor->assets.collect();
            sceneInput.loadEditor(renderer, *renderBackend, std::move(editor),
                                  empty);
            panels->resetLocal();
            resetOrbit(glm::vec3(0));
            EM_ASM({
                delete viewer.asset;
                delete viewer.clip;
                viewer.sequence = "0";
                viewer.inputError = "";
                viewer.showStatus('Local scene');
            });
        }

        // Apply simulation and animation changes before syncing the scene once.
#ifdef KANGENGINE_USE_PHYSX
        if (physics &&
            physics->advance(delta, sceneInput, renderer, *renderBackend)) {
            panels->resetLocal();
        }
#else
        if (content)
            content->advance(delta);
#endif
        panels->navigate(float(std::min(delta, 0.1)));
        if (playback)
            playback->tick(delta);
        if (auto* editor = sceneInput.editor(); editor && editor->tick(delta))
            panels->reloadInspector();
        sceneInput.refreshLocal(renderer);
        if (playback && playback->loaded()) {
            EM_ASM(
                {
                    viewer.clip =
                        ({frame : $0, count : $1, fps : $2, playing : !!$3});
                },
                playback->frame(), playback->count(), playback->fps(),
                playback->playing);
        }

        // A pick can span frames. Resolve it only against its original scene.
        device.beginFrame();
        renderer.syncFrame(nullptr, camera.getViewMatrix(),
                           camera.getProjMatrix());
        if (auto result = renderer.pollPick()) {
            if (sceneInput.isCurrentPick(pickContext)) {
                panels->picked(
                    sceneInput.resolvePick(result->hit, pickContext));
#ifdef KANGENGINE_USE_PHYSX
                panels->pickPhysics(result->hit);
#endif
            }
            EM_ASM({ viewer.pickCompleted = (viewer.pickCompleted || 0) + 1; });
        }

        // Issue new picks against the same camera and batches as the color
        // pass.
        renderer.prepareFrame(camera, camera.getUpAxis());
        renderer.beginFrame();
        renderer.renderScene(camera.getViewMatrix(), camera.getProjMatrix(),
                             false);
        if (panels->pickPosition) {
            pickContext = sceneInput.capturePick();
            renderer.requestPick(*panels->pickPosition);
            panels->pickPosition.reset();
        }
        const auto selection = sceneInput.selection(*renderBackend);

        // In editor mode the shared Viewport draws the output texture itself.
        renderer.endFrame(selection, !panels->editorViewport());
        EM_ASM({ viewer.selectionVisible = !!$0; }, selection.hit);
        if (panels) {
            panels->draw(width, height, float((now - lastFrame) / 1000),
                         float(scale));
            lastFrame = now;
        }
        device.endFrame();
        EM_ASM({ window.viewer.frames = $0; }, ++frames);
        return EM_TRUE;
    } catch (const std::exception& error) {
        device.abortFrame();
        fail(error.what());
        return EM_FALSE;
    }
}

void start(wgpu::Device gpu) {
    device.initializeCanvas(instance, adapter, std::move(gpu), surface,
                            "#canvas");
    auto backend = std::make_unique<KE::NativeRenderSystem>(device, renderer);
    renderBackend = backend.get();
    renderer.initialize(device, 1, 1, std::move(backend));
    playback = std::make_unique<KE::Web::ScenePlayback>(sceneInput, renderer,
                                                        *renderBackend);
    panels = std::make_unique<KE::Web::ViewerPanels>(
        device, renderer, sceneInput, *playback, camera, input);
    panels->setLocalMode(EM_ASM_INT(
        { return !new URLSearchParams(location.search).has('stream'); }));
    // Keep JavaScript's strict comparison operator intact when formatting C++.
    // clang-format off
    panels->setOpen(EM_ASM_INT({
        return new URLSearchParams(location.search).get('ui') !== '0';
    }));
    // clang-format on
    ready = true;
    const auto name = device.adapterName();
    EM_ASM({ window.viewer.ready(UTF8ToString($0)); }, name.c_str());
    emscripten_request_animation_frame_loop(frame, nullptr);
}
} // namespace

namespace KE::Web {
#ifndef KANGENGINE_USE_PHYSX
ViewerContent* activeContent() { return stopped ? nullptr : content.get(); }

int openContent(ContentFactory create, const uint8_t* data, size_t size) {
    if (!ready || stopped || !panels->isLocal() || content ||
        size > 64 * 1024 * 1024)
        return 0;
    try {
        content = create({sceneInput, renderer, *renderBackend, camera}, data, size);
        panels->resetLocal();
        orbitScale = 1;
        camera.updateProjMatrix(width, height);
        EM_ASM({ viewer.objects = $0; }, sceneInput.batchCount());
        return 1;
    } catch (const std::exception& error) {
        EM_ASM({ viewer.inputError = UTF8ToString($0); }, error.what());
        return 0;
    }
}
#else
PhysicsRuntime* activePhysics() { return stopped ? nullptr : physics.get(); }

int openPhysics(PhysicsFactory create) {
    if (!ready || stopped || !panels->isLocal() || physics)
        return 0;
    try {
        auto runtime = create ? create(camera) : std::make_unique<PhysicsRuntime>();
        runtime->loadScene(sceneInput, renderer, *renderBackend);
        if (create)
            camera.updateProjMatrix(width, height);
        else
            resetOrbit({0, 1, 0});
        physics = std::move(runtime);
        panels->setPhysics(physics.get());
        return 1;
    } catch (const std::exception& error) {
        EM_ASM({ viewer.inputError = UTF8ToString($0); }, error.what());
        return 0;
    }
}
#endif
} // namespace KE::Web

extern "C" {
#ifdef KANGENGINE_USE_PHYSX
EMSCRIPTEN_KEEPALIVE int viewer_physics_start() {
    return KE::Web::openPhysics(nullptr);
}

EMSCRIPTEN_KEEPALIVE int viewer_force_mode() {
    return panels && panels->forceMode();
}

// Embedded viewers can run without the ImGui toolbar.
EMSCRIPTEN_KEEPALIVE void viewer_physics_control(int action) {
    if (!physics || stopped)
        return;
    enum Action { Pause = 0, Play, Step, Reset };
    switch (action) {
    case Pause:
        physics->pause();
        break;
    case Play:
        if (physics->paused())
            physics->togglePause();
        break;
    case Step:
        physics->step();
        break;
    case Reset:
        physics->reset(true);
        break;
    }
}

EMSCRIPTEN_KEEPALIVE int viewer_drive_target(const char* name, float value) {
    return physics && !stopped && name && physics->setDriveTarget(name, value);
}

#endif

EMSCRIPTEN_KEEPALIVE void viewer_asset_option(const char* path) {
    if (panels && panels->isLocal())
        panels->addAssetChoice(path);
}

EMSCRIPTEN_KEEPALIVE int viewer_open_editor(const uint8_t* data, size_t size,
                                            const char* directory) {
    if (!ready || stopped || !panels->isLocal())
        return 0;
#ifdef KANGENGINE_USE_PHYSX
    if (physics)
        return 0;
#endif
    try {
        KE::Web::SceneEditor::Orbit orbit;
        auto editor = KE::Web::SceneEditor::load(data, size, orbit, directory);
        const auto axis = editor->assets.document->upAxis;
        auto snapshot = editor->assets.collect();
        KE::NativeRenderSystem::validateLights(snapshot.lighting);
        for (const auto& object : snapshot.objects)
            KE::NativeRenderSystem::validateStaticObject(object);
        sceneInput.loadEditor(renderer, *renderBackend, std::move(editor),
                              snapshot);
        playback->clear();
        panels->resetLocal();
        orbitScale = orbit.scale;
        camera.init(orbit.position, orbit.target, axis);
        camera.updateProjMatrix(width, height);
        camera.setFoV(orbit.verticalFovDegrees);
        camera.setNearPlane(orbit.nearPlane);
        camera.setFarPlane(orbit.farPlane);
        EM_ASM(
            {
                delete viewer.clip;
                viewer.inputError = "";
                viewer.sequence = "0";
                viewer.objects = $0;
                viewer.batches = 0;
            },
            sceneInput.objectCount());
        return 1;
    } catch (const std::exception& error) {
        EM_ASM({ viewer.inputError = UTF8ToString($0); }, error.what());
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int viewer_import(const char* path) {
    if (!ready || stopped || !panels->isLocal())
        return 0;
    try {
        std::unique_ptr<KE::Web::SceneEditor> editor;
        auto read = [&]() {
#ifdef KANGENGINE_USE_PHYSX
            if (physics)
                return physics->load(path);
#endif
            editor = std::make_unique<KE::Web::SceneEditor>();
            return editor->assets.read(path);
        };
        auto asset = read();

        if (asset.skins.empty()) {
            if (editor)
                sceneInput.loadEditor(renderer, *renderBackend,
                                      std::move(editor), asset.frame);
            else
                sceneInput.loadLocal(renderer, *renderBackend, asset.frame);
            playback->clear();
        } else {
            sceneInput.loadCharacter(renderer, *renderBackend,
                                     std::move(asset.frame),
                                     std::move(asset.skins));
            playback->loadMotion(std::move(asset.motion));
        }
        panels->resetLocal();
        // Fit with the orbit camera so authored units and world transforms
        // survive.
        const float scale = glm::length(asset.bounds.extents()) * 0.52f *
                            std::max(1.f, float(height) / std::max(1, width));
        resetOrbit(asset.bounds.center(), scale);
        if (auto* local = sceneInput.editor())
            local->frameCamera(asset.bounds.center(), orbitScale);
        EM_ASM(
            {
                viewer.objects = $0;
                viewer.batches = $1;
                viewer.sequence = "0";
                viewer.inputError = "";
                delete viewer.clip;
            },
            sceneInput.objectCount(), sceneInput.batchCount());
        return 1;
    } catch (const std::exception& error) {
        EM_ASM({ viewer.inputError = UTF8ToString($0); }, error.what());
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int viewer_load_clip(const uint8_t* data, size_t size) {
    try {
        playback->load(data, size);
        return 1;
    } catch (const std::exception& error) {
        EM_ASM({ viewer.inputError = UTF8ToString($0); }, error.what());
        return 0;
    }
}
EMSCRIPTEN_KEEPALIVE void viewer_playback(int action, int frame) {
    enum PlaybackAction { Pause = 0, Play = 1, Seek = 2 };
    if (action == Pause && sceneInput.editor())
        sceneInput.editor()->playing = false;
#ifdef KANGENGINE_USE_PHYSX
    if (physics && action == Pause)
        physics->pause();
#else
    if (content)
        content->control(action, frame);
#endif
    if (!playback || !playback->loaded())
        return;
    try {
        if (action == Pause)
            playback->playing = false;
        else if (action == Play)
            playback->playing = true;
        else if (action == Seek) {
            playback->playing = false;
            playback->seek(size_t(frame));
        }
    } catch (const std::exception& error) {
        EM_ASM({ viewer.inputError = UTF8ToString($0); }, error.what());
    }
}
EMSCRIPTEN_KEEPALIVE void viewer_ui_pointer(float x, float y, int button,
                                            int down, int modifiers) {
    if (panels)
        panels->pointer(x, y, button, down, modifiers);
}
EMSCRIPTEN_KEEPALIVE void viewer_ui_wheel(float x, float y, float dx,
                                          float dy) {
    if (panels)
        panels->wheel(x, y, dx, dy);
}
EMSCRIPTEN_KEEPALIVE int viewer_ui_key(const char* code, int down,
                                       int modifiers) {
    return panels && panels->key(code, down, modifiers);
}
EMSCRIPTEN_KEEPALIVE void viewer_ui_text(const char* value) {
    if (panels)
        panels->text(value);
}
EMSCRIPTEN_KEEPALIVE void viewer_ui_focus(int focused) {
    if (panels)
        panels->focus(focused);
}
EMSCRIPTEN_KEEPALIVE void viewer_ui_state(int mode, int paused, int reset,
                                          int hotkeys, int truncated) {
    if (panels)
        panels->beginState(mode, paused, reset, hotkeys, truncated);
}
EMSCRIPTEN_KEEPALIVE void
viewer_ui_node(const char* path, const char* type, int depth, unsigned flags,
               const float* local, const float* world, const char* batch,
               const char* owner, const float* properties, const char* details,
               const char* role) {
    if (panels)
        panels->addNode(path, type, depth, flags, local, world,
                        std::strtoull(batch, nullptr, 10),
                        std::strtoull(owner, nullptr, 10), properties, details,
                        role);
}
EMSCRIPTEN_KEEPALIVE void viewer_pick(float x, float y) {
    if (ready && !stopped && width > 0 && height > 0 && x >= 0 && y >= 0 &&
        x < width && y < height)
        panels->pickPosition = panels->screenToNdc(x, y);
}
EMSCRIPTEN_KEEPALIVE void viewer_ui_end_state(const char* selected,
                                              const char* target) {
    if (panels)
        panels->endState(selected, target);
}
EMSCRIPTEN_KEEPALIVE void viewer_ui_disconnected() {
    if (panels)
        panels->disconnected();
}
EMSCRIPTEN_KEEPALIVE void viewer_ui_error(const char* error) {
    if (panels)
        panels->setError(error);
}
EMSCRIPTEN_KEEPALIVE void viewer_ui_pending(int pending) {
    if (panels)
        panels->setPending(pending);
}
EMSCRIPTEN_KEEPALIVE void viewer_demo() {
    if (ready && !stopped) {
        camera.setNearPlane(0.01f);
        sceneInput.loadDemo(renderer, *renderBackend);
        playback->clear();
        EM_ASM({ delete viewer.clip; });
    }
}

EMSCRIPTEN_KEEPALIVE int viewer_apply(const uint8_t* data, size_t size) {
    if (!ready || stopped)
        return 0;
    try {
        sceneInput.apply(renderer, *renderBackend, data, size);
        // A direct packet replaces the scene whose bones the FBX player owns.
        if (playback->loaded()) {
            playback->clear();
            EM_ASM({ delete viewer.clip; });
        }
        const auto sequence = std::to_string(sceneInput.sequence());
        EM_ASM(
            {
                window.viewer.sequence = UTF8ToString($0);
                window.viewer.objects = $1;
                window.viewer.batches = $2;
                window.viewer.inputError = "";
            },
            sequence.c_str(), sceneInput.objectCount(),
            sceneInput.batchCount());
        return 1;
    } catch (const std::exception& error) {
        EM_ASM({ window.viewer.inputError = UTF8ToString($0); }, error.what());
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE void viewer_camera_callback(int enabled) {
    if (!enabled) {
        input.cameraInput = {};
        return;
    }
    input.cameraInput = [](const char* action, float x, float y) {
        // Only an explicit true consumes the default camera action.
        // clang-format off
        return EM_ASM_INT({
            return cameraInput(UTF8ToString($0), $1, $2) === true;
        }, action, x, y);
        // clang-format on
    };
}

EMSCRIPTEN_KEEPALIVE void viewer_camera(float azimuth, float elevation,
                                        float distance) {
    if (!ready || stopped || !std::isfinite(azimuth) ||
        !std::isfinite(elevation) || !std::isfinite(distance) || distance <= 0)
        return;
    setOrbit(azimuth, elevation, distance);
}

EMSCRIPTEN_KEEPALIVE void viewer_camera_target(float x, float y, float z) {
    if (ready && !stopped && std::isfinite(x) && std::isfinite(y) &&
        std::isfinite(z))
        camera.setTargetPos({x, y, z});
}

// Read the actual viewport, including changes made outside the orbit control.
EMSCRIPTEN_KEEPALIVE void viewer_get_camera(float* out) {
    const auto position = camera.getCameraPos();
    const auto target = camera.getTargetPos();
    for (int i = 0; i < 3; ++i) {
        out[i] = position[i];
        out[i + 3] = target[i];
    }
}

EMSCRIPTEN_KEEPALIVE void viewer_stop() {
    stopped = true;
    ready = false;
    panels.reset();
#ifdef KANGENGINE_USE_PHYSX
    physics.reset();
#else
    content.reset();
#endif
    playback.reset();
    sceneInput.clear(renderBackend);
    renderer.release();
    renderBackend = nullptr;
    device.shutdown();
    surface = nullptr;
    adapter = nullptr;
    instance = nullptr;
}
}

int main() {
    instance = wgpu::CreateInstance();
    wgpu::EmscriptenSurfaceSourceCanvasHTMLSelector canvas;
    canvas.selector = "#canvas";
    wgpu::SurfaceDescriptor desc;
    desc.nextInChain = &canvas;
    surface = instance.CreateSurface(&desc);
    wgpu::RequestAdapterOptions options;
    options.compatibleSurface = surface;
    options.powerPreference = wgpu::PowerPreference::HighPerformance;
    instance.RequestAdapter(
        &options, wgpu::CallbackMode::AllowSpontaneous,
        [](wgpu::RequestAdapterStatus status, wgpu::Adapter result,
           wgpu::StringView message) {
            if (stopped)
                return;
            if (status != wgpu::RequestAdapterStatus::Success) {
                fail("Adapter request failed: " + messageOf(message));
                return;
            }
            adapter = std::move(result);
            wgpu::DeviceDescriptor deviceDesc;
            deviceDesc.SetUncapturedErrorCallback([](const wgpu::Device&,
                                                     wgpu::ErrorType,
                                                     wgpu::StringView message) {
                fail("WebGPU validation: " + messageOf(message));
            });
            deviceDesc.SetDeviceLostCallback(
                wgpu::CallbackMode::AllowSpontaneous,
                [](const wgpu::Device&, wgpu::DeviceLostReason,
                   wgpu::StringView message) {
                    if (!stopped)
                        fail("WebGPU device lost: " + messageOf(message));
                });
            adapter.RequestDevice(
                &deviceDesc, wgpu::CallbackMode::AllowSpontaneous,
                [](wgpu::RequestDeviceStatus status, wgpu::Device result,
                   wgpu::StringView message) {
                    if (stopped) {
                        if (result)
                            result.Destroy();
                        return;
                    }
                    if (status != wgpu::RequestDeviceStatus::Success) {
                        fail("Device request failed: " + messageOf(message));
                        return;
                    }
                    try {
                        start(std::move(result));
                    } catch (const std::exception& error) {
                        fail(error.what());
                    }
                });
        });
}
