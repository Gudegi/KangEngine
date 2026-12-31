#include "app.hpp"
#include "asset/asset_manager.hpp"
#include "asset/bvh_loader.hpp"
#include "engine/graphics/backend/base/graphics_device.hpp"
#include "engine/graphics/backend/opengl/opengl_image_presenter.hpp"
#include "engine/graphics/renderer/rasterizer.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_extension.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/light_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/scene_physics_system.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/component/transform_component.hpp"
#include "engine/scene/io/scene_document.hpp"
#include "engine/scene/native/prim.hpp"
#include "engine/scene/prim_path.hpp"
#include "engine/scene/scene_backend.hpp"
#include "engine/scene/debug_draw.hpp"
#include "engine/core/ui/base_panel.hpp"
#include "engine/core/ui/motion_sequencer_panel.hpp"
#include "engine/core/ui/preferences.hpp"
#include "engine/core/ui/renderer_widgets.hpp"
#include "engine/core/ui/scene_widgets.hpp"
#if defined(__APPLE__) && defined(KANGENGINE_USE_WEBGPU)
#include "engine/core/window/mac_display_link.hpp"
#elif defined(__linux__) && defined(KANGENGINE_USE_WEBGPU)
#include "engine/core/window/linux_frame_pacer.hpp"
#endif
#include "utils/glm_utils.hpp"
#include "utils/print_debug.hpp"
#include "utils/asset_path.hpp"
#include "utils/types.hpp"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#include <IconsFontAwesome7.h>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fmt/base.h>
#include <glm/fwd.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

namespace KE {
namespace {

struct FrameGuard {
    bool& active;
    Backend::GraphicsDevice* device = nullptr;
    bool uiFrame = false;
    explicit FrameGuard(bool& value) : active(value) { active = true; }
    ~FrameGuard() {
        if (device)
            device->abortFrame();
        if (uiFrame)
            ImGui::EndFrame();
        active = false;
    }
};

// GLFW key values keep local and remote App input on the same public API.
ImGuiKey remoteKey(int key) {
    if (key >= GLFW_KEY_A && key <= GLFW_KEY_Z)
        return ImGuiKey(ImGuiKey_A + key - GLFW_KEY_A);
    if (key >= GLFW_KEY_0 && key <= GLFW_KEY_9)
        return ImGuiKey(ImGuiKey_0 + key - GLFW_KEY_0);
    if (key >= GLFW_KEY_F1 && key <= GLFW_KEY_F24)
        return ImGuiKey(ImGuiKey_F1 + key - GLFW_KEY_F1);
    if (key >= GLFW_KEY_KP_0 && key <= GLFW_KEY_KP_9)
        return ImGuiKey(ImGuiKey_Keypad0 + key - GLFW_KEY_KP_0);
    switch (key) {
    case GLFW_KEY_SPACE: return ImGuiKey_Space;
    case GLFW_KEY_ESCAPE: return ImGuiKey_Escape;
    case GLFW_KEY_ENTER: return ImGuiKey_Enter;
    case GLFW_KEY_TAB: return ImGuiKey_Tab;
    case GLFW_KEY_BACKSPACE: return ImGuiKey_Backspace;
    case GLFW_KEY_INSERT: return ImGuiKey_Insert;
    case GLFW_KEY_DELETE: return ImGuiKey_Delete;
    case GLFW_KEY_RIGHT: return ImGuiKey_RightArrow;
    case GLFW_KEY_LEFT: return ImGuiKey_LeftArrow;
    case GLFW_KEY_DOWN: return ImGuiKey_DownArrow;
    case GLFW_KEY_UP: return ImGuiKey_UpArrow;
    case GLFW_KEY_PAGE_UP: return ImGuiKey_PageUp;
    case GLFW_KEY_PAGE_DOWN: return ImGuiKey_PageDown;
    case GLFW_KEY_HOME: return ImGuiKey_Home;
    case GLFW_KEY_END: return ImGuiKey_End;
    case GLFW_KEY_APOSTROPHE: return ImGuiKey_Apostrophe;
    case GLFW_KEY_COMMA: return ImGuiKey_Comma;
    case GLFW_KEY_MINUS: return ImGuiKey_Minus;
    case GLFW_KEY_PERIOD: return ImGuiKey_Period;
    case GLFW_KEY_SLASH: return ImGuiKey_Slash;
    case GLFW_KEY_SEMICOLON: return ImGuiKey_Semicolon;
    case GLFW_KEY_EQUAL: return ImGuiKey_Equal;
    case GLFW_KEY_LEFT_BRACKET: return ImGuiKey_LeftBracket;
    case GLFW_KEY_BACKSLASH: return ImGuiKey_Backslash;
    case GLFW_KEY_RIGHT_BRACKET: return ImGuiKey_RightBracket;
    case GLFW_KEY_GRAVE_ACCENT: return ImGuiKey_GraveAccent;
    case GLFW_KEY_LEFT_SHIFT: return ImGuiKey_LeftShift;
    case GLFW_KEY_RIGHT_SHIFT: return ImGuiKey_RightShift;
    case GLFW_KEY_LEFT_CONTROL: return ImGuiKey_LeftCtrl;
    case GLFW_KEY_RIGHT_CONTROL: return ImGuiKey_RightCtrl;
    case GLFW_KEY_LEFT_ALT: return ImGuiKey_LeftAlt;
    case GLFW_KEY_RIGHT_ALT: return ImGuiKey_RightAlt;
    case GLFW_KEY_LEFT_SUPER: return ImGuiKey_LeftSuper;
    case GLFW_KEY_RIGHT_SUPER: return ImGuiKey_RightSuper;
    case GLFW_KEY_KP_ENTER: return ImGuiKey_KeypadEnter;
    case GLFW_KEY_KP_DECIMAL: return ImGuiKey_KeypadDecimal;
    case GLFW_KEY_KP_DIVIDE: return ImGuiKey_KeypadDivide;
    case GLFW_KEY_KP_MULTIPLY: return ImGuiKey_KeypadMultiply;
    case GLFW_KEY_KP_SUBTRACT: return ImGuiKey_KeypadSubtract;
    case GLFW_KEY_KP_ADD: return ImGuiKey_KeypadAdd;
    case GLFW_KEY_KP_EQUAL: return ImGuiKey_KeypadEqual;
    default: return ImGuiKey_None;
    }
}

constexpr const char* SelectedLightOverlayPath =
    "/__editor__/selected_light_overlay";
constexpr const char* SelectedCameraOverlayPath =
    "/__editor__/selected_camera_overlay";

std::string defaultMotionScenePath(const std::string& path,
                                   const Animation::SkeletonMotion& motion) {
    std::string name = motion.motionName();
    if (name.empty())
        name = std::filesystem::path(path).stem().string();
    return "/" + Scene::PrimPath::safeToken(name, "motion");
}

bool widgetOwnsKeyboard() {
    return ImGui::GetIO().WantTextInput || ImGui::IsAnyItemActive() ||
           ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId |
                                       ImGuiPopupFlags_AnyPopupLevel);
}

bool isPickablePrim(const Scene::Prim* prim) {
    if (!prim)
        return true;
    auto selection = prim->getSelectionComponent();
    return !selection || selection->isPickable();
}

bool isSelectablePrim(const Scene::Prim* prim) {
    if (!prim)
        return true;
    auto selection = prim->getSelectionComponent();
    return !selection || selection->isSelectable();
}

bool allowsForceDragPick(const RayPickResult& pick,
                         bool externalForceDragEnabled) {
    if (!pick.hit)
        return false;
    // ExternalBuffer transforms are owned by simulation/data streams. Keep
    // force drag disabled unless their adapter explicitly opts in and handles
    // the callback without writing render transforms directly.
    if (pick.transformSource == TransformSource::ExternalBuffer)
        return externalForceDragEnabled;
    if (!pick.prim)
        return false;
    auto selection = pick.prim->getSelectionComponent();
    return !selection || selection->isForceDraggable();
}

RayPickResult selectablePick(const RayPickResult& pick) {
    if (pick.hit && pick.prim && !isSelectablePrim(pick.prim))
        return RayPickResult{};
    return pick;
}

RayPickResult pickAllowedForMode(const RayPickResult& pick,
                                 InteractionMode mode,
                                 bool externalForceDragEnabled) {
    if (mode == InteractionMode::Force &&
        !allowsForceDragPick(pick, externalForceDragEnabled))
        return RayPickResult{};
    return pick;
}

Scene::ResourceHandle registerAppTexture(Scene::SceneResourceManager& resources,
                                         Backend::Texture* texture,
                                         Scene::TextureSourceResource source) {
    if (source.path.empty())
        return resources.registerTexture("Image", texture, {},
                                         std::move(source));

    const auto name = std::filesystem::path(source.path).filename().string();
    if (!texture)
        return resources.registerTextureSource(name, std::move(source));

    const auto uri = source.path + "#flip=" + std::to_string(source.flip) +
                     "&srgb=" + std::to_string(source.srgb);
    return resources.registerTexture(name, texture, uri, std::move(source));
}

struct RotationStart {
    std::string path;
    glm::mat4 local;
    std::optional<Scene::TransformKey> pose;
    bool sampled = false;
    float radians = 0;

    void capture(Scene::Prim& prim, const App& app, float pickup) {
        path = prim.getPath();
        local = prim.computeLocalMatrix();
        radians = pickup;
        pose = app.editableLocalTRS(prim, local, sampled);
    }

    // Evaluate from pickup, even if the previous world angle was rejected.
    glm::mat4 rotatedMatrix(const GizmoController::RotationDrag& drag, const glm::mat3& parent) const {
        if (drag.radians == 0.f)
            return local;
        glm::mat3 basis(local);
        if (drag.localAxis >= 0) {
            // Keep any existing local shear by turning all columns together.
            const auto axis = glm::normalize(basis[drag.localAxis]);
            basis = glm::mat3_cast(glm::angleAxis(drag.radians, axis)) * basis;
        } else {
            const auto turn = glm::mat3_cast(glm::angleAxis(drag.radians, drag.worldAxis));
            basis = glm::inverse(parent) * turn * parent * basis;
        }
        glm::mat4 result(basis);
        result[3] = local[3];
        return result;
    }
};

} // namespace

void App::GLFWCallbackWrapper::framebufferSizeCallbackWrapper(
    GLFWwindow* window, int width, int height) {
    _app->framebufferSizeCallback(window, width, height);
}

void App::GLFWCallbackWrapper::scrollCallbackWrapper(GLFWwindow* window,
                                                     double xoffset,
                                                     double yoffset) {
    // Report script exceptions on the App thread after GLFW returns.
    try {
        _app->scrollCallback(window, xoffset, yoffset);
    } catch (...) {
        _app->_inputError = std::current_exception();
    }
}

void App::GLFWCallbackWrapper::cursorPositionCallbackWrapper(GLFWwindow* window,
                                                             double xpos,
                                                             double ypos) {
    _app->cursorPositionCallback(window, xpos, ypos);
}

void App::GLFWCallbackWrapper::mouseButtonCallbackWrapper(GLFWwindow* window,
                                                          int button,
                                                          int action,
                                                          int mods) {
    try {
        _app->mouseButtonCallback(window, button, action, mods);
    } catch (...) {
        _app->_inputError = std::current_exception();
    }
}

void App::GLFWCallbackWrapper::setApp(App* app) {
    GLFWCallbackWrapper::_app = app;
}

App* App::GLFWCallbackWrapper::_app = nullptr;

void App::registerCallbacks() {
    GLFWCallbackWrapper::setApp(this);
    GLFWwindow* window = _window.getGlfwWindow();
    glfwSetWindowUserPointer(window, this);
    glfwSetFramebufferSizeCallback(
        window, GLFWCallbackWrapper::framebufferSizeCallbackWrapper);
    glfwSetScrollCallback(window, GLFWCallbackWrapper::scrollCallbackWrapper);
    glfwSetCursorPosCallback(
        window, GLFWCallbackWrapper::cursorPositionCallbackWrapper);
    glfwSetMouseButtonCallback(window,
                               GLFWCallbackWrapper::mouseButtonCallbackWrapper);
}
struct App::IO {
    InputController::Pointer pointer;
    RotationStart rotationStart;
    glm::vec2 pickNDC{0.0f};
    bool forcePickRequested = false;
    bool isHKeyPressed = false;
    bool isHelpKeyPressed = false;       // Shift + /
    bool isScreenshotKeyPressed = false; // t
    bool isEscKeyPressed = false;
    bool remoteWidgetActive = false;
    bool isPickMode = false; // Force-drag hover callbacks.
    glm::vec2 hoverNDC{0.0f};
    double nextHover = 0.0;
    bool hoverRequested = false;
};

struct App::RenderVariable {
    float deltaTime = 0.0f;
    double lastFrameTime = 0.0;
};

App::App()
    : _width(), _height(), _hideUI(), _window(), _camera(),
      _renderWireframe(false), _io(new App::IO),
      _renderVariable(new App::RenderVariable) {}

// Destruction, including Python finalization, belongs to the creating thread.
App::~App() { close(); }

void App::requireOwnerThread() const {
    if (std::this_thread::get_id() != _ownerThread)
        throw std::runtime_error("App must be used on its creating thread");
}

double App::currentTimeSeconds() const {
    if (_window.getGlfwWindow())
        return glfwGetTime();
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

Asset::AssetManager& App::assets() {
    requireOwnerThread();
    if (!_initialized || _closed)
        throw std::runtime_error("Asset loading requires an open App");
    if (!_assets)
        _assets.reset(new Asset::AssetManager(*this));
    return *_assets;
}

void App::close() {
    if (_closed)
        return;
    requireOwnerThread();
    if (_inFrame)
        throw std::runtime_error(
            "Cannot close App during a frame; use request_close instead");
    _closed = true;
    // Roll back staged resources before invalidating the scene or GL context.
    _assets.reset();
    _initialized = false;
    _automationRequested.store(false, std::memory_order_relaxed);
    _frameCaptureActive = false;
    _playbackToggle = {};
    _input->cameraInput = {};
    _colliders.readContacts = {};
    _colliders.contactDisplay.reset();
    _colliders.readMotion = {};
    _colliders.clearInspection();
    _inspectSelection = {};
    _physicsInspector = {};
    _physicsInspectorSync = {};
    _physicsInspectorPick = {};
    _window.makeContextCurrent();

    // Scene registrations and GL owners must be released while the context
    // lives.
    _physicsPreview.stop();
    _physicsPreview.setFactory({});
    _sceneRenderSystem.clear();
    _sceneRenderSystem.bind(nullptr);
    if (_sceneDocument)
        Scene::ScenePhysicsSystem::detachSubtree(
            *_sceneDocument->scene.getRootPrim());
    _sceneResourceManager.clear();
    _sceneResourceManager.bindScene(nullptr);
    releaseSceneDocumentTextures();
    if (_editObserver && _sceneDocument)
        _sceneDocument->scene.getRootPrim()->observeEdits(nullptr);
    _sceneDocument.reset();
    _scene.reset();
    _interaction = InteractionController{};
    _preferences.reset();
    _panelManager.shutdown();
    _uiReadback.reset();
    _uiOutputTarget.reset();
    _uiOutputView.reset();
    _uiOutput.reset();
    _editorViewportPanel = nullptr;
    _imagePresenter.reset();
    _renderer.release();
    _materials.clear();
    _textures.clear();
    _graphicsDevice.reset();
    _profileContext.reset();
    if (_window.getGlfwWindow())
        GLFWCallbackWrapper::setApp(nullptr);
    _window.close();
}

std::pair<std::unique_ptr<Backend::Texture>, Scene::ResourceHandle>
App::createSceneTexture(Scene::TextureSourceResource source) {
    requireOwnerThread();
    if (!_initialized)
        throw std::runtime_error("Initialize App before creating textures");

    // Publish the source only after a successful Native upload.
    std::unique_ptr<Backend::Texture> texture;
    if (_renderer.rasterizer()) {
        texture = _renderer.native().createTexture(source);
        if (!texture)
            throw std::runtime_error("Failed to create texture: " +
                                     source.path);
    }
    const auto handle = registerAppTexture(_sceneResourceManager, texture.get(),
                                           std::move(source));
    return {std::move(texture), handle};
}

std::shared_ptr<Asset::AssetJobFor<Backend::Texture*>>
App::loadTextureAsync(const std::string& path, bool flip, bool srgb,
                      TaskPriority priority) {
    return assets().loadTextureAsync(path, flip, srgb, priority);
}

Backend::Texture* App::loadTexture(const std::string& path, bool flip,
                                   bool srgb) {
    requireOwnerThread();
    if (!_initialized)
        throw std::runtime_error("Initialize App before loading textures");
    _renderer.native();

    const auto resolved = std::filesystem::absolute(path).lexically_normal();
    const auto key = std::make_tuple(resolved.string(), flip, srgb);
    const auto& file = std::get<0>(key);
    const auto found = _textures.find(key);
    if (found != _textures.end()) {
        // A cached image can outlive the scene that registered it.
        auto* texture = found->second.get();
        if (_sceneResourceManager.textureHandle(texture) ==
            Scene::InvalidResourceHandle)
            registerAppTexture(_sceneResourceManager, texture,
                               {file, srgb, flip, {}});
        return texture;
    }

    auto texture = createSceneTexture({file, srgb, flip, {}}).first;
    return _textures.emplace(key, std::move(texture)).first->second.get();
}

Material* App::rememberMaterial(std::unique_ptr<Material> material) {
    requireOwnerThread();
    if (!_initialized || !material)
        throw std::invalid_argument(
            "Material retention requires an initialized App and material");
    auto* result = material.get();
    _materials.push_back(std::move(material));
    _sceneResourceManager.registerMaterial(
        "Material_" + std::to_string(_materials.size()), result);
    return result;
}

void App::initialize(int width, int height, bool hideUI, UpAxis upAxis,
                     Backend::BackendType graphicsBackendType,
                     Scene::BackendType sceneBackendType, bool headless,
                     std::unique_ptr<RenderBackend> renderBackend) {
    requireOwnerThread();
    if (_closed)
        throw std::runtime_error("App is closed");
    if (_initialized)
        throw std::runtime_error("App is already initialized");
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("App dimensions must be positive");
    const bool customBackend = static_cast<bool>(renderBackend);
    // OpenGL still needs a window context; WebGPU can render without a surface.
    const bool needsWindow =
        !headless || (customBackend && !hideUI) ||
        (!customBackend && graphicsBackendType != Backend::BackendType::WebGPU);
    if (customBackend && (!headless || !hideUI) &&
        graphicsBackendType != Backend::BackendType::OpenGL)
        throw std::invalid_argument(
            "External renderer window presentation currently requires OpenGL");
    if (customBackend && (!headless || !hideUI) &&
        !renderBackend->capabilities().screenPresentation &&
        !renderBackend->capabilities().cudaImageOutput)
        throw std::invalid_argument(
            "Windowed render backend requires screen presentation or CUDA images");
    _width = width;
    _height = height;
    _logicalWidth = width;
    _logicalHeight = height;
    _hideUI = hideUI;
    _upAxis = upAxis;

    if (sceneBackendType == Scene::BackendType::Native) {
        _sceneDocument = std::make_shared<Scene::SceneDocument>();
        _sceneDocument->upAxis = upAxis;
        _scene = std::shared_ptr<Scene::SceneBackend>(_sceneDocument,
                                                      &_sceneDocument->scene);
    } else {
        _scene = Scene::SceneFactory::createBackend(sceneBackendType);
    }
    if (!_scene) {
        std::cerr << "Failed to create scene" << std::endl;
        return;
    }
    _sceneResourceManager.bindScene(_scene.get());

    // External GPU initialization must precede the OpenGL presentation context.
    if (customBackend)
        _renderer.initialize(std::move(renderBackend), _width, _height);

    if (!customBackend || needsWindow) {
        _graphicsDevice =
            Backend::GraphicsFactory::createDevice(graphicsBackendType);
        if (!_graphicsDevice)
            throw std::runtime_error("Failed to create graphics device");
        if (needsWindow) {
            _window.init(_width, _height, headless, graphicsBackendType);
            if (_window.getGlfwWindow() == nullptr) {
                std::cerr << "Failed to initialize window" << std::endl;
                return;
            }

            registerCallbacks();
            glfwGetFramebufferSize(_window.getGlfwWindow(), &_width, &_height);
            glfwGetWindowSize(_window.getGlfwWindow(), &_logicalWidth,
                              &_logicalHeight);
            _uiScale.update(_window.getGlfwWindow());
        }

        _graphicsDevice->initialize(getWindow());
        _vsync = _graphicsDevice->setVSync(_vsync);
        _profileContext = _graphicsDevice->profileContext();
    } else {
        _profileContext = std::make_shared<Backend::ProfileContext>();
    }

    glm::vec3 cameraPos, cameraTarget;
    if (_upAxis == UpAxis::Z) {
        cameraPos = glm::vec3(10.0f, 0.0f, 5.0f); // 5.0m
        cameraTarget = glm::vec3(0.0f, 0.0f, 0.85f);
    } else {
        cameraPos = glm::vec3(0.0f, 5.0f, 10.0f);
        cameraTarget = glm::vec3(0.0f, 0.85f, 0.0f);
    }
    _camera.init(cameraPos, cameraTarget, _upAxis);
    _camera.updateProjMatrix(_width, _height);
    _sceneCamera.init(cameraPos, cameraTarget, _upAxis);
    _sceneCamera.updateProjMatrix(_width, _height);
    _fpsWindowStart = currentTimeSeconds();
    _fpsWindowFrames = 0;
    _measuredRenderFPS = 0.0f;
    if (_window.getGlfwWindow() || !hideUI) {
        _panelManager.init(this->getWindow(), _graphicsDevice.get());
        if (hideUI)
            _panelManager.applyAppearance(0, 1.f, _panelManager.getFontSize());
        _panelManager.addPanel(std::make_unique<MenuBarPanel>(this));
        auto viewportPanel = std::make_unique<ViewportPanel>(this, &_camera);
        _editorViewportPanel = viewportPanel.get();
        _panelManager.addPanel(std::move(viewportPanel));
        if (!customBackend) {
            auto cameraViewPanel = std::make_unique<CameraViewPanel>(this);
            cameraViewPanel->setOpen(false);
            _panelManager.addPanel(std::move(cameraViewPanel));
        }
        _panelManager.addPanel(std::make_unique<ScenePanel>(this));
        _panelManager.addPanel(std::make_unique<PerformancePanel>(this));
        _panelManager.addPanel(std::make_unique<InspectorPanel>(this));
        _panelManager.addPanel(std::make_unique<RendererDebugPanel>(this));
        if (!getWindow()) {
            _uiReadback = _graphicsDevice->createImageReadback();
            rebuildUIOutput();
            _panelManager.setLayoutMode(UILayoutMode::Editor);
        }
    }

    if (_graphicsDevice) {
        if (customBackend) {
            _renderer.resizeFrame(_width, _height);
            _renderer.profiler().bind(_profileContext, _graphicsDevice.get());
        } else {
            _renderer.initialize(*_graphicsDevice, _width, _height);
        }
        // External output (currently ovrtx) -> OpenGL window and viewport.
        if (!_renderer.capabilities().screenPresentation)
            _imagePresenter =
                std::make_unique<Backend::OpenGLImagePresenter>(*_graphicsDevice);
    } else {
        _renderer.profiler().bind(_profileContext);
    }
    _renderWidth = _width;
    _renderHeight = _height;
    _renderer.bindSceneResources(_sceneResourceManager);
    _sceneRenderSystem.bind(&_renderer, &_sceneResourceManager);
    registerBuiltinRenderResources();

    if (_createDefaultLight) {
        DirectionalLight defaultLight;
        defaultLight.direction = glm::normalize(
            _upAxis == UpAxis::Z ? glm::vec3(-0.2f, -0.5f, -1.0f)
                                 : glm::vec3(-0.5f, -1.0f, -0.2f));
        if (Scene::Prim* lightPrim = defaultDirectionalLightPrim())
            lightPrim->setDirectionalLight(defaultLight);
        else
            getRenderer().setLight(defaultLight);
    }
    if (!hideUI)
        _preferences = std::make_unique<Preferences>(*this);
    _initialized = true;
}

Preferences& App::preferences() {
    requireOwnerThread();
    if (!_preferences)
        throw std::logic_error("Preferences require an initialized UI");
    return *_preferences;
}

void App::registerBuiltinRenderResources() {
    if (!getRasterizer())
        return;
    struct BuiltinShader {
        const char* name;
        const char* path;
        Backend::ShaderType stage;
        const char* wgsl;
        const char* define = nullptr;
    };
    static constexpr BuiltinShader shaders[] = {
        {"ForwardVertexColorVS", "shaders/rhi/gl/forward_vertex_color.vs",
         Backend::ShaderType::Vertex,
         "shaders/rhi/webgpu/forward_vertex_color.wgsl"},
        {"ForwardSkinnedVertexColorVS",
         "shaders/rhi/gl/forward_skinned_vertex_color.vs",
         Backend::ShaderType::Vertex,
         "shaders/rhi/webgpu/forward_vertex_color.wgsl", "KE_SKINNED"},
        {"ForwardMaterialVS", "shaders/rhi/gl/forward_material.vs",
         Backend::ShaderType::Vertex, "shaders/rhi/webgpu/forward_phong.wgsl"},
        {"ForwardSkinnedMaterialVS",
         "shaders/rhi/gl/forward_skinned_material.vs",
         Backend::ShaderType::Vertex, "shaders/rhi/webgpu/forward_phong.wgsl",
         "KE_SKINNED"},
        {"ForwardVertexColorFS", "shaders/rhi/gl/forward_vertex_color.fs",
         Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/forward_vertex_color.wgsl"},
        {"ForwardTexturedVertexColorFS",
         "shaders/rhi/gl/forward_textured_vertex_color.fs",
         Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/forward_textured_vertex_color.wgsl"},
        {"ForwardGroundPbrFS", "shaders/rhi/gl/forward_ground_pbr.fs",
         Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/forward_ground_pbr.wgsl"},
        {"ForwardGroundPhongFS", "shaders/rhi/gl/forward_ground_phong.fs",
         Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/forward_ground_phong.wgsl"},
        {"ForwardDebugCheckerFS", "shaders/rhi/gl/forward_debug_checker.fs",
         Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/forward_debug_checker.wgsl"},
        {"ForwardPhongFS", "shaders/rhi/gl/forward_phong.fs",
         Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/forward_phong.wgsl"},
        {"ForwardPBRFS", "shaders/rhi/gl/forward_pbr.fs",
         Backend::ShaderType::Fragment, "shaders/rhi/webgpu/forward_pbr.wgsl"},
        {"ShadowVS", "shaders/rhi/gl/shadow.vs", Backend::ShaderType::Vertex,
         "shaders/rhi/webgpu/shadow.wgsl"},
        {"SkinnedShadowVS", "shaders/rhi/gl/skinned_shadow.vs",
         Backend::ShaderType::Vertex, "shaders/rhi/webgpu/shadow.wgsl",
         "KE_SKINNED"},
        {"ShadowFS", "shaders/rhi/gl/shadow.fs", Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/shadow.wgsl"},
        {"SelectionMaskVS", "shaders/rhi/gl/selection_mask.vs",
         Backend::ShaderType::Vertex, "shaders/rhi/webgpu/selection_mask.wgsl"},
        {"SkinnedSelectionMaskVS", "shaders/rhi/gl/skinned_selection_mask.vs",
         Backend::ShaderType::Vertex, "shaders/rhi/webgpu/selection_mask.wgsl",
         "KE_SKINNED"},
        {"SelectionMaskFS", "shaders/rhi/gl/selection_mask.fs",
         Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/selection_mask.wgsl"},
        {"SkyboxVS", "shaders/rhi/gl/skybox.vs", Backend::ShaderType::Vertex,
         "shaders/rhi/webgpu/skybox.wgsl"},
        {"SkyboxFS", "shaders/rhi/gl/skybox.fs", Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/skybox.wgsl"},
        {"DebugVS", "shaders/rhi/gl/debug.vs", Backend::ShaderType::Vertex,
         "shaders/rhi/webgpu/debug.wgsl"},
        {"DebugLineFS", "shaders/rhi/gl/debug_line.fs",
         Backend::ShaderType::Fragment, "shaders/rhi/webgpu/debug.wgsl"},
        {"DebugPointFS", "shaders/rhi/gl/debug_point.fs",
         Backend::ShaderType::Fragment, "shaders/rhi/webgpu/debug.wgsl",
         "KE_POINTS"},
        {"TextVS", "shaders/rhi/gl/text.vs", Backend::ShaderType::Vertex,
         "shaders/rhi/webgpu/text.wgsl"},
        {"TextFS", "shaders/rhi/gl/text.fs", Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/text.wgsl"},
        {"DebugPointVS", "shaders/rhi/gl/debug.vs", Backend::ShaderType::Vertex,
         "shaders/rhi/webgpu/debug.wgsl", "KE_POINTS"},
        {"FullscreenVS", "shaders/rhi/gl/fullscreen.vs",
         Backend::ShaderType::Vertex, "shaders/rhi/webgpu/tone_map.wgsl"},
        {"SelectionOutlineFS", "shaders/rhi/gl/selection_outline.fs",
         Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/selection_outline.wgsl"},
        {"BloomExtractFS", "shaders/rhi/gl/bright_extract.fs",
         Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/bright_extract.wgsl"},
        {"BloomBlurFS", "shaders/rhi/gl/bloom_blur.fs",
         Backend::ShaderType::Fragment, "shaders/rhi/webgpu/bloom_blur.wgsl"},
        {"BloomCompositeFS", "shaders/rhi/gl/bloom_composite.fs",
         Backend::ShaderType::Fragment,
         "shaders/rhi/webgpu/bloom_composite.wgsl"},
        {"ToneMapFS", "shaders/rhi/gl/tone_map.fs",
         Backend::ShaderType::Fragment, "shaders/rhi/webgpu/tone_map.wgsl"},
    };

    const auto backend = _graphicsDevice->getBackendType();
    const bool wgsl = backend == Backend::BackendType::WebGPU;
    std::unordered_map<std::string, Scene::ResourceHandle> shaderHandles;
    shaderHandles.reserve(std::size(shaders));
    for (const BuiltinShader& shader : shaders) {
        const std::string glPath = KE::getAssetPath(shader.path);
        const std::string wgslPath = KE::getAssetPath(shader.wgsl);
        const std::vector<std::string> defines =
            shader.define ? std::vector<std::string>{shader.define}
                          : std::vector<std::string>{};
        const auto descriptor = getRasterizer()->shaderLibrary().loadGraphics(
            backend, glPath, glPath, wgslPath, defines);
        const auto& stage =
            descriptor
                .stages[shader.stage == Backend::ShaderType::Vertex ? 0 : 1];
        const std::string& path = wgsl ? wgslPath : glPath;
        Scene::ShaderSourceResource resource;
        resource.stage = shader.stage;
        resource.language =
            wgsl ? Scene::ShaderLanguage::WGSL : Scene::ShaderLanguage::GLSL;
        resource.source = stage.source;
        resource.entryPoint = stage.entryPoint;
        shaderHandles.emplace(shader.name,
                              _sceneResourceManager.registerShaderSource(
                                  shader.name, std::move(resource), path));
    }

    const auto variants = [](bool skinned, bool transparent, bool doubleSided) {
        std::vector<std::string> result;
        for (int skin = 0; skin <= (skinned ? 1 : 0); ++skin)
            for (int alpha = 0; alpha <= (transparent ? 1 : 0); ++alpha)
                for (int sided = 0; sided <= (doubleSided ? 1 : 0); ++sided)
                    result.push_back(std::string(skin ? "skinned" : "static") +
                                     "/" + (alpha ? "transparent" : "opaque") +
                                     "/" +
                                     (sided ? "double-sided" : "back-face"));
        return result;
    };
    const auto addPipeline =
        [&](const char* name, std::initializer_list<const char*> shaderNames,
            std::vector<std::string> pipelineVariants, const char* summary) {
            Scene::PipelineResource resource;
            resource.type = Scene::AuthoredPipelineType::Graphics;
            for (const char* shaderName : shaderNames)
                resource.shaderSources.push_back(shaderHandles.at(shaderName));
            resource.variants = std::move(pipelineVariants);
            resource.stateSummary = summary;
            _sceneResourceManager.registerPipeline(
                name, std::move(resource),
                std::string("builtin://pipeline/") + name);
        };

    addPipeline("ForwardVertexColor",
                {"ForwardVertexColorVS", "ForwardSkinnedVertexColorVS",
                 "ForwardVertexColorFS"},
                variants(true, true, true), "scene forward vertex color");
    addPipeline("ForwardTexturedVertexColor",
                {"ForwardMaterialVS", "ForwardSkinnedMaterialVS",
                 "ForwardTexturedVertexColorFS"},
                variants(true, true, true), "scene forward sampled color");
    addPipeline("ForwardGroundPBR", {"ForwardMaterialVS", "ForwardGroundPbrFS"},
                variants(false, true, true),
                "PBR ground with procedural checker/grid");
    addPipeline("ForwardGroundPhong",
                {"ForwardMaterialVS", "ForwardGroundPhongFS"},
                variants(false, true, true),
                "Phong ground with procedural checker/grid");
    addPipeline("ForwardDebugChecker",
                {"ForwardMaterialVS", "ForwardSkinnedMaterialVS",
                 "ForwardDebugCheckerFS"},
                variants(true, true, true), "diagnostic UV checker/grid");
    addPipeline(
        "ForwardPhong",
        {"ForwardMaterialVS", "ForwardSkinnedMaterialVS", "ForwardPhongFS"},
        variants(true, true, true), "Phong material family");
    addPipeline(
        "ForwardPBR",
        {"ForwardMaterialVS", "ForwardSkinnedMaterialVS", "ForwardPBRFS"},
        variants(true, true, true), "PBR material family");
    addPipeline("Shadow", {"ShadowVS", "SkinnedShadowVS", "ShadowFS"},
                variants(true, true, true), "depth-only CSM family");
    addPipeline(
        "SelectionMask",
        {"SelectionMaskVS", "SkinnedSelectionMaskVS", "SelectionMaskFS"},
        variants(true, true, true), "selection binary mask");
    addPipeline("Skybox", {"SkyboxVS", "SkyboxFS"}, {"default"},
                "scene background cubemap");
    addPipeline("DebugLines", {"DebugVS", "DebugLineFS"}, {"instanced-quads"},
                "debug overlay lines");
    addPipeline("DebugPoints", {"DebugPointVS", "DebugPointFS"},
                {"instanced-quads"}, "debug overlay points");
    addPipeline("Text", {"TextVS", "TextFS"}, {"world", "screen"},
                "glyph atlas text");
    addPipeline("SelectionOutline", {"FullscreenVS", "SelectionOutlineFS"},
                {"composite"}, "fullscreen selection outline shader");
    addPipeline(
        "Bloom",
        {"FullscreenVS", "BloomExtractFS", "BloomBlurFS", "BloomCompositeFS"},
        {"extract", "blur-horizontal", "blur-vertical", "composite"},
        "fullscreen bloom shaders");
    addPipeline("FinalOutput", {"FullscreenVS", "ToneMapFS"},
                {"tone-map/gamma"}, "fullscreen final-output shader");
}

// for entire process in c++
// //////////////////////////////////////////////////////////////////////
void App::start(bool closeOnExit) {
    requireOwnerThread();
    if (_closed || !_initialized)
        throw std::runtime_error(
            "App must be initialized and open before start");
    if (_setupStarted)
        throw std::runtime_error("App.start can only be called once");

    try {
        _setupStarted = true;
        setup();
        _renderVariable->lastFrameTime = 0.0;
        _lastUpdateTime = -1.0;
        _lastEventTime = -1.0;
        _fixedStepClock.reset();
#if defined(KANGENGINE_USE_WEBGPU) && (defined(__APPLE__) || defined(__linux__))
#ifdef __APPLE__
        using FramePacer = MacDisplayLink;
#else
        using FramePacer = LinuxFramePacer;
#endif
        std::optional<FramePacer> framePacer;
        if (getWindow() && _graphicsDevice &&
            _graphicsDevice->getBackendType() == Backend::BackendType::WebGPU)
            framePacer.emplace(getWindow());
#endif

        while (!shouldClose()) {
#if defined(KANGENGINE_USE_WEBGPU) && (defined(__APPLE__) || defined(__linux__))
            // An explicit render rate takes precedence over display pacing.
            if (framePacer && _vsync && _renderHz == 0.0f) {
                const auto tick = framePacer->waitForTick();
                if (shouldClose())
                    break;
                if (tick == FramePacer::Tick::Pending) {
                    glfwPollEvents();
                    continue;
                }
                if (tick == FramePacer::Tick::Ready) {
                    executeFrame(true, true);
                    continue;
                }
            } else if (framePacer) {
                framePacer->pause();
            }
#endif
            const double currentFrame = currentTimeSeconds();
            const double deltaTime =
                _renderVariable->lastFrameTime > 0.0
                    ? currentFrame - _renderVariable->lastFrameTime
                    : 0.0;
            const float renderInterval =
                (_renderHz > 0.0f) ? (1.0f / _renderHz) : 0.0f;
            if (_renderVariable->lastFrameTime > 0.0 && renderInterval > 0.0f &&
                deltaTime < renderInterval) {
                const double remaining = renderInterval - deltaTime;
                if (remaining > 0.002f) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(
                        static_cast<int>((remaining - 0.001f) * 1000)));
                }
                if (_window.getGlfwWindow())
                    glfwPollEvents();
                continue;
            }
            updateAndDraw();
        }
    } catch (...) {
        if (closeOnExit)
            close();
        throw;
    }
    if (closeOnExit)
        close();
}

bool App::shouldClose() {
    if (_closed || !_initialized || _closeRequested)
        return true;
    GLFWwindow* window = _window.getGlfwWindow();
    if (!window || !glfwWindowShouldClose(window))
        return false;
    if (!_hideUI && _editorAction && _editorAction("exit", "")) {
        glfwSetWindowShouldClose(window, false);
        return false;
    }
    return true;
}

void App::requestClose() {
    _closeRequested = true;
    GLFWwindow* window = _window.getGlfwWindow();
    if (window)
        glfwSetWindowShouldClose(window, true);
}

void App::renderSceneToFramebuffer(Camera& camera, Backend::Framebuffer* target,
                                   int width, int height, bool clear) {
    getRenderer().syncSceneLights(getScene(), viewportEditor());
    getRenderer().renderSceneToFramebuffer(camera, target, width, height,
                                           clear);
}

Backend::Texture* App::renderActiveSceneCameraPreview(int width, int height,
                                                      float aspectOverride,
                                                      RenderImage* capture) {
    if (!syncActiveSceneCameraView())
        return nullptr;
    return renderCameraPreview(_sceneCamera, width, height, aspectOverride,
                               true, false, capture);
}

Backend::Texture* App::renderCameraPreview(Camera camera, int width, int height,
                                          float aspect, bool includeDebug,
                                          bool transparent,
                                          RenderImage* capture) {
    if (!_graphicsDevice || !getRasterizer() || width <= 1 || height <= 1)
        return nullptr;
    camera.setAspectRatio(aspect > 0 ? aspect : float(width) / height);
    _renderer.syncSceneLights(getScene(), viewportEditor());
    return _renderer.renderCameraPreview(camera, _upAxis, width, height,
                                         includeDebug, transparent, capture);
}

bool App::writeActiveSceneCameraPreviewPNG(int width, int height,
                                           float aspectOverride) {
    Backend::Texture* rendered =
        renderActiveSceneCameraPreview(width, height, aspectOverride);
    if (!rendered || rendered->getWidth() <= 0 || rendered->getHeight() <= 0)
        return false;
    const auto image = _renderer.readCameraPreview();
    return writeScreenshotFrame(&image);
}

bool App::writeScreenshotFrame(const RenderImage* camera) {
    namespace fs = std::filesystem;
    fs::path directory = fs::path(".") / "tmp";
    if (camera)
        directory /= "camera_view";
    const char* label = camera ? "camera screenshot" : "screenshot";
    std::error_code ec;
    fs::create_directories(directory, ec);
    if (ec) {
        fmt::print("Failed to create {} directory {}: {}\n", label,
                   directory.string(), ec.message());
        return false;
    }

    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now.time_since_epoch()) % 1000;
    const std::time_t time = std::chrono::system_clock::to_time_t(now);
    std::tm localTime{};
    localtime_r(&time, &localTime);

    std::ostringstream name;
    if (camera)
        name << "camera_view_";
    name << _frameIndex << "_" << std::put_time(&localTime, "%Y%m%d_%H%M%S")
         << "_" << std::setw(3) << std::setfill('0') << ms.count() << ".png";
    const auto path = (directory / name.str()).string();
    const bool ok = camera ? writeImagePNG(*camera, path) : writePixelsPNG(path, true);
    fmt::print("{} {}: {}\n", ok ? "Saved" : "Failed to save", label, path);
    return ok;
}

void App::processEvents() {
    requireOwnerThread();
    if (_closed || !_initialized)
        throw std::runtime_error(
            "App must be initialized and open before processing events");
    if (shouldClose())
        return;
    if (!_window.getGlfwWindow() && !_uiReadback)
        return;
    if (_window.getGlfwWindow()) {
        auto scope = _profileContext->cpuScope("event_poll");
        glfwPollEvents();
        if (_inputError)
            std::rethrow_exception(std::exchange(_inputError, nullptr));
    }
    if (shouldClose())
        return;
    const double now = currentTimeSeconds();
    _eventDeltaTime =
        _lastEventTime >= 0.0 ? static_cast<float>(now - _lastEventTime) : 0.0f;
    _lastEventTime = now;
    if (_uiReadback)
        return;
    processInput();
    processPlaybackHotkeys();
}

void App::updateAndDraw() { executeFrame(true); }

void App::drawFrame() { executeFrame(false); }

RenderImage App::captureUIFrame() {
    requireFrameReady();
    if (!_graphicsDevice || _hideUI)
        throw std::runtime_error("Capture requires an initialized UI between frames");

    // Windowless WebGPU already has a UI target. A hidden OpenGL context
    // normally presents to its window, so redirect only the requested frame.
    struct TemporaryTarget {
        App* app;
        ~TemporaryTarget() {
            if (!app)
                return;
            app->_uiOutputTarget.reset();
            app->_uiOutputView.reset();
            app->_uiOutput.reset();
        }
    } temporary{_uiOutputTarget ? nullptr : this};
    if (temporary.app)
        rebuildUIOutput();
    drawFrame();
    if (!_uiOutputTarget)
        throw std::runtime_error("UI closed during capture");
    const int width = _uiOutputTarget->getWidth();
    const int height = _uiOutputTarget->getHeight();
    RenderImage image{width, height, std::vector<uint8_t>(size_t(width) * height * 4), 4};
    _uiOutputTarget->readRgba8Into(0, image.pixels.data(), image.pixels.size(), 0, 1);
    return image;
}

void App::requireFrameReady() const {
    requireOwnerThread();
    if (_closed || !_initialized)
        throw std::runtime_error(
            "App must be initialized and open before rendering");
    if (_inFrame)
        throw std::runtime_error("App cannot render a nested frame");
}

void App::renderViews(const std::vector<std::string>& cameraPaths, int width,
                      int height, uint8_t* pixels, size_t bytes,
                      const std::vector<int>& envIds, bool shadows, bool withAlpha,
                      CameraSurfaces surfaces, CameraCudaStream cuda, bool tiled,
                      const float* opticalPoses, bool msaa, bool postprocess) {
    requireFrameReady();
    _renderer.capabilities().requireCameraOutputs(pixels != nullptr, bool(surfaces), bool(cuda));
    FrameGuard frameGuard(_inFrame);
    _viewCameras.clear();
    _viewCameras.reserve(cameraPaths.size());
    for (size_t i = 0; i < cameraPaths.size(); ++i) {
        const auto& path = cameraPaths[i];
        // Consecutive replicas share the lens, while poses belong to this call.
        auto camera = i && path == cameraPaths[i - 1] ? _viewCameras.back()
            : Scene::RenderSceneDataCollector::collectCamera(*_scene, path);
        if (opticalPoses) {
            float p[7];
            std::memcpy(p, opticalPoses + i * 7, sizeof(p));
            glm::quat q(p[6], p[3], p[4], p[5]);
            const float norm = glm::dot(q, q);
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
                !std::isfinite(norm) || std::abs(norm - 1.f) > 1e-3f)
                throw std::invalid_argument("Expected a finite optical pose with a unit quaternion");
            // Optical +Y down, +Z forward -> renderer +Y up, -Z forward.
            camera.world = glm::mat4_cast(glm::normalize(q));
            camera.world[1] *= -1.f;
            camera.world[2] *= -1.f;
            camera.world[3] = glm::vec4(p[0], p[1], p[2], 1.f);
        }
        _viewCameras.push_back(camera);
    }
    const RenderViewBatch batch(_viewCameras, width, height, _upAxis, pixels,
                                bytes, envIds, shadows, withAlpha, surfaces, cuda, tiled,
                                msaa, postprocess);
    _sceneRenderSystem.syncScene(*_scene, _sceneResourceManager);
    _renderer.renderViews(getScene(), batch);
}

void App::executeFrame(bool update, bool displayPaced) {
    requireFrameReady();
    // The menu defers replacement until the previous UI draw has finished.
    if (!_pendingScenePath.empty()) {
        try {
            loadScene(std::exchange(_pendingScenePath, {}));
        } catch (const std::exception& error) {
            _sceneFileError = error.what();
        }
    }
    // Clear the request before dispatch so a pending job can request another frame.
    if (std::exchange(_projectStep, false) && _editorAction)
        _editorAction("project_step", "");
    FrameGuard frameGuard(_inFrame);

    auto smoothMetric = [](float& metric, double valueSeconds) {
        const float valueMs = static_cast<float>(valueSeconds * 1000.0);
        metric = metric <= 0.0f ? valueMs : metric * 0.9f + valueMs * 0.1f;
    };

    const double frameStart = currentTimeSeconds();
    GLFWwindow* window = _window.getGlfwWindow();
    if (shouldClose())
        return;

    const bool automationFrame =
        _automationRequested.load(std::memory_order_relaxed) &&
        _automationRequested.exchange(false, std::memory_order_relaxed);
    if (automationFrame) {
        this->onFrameStartedInternal();
        if (shouldClose())
            return;
    }

    auto profileFrame = getRenderer().profiler().frame(
        _frameIndex, _graphicsDevice
                         ? std::make_optional(_graphicsDevice->getBackendType())
                         : std::nullopt);
    auto& profile = *_profileContext;
    auto gpuFrame = _graphicsDevice
                        ? _graphicsDevice->profileExternalScope("frame")
                        : nullptr;
    if (profile.active()) {
        if (_graphicsDevice &&
            _graphicsDevice->profilerCapabilities().externalTimestamps) {
            profile.setMetadata("gpu_timing_exclusions",
                                "present,cuda,worker_recording");
            profile.setMetadata("gpu_frame_semantics",
                                "gl_interval_before_swap_includes_idle_gaps");
        }
        profile.setMetadata("width", std::to_string(_width));
        profile.setMetadata("height", std::to_string(_height));
        profile.setMetadata("vsync", getVSync() ? "true" : "false");
        profile.setMetadata("ui", _hideUI ? "false" : "true");
        profile.setMetadata("window_visible",
                            window && glfwGetWindowAttrib(window, GLFW_VISIBLE)
                                ? "true"
                                : "false");
        profile.setMetadata("render_hz", std::to_string(_renderHz));
        profile.setMetadata("pacing_coverage", "outside_frame_excluded");
        profile.setMetadata("frame_execution",
                            update ? "update_and_draw" : "draw_frame");
        if (displayPaced) {
#ifdef __linux__
            profile.setMetadata("frame_pacing", "refresh_timer");
#else
            profile.setMetadata("frame_pacing", "display_link");
#endif
        }
        if (getRasterizer()) {
            profile.setMetadata("tone_map_mode",
                                std::to_string(static_cast<int>(
                                    getRenderer().settings().toneMapMode)));
            profile.setMetadata("bloom", getRenderer().settings().bloom.enabled
                                             ? "true"
                                             : "false");
            profile.setMetadata("scene_msaa",
                                std::to_string(_renderer.sampleCount()));
            profile.setMetadata(
                "shadow_distance",
                std::to_string(getRasterizer()
                                   ? getRasterizer()->getShadowDistance()
                                   : 0.0f));
            profile.setMetadata(
                "shadow_cascades",
                std::to_string(
                    getRasterizer() ? getRasterizer()->getCascadeCount() : 0));
            profile.setMetadata(
                "culling",
                getRasterizer() && getRasterizer()->isFrustumCullingEnabled()
                    ? "true"
                    : "false");
            profile.setMetadata("ui_layout",
                                std::to_string(static_cast<int>(
                                    _panelManager.getLayoutMode())));
        }
    }

    const double currentFrame = currentTimeSeconds();
    const double frameDelta =
        _renderVariable->lastFrameTime > 0.0
            ? currentFrame - _renderVariable->lastFrameTime
            : 0.0;
    _renderVariable->deltaTime = static_cast<float>(frameDelta);
    _renderVariable->lastFrameTime = currentFrame;
    if (profile.active() && frameDelta > 0.0)
        profile.setMetadata("frame_interval_ms",
                            std::to_string(frameDelta * 1000.0));

    const double updateStart = currentTimeSeconds();
    int fixedUpdateCount = 0;
    if (update) {
        processEvents();
        if (shouldClose())
            return;
        const double now = currentTimeSeconds();
        const double updateDelta =
            _lastUpdateTime >= 0.0 ? now - _lastUpdateTime : 0.0;
        _lastUpdateTime = now;
        _renderVariable->deltaTime = static_cast<float>(updateDelta);
        {
            auto scope = profile.cpuScope("simulation/pre_update");
            this->preUpdate();
        }
        if (_physicsPreview.active())
            _physicsPreview.advance(updateDelta);
        fixedUpdateCount = _fixedStepClock.advance(updateDelta);
        const double fixedDt = _fixedStepClock.getStepInterval();
        for (int i = 0; i < fixedUpdateCount; ++i) {
            auto scope = profile.cpuScope("simulation/fixed_update");
            this->fixedUpdate(fixedDt);
        }
    }
    if (_assets) {
        auto scope = profile.cpuScope("assets/update");
        _assets->update();
        if (shouldClose())
            return;
    }
    if (profile.active())
        profile.setMetadata("fixed_update_count",
                            std::to_string(fixedUpdateCount));

    if (_imagePresenter)
        updateExternalRenderSize();
    if (profile.active()) {
        profile.setMetadata("render_width", std::to_string(_renderWidth));
        profile.setMetadata("render_height", std::to_string(_renderHeight));
    }

    const bool useSceneCameraForMainView =
        (_hideUI || _panelManager.getLayoutMode() != UILayoutMode::Editor) &&
        syncActiveSceneCameraView();
    Camera& frameCamera = useSceneCameraForMainView ? _sceneCamera : _camera;
    _viewMatrix = frameCamera.getViewMatrix();
    _projectionMatrix = frameCamera.getProjMatrix();

    const bool drawUI = !_hideUI || _showExitConfirmation || _uiReadback;
    if (!_hideUI && !_preferences)
        _preferences = std::make_unique<Preferences>(*this);
    if (drawUI && _preferences)
        _preferences->beforeFrame();
#ifdef __APPLE__
    // Use the same theme for the native controls and the ImGui toolbar.
    if (getWindow())
        _panelManager.syncMacWindow(_hideUI ? nullptr : getWindow(), editorNavigation());
#endif
    // ImGui::NewFrame() must come before any ImGui widget calls
    if (drawUI) {
        // Remote shortcuts run after widgets. Remember who owned the key before
        // NewFrame can dismiss a popup or deactivate a text field.
        _io->remoteWidgetActive = _uiReadback && !_hideUI && widgetOwnsKeyboard();
        _panelManager.preRender(_width, _height,
                                static_cast<float>(frameDelta));
        frameGuard.uiFrame = true;
    }

    {
        auto scope = profile.cpuScope("simulation/pre_render");
        this->preRender();
        // Inspect only after the application has fetched simulation results.
        if (_physicsInspectorSync)
            _physicsInspectorSync();
    }
    if (getRasterizer()) {
        renderSelectedLightOverlay();
        renderSelectedCameraOverlay();
    }
    const double updateEnd = currentTimeSeconds();
    {
        auto sceneSync = profile.cpuScope("scene_sync");
        _sceneRenderSystem.syncScene(*_scene, _sceneResourceManager);
        _renderer.syncFrame(getScene(), _viewMatrix, _projectionMatrix,
                            viewportEditor());
    }
    // A selection made before the first sync has no instance yet. A policy
    // change can also move a selected mesh to another batch.
    const auto& selection = _interaction.selection();
    if (selection.hit && selection.prim &&
        selection.transformSource == TransformSource::SceneGraph &&
        selection.prim->hasRenderComponent() &&
        (selection.handle == InvalidHandle ||
         _renderer.resolvePick(selection).prim != selection.prim)) {
        const auto component = selection.prim->getRenderComponent();
        RayPickResult current;
        if (component->transformSource() == TransformSource::SceneGraph &&
            _sceneRenderSystem.hasBatch(*component) &&
            selection.prim->isActiveInHierarchy() && selection.prim->isVisibleInHierarchy() &&
            _renderer.buildPrimSelection(*selection.prim, current))
            _interaction.select(current);
    }
    if (_mousePickRequested && _colliders.picking() && !_physicsInspectorPick &&
        _interaction.mode() == InteractionMode::Inspect) {
        auto* hit = _colliders.pickBody(*_scene->getRootPrim(),
                                       _projectionMatrix * _viewMatrix,
                                       _io->pickNDC);
        const int shapeIdx = _colliders.pickedShapeIdx;
        selectPrim(hit);
        _colliders.pickedShapeIdx = shapeIdx;
        _mousePickRequested = false;
        _io->forcePickRequested = false;
    }
    if (_mousePickRequested && _physicsInspectorPick &&
        _interaction.mode() == InteractionMode::Inspect) {
        const InspectionRay ray(_projectionMatrix * _viewMatrix, _io->pickNDC);
        const bool hit =
            _physicsInspectorPick(ray.origin, ray.direction, ray.length);
        selectPrim(hit ? _scene->getPrimAtPath("/.Resources/PhysicsInspection")
                       : nullptr);
        _mousePickRequested = false;
        _io->forcePickRequested = false;
    }
    // Reuse the picking pass at tooltip cadence. Clicks always take priority.
    auto* viewport = _editorViewportPanel;
    const bool picking = _renderer.capabilities().screenPicking;
    const bool hover = picking && viewport && viewport->describeHover &&
                       !_mousePickRequested && !_io->isPickMode &&
                       _io->pointer.action == InputController::Action::None &&
                       isEditorViewportInputActive() && !viewport->viewGuizmoCapturesMouse() &&
                       !_gizmo.isOver() && !_gizmo.isUsing();
    const auto hoverNDC = hover ? getMouseNDC() : glm::vec2(0.f);
    if (viewport && (!hover || hoverNDC != _io->hoverNDC)) {
        viewport->hoverLabel.clear();
        _io->hoverRequested = false;
    }
    const bool sample = hover && ImGui::GetTime() >= _io->nextHover;
    if (picking && (_mousePickRequested ||
                    ((_io->isPickMode || sample) && !_renderer.hasPendingPick()))) {
        _io->hoverRequested = sample;
        if (sample) {
            _io->hoverNDC = hoverNDC;
            _io->nextHover = ImGui::GetTime() + ImGui::GetStyle().HoverStationaryDelay;
        }
        _pickIsClick = _mousePickRequested;
        _pickForceDrag = _io->forcePickRequested;
        _pickLookDir = frameCamera.getCameraLookDir();
        const auto ndc = _mousePickRequested ? _io->pickNDC : getMouseNDC();
        // A pick can return after the camera or pointer has moved.
        if (_pickForceDrag && _physicsPreview.active())
            _pickRayOrigin = InspectionRay(_projectionMatrix * _viewMatrix, ndc).origin;
        _renderer.requestPick(ndc);
        _mousePickRequested = false;
        _io->forcePickRequested = false;
    }
    if (!picking) {
        _mousePickRequested = false;
        _io->forcePickRequested = false;
    }
    if (const auto response = _renderer.pollPick()) {
        const RayPickResult mousePick =
            _sceneRenderSystem.resolvePick(response->hit);
        // A removed identity is stale, not an empty-space click.
        if (!response->hit.hit ||
            (mousePick.hit && isPickablePrim(mousePick.prim))) {
            if (_pickIsClick) {
                _colliders.pickedShapeIdx = -1;
                _colliders.clearInspection();
                const RayPickResult pick = selectablePick(mousePick);
                const bool forceDrag =
                    _pickForceDrag &&
                    _io->pointer.action == InputController::Action::Force;
                const RayPickResult interactionPick =
                    forceDrag ? pickAllowedForMode(pick, _interaction.mode(),
                                                   _externalForceDragEnabled)
                              : pick;
                if (_interaction.handlePick(interactionPick, _pickLookDir,
                                            forceDrag)) {
                    if (_physicsPreview.active()) {
                        if (!_physicsPreview.beginDrag(_interaction.forceDragPick(),
                                                       _pickRayOrigin))
                            _interaction.endForceDrag();
                    } else {
                        onForceDragBegin(_interaction.forceDragPick(),
                                         _interaction.forceDragPlanePoint());
                    }
                }
                onRayPicked(_interaction.lastPick());
            }
            if (_io->hoverRequested) {
                // Retain only text across frames. Scene prims can disappear before the next pick.
                viewport->hoverLabel.clear();
                if (mousePick.hit) {
                    viewport->hoverLabel = viewport->describeHover(mousePick);
                    if (viewport->hoverLabel.empty() && mousePick.prim)
                        viewport->hoverLabel = mousePick.prim->getName();
                }
            }
            if (_io->isPickMode || _io->hoverRequested) {
                _interaction.handleHoverPick(mousePick);
                onRayPickHover(_interaction.lastPick());
            }
        }
    }
    if (_interaction.isForceDragActive()) {
        glm::vec3 target;
        const auto ray = getMouseRay();
        if (_interaction.forceDragTarget(ray, target)) {
            if (_physicsPreview.active()) {
                if (!_physicsPreview.updateDrag(target, ray.origin))
                    _interaction.endForceDrag();
            } else {
                onForceDragUpdate(_interaction.forceDragPick(), target);
            }
        }
    }
    _renderer.prepareFrame(frameCamera, _upAxis);
    const double renderStart = currentTimeSeconds();

    if (_graphicsDevice) {
        frameGuard.device = _graphicsDevice.get();
        _graphicsDevice->beginFrame();
    }
    const bool editorViewportMode =
        !_hideUI && _panelManager.getLayoutMode() == UILayoutMode::Editor;
    if (_sceneAuthoring && getRasterizer()) {
        // Respect custom clear colors, authored environments and standalone viewers.
        _renderer.native().viewportGradient = editorViewportMode && editorTheme().brand &&
            _renderer.settings().background.backgroundColor == ViewportPanel::defaultBackground;
    }
    _renderer.beginFrame();
    {
        auto scope = profile.cpuScope("render/scene");
        coreRender();
        this->render();
    }
    _renderer.endFrame(_renderer.capabilities().selectionOutline
                           ? _interaction.selection()
                           : RayPickResult{},
                       window && !editorViewportMode &&
                           _renderer.capabilities().screenPresentation);

    // Copy external GPU output before the viewport samples it; no CPU readback.
    if (_imagePresenter) {
        const auto* image = _renderer.cudaImage();
        if (!image)
            throw std::runtime_error("Render backend returned no CUDA image");
        _imagePresenter->upload(*image);
        if (!editorViewportMode) {
            auto scope = profile.cpuScope("presentation/blit");
            _imagePresenter->present(_width, _height);
        }
    }

    if (editorViewportMode && !_uiOutputTarget) {
        auto gpuClear =
            _graphicsDevice->profileExternalScope("render/ui_clear");
        auto target = _graphicsDevice->createPresentationTarget(
            Backend::LoadOp::Clear, {0.1f, 0.1f, 0.13f, 1.0f});
        if (target) {
            auto encoder = _graphicsDevice->createCommandEncoder();
            auto pass = encoder->beginRenderPass(target.get());
            pass->end();
            auto commands = encoder->finish();
            _graphicsDevice->submit(*commands);
        }
    }

    if (_screenshotRequested) {
        writeScreenshotFrame();
        _screenshotRequested = false;
    }

    // Compose panels onto the window or the remote UI target.
    if (drawUI) {
        auto uiScope = profile.cpuScope("render/ui");
        if (_uiOutputTarget && !editorViewportMode) {
            const bool topDown = presentedImageTopDown();
            ImGui::GetBackgroundDrawList()->AddImage(
                uiTextureId(getPresentedTexture()), ImVec2(0, 0),
                ImVec2(float(_width), float(_height)),
                topDown ? ImVec2(0, 0) : ImVec2(0, 1),
                topDown ? ImVec2(1, 1) : ImVec2(1, 0));
        }
        if (!_hideUI) {
            _panelManager.render();
            renderViewMenu();
            renderShortcutHelp();
            renderRecordingIndicator();
            if (!_showExitConfirmation &&
                _panelManager.getLayoutMode() != UILayoutMode::Editor)
                renderSelectionGizmo();
        }
        renderExitConfirmation();
        if (_uiReadback)
            processRemoteInput();
        auto gpuUI = _graphicsDevice->profileExternalScope("render/ui");
        _panelManager.postRender(_uiOutputTarget.get());
        if (_uiReadback)
            _uiFrameReady = true;
        frameGuard.uiFrame = false;
    }
    {
        auto scope = profile.cpuScope("render/post_callback");
        this->postRender();
    }
    if (_videoRecordingToggleRequested || _frameCaptureActive ||
        automationFrame) {
        this->onFrameRenderedInternal();
        _videoRecordingToggleRequested = false;
    }
    const double renderEnd = currentTimeSeconds();
    // End the ordered GL interval before swap/VSync.
    gpuFrame.reset();

    if (_graphicsDevice) {
        auto scope = profile.cpuScope(window ? "present" : "device/end_frame");
        _graphicsDevice->endFrame();
        frameGuard.device = nullptr;
    }
    const double frameEnd = currentTimeSeconds();
    ++_frameIndex;

    smoothMetric(_updateCPUTimeMs, updateEnd - updateStart);
    smoothMetric(_renderCPUTimeMs, renderEnd - renderStart);
    smoothMetric(_presentCPUTimeMs, frameEnd - renderEnd);
    smoothMetric(_frameCPUTimeMs, frameEnd - frameStart);

    ++_fpsWindowFrames;
    const double fpsNow = currentTimeSeconds();
    const double fpsElapsed = fpsNow - _fpsWindowStart;
    if (fpsElapsed >= 1.0) {
        _measuredRenderFPS = static_cast<float>(_fpsWindowFrames / fpsElapsed);
        _fpsWindowFrames = 0;
        _fpsWindowStart = fpsNow;
    }
}

void App::setVSync(bool enabled) {
    _vsyncSet = true;
    _vsync = _graphicsDevice ? _graphicsDevice->setVSync(enabled) : enabled;
}

bool App::getVSync() const { return _vsync; }

void App::setRenderHz(float renderHz) {
    _renderHzSet = true;
    _renderHz = (renderHz > 0.0f) ? renderHz : 0.0f;
}

void App::setFixedUpdateHz(double updateHz) {
    _fixedStepClock.setStepHz(updateHz);
}

double App::getFixedUpdateHz() const { return _fixedStepClock.getStepHz(); }

void App::setMaxCatchUpSteps(int count) {
    _fixedStepClock.setMaxCatchUpSteps(count);
}

int App::getMaxCatchUpSteps() const {
    return _fixedStepClock.getMaxCatchUpSteps();
}

void App::setMaxFrameDelta(double seconds) {
    _fixedStepClock.setMaxFrameDelta(seconds);
}

double App::getMaxFrameDelta() const {
    return _fixedStepClock.getMaxFrameDelta();
}

void App::setSimulationPaused(bool paused) {
    _fixedStepClock.setPaused(paused);
}

bool App::isSimulationPaused() const { return _fixedStepClock.isPaused(); }

void App::requestSimulationStep() { _fixedStepClock.requestSingleStep(); }

bool App::consumeSimulationStep() {
    return _fixedStepClock.consumeSingleStep();
}

void App::setSimulationHotkeysEnabled(bool enabled) {
    _simulationHotkeysEnabled = enabled;
    _simulationPauseKeyWasDown = false;
    _simulationStepKeyWasDown = false;
    _previewResetKeyWasDown = false;
}

App::PlaybackMode App::playbackMode() {
    // A running or paused preview keeps control until Stop, even with hidden UI.
    if (_physicsPreview.active())
        return PlaybackMode::Preview;
    if (_playbackToggle)
        return PlaybackMode::Motion;
    if (_simulationHotkeysEnabled)
        return PlaybackMode::Simulation;
    if (!_hideUI && _sceneAuthoring && _sceneDocument && sceneColliders())
        return PlaybackMode::Preview;
    return PlaybackMode::Disabled;
}

void App::processPlaybackHotkeys() {
    if (!getWindow() && !_uiReadback)
        return;

    const auto mode = playbackMode();
    if (mode == PlaybackMode::Disabled)
        return;
    const bool preview = mode == PlaybackMode::Preview;

    const bool pauseKeyDown =
        isKeyPressed(GLFW_KEY_ENTER) || isKeyPressed(GLFW_KEY_KP_ENTER);
    const bool pausePressed = pauseKeyDown && !_simulationPauseKeyWasDown;
    _simulationPauseKeyWasDown = pauseKeyDown;

    const bool stepKeyDown = isKeyPressed(GLFW_KEY_SPACE);
    const bool spacePressed = stepKeyDown && !_simulationStepKeyWasDown;
    _simulationStepKeyWasDown = stepKeyDown;
    const bool resetDown = preview && isKeyPressed(GLFW_KEY_R);
    const bool resetPressed = resetDown && !_previewResetKeyWasDown;
    _previewResetKeyWasDown = resetDown;
    if (!pausePressed && !spacePressed && !resetPressed)
        return;
    if (_showExitConfirmation)
        return;
    for (int key :
         {GLFW_KEY_LEFT_CONTROL, GLFW_KEY_RIGHT_CONTROL, GLFW_KEY_LEFT_ALT,
          GLFW_KEY_RIGHT_ALT, GLFW_KEY_LEFT_SUPER, GLFW_KEY_RIGHT_SUPER}) {
        if (isKeyPressed(key))
            return;
    }

    // Consume key edges even while editing, so held keys do not fire on focus
    // loss.
    if (!_hideUI && ImGui::GetCurrentContext()) {
        // The viewport also owns its comparison header and the margins around a
        // fitted image. Keep mouse picking restricted to the image itself.
        const bool viewportFocus = _editorViewportPanel && _editorViewportPanel->isOpen() &&
                                   _editorViewportPanel->isFocused();
        const bool playbackFocus = preview
            ? viewportFocus && getUILayoutMode() == UILayoutMode::Editor
            : mode == PlaybackMode::Motion &&
              (MotionSequencerPanel::hasPlaybackFocus() || (spacePressed && viewportFocus));
        const bool captured = playbackFocus ? _io->remoteWidgetActive || widgetOwnsKeyboard()
                                            : isKeyboardInputCaptured();
        if (captured || _gizmo.isUsing() ||
            (mode == PlaybackMode::Motion && _editorViewportPanel &&
             _editorViewportPanel->toolOwnsInput &&
             _editorViewportPanel->toolOwnsInput()))
            return;
    }
    const auto handle = [this, preview, mode](char key) {
        using Shortcut = InputController::Shortcut;
        const bool paused =
            preview ? !_physicsPreview.running() : isSimulationPaused();
        const auto action = _input->shortcut(
            key, false, mode == PlaybackMode::Motion, paused);
        if (preview) {
            if (auto command = _physicsPreview.actionForShortcut(action))
                _physicsPreview.apply(*command, *_scene->getRootPrim(), _upAxis);
            return;
        }
        switch (action) {
        case Shortcut::Play:
            if (_playbackToggle)
                _playbackToggle();
            break;
        case Shortcut::Pause:
            setSimulationPaused(!paused);
            break;
        case Shortcut::Step:
            requestSimulationStep();
            break;
        default:
            break;
        }
    };
    if (resetPressed && _physicsPreview.active()) {
        handle('R');
        return;
    }
    if (pausePressed)
        handle('\r');
    if (spacePressed)
        handle(' ');
}

double App::getDroppedWallTime() const {
    return _fixedStepClock.getDroppedWallTime();
}

void App::resizeHeadless(int width, int height) {
    requireOwnerThread();
    if (!_initialized || _window.getGlfwWindow() || _inFrame)
        throw std::runtime_error(
            "resize_headless requires a windowless App between frames");
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("Render dimensions must be positive");
    if (_width == width && _height == height)
        return;
    // Windowless sessions have no GLFW resize callback to update these values.
    _renderer.resizeFrame(width, height);
    _width = _logicalWidth = _renderWidth = width;
    _height = _logicalHeight = _renderHeight = height;
    _camera.updateProjMatrix(width, height);
    _sceneCamera.updateProjMatrix(width, height);
    if (_uiReadback)
        rebuildUIOutput();
}

void App::rebuildUIOutput() {
    _uiFrameReady = false;
    _uiOutputTarget.reset();
    _uiOutputView.reset();
    _uiOutput.reset();
    Backend::TextureResourceDesc desc;
    desc.extent = {uint32_t(_width), uint32_t(_height), 1};
    desc.format = Backend::TextureFormat::RGBA8Unorm;
    desc.usage = Backend::TextureUsage::RenderAttachment |
                 Backend::TextureUsage::CopySrc;
    _uiOutput = _graphicsDevice->createTexture(desc);
    _uiOutputView = _graphicsDevice->createTextureView(_uiOutput.get());
    Backend::RenderPassDesc pass;
    pass.colorAttachments = {{_uiOutputView.get(), nullptr,
                              Backend::LoadOp::Clear, Backend::StoreOp::Store,
                              {0.1f, 0.1f, 0.13f, 1.0f}}};
    _uiOutputTarget = _graphicsDevice->createRenderTarget(pass);
}

void App::requireRemoteUI() const {
    requireOwnerThread();
    if (!_initialized || !_uiReadback || _inFrame)
        throw std::runtime_error(
            "Remote UI requires a windowless App with UI enabled, between frames");
}

std::optional<uint64_t> App::requestUIImage() {
    requireRemoteUI();
    if (!_uiFrameReady)
        throw std::runtime_error("Draw a UI frame before requesting capture");
    if (!_uiReadback->request(_uiOutput.get(), _nextUICaptureId, true))
        return std::nullopt;
    return _nextUICaptureId++;
}

std::optional<RenderImageCapture> App::pollUIImage() {
    requireRemoteUI();
    auto result = _uiReadback->poll();
    if (!result)
        return std::nullopt;
    return RenderImageCapture{
        result->requestId,
        {result->width, result->height, std::move(result->pixels)}};
}

void App::sendPointerEvent(double x, double y, unsigned buttons,
                           double wheelX, double wheelY) {
    requireRemoteUI();
    if (!std::isfinite(float(x)) || !std::isfinite(float(y)) ||
        !std::isfinite(float(wheelX)) || !std::isfinite(float(wheelY)) ||
        buttons > 7)
        throw std::invalid_argument("Invalid remote pointer state");
    auto& io = ImGui::GetIO();
    io.AddMousePosEvent(float(x), float(y));
    const unsigned masks[] = {1, 2, 4};
    for (int button = 0; button < 3; ++button)
        io.AddMouseButtonEvent(button, (buttons & masks[button]) != 0);
    if (wheelX != 0 || wheelY != 0)
        io.AddMouseWheelEvent(float(wheelX), float(wheelY));
}

void App::processRemoteInput() {
    // Match ImGui's event trickling and current panel/gizmo capture state.
    const auto& io = ImGui::GetIO();
    cursorPositionCallback(nullptr, io.MousePos.x, io.MousePos.y);
    const int mods = (io.KeyShift ? GLFW_MOD_SHIFT : 0) |
                     (io.KeyCtrl ? GLFW_MOD_CONTROL : 0) |
                     (io.KeyAlt ? GLFW_MOD_ALT : 0) |
                     (io.KeySuper ? GLFW_MOD_SUPER : 0);
    unsigned buttons = 0;
    for (int button = 0; button < 3; ++button) {
        const unsigned mask = 1u << button;
        const bool down = io.MouseDown[button];
        if (down)
            buttons |= mask;
        if (down != ((_remoteMouseButtons & mask) != 0))
            mouseButtonCallback(nullptr, button,
                                 down ? GLFW_PRESS : GLFW_RELEASE, mods);
    }
    _remoteMouseButtons = buttons;
    if (io.MouseWheelH != 0 || io.MouseWheel != 0)
        scrollCallback(nullptr, io.MouseWheelH, io.MouseWheel);
    processInput();
    processPlaybackHotkeys();
}

void App::sendKeyEvent(int key, bool down) {
    requireRemoteUI();
    const auto translated = remoteKey(key);
    if (translated == ImGuiKey_None)
        throw std::invalid_argument("Unsupported remote key");
    if (down)
        _remoteKeys.insert(key);
    else
        _remoteKeys.erase(key);
    auto& io = ImGui::GetIO();
    io.AddKeyEvent(ImGuiMod_Ctrl, _remoteKeys.count(GLFW_KEY_LEFT_CONTROL) ||
                                   _remoteKeys.count(GLFW_KEY_RIGHT_CONTROL));
    io.AddKeyEvent(ImGuiMod_Shift, _remoteKeys.count(GLFW_KEY_LEFT_SHIFT) ||
                                    _remoteKeys.count(GLFW_KEY_RIGHT_SHIFT));
    io.AddKeyEvent(ImGuiMod_Alt, _remoteKeys.count(GLFW_KEY_LEFT_ALT) ||
                                  _remoteKeys.count(GLFW_KEY_RIGHT_ALT));
    io.AddKeyEvent(ImGuiMod_Super, _remoteKeys.count(GLFW_KEY_LEFT_SUPER) ||
                                    _remoteKeys.count(GLFW_KEY_RIGHT_SUPER));
    io.AddKeyEvent(translated, down);
}

void App::sendTextInput(const std::string& text) {
    requireRemoteUI();
    ImGui::GetIO().AddInputCharactersUTF8(text.c_str());
}

bool App::isKeyPressed(int key) {
    if (getWindow())
        return glfwGetKey(getWindow(), key) == GLFW_PRESS;
    const auto translated = remoteKey(key);
    return _uiReadback && translated != ImGuiKey_None &&
           ImGui::IsKeyDown(translated);
}

void App::resetRemoteInput() {
    requireRemoteUI();
    auto& io = ImGui::GetIO();
    io.ClearEventsQueue();
    io.ClearInputMouse();
    io.ClearInputKeys();
    _remoteKeys.clear();
    _io->remoteWidgetActive = false;
    // Cancel the gesture without interpreting a disconnect as a click.
    _io->pointer.begin(InputController::Action::None);
    _mousePickRequested = false;
    _renderer.cancelPick();
    for (int button = 0; button < 3; ++button)
        mouseButtonCallback(nullptr, button, GLFW_RELEASE, 0);
    _remoteMouseButtons = 0;
    _io->isHKeyPressed = false;
    _io->isEscKeyPressed = false;
    _io->isHelpKeyPressed = false;
    _io->isScreenshotKeyPressed = false;
    _simulationPauseKeyWasDown = false;
    _simulationStepKeyWasDown = false;
}

RenderImage App::readImage(bool flipY) {
    requireOwnerThread();
    return _renderer.readImage(flipY);
}

std::vector<uint8_t> App::readRgbPixels(bool flipY) {
    return readImage(flipY).pixels;
}

std::vector<uint8_t> App::readRgbPixelsResized(int width, int height,
                                               bool flipY) {
    requireOwnerThread();
    return _renderer.readImageResized(width, height, flipY).pixels;
}

bool App::writeImagePNG(const RenderImage& image, const std::string& path) {
    if (!image.hasPackedPixels())
        return false;
    return stbi_write_png(path.c_str(), image.width, image.height, image.channels,
                          image.pixels.data(), image.width * image.channels) != 0;
}

bool App::writePixelsPNG(const std::string& path, bool flipY) {
    return writeImagePNG(readImage(flipY), path);
}

void App::renderSceneColliders(ImVec2 origin, ImVec2 size, ImDrawList* drawList) {
    if (auto* root = _scene->getRootPrim())
        SceneWidgets::drawColliders(
            _colliders, *root, getSelection().prim, _projectionMatrix * _viewMatrix,
            origin, size, _physicsPreview.world(), drawList);
}

std::string App::motionPreviewRoot() {
    if (!_sceneAuthoring || !_sceneDocument)
        throw std::logic_error("Motion previews require an editable scene");
    auto& root = _sceneDocument->editor.previewRoot;
    if (root.empty())
        root = Scene::PrimPath::nextAvailable(*_scene, "/MotionPreview");
    return root;
}

bool App::isPreviewPrim(const Scene::Prim* prim) const {
    return prim && _sceneDocument && _sceneDocument->editor.isPreview(prim->getPath());
}

const Scene::SceneEditorState* App::viewportEditor() const {
    return _sceneDocument && _sceneDocument->editor.lighting
               ? &_sceneDocument->editor
               : nullptr;
}

std::pair<double, bool> App::sceneViewportInfo() const {
    if (!_sceneDocument)
        throw std::runtime_error("Viewport requires a native scene");
    return {_sceneDocument->metersPerUnit,
            _sceneDocument->editor.viewport.has_value()};
}

Geometry::AABB App::sceneBounds(bool selection) const {
    requireOwnerThread();
    auto bounds = Geometry::AABB::empty();
    if (!_scene)
        return bounds;
    auto* root = selection ? getSelection().prim : _scene->getRootPrim();
    if (!root)
        return bounds;

    // Shared meshes need one local box, but each prim has its own world pose.
    std::unordered_map<const Scene::MeshData*, Geometry::AABB> boxes;
    root->traverse([&](Scene::Prim* prim) {
        if (isPreviewPrim(prim) || SceneTree::isResource(prim->getPath()) ||
            !prim->isActiveInHierarchy() || !prim->isVisibleInHierarchy())
            return;
        const auto interaction = prim->getSelectionComponent();
        if (interaction &&
            (interaction->interactionKind() == Scene::InteractionKind::Helper ||
             interaction->interactionKind() ==
                 Scene::InteractionKind::DebugVisual))
            return;
        const auto render = prim->getRenderComponent();
        if (!render || render->transformSource() != TransformSource::SceneGraph)
            return;
        const auto mesh = prim->getMeshData();
        if (!mesh)
            return;
        auto [it, inserted] = boxes.try_emplace(mesh.get());
        if (inserted)
            it->second = mesh->computeLocalAABB();
        bounds.expand(
            Geometry::transformAABB(it->second, prim->computeWorldMatrix()));
    });
    return bounds;
}

void App::setViewportLighting(bool automatic, const DirectionalLight* key,
                              const std::vector<PointLight>& points) {
    requireOwnerThread();
    if (!_sceneDocument)
        throw std::runtime_error("Viewport requires a native scene");
    auto& lighting = _sceneDocument->editor.lighting.emplace();
    lighting.automatic = automatic;
    if (key)
        lighting.preview.lights.push_back({"Key", *key});
    for (size_t idx = 0; idx < points.size(); ++idx)
        lighting.preview.lights.push_back(
            {"Point" + std::to_string(idx), points[idx]});
}

void App::viewSceneCamera(const std::string& path) {
    requireOwnerThread();
    auto* prim = _scene ? _scene->getPrimAtPath(path) : nullptr;
    if (!prim || isPreviewPrim(prim) || !prim->hasCameraComponent())
        throw std::invalid_argument("Expected an authored camera");
    // Copy the current view. Navigation must never edit the camera prim.
    _camera.setSceneView(prim->computeWorldMatrix(),
                         prim->getCameraComponent()->projection(),
                         float(_renderWidth) / _renderHeight);
}

Scene::Prim& App::editablePrim(const std::string& path) {
    auto* prim = _scene ? _scene->getPrimAtPath(path) : nullptr;
    if (!prim || path == "/" || SceneTree::isResource(path) ||
        isPreviewPrim(prim) || physicsPreviewActive() ||
        !prim->hasTransformComponent())
        throw std::invalid_argument("Expected an editable scene prim");
    for (auto* p = prim; p; p = p->getParent()) {
        auto selection = p->getSelectionComponent();
        auto render = p->getRenderComponent();
        TransformSource source = TransformSource::SceneGraph;
        if ((selection && selection->batchInstanceCount()) ||
            (render && render->transformSource() == TransformSource::ExternalBuffer) ||
            (getPrimTransformSource(p, source) && source == TransformSource::ExternalBuffer))
            throw std::invalid_argument("Transform belongs to an external buffer");
    }
    return *prim;
}

SceneColliders* App::sceneColliders() {
    auto* root = _scene->getRootPrim();
    return root && !_colliders.bodies(*root).empty() ? &_colliders : nullptr;
}

bool App::drawPhysicsInspector() {
    auto* colliders = sceneColliders();
    if (!colliders && !_physicsInspector)
        return false;
    RendererWidgets::physicsInspectorContents(colliders, _physicsInspector);
    return true;
}

void App::renderViewMenu() {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImVec2 origin = viewport->WorkPos;
    ImVec2 size = viewport->WorkSize;
    const bool editor = getUILayoutMode() == UILayoutMode::Editor;
    if (editor) {
        if (!_editorViewportPanel || !_editorViewportPanel->isOpen())
            return;
        const auto bounds = _editorViewportPanel->toolBounds();
        origin = bounds.first;
        size = bounds.second;
    }
    auto* colliders = sceneColliders();
    // The undocked scene fills the framebuffer behind floating panels.
    if (colliders && !editor)
        renderSceneColliders(viewport->Pos, viewport->Size,
                             ImGui::GetBackgroundDrawList());
    const auto renderOutput = [this] {
        const auto settings = _renderer.viewSettings();
        constexpr const char* labels[] = {"RGB", "Depth", "Normals",
                                          "Object IDs"};
        for (int i = 0; i < 4; ++i) {
            const auto mode = static_cast<RenderViewMode>(i);
            const bool supported = _renderer.supportsViewMode(mode);
            ImGui::BeginDisabled(!supported);
            if (ImGui::Selectable(labels[i], settings.mode == mode))
                _renderer.setViewMode(mode, settings.depthMax);
            ImGui::EndDisabled();
            if (!supported &&
                ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("Not supported by this render backend");
        }
        if (settings.mode == RenderViewMode::Depth) {
            float limit = settings.depthMax;
            if (ImGui::InputFloat("Depth limit", &limit) &&
                std::isfinite(limit) && limit > 0)
                _renderer.setViewMode(settings.mode, limit);
            ImGui::TextDisabled("Camera-forward depth in scene units.");
            ImGui::TextDisabled("Black: background. White: limit or farther.");
        } else if (settings.mode == RenderViewMode::Normals) {
            ImGui::TextDisabled("World-space normals: XYZ -> RGB.");
        } else if (settings.mode == RenderViewMode::ObjectIds) {
            ImGui::TextDisabled("Instance colors, not semantic labels.");
        }
    };
    RendererWidgets::viewMenu(origin, size, editor, colliders,
                              _physicsInspector, renderOutput, [this] {
                                  if (_editorAction)
                                      _editorAction("view", "");
                              });
}

void App::renderRecordingIndicator() {
    if (!_frameCaptureActive)
        return;

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    const ImVec2 position(viewport->WorkPos.x + viewport->WorkSize.x - 18.0f,
                          viewport->WorkPos.y + 18.0f);
    ImGui::SetNextWindowPos(position, ImGuiCond_Always, ImVec2(1.0f, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.55f);
    constexpr ImGuiWindowFlags flags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
        ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs;
    if (ImGui::Begin("##RecordingIndicator", nullptr, flags))
        ImGui::TextColored(ImVec4(1.0f, 0.15f, 0.1f, 1.0f), "REC");
    ImGui::End();
}

void App::renderShortcutHelp() {
    if (!_showShortcutHelp)
        return;
    const auto mode = playbackMode();
    RendererWidgets::shortcutHelp(
        _showShortcutHelp, getCameraKeyboardEnabled(),
        mode == PlaybackMode::Motion,
        mode == PlaybackMode::Simulation || mode == PlaybackMode::Preview,
        true, true, editorNavigation());
}

float App::getDeltaTime() const { return _renderVariable->deltaTime; }

Backend::Texture* App::getPresentedTexture() {
    return _imagePresenter ? _imagePresenter->texture()
                           : _renderer.presentedTexture();
}

void App::updateExternalRenderSize() {
    int width = _width, height = _height;
    if (!_hideUI && _panelManager.getLayoutMode() == UILayoutMode::Editor) {
        if (!_editorViewportPanel || !_editorViewportPanel->isOpen())
            return;
        // Use the previous UI layout; resize only before rendering the next frame.
        const ImVec2 size = _editorViewportPanel->contentSize();
        if (size.x <= 1.0f || size.y <= 1.0f ||
            _logicalWidth <= 0 || _logicalHeight <= 0)
            return;
        width = std::max(1, static_cast<int>(std::lround(
                                size.x * _width / _logicalWidth)));
        height = std::max(1, static_cast<int>(std::lround(
                                 size.y * _height / _logicalHeight)));
    }
    if (width == _renderWidth && height == _renderHeight)
        return;
    _renderer.resizeFrame(width, height);
    _renderWidth = width;
    _renderHeight = height;
    _camera.updateProjMatrix(width, height);
    _sceneCamera.updateProjMatrix(width, height);
}

void App::setCameraMoveSpeed(float speed) {
    _moveSpeedSet = true;
    _input->moveSpeed = std::max(0.0f, speed);
}

void App::setInputController(std::unique_ptr<InputController> input) {
    if (!input)
        throw std::invalid_argument("Expected an input controller");
    _inputSet = true;
    _input = std::move(input);
}

void App::coreRender() {
    if (_initialized)
        _renderer.renderScene(_viewMatrix, _projectionMatrix, _renderWireframe);
}

void App::rebuildSceneRenderTarget() { _renderer.rebuildSceneRenderTarget(); }

void App::rebuildSceneClearTarget(const glm::vec4& clearColor) {
    _renderer.rebuildSceneClearTarget(clearColor);
}

Scene::Prim* App::defaultDirectionalLightPrim() {
    if (!_scene)
        return nullptr;
    return _scene->definePrim("/lights/default_directional",
                              Scene::PrimType::Light);
}

Scene::Prim* App::activeSceneCameraPrim() const {
    if (!_scene || _activeSceneCameraPath.empty())
        return nullptr;
    return _scene->getPrimAtPath(_activeSceneCameraPath);
}

bool App::syncActiveSceneCameraView() {
    Scene::Prim* prim = activeSceneCameraPrim();
    if (!prim || prim->getType() != Scene::PrimType::Camera ||
        !prim->hasCameraComponent()) {
        if (!_activeSceneCameraPath.empty())
            _activeSceneCameraPath.clear();
        return false;
    }

    auto component = prim->getCameraComponent();
    if (!component || !component->isAttached()) {
        _activeSceneCameraPath.clear();
        return false;
    }

    _sceneCamera.setSceneView(prim->computeWorldMatrix(), component->projection(),
                              _height > 0 ? float(_width) / _height : 1.0f);
    return true;
}

void App::checkError() {
    if (!_graphicsDevice)
        throw std::runtime_error(
            "Graphics device checks require the Native renderer");
    _graphicsDevice->checkError();
}

RenderableHandle App::addRenderable(Material* material, Scene::Prim* prim,
                                    TransformSource transformSource) {
    if (!prim)
        return InvalidHandle;
    if (!getRasterizer())
        throw std::runtime_error("Batch handles require Native rendering; use "
                                 "SceneRenderSystem registration");
    auto component =
        _sceneRenderSystem.addRenderable(*prim, material, transformSource);
    _sceneResourceManager.invalidateUsageCache();
    return component ? _sceneRenderSystem.handle(*component) : InvalidHandle;
}

RenderableHandle
App::addSkinnedRenderable(Material* material, Scene::Prim* prim,
                          const Scene::SkinnedMeshData& skinnedMesh,
                          TransformSource transformSource) {
    if (!prim)
        return InvalidHandle;
    auto component = _sceneRenderSystem.addSkinnedRenderable(
        *prim, material, skinnedMesh, transformSource);
    _sceneResourceManager.invalidateUsageCache();
    return component ? _sceneRenderSystem.handle(*component) : InvalidHandle;
}

void App::removePrim(RenderableHandle handle, Scene::Prim* prim) {
    if (!prim)
        return;
    auto component = prim->getRenderComponent();
    if (component && _sceneRenderSystem.handle(*component) == handle) {
        prim->removeRenderComponent();
        _sceneResourceManager.invalidateUsageCache();
        return;
    }
    getRenderer().removePrim(handle, prim);
    _sceneResourceManager.invalidateUsageCache();
}

bool App::removePrim(Scene::Prim* prim) {
    if (!prim || !_scene || _scene->getPrimAtPath(prim->getPath()) != prim)
        return false;
    return removePrim(prim->getPath());
}

bool App::removePrim(const std::string& path) {
    if (!_scene || path.empty() || path == "/")
        return false;

    Scene::Prim* prim = _scene->getPrimAtPath(path);
    if (!prim || prim->containsStagedImport())
        return false;
    if (hasLinkedStage() && !isPreviewPrim(prim))
        throw std::invalid_argument("Cannot remove linked USD prims");

    if (_sceneDocument && !_sceneDocument->editor.skins.empty()) {
        const auto within = [&](const std::string& name) {
            return name == path || name.rfind(path + "/", 0) == 0;
        };
        for (const auto& [mesh, skin] : _sceneDocument->editor.skins)
            if (within(skin.skeleton) && !within(mesh))
                throw std::invalid_argument("Skeleton still bound to " + mesh);
    }
    // Removal also detaches inactive descendants. Only collect resources
    // created by scene imports, never arbitrary user-owned catalog entries.
    std::vector<Scene::ResourceHandle> imported;
    const auto collect = [&](Scene::ResourceHandle handle) {
        const auto* item = _sceneResourceManager.entry(handle);
        if (item && item->imported)
            imported.push_back(handle);
    };
    std::vector<Scene::Prim*> subtree;
    const auto visit = [&](auto& self, Scene::Prim& child) -> void {
        subtree.push_back(&child);
        if (const auto mesh = child.getMeshComponent())
            collect(mesh->resourceHandle());
        if (const auto* material = child.getMaterial())
            collect(_sceneResourceManager.materialHandle(material));
        child.forEachChild([&](Scene::Prim& nested) { self(self, nested); });
    };
    visit(visit, *prim);

    const auto& selection = _interaction.selection();
    const bool removesSelection = selection.hit && std::any_of(
        subtree.begin(), subtree.end(), [&](Scene::Prim* child) {
            if (selection.prim)
                return child == selection.prim;
            const auto component = child->getRenderComponent();
            return component && selection.handle != InvalidHandle &&
                   _sceneRenderSystem.handle(*component, false) == selection.handle;
        });
    if (removesSelection)
        clearSelection();

    _sceneRenderSystem.detachSubtree(*prim);
    for (Scene::Prim* child : subtree)
        getRenderer().removePrim(child);

    for (Scene::Prim* child : subtree) {
        if (child && child->getPath() == _activeSceneCameraPath) {
            _activeSceneCameraPath.clear();
            break;
        }
    }

    if (_sceneDocument && (_sceneDocument->editor.timeline ||
                           !_sceneDocument->editor.skeletonRoots.empty())) {
        auto& editor = _sceneDocument->editor;
        for (const auto* child : subtree) {
            const auto& name = child->getPath();
            editor.skeletonRoots.erase(name);
            editor.skeletons.erase(name);
            editor.skins.erase(name);
            if (editor.timeline)
                editor.timeline->tracks.erase(name);
        }
    }
    // The input path can refer to the prim's own storage.
    const std::string removedPath = _editorAction && !isPreviewPrim(prim) ? path : "";
    const bool removed = _scene->removePrim(path);
    if (removed) {
        if (!imported.empty()) {
            getRenderer().releaseUnusedSceneBatches();
            _sceneResourceManager.discardImport(imported);
        }
        _sceneResourceManager.invalidateUsageCache();
        if (!removedPath.empty())
            _editorAction("removed", removedPath);
    }
    return removed;
}

App::MeshPrimResult App::addMeshPrim(MeshPrimDesc desc) {
    MeshPrimResult result;
    if (!desc.material || !_scene || desc.path.empty())
        return result;

    auto* prim = _scene->definePrim(desc.path, Scene::PrimType::Mesh);
    prim->setMeshData(
        std::make_shared<Scene::MeshData>(std::move(desc.meshData)));
    prim->setLocalTranslation(desc.position);
    prim->setLocalRotation(glm::normalize(desc.orientation));
    prim->setLocalScale(desc.scale);
    prim->setDisplayColorAlpha(desc.color);

    RenderableHandle handle = addRenderable(desc.material, prim);
    if (handle != InvalidHandle) {
        setRenderableDoubleSided(handle, desc.doubleSided);
        setRenderableCastsShadow(handle, desc.castsShadow);
    }

    result.prim = prim;
    result.handle = handle;
    return result;
}

App::MeshPrimResult App::addSkinnedMeshPrim(Material* material,
                                            const std::string& path,
                                            Scene::SkinnedMeshData skinnedMesh,
                                            glm::vec3 position, glm::vec4 color,
                                            bool castsShadow) {
    MeshPrimResult result;
    if (!material || !_scene || path.empty() ||
        !skinnedMesh.hasValidVertexSkinning())
        return result;

    auto* prim = _scene->definePrim(path, Scene::PrimType::Mesh);
    prim->setMeshData(std::make_shared<Scene::MeshData>(skinnedMesh.mesh));
    prim->setLocalTranslation(position);
    prim->setDisplayColorAlpha(color);

    RenderableHandle handle = addSkinnedRenderable(material, prim, skinnedMesh);
    if (handle != InvalidHandle) {
        setRenderableCastsShadow(handle, castsShadow);
    }

    result.prim = prim;
    result.handle = handle;
    return result;
}

Animation::SkeletonMotion App::loadBVHMotion(const std::string& bvhPath,
                                             float scale,
                                             const std::string& scenePath) {
    Animation::SkeletonMotion motion =
        Asset::BVHLoader::loadMotion(bvhPath, scale);
    const std::string basePath =
        scenePath.empty() ? defaultMotionScenePath(bvhPath, motion) : scenePath;
    Scene::defineSkeletonTree(getScene(), basePath + "/skeleton_tree",
                              motion.skeletonTree());
    return motion;
}

glm::vec3 App::upPos(glm::vec3 pos, UpAxis from) const {
    return axisPos(pos, from, _upAxis);
}

glm::vec3 App::upPos(float x, float y, float z, UpAxis from) const {
    return axisPos(glm::vec3(x, y, z), from, _upAxis);
}

glm::vec3 App::axisPos(float x, float y, float z, UpAxis from,
                       UpAxis to) const {
    return axisPos(glm::vec3(x, y, z), from, to);
}

glm::vec3 App::axisPos(glm::vec3 pos, UpAxis from, UpAxis to) const {
    if (from == to)
        return pos;

    // Convert 'from' to Z-Up
    glm::vec3 zUpPos = pos;
    if (from == UpAxis::X) {
        zUpPos = glm::vec3(pos.y, pos.z, pos.x);
    } else if (from == UpAxis::Y) {
        zUpPos = glm::vec3(pos.z, pos.x, pos.y);
    }

    // Convert Z-Up to 'to'
    if (to == UpAxis::X) {
        return glm::vec3(zUpPos.z, zUpPos.x, zUpPos.y);
    } else if (to == UpAxis::Y) {
        return glm::vec3(zUpPos.y, zUpPos.z, zUpPos.x);
    }
    return zUpPos;
}

glm::quat App::upQuat(glm::quat ori, UpAxis from) const {
    return axisQuat(ori, from, _upAxis);
}

glm::quat App::upQuat(float w, float x, float y, float z, UpAxis from) const {
    return axisQuat(glm::quat(w, x, y, z), from, _upAxis);
}

glm::quat App::axisQuat(float w, float x, float y, float z, UpAxis from,
                        UpAxis to) const {
    return axisQuat(glm::quat(w, x, y, z), from, to);
}

glm::quat App::axisQuat(glm::quat ori, UpAxis from, UpAxis to) const {
    if (from == to)
        return ori;

    glm::quat zUpOri = ori;
    if (from == UpAxis::X) {
        zUpOri = glm::quat(ori.w, ori.y, ori.z, ori.x);
    } else if (from == UpAxis::Y) {
        zUpOri = glm::quat(ori.w, ori.z, ori.x, ori.y);
    }

    if (to == UpAxis::X) {
        return glm::quat(zUpOri.w, zUpOri.z, zUpOri.x, zUpOri.y);
    } else if (to == UpAxis::Y) {
        return glm::quat(zUpOri.w, zUpOri.y, zUpOri.z, zUpOri.x);
    }
    return zUpOri;
}

void App::setLightDirection(const glm::vec3& dir) {
    if (glm::length(dir) < 1e-4f)
        return;
    Scene::Prim* lightPrim = defaultDirectionalLightPrim();
    DirectionalLight light =
        lightPrim ? lightPrim->getDirectionalLight() : getLight();
    light.direction = glm::normalize(dir);
    if (lightPrim)
        lightPrim->setDirectionalLight(light);
    else
        setLight(light);
}
void App::setLightColor(const glm::vec3& color) {
    Scene::Prim* lightPrim = defaultDirectionalLightPrim();
    DirectionalLight light =
        lightPrim ? lightPrim->getDirectionalLight() : getLight();
    light.color = glm::clamp(color, glm::vec3(0.0f), glm::vec3(1.0f));
    if (lightPrim)
        lightPrim->setDirectionalLight(light);
    else
        setLight(light);
}
void App::setLightIntensity(float intensity) {
    Scene::Prim* lightPrim = defaultDirectionalLightPrim();
    DirectionalLight light =
        lightPrim ? lightPrim->getDirectionalLight() : getLight();
    light.intensity = std::max(0.0f, intensity);
    if (lightPrim)
        lightPrim->setDirectionalLight(light);
    else
        setLight(light);
}
void App::setLightAmbient(const glm::vec3& ambient) {
    Scene::Prim* lightPrim = defaultDirectionalLightPrim();
    DirectionalLight light =
        lightPrim ? lightPrim->getDirectionalLight() : getLight();
    light.ambient = glm::clamp(ambient, glm::vec3(0.0f), glm::vec3(1.0f));
    if (lightPrim)
        lightPrim->setDirectionalLight(light);
    else
        setLight(light);
}

void App::updateRenderableTransforms(RenderableHandle handle,
                                     const std::vector<glm::mat4>& transforms,
                                     const std::vector<glm::vec4>* colors) {
    getRenderer().updateRenderableTransforms(handle, transforms, colors);
}

bool App::getRenderableInstanceTransform(RenderableHandle handle,
                                         int instanceIndex,
                                         glm::mat4& outTransform) const {
    return getRenderer().getRenderableInstanceTransform(handle, instanceIndex,
                                                        outTransform);
}

bool App::setRenderableInstanceTransform(RenderableHandle handle,
                                         int instanceIndex,
                                         const glm::mat4& transform) {
    return getRenderer().setRenderableInstanceTransform(handle, instanceIndex,
                                                        transform);
}

void App::updateRenderableTransforms(RenderableHandle handle,
                                     const float* transforms,
                                     const float* colors, size_t count,
                                     size_t colorCount) {
    if (count > 0 && !transforms)
        return;
    if (colorCount > 0 && !colors)
        return;
    if (colorCount != 0 && colorCount != 1 && colorCount != count)
        return;

    std::vector<glm::mat4> transformVec;
    transformVec.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        glm::mat4 m(1.0f);
        std::memcpy(&m[0][0], transforms + i * 16, sizeof(float) * 16);
        transformVec.push_back(m);
    }

    std::vector<glm::vec4> colorVec;
    const std::vector<glm::vec4>* colorPtr = nullptr;
    if (colorCount > 0) {
        colorVec.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const float* c = colors + (colorCount == 1 ? 0 : i * 4);
            colorVec.emplace_back(c[0], c[1], c[2], c[3]);
        }
        colorPtr = &colorVec;
    }

    getRenderer().updateRenderableTransforms(handle, transformVec, colorPtr);
}

void App::setRenderableExternalBuffer(RenderableHandle handle,
                                      const ExternalBufferDesc& desc) {
    getRenderer().setRenderableExternalBuffer(handle, desc);
}

void App::setRenderableColors(RenderableHandle handle,
                              const std::vector<glm::vec4>& colors) {
    getRenderer().setRenderableColors(handle, colors);
}

void App::setRenderableColors(RenderableHandle handle, const float* colors,
                              size_t colorCount) {
    if (colorCount > 0 && !colors)
        return;
    std::vector<glm::vec4> colorVec;
    colorVec.reserve(colorCount);
    for (size_t i = 0; i < colorCount; ++i) {
        const float* c = colors + i * 4;
        colorVec.emplace_back(c[0], c[1], c[2], c[3]);
    }
    getRenderer().setRenderableColors(handle, colorVec);
}

void App::setRenderableDoubleSided(RenderableHandle handle, bool doubleSided) {
    getRenderer().setRenderableDoubleSided(handle, doubleSided);
}

void App::setRenderableCastsShadow(RenderableHandle handle, bool castsShadow) {
    getRenderer().setRenderableCastsShadow(handle, castsShadow);
}

void App::setRenderableAlphaMode(RenderableHandle handle, AlphaMode mode,
                                 float cutoff) {
    getRenderer().setRenderableAlphaMode(handle, mode, cutoff);
}

void App::setRenderableTexture(RenderableHandle handle, Backend::Texture* tex,
                               TextureRole role) {
    getRenderer().setRenderableTexture(handle, tex, role);
    _sceneResourceManager.invalidateUsageCache();
}

void App::setRenderableTexture(RenderableHandle handle, Backend::Texture* tex,
                               int slot) {
    getRenderer().setRenderableTexture(handle, tex, slot);
    _sceneResourceManager.invalidateUsageCache();
}

void App::updateRenderableGeometry(RenderableHandle handle,
                                   const std::vector<glm::vec3>& positions,
                                   const std::vector<glm::vec3>& normals) {
    getRenderer().updateRenderableGeometry(handle, positions, normals);
}

void App::updateRenderableGeometry(RenderableHandle handle,
                                   const float* positions, const float* normals,
                                   size_t count, size_t normalCount) {
    if (count > 0 && !positions)
        return;
    if (normalCount > 0 && !normals)
        return;
    if (normalCount != 0 && normalCount != count)
        return;

    std::vector<glm::vec3> positionVec;
    positionVec.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const float* p = positions + i * 3;
        positionVec.emplace_back(p[0], p[1], p[2]);
    }

    std::vector<glm::vec3> normalVec;
    normalVec.reserve(normalCount);
    for (size_t i = 0; i < normalCount; ++i) {
        const float* n = normals + i * 3;
        normalVec.emplace_back(n[0], n[1], n[2]);
    }

    getRenderer().updateRenderableGeometry(handle, positionVec, normalVec);
}

void App::updateRenderableSkinningMatrices(
    RenderableHandle handle, const std::vector<glm::mat4>& boneMatrices) {
    getRenderer().updateRenderableSkinningMatrices(handle, boneMatrices);
}

void App::updateRenderableSkinningMatrices(RenderableHandle handle,
                                           const float* rowMajorMatrices,
                                           size_t count) {
    if (!rowMajorMatrices)
        return;

    std::vector<glm::mat4> matrices;
    matrices.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const float* p = rowMajorMatrices + i * 16;
        glm::mat4 m(1.0f);
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col)
                m[col][row] = p[row * 4 + col];
        }
        matrices.push_back(m);
    }
    getRenderer().updateRenderableSkinningMatrices(handle, matrices);
}

void App::logDebugLines(const std::string& path,
                       const std::vector<glm::vec3>& starts,
                       const std::vector<glm::vec3>& ends,
                       const std::vector<glm::vec4>& colors, float width,
                       bool hidden, bool overlay) {
    _renderer.debugDraw().logLines(path, starts, ends, colors, width, hidden,
                                  overlay);
}

void App::logDebugAxes(const std::string& path, const glm::mat4& transform,
                      float length, float width, bool hidden, bool overlay) {
    _renderer.debugDraw().logAxes(path, transform, length, width, hidden,
                                 overlay);
}

void App::logDebugAxes(const std::string& path, const glm::vec3& origin,
                      const glm::vec3& xAxis, const glm::vec3& yAxis,
                      const glm::vec3& zAxis, float length, float width,
                      bool hidden, bool overlay) {
    _renderer.debugDraw().logAxes(path, origin, xAxis, yAxis, zAxis, length,
                                 width, hidden, overlay);
}

void App::clearDebugLines(const std::string& path) {
    _renderer.debugDraw().clearLines(path);
}

void App::logDebugPoints(const std::string& path,
                        const std::vector<glm::vec3>& points,
                        const std::vector<glm::vec4>& colors, float size,
                        bool hidden, bool overlay) {
    _renderer.debugDraw().logPoints(path, points, colors, size, hidden,
                                   overlay);
}

void App::clearDebugPoints(const std::string& path) {
    _renderer.debugDraw().clearPoints(path);
}

void App::setDebugVisible(const std::string& path, bool visible) {
    _renderer.debugDraw().setVisible(path, visible);
}

void App::removeDebug(const std::string& path) {
    _renderer.debugDraw().remove(path);
}

void App::removeAllDebug() { _renderer.debugDraw().removeAll(); }

void App::setWorldText(const std::string& path, const WorldTextDesc& desc) {
    _renderer.textDraw().setWorldText(path, desc);
}

void App::setWorldTextString(const std::string& path, std::string text) {
    _renderer.textDraw().setWorldString(path, std::move(text));
}

void App::setWorldTextPosition(const std::string& path,
                               const glm::vec3& position) {
    _renderer.textDraw().setWorldPosition(path, position);
}

void App::setWorldTextHidden(const std::string& path, bool hidden) {
    _renderer.textDraw().setWorldHidden(path, hidden);
}

void App::removeWorldText(const std::string& path) {
    _renderer.textDraw().removeWorldText(path);
}

void App::clearWorldText() { _renderer.textDraw().clearWorldText(); }

void App::setScreenText(const std::string& path, const ScreenTextDesc& desc) {
    _renderer.textDraw().setScreenText(path, desc);
}

void App::setScreenTextString(const std::string& path, std::string text) {
    _renderer.textDraw().setScreenString(path, std::move(text));
}

void App::setScreenTextPosition(const std::string& path,
                                const glm::vec2& position) {
    _renderer.textDraw().setScreenPosition(path, position);
}

void App::setScreenTextHidden(const std::string& path, bool hidden) {
    _renderer.textDraw().setScreenHidden(path, hidden);
}

void App::removeScreenText(const std::string& path) {
    _renderer.textDraw().removeScreenText(path);
}

void App::clearScreenText() { _renderer.textDraw().clearScreenText(); }

void App::setSkybox(const std::string& path) {
    _renderer.native().rasterizer().setSkybox(path, _upAxis);
}

void App::setSkybox(const std::vector<std::string>& paths) {
    _renderer.native().rasterizer().setSkybox(paths, _upAxis);
}

//////////////// Call backs
///////////////////////////////////////////////////////////
void App::framebufferSizeCallback(GLFWwindow* window, int width, int height) {
    if (width <= 0 || height <= 0)
        return;

    _width = width;
    _height = height;
    glfwGetWindowSize(window, &_logicalWidth, &_logicalHeight);
    _uiScale.update(window);
    if (!_imagePresenter) {
        _camera.updateProjMatrix(_width, _height);
        _sceneCamera.updateProjMatrix(_width, _height);
        _renderer.resizeFrame(_width, _height);
        _renderWidth = _width;
        _renderHeight = _height;
    }
}

void App::scrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
    if (shouldBlockMouseInput())
        return;

    _input->scroll(_camera, float(yoffset));
}

void App::cursorPositionCallback(GLFWwindow*, double xpos, double ypos) {
    _io->pointer.move({xpos, ypos});
}

void App::mouseButtonCallback(GLFWwindow*, int button, int action, int mods) {
    using Action = InputController::Action;
    const bool middle = button == GLFW_MOUSE_BUTTON_MIDDLE && editorNavigation();
    if (button != GLFW_MOUSE_BUTTON_LEFT && button != GLFW_MOUSE_BUTTON_RIGHT &&
        !middle)
        return;
    auto& pointer = _io->pointer;
    const bool right = button == GLFW_MOUSE_BUTTON_RIGHT;
    const bool gizmo = !_hideUI && _interaction.hasEditableSelection() &&
                       (_gizmo.isOver() || _gizmo.isUsing());
    if (action == GLFW_PRESS) {
        if (pointer.action != Action::None)
            return;
        if (middle) {
            if (shouldBlockMouseInput() || _gizmo.isUsing() || hasActiveSceneCamera())
                return;
            const bool docked = !_hideUI && getUILayoutMode() == UILayoutMode::Editor;
            if (docked && !isEditorViewportInputActive())
                return;
            pointer.panHeight = docked ? _editorViewportPanel->imageSize().y
                                       : float(_logicalHeight);
            pointer.begin(Action::Pan);
            return;
        }
        if (shouldBlockMouseInput()) {
            pointer.begin(Action::Panel, right);
            return;
        }
        const bool shift = (mods & GLFW_MOD_SHIFT) ||
                           isKeyPressed(GLFW_KEY_LEFT_SHIFT) ||
                           isKeyPressed(GLFW_KEY_RIGHT_SHIFT);
        const bool modified =
            mods & (GLFW_MOD_CONTROL | GLFW_MOD_ALT | GLFW_MOD_SUPER);
        const bool force = _interaction.mode() == InteractionMode::Force;
        pointer.begin(gizmo && !right
                          ? Action::Gizmo
                          : _input->press(right, shift, modified, force),
                      right);
        if (pointer.action == Action::Force) {
            _io->forcePickRequested = true;
            _io->pickNDC = getMouseNDC();
            _mousePickRequested = true;
            _io->isPickMode = true;
        }
        return;
    }

    if (action != GLFW_RELEASE || right != pointer.rightButton ||
        middle != (pointer.action == Action::Pan))
        return;
    if (_input->release(_camera, pointer, right, mods & GLFW_MOD_SHIFT,
                        shouldBlockMouseInput() || (!middle && gizmo))) {
        _io->pickNDC = getMouseNDC();
        _mousePickRequested = true;
    }
    // A press and release between frames must not leave a force drag active.
    _io->forcePickRequested = false;
    _io->isPickMode = false;
    if (_interaction.isForceDragActive()) {
        _interaction.endForceDrag();
        if (_physicsPreview.active())
            _physicsPreview.endDrag();
        else
            onForceDragEnd();
    }
}

void App::renderExitConfirmation() {
    if (!_showExitConfirmation)
        return;

    constexpr const char* title = "Exit Confirmation";
    const bool opening = !ImGui::IsPopupOpen(title);
    if (opening)
        ImGui::OpenPopup(title);
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(),
                            ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal(title, nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted("Are you sure you want to exit?");
        ImGui::Spacing();
        const float buttonWidth = 100.0f;
        const float buttonsWidth =
            buttonWidth * 2 + ImGui::GetStyle().ItemSpacing.x;
        ImGui::SetCursorPosX(
            ImGui::GetCursorPosX() +
            std::max(0.0f,
                     (ImGui::GetContentRegionAvail().x - buttonsWidth) * 0.5f));
        const bool yes = ImGui::Button("Yes", ImVec2(buttonWidth, 0));
        ImGui::SetItemDefaultFocus();
        ImGui::SameLine();
        const bool no = ImGui::Button("No", ImVec2(buttonWidth, 0));
        const bool enter = ImGui::IsKeyPressed(ImGuiKey_Enter, false) ||
                           ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false);
        const bool escape =
            !opening && ImGui::IsKeyPressed(ImGuiKey_Escape, false);
        if (yes || enter || no || escape) {
            // Remote input runs after the modal. Consume its cancel key before
            // processInput() can treat it as a new exit request.
            if (escape)
                _io->isEscKeyPressed = true;
            ImGui::CloseCurrentPopup();
            _showExitConfirmation = false;
            if ((yes || enter) && (!_editorAction || !_editorAction("exit", "")))
                requestClose();
        }
        ImGui::EndPopup();
    }
}

void App::processInput() {
    using Shortcut = InputController::Shortcut;

    const auto keyDown = [this](int key) {
        return isKeyPressed(key);
    };
    const bool keyboardCaptured = isKeyboardInputCaptured();
    const bool shiftPressed =
        keyDown(GLFW_KEY_LEFT_SHIFT) || keyDown(GLFW_KEY_RIGHT_SHIFT);
    const auto pressed = [&](int key, bool& held, char code) {
        const bool down = keyDown(key);
        const bool edge = down && !held;
        held = down;
        return edge ? _input->shortcut(code, shiftPressed, false, false)
                    : Shortcut::None;
    };
    const auto escape = pressed(GLFW_KEY_ESCAPE, _io->isEscKeyPressed, 27);
    if (_showExitConfirmation)
        return;
    for (const auto action :
         {pressed(GLFW_KEY_H, _io->isHKeyPressed, 'H'),
          pressed(GLFW_KEY_SLASH, _io->isHelpKeyPressed, '/'),
          pressed(GLFW_KEY_T, _io->isScreenshotKeyPressed, 'T')}) {
        if (keyboardCaptured)
            continue;
        switch (action) {
        case Shortcut::ToggleUI:
            _hideUI = !_hideUI;
            break;
        case Shortcut::Help:
            _showShortcutHelp = !_showShortcutHelp;
            if (_showShortcutHelp)
                _hideUI = false;
            break;
        case Shortcut::Record:
            _videoRecordingToggleRequested = true;
            break;
        case Shortcut::Screenshot:
            _screenshotRequested = true;
            break;
        default:
            break;
        }
    }

    if (!shiftPressed) {
        _io->isPickMode = false;
    }

    const bool uiOwnsEscape = !_hideUI && (_io->remoteWidgetActive || widgetOwnsKeyboard());
    const bool cancelEdit = escape == Shortcut::Cancel && !_hideUI && _editorAction &&
                            !ImGui::GetIO().WantTextInput &&
                            !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) &&
                            _editorAction("cancel", "");
    if (escape == Shortcut::Cancel && !uiOwnsEscape && !cancelEdit) {
        if (!_hideUI && _preferences && _preferences->closeWindow())
            return;
        _renderer.cancelPick();
        _mousePickRequested = false;
        _io->pointer.begin(InputController::Action::None);
        _io->isPickMode = false;
        bool endedForceDrag = false;
        // A workspace selection is persistent, including a motion tool's handle.
        if ((!_panelManager.hasWorkspace() || _interaction.isForceDragActive()) &&
            _interaction.cancelActiveInteraction(endedForceDrag)) {
            if (endedForceDrag) {
                if (_physicsPreview.active())
                    _physicsPreview.endDrag();
                else
                    onForceDragEnd();
            }
        } else {
            if (_hideUI) {
                // Hidden UI has no ImGui frames to consume queued key events.
                auto& io = ImGui::GetIO();
                io.ClearEventsQueue();
                io.ClearInputKeys();
                io.ClearInputMouse();
            }
            _showExitConfirmation = true;
        }
        return;
    }

    const bool modified = !_hideUI &&
        (ImGui::GetIO().KeyCtrl || ImGui::GetIO().KeyAlt || ImGui::GetIO().KeySuper);
    const bool relative = editorNavigation();
    const bool blockKeys = keyboardCaptured || modified ||
                           (relative && hasActiveSceneCamera());
    const auto axes = blockKeys ? glm::vec2(0) : _input->movement(keyDown);
    _input->navigate(_camera, _io->pointer, axes, float(_eventDeltaTime),
                     shiftPressed, shouldBlockMouseInput() || _gizmo.isUsing(),
                     relative);
}

bool App::isEditorViewportInputActive() const {
    if (_hideUI || _panelManager.getLayoutMode() != UILayoutMode::Editor ||
        !_editorViewportPanel || !_editorViewportPanel->isOpen()) {
        return false;
    }

    const ImVec2 imageMin = _editorViewportPanel->imageMin();
    const ImVec2 imageSize = _editorViewportPanel->imageSize();
    const double imageMaxX = imageMin.x + imageSize.x;
    const double imageMaxY = imageMin.y + imageSize.y;
    const bool popupOpen = ImGui::IsPopupOpen(
        nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
    return !popupOpen && _editorViewportPanel->isHovered() &&
           imageSize.x > 0.0f && imageSize.y > 0.0f &&
           _io->pointer.position.x >= imageMin.x &&
           _io->pointer.position.x < imageMaxX &&
           _io->pointer.position.y >= imageMin.y &&
           _io->pointer.position.y < imageMaxY;
}

bool App::shouldBlockMouseInput() const {
    if (_showExitConfirmation ||
        _io->pointer.action == InputController::Action::Panel)
        return true;
    if (_hideUI)
        return false;
    if (_editorViewportPanel &&
        _editorViewportPanel->viewGuizmoCapturesMouse()) {
        return true;
    }
    return ImGui::GetIO().WantCaptureMouse && !isEditorViewportInputActive();
}

bool App::isKeyboardInputCaptured() const {
    if (_showExitConfirmation)
        return true;
    if (_hideUI || !ImGui::GetCurrentContext())
        return false;
    const auto& io = ImGui::GetIO();
    return _io->remoteWidgetActive || widgetOwnsKeyboard() ||
           (io.WantCaptureKeyboard && !isEditorViewportInputActive());
}

glm::vec2 App::getMouseNDC() const {
    // Fit to editor viewport panel
    if (_panelManager.getLayoutMode() == UILayoutMode::Editor &&
        _editorViewportPanel && _editorViewportPanel->isOpen()) {
        const ImVec2 imageMin = _editorViewportPanel->imageMin();
        const ImVec2 imageSize = _editorViewportPanel->imageSize();
        if (imageSize.x > 0.0f && imageSize.y > 0.0f) {
            const float x =
                static_cast<float>(_io->pointer.position.x) - imageMin.x;
            const float y =
                static_cast<float>(_io->pointer.position.y) - imageMin.y;
            return glm::vec2((x / imageSize.x) * 2.0f - 1.0f,
                             1.0f - (y / imageSize.y) * 2.0f);
        }
    }
    return glm::vec2(
        (static_cast<float>(_io->pointer.position.x) / _logicalWidth) * 2.0f -
            1.0f,
        1.0f - (static_cast<float>(_io->pointer.position.y) / _logicalHeight) *
                   2.0f);
}

glm::vec2 App::getScreenToNDC(float scrX, float scrY) {
    // screen[0, 1] space to NDC[-1, 1] in xy-plane
    float x = (scrX / _logicalWidth) * 2.0f - 1.0f;
    float y = 1.0f - (scrY / _logicalHeight) * 2.0f;
    return glm::vec2(x, y);
}

Geometry::Ray App::getMouseRay() {
    glm::vec2 ndc = getMouseNDC();
    glm::mat4 invProj = glm::inverse(_projectionMatrix);
    glm::mat4 invView = glm::inverse(_viewMatrix);
    // ndc to cam space
    glm::vec4 clipNear = glm::vec4(ndc.x, ndc.y, -1.0f, 1.0f);
    glm::vec4 clipFar = glm::vec4(ndc.x, ndc.y, 1.0f, 1.0f);
    glm::vec4 camNear = invProj * clipNear;
    glm::vec4 camFar = invProj * clipFar;
    camNear /= camNear.w;
    camFar /= camFar.w;
    // cam to world
    glm::vec3 worldNear = glm::vec3(invView * camNear);
    glm::vec3 worldFar = glm::vec3(invView * camFar);
    return Geometry::Ray(worldNear, glm::normalize(worldFar - worldNear));
}

RayPickResult App::raycast(const Geometry::Ray& ray) const {
    RayPickResult result = _sceneRenderSystem.raycast(ray);
    if (result.hit && result.prim && !isPickablePrim(result.prim))
        return RayPickResult{};
    return result;
}

RayPickResult App::pickMouse() {
    return _renderer.native().rasterizer().pickScreen(
        getMouseNDC(), _viewMatrix, _projectionMatrix, _width, _height);
}

bool App::setActiveSceneCamera(Scene::Prim* prim) {
    if (!prim || prim->getType() != Scene::PrimType::Camera)
        return false;
    if (!prim->hasCameraComponent())
        prim->addCameraComponent();
    if (!prim->getCameraComponent())
        return false;
    _activeSceneCameraPath = prim->getPath();
    syncActiveSceneCameraView();
    return true;
}

void App::clearActiveSceneCamera() { _activeSceneCameraPath.clear(); }

void App::selectPrim(Scene::Prim* prim) {
    _colliders.pickedShapeIdx = -1;
    _colliders.clearInspection();
    _renderer.cancelPick();
    if (!prim || !isSelectablePrim(prim)) {
        _interaction.clearSelection();
        return;
    }

    const RayPickResult selection = _sceneRenderSystem.buildPrimSelection(*prim);
    _interaction.setLastPick(selection);
    _interaction.select(selection);
    onRayPicked(selection);
}

void App::setPhysicsInspectorPickCallback(
    std::function<bool(glm::vec3, glm::vec3, float)> callback) {
    constexpr const char* path = "/.Resources/PhysicsInspection";
    if (callback) {
        // One read-only selection target, never a Prim per simulated body.
        auto* prim = _scene->definePrim(path, Scene::PrimType::Xform);
        auto component = prim->getSelectionComponent();
        if (!component)
            component = prim->addSelectionComponent();
        component->setInteractionKind(Scene::InteractionKind::Helper);
        component->setManipulatable(false);
        component->setForceDraggable(false);
    } else if (_scene) {
        auto* prim = _scene->getPrimAtPath(path);
        if (prim && _interaction.selection().prim == prim)
            clearSelection();
        if (prim)
            _scene->removePrim(path);
    }
    _physicsInspectorPick = std::move(callback);
}

Scene::Prim* App::manipulationTarget(const RayPickResult& result) const {
    // Edit may already be selected when playback takes ownership of poses.
    if (_physicsPreview.active())
        return nullptr;
    // ExternalBuffer instances are pickable, but only their producer can move
    // them.
    if (!result.hit || result.transformSource != TransformSource::SceneGraph ||
        !Scene::isManipulatablePrim(result.prim))
        return nullptr;
    auto* target = result.prim->resolveManipulationTarget();
    // Only explicit control groups accept gizmo edits in a preview subtree.
    if (isPreviewPrim(result.prim) &&
        (!target || target->getManipulationPolicy() != Scene::ManipulationPolicy::Root))
        return nullptr;
    return Scene::isManipulatablePrim(target) && target->isActiveInHierarchy()
               ? target
               : nullptr;
}

void App::renderSelectedLightOverlay() {
    if (_hideUI || !getRasterizer() || !_interaction.hasSelection()) {
        clearDebugLines(SelectedLightOverlayPath);
        return;
    }

    const RayPickResult& selection = _interaction.selection();
    // Match the inspector's subject; a manipulation group only owns transforms.
    Scene::Prim* prim = selection.prim;
    if (!prim || prim->getType() != Scene::PrimType::Light ||
        !prim->hasLightComponent() || !prim->isActiveInHierarchy() ||
        !prim->isVisibleInHierarchy()) {
        clearDebugLines(SelectedLightOverlayPath);
        return;
    }

    auto component = prim->getLightComponent();
    if (!component || !component->isAttached()) {
        clearDebugLines(SelectedLightOverlayPath);
        return;
    }

    std::vector<glm::vec3> starts;
    std::vector<glm::vec3> ends;
    glm::vec4 color(1.0f, 0.83f, 0.22f, 1.0f);
    const glm::mat4 world = prim->computeWorldMatrix();
    const glm::vec3 origin(world[3]);

    switch (component->type()) {
    case Scene::LightType::Directional: {
        const Scene::DirectionalLight light =
            evaluateWorldLight(component->directionalLight(), world);
        Scene::DebugGeometry::appendSphereWire(starts, ends, origin, 0.15f, 24);
        Scene::DebugGeometry::appendDirectionArrowWire(starts, ends, origin,
                                                       light.direction, 2.0f);
        break;
    }
    case Scene::LightType::Point: {
        const Scene::PointLight light =
            evaluateWorldLight(component->pointLight(), world);
        Scene::DebugGeometry::appendSphereWire(starts, ends, light.position,
                                               light.range);
        break;
    }
    case Scene::LightType::Spot: {
        const Scene::SpotLight light =
            evaluateWorldLight(component->spotLight(), world);
        Scene::DebugGeometry::appendSphereWire(starts, ends, origin, 0.08f, 16);
        Scene::DebugGeometry::appendConeWire(starts, ends, light.position,
                                             light.direction, light.range,
                                             light.outerConeAngle);
        break;
    }
    case Scene::LightType::Rect: {
        const Scene::RectLight light = component->rectLight();
        Scene::DebugGeometry::appendRectLightWire(starts, ends, world,
                                                  light.width, light.height);
        break;
    }
    case Scene::LightType::Dome:
        Scene::DebugGeometry::appendDomeLightWire(starts, ends, origin);
        break;
    }

    if (starts.empty()) {
        clearDebugLines(SelectedLightOverlayPath);
        return;
    }
    getRasterizer()->logDebugLines(SelectedLightOverlayPath, starts, ends,
                                   {color}, 1.5f, false, true);
}

void App::renderSelectedCameraOverlay() {
    if (_hideUI || !_scene) {
        clearDebugLines(SelectedCameraOverlayPath);
        return;
    }

    Scene::Prim* selectedPrim = nullptr;
    if (_interaction.hasSelection()) {
        const RayPickResult& selection = _interaction.selection();
        selectedPrim = selection.prim
                           ? selection.prim->resolveManipulationTarget()
                           : nullptr;
    }

    const float aspect =
        _height > 0 ? static_cast<float>(_width) / static_cast<float>(_height)
                    : 1.0f;
    std::vector<glm::vec3> starts;
    std::vector<glm::vec3> ends;
    std::vector<glm::vec4> colors;

    _scene->getRootPrim()->traverse([&](Scene::Prim* prim) {
        if (!prim || prim->getType() != Scene::PrimType::Camera ||
            !prim->hasCameraComponent() || !prim->isActiveInHierarchy() ||
            !prim->isVisibleInHierarchy())
            return;

        auto component = prim->getCameraComponent();
        if (!component || !component->isAttached())
            return;

        const bool selected = prim == selectedPrim;
        const bool active = prim->getPath() == _activeSceneCameraPath;
        const glm::vec4 color = selected ? glm::vec4(0.34f, 0.74f, 1.0f, 1.0f)
                                : active ? glm::vec4(0.42f, 0.96f, 0.74f, 1.0f)
                                         : glm::vec4(0.54f, 0.62f, 0.72f, 1.0f);

        const size_t before = starts.size();
        Scene::DebugGeometry::appendCameraGlyphWire(
            starts, ends, component->position(), component->forward(),
            component->up(), selected || active ? 0.42f : 0.32f);

        if (selected) {
            if (component->projectionType() ==
                Scene::CameraProjectionType::Orthographic) {
                Scene::DebugGeometry::appendOrthographicFrustumWire(
                    starts, ends, component->position(), component->forward(),
                    component->up(), component->orthographicSize(), aspect,
                    component->nearPlane(), component->farPlane());
            } else {
                Scene::DebugGeometry::appendPerspectiveFrustumWire(
                    starts, ends, component->position(), component->forward(),
                    component->up(),
                    glm::radians(component->verticalFovDegrees()), aspect,
                    component->nearPlane(), component->farPlane());
            }
        }

        colors.insert(colors.end(), starts.size() - before, color);
    });

    if (starts.empty()) {
        clearDebugLines(SelectedCameraOverlayPath);
        return;
    }

    logDebugLines(SelectedCameraOverlayPath, starts, ends, colors, 1.5f, false);
}

void App::renderSelectionGizmo() {
    ImGuiViewport* mainViewport = ImGui::GetMainViewport();
    renderSelectionGizmo(_camera, mainViewport->Pos, mainViewport->Size,
                         nullptr);
}

void App::renderSelectionGizmo(Camera& camera, const ImVec2& rectMin,
                               const ImVec2& rectSize, ImDrawList* drawList) {
    if (_hideUI || _showExitConfirmation ||
        !_interaction.hasEditableSelection() ||
        (_editorViewportPanel &&
         _editorViewportPanel->viewGuizmoCapturesMouse()))
        return;

    auto* target = manipulationTarget(_interaction.selection());
    if (!target || (!isPreviewPrim(target) &&
                    !canEditScenePrim(target->getPath(), true))) {
        _gizmo.hide();
        return;
    }
    // setWorldMatrix needs the inverse parent even when a rotated child
    // obscures the collapsed axis in its rounded world matrix.
    auto* parent = target->getParent();
    if (parent && !GizmoController::hasUsableBasis(parent->computeWorldMatrix())) {
        _gizmo.hide();
        return;
    }
    // A scale tool selected before switching objects can still be active.
    if ((_gizmo.operation() == GizmoOperation::Scale ||
         _gizmo.operation() == GizmoOperation::Universal) &&
        _colliders.requiresRigidTransform(target))
        _gizmo.setOperation(GizmoOperation::TranslateRotate);
    glm::mat4 transform = target->computeModelMatrix();

    const bool wasUsing = _gizmo.isUsing();
    const bool changed = _gizmo.manipulateTransform(camera, transform, rectMin.x, rectMin.y,
                                                   rectSize.x, rectSize.y, drawList);
    if (_gizmo.isUsing() && _io->pointer.action != InputController::Action::None &&
        _io->pointer.action != InputController::Action::Pan)
        _io->pointer.begin(InputController::Action::Gizmo);
    if (!changed && !_gizmo.isUsing())
        return;

    const bool preview = isPreviewPrim(target);
    const auto begin = [&] {
        return !_editorAction || _editorAction(preview ? "preview" : "transform", target->getPath());
    };
    GizmoController::RotationDrag drag;
    if (preview || !_gizmo.rotationDrag(drag) || (drag.localAxis < 0 && !_sceneAutoKey)) {
        if (changed && begin())
            target->setWorldMatrix(transform);
        return;
    }

    auto& start = _io->rotationStart;
    if (!wasUsing) {
        start.capture(*target, *this, drag.radians);
        return;
    }
    if (start.path != target->getPath()) {
        _gizmo.hide();
        return;
    }
    const auto parentBasis = parent ? glm::mat3(parent->computeWorldMatrix()) : glm::mat3(1);
    drag.radians -= start.radians;
    // A reflected parent reverses the local direction of a positive turn.
    if (drag.localAxis >= 0 && glm::determinant(parentBasis) < 0)
        drag.radians = -drag.radians;
    if (drag.localAxis >= 0 && start.pose) {
        if (!changed || !begin())
            return;
        auto next = *start.pose;
        glm::vec3 axis(0);
        axis[drag.localAxis] = glm::sign(next.scale[drag.localAxis]);
        next.rotation = glm::normalize(next.rotation * glm::angleAxis(drag.radians, axis));
        if (start.sampled)
            next.writeTRS(*target->getTransformComponent());
        else
            target->setLocalRotation(next.rotation);
        return;
    }

    const auto local = start.rotatedMatrix(drag, parentBasis);
    if (local == target->computeLocalMatrix())
        return;
    Scene::TransformKey key;
    if (_sceneAutoKey && !key.decompose(local)) {
        // Keep the angle readout and ring clear while the pointer moves.
        ImGui::SetNextWindowPos({rectMin.x + rectSize.x * 0.5f, rectMin.y + ImGui::GetFrameHeight()},
                                ImGuiCond_Always, {0.5f, 0});
        if (ImGui::BeginTooltip()) {
            ImGui::TextUnformatted(drag.localAxis < 0
                ? "Auto Key cannot store shear. Use a colored ring in Local mode."
                : "This object already has local shear. Turn off Auto Key to rotate it.");
            ImGui::EndTooltip();
        }
        return;
    }
    if (changed && begin())
        target->setLocalMatrix(local);
}

} // namespace KE

//////////////// Call backs
///////////////////////////////////////////////////////////
