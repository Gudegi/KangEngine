///
/// Author Kyungwon Kang, 2024/11
///

#ifndef _APP_HPP_
#define _APP_HPP_

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/fwd.hpp>
#include <atomic>
#include <exception>
#include <iostream>
#include <memory>
#include <map>
#include <tuple>
#include <utility>
#include <string>
#include <stdexcept>
#include <thread>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <glm/gtc/quaternion.hpp>
#include <cstdint>
#include <functional>
#include <vector>
#include <unordered_set>
#include <unordered_map>

#include "engine/scene/types/camera.hpp"
#include "engine/core/tasks/task_types.hpp"
#include "engine/core/ui/panel_manager.hpp"
#include "engine/core/ui/ui_scale.hpp"
#include "utils/asset_path.hpp"
#include "geometry/ray.hpp"
#include "engine/core/app/interaction_controller.hpp"
#include "engine/core/app/input_controller.hpp"
#include "engine/core/app/fixed_step_clock.hpp"
#include "engine/core/app/scene_physics_preview.hpp"
#include "engine/core/ui/scene_colliders.hpp"
#include "engine/core/window/window.hpp"
#include "engine/graphics/backend/base/graphics_device.hpp"
#include "engine/graphics/backend/graphics_factory.hpp"
#include "utils/types.hpp"
#include "engine/graphics/material/material.hpp"
#include "engine/graphics/renderer/renderer.hpp"
#include "engine/graphics/renderer/rasterizer.hpp"
#include "engine/graphics/renderer/post_processor.hpp"
#include "engine/graphics/renderer/selection_outline_processor.hpp"
#include "engine/graphics/renderer/light.hpp"
#include "engine/scene/scene_backend.hpp"
#include "engine/scene/scene_resource_manager.hpp"
#include "engine/scene/render/render_material_data.hpp"
#include "engine/scene/component/scene_render_system.hpp"
#include "engine/scene/io/scene_document.hpp"
#include "engine/scene/native/prim.hpp"
namespace KE {

namespace Animation {
class SkeletonMotion;
}
namespace Asset {
class AssetManager;
template <class Result> class AssetJobFor;
class SceneImport;
}
namespace Bridge {
struct SkeletalVisualConfig;
}

class ViewportPanel;
class Preferences;
namespace Backend {
class OpenGLImagePresenter;
}

class App {
    friend class InspectorPanel;
    friend class ScenePanel;
    friend class MenuBarPanel;
    friend class ViewportPanel;
    friend class CameraViewPanel;
    friend class Preferences;

  private:
    class GLFWCallbackWrapper { // https://stackoverflow.com/a/41089765
      private:
        static App* _app;

      public:
        GLFWCallbackWrapper() = delete;
        GLFWCallbackWrapper(const GLFWCallbackWrapper&) = delete;
        GLFWCallbackWrapper(GLFWCallbackWrapper&&) = delete;
        ~GLFWCallbackWrapper() = delete;
        static void framebufferSizeCallbackWrapper(GLFWwindow* window,
                                                   int width, int height);
        static void scrollCallbackWrapper(GLFWwindow* window, double xoffset,
                                          double yoffset);
        static void cursorPositionCallbackWrapper(GLFWwindow* window,
                                                  double xpos, double ypos);
        static void mouseButtonCallbackWrapper(GLFWwindow* window, int button,
                                               int action, int mods);
        static void setApp(App* app);
    };

  public:
    int _width, _height; // framebuffer pixels
    int _logicalWidth,
        _logicalHeight; // screen/logical pixels (matches mouse coords)
    bool _hideUI, _renderWireframe;
    bool _vsync = true;
    bool _initialized = false;
    bool _screenshotRequested = false;
    bool _videoRecordingToggleRequested = false;
    bool _frameCaptureActive = false;
    bool _mousePickRequested = false;
    bool _showShortcutHelp = false;
    SceneColliders _colliders;
    uint64_t _frameIndex = 0;
    glm::mat4 _viewMatrix,
        _projectionMatrix; // variable to containing main camera's view and
                           // project matrix.
    UpAxis _upAxis;

    Window _window;
    Camera _camera;      // editor viewport navigation camera
    Camera _sceneCamera; // active CameraComponent mirror for
                         // viewer/overlay/hidden UI paths
    PanelManager _panelManager;
    std::unique_ptr<Preferences> _preferences;
    // Explicit application settings take precedence over saved user defaults.
    bool _vsyncSet = false;
    bool _renderHzSet = false;
    bool _moveSpeedSet = false;
    bool _inputSet = false;
    UIScale _uiScale;

  private:
    const std::thread::id _ownerThread = std::this_thread::get_id();
    std::unique_ptr<InputController> _input =
        std::make_unique<InputController>();
    std::exception_ptr _inputError;
    bool _closed = false;
    bool _closeRequested = false;
    bool _setupStarted = false;
    bool _inFrame = false;
    bool _pickIsClick = false;
    bool _pickForceDrag = false;
    glm::vec3 _pickLookDir{0.0f};
    glm::vec3 _pickRayOrigin{0.0f};
    std::atomic<bool> _automationRequested{false};
    void requireOwnerThread() const;
    void requireFrameReady() const;
    void rebuildUIOutput();
    void requireRemoteUI() const;
    void processRemoteInput();
    // Allocated only for windowless sessions with UI enabled.
    std::unique_ptr<Backend::Texture> _uiOutput;
    std::unique_ptr<Backend::TextureView> _uiOutputView;
    std::unique_ptr<Backend::RenderTarget> _uiOutputTarget;
    std::unique_ptr<Backend::ImageReadback> _uiReadback;
    uint64_t _nextUICaptureId = 1;
    unsigned _remoteMouseButtons = 0;
    std::unordered_set<int> _remoteKeys;
    bool _uiFrameReady = false;
    double currentTimeSeconds() const;
    std::shared_ptr<Backend::ProfileContext> _profileContext;
    std::unique_ptr<Backend::GraphicsDevice> _graphicsDevice;
    // Displays external CUDA images (currently ovrtx); unused by Native.
    std::unique_ptr<Backend::OpenGLImagePresenter> _imagePresenter;
    // Scene output pixels; external Editor output follows the viewport.
    int _renderWidth = 0, _renderHeight = 0;
    std::shared_ptr<Scene::SceneBackend> _scene;
    std::function<void(const Scene::Prim&)> _editObserver;
    std::unordered_set<std::string> _sceneEdits;
    // Materials expose editable values directly and can be shared by many prims.
    struct EditorMaterial {
        Scene::RenderMaterialData values;
        std::vector<Scene::ResourceHandle> textures;
    };
    std::unordered_map<Scene::ResourceHandle, EditorMaterial> _editorMaterials;
    void trackMaterial(const Scene::Prim& prim);
    std::shared_ptr<Scene::SceneDocument> _sceneDocument;
    std::vector<std::unique_ptr<Backend::Texture>> _sceneDocumentTextures;
    std::string _scenePath, _pendingScenePath, _sceneFileError;
    Scene::ScenePhysicsPreview _physicsPreview;

    Renderer _renderer;
    Scene::SceneRenderSystem _sceneRenderSystem;
    std::vector<Scene::RenderCameraSource> _viewCameras;
    Scene::SceneResourceManager _sceneResourceManager;
    friend class TextureBatch;
    friend class Asset::SceneImport;
    friend class Asset::AssetManager;
    std::unique_ptr<Asset::AssetManager> _assets;
    std::map<std::tuple<std::string, bool, bool>,
             std::unique_ptr<Backend::Texture>> _textures;
    std::vector<std::unique_ptr<Material>> _materials;
    InteractionController _interaction;
    bool _externalForceDragEnabled = false;
    bool _showExitConfirmation = false;
    GizmoController _gizmo;
    ViewportPanel* _editorViewportPanel = nullptr;
    // Optional viewport inspector; physics state stays with its provider.
    std::function<void()> _physicsInspector;
    std::function<void()> _physicsInspectorSync;
    using InspectionCallback = std::function<std::pair<
        std::shared_ptr<Scene::InspectedBody>, std::optional<Scene::BodyMotion>>()>;
    InspectionCallback _inspectSelection;
    std::function<bool(glm::vec3, glm::vec3, float)> _physicsInspectorPick;
    std::string _activeSceneCameraPath;

    Scene::SceneViewport prepareSceneSave();
    const Scene::SceneEditorState* viewportEditor() const;
    void requireSceneInstall() const;
    struct SceneUpload;
    void replaceScene(std::shared_ptr<Scene::SceneDocument> next,
                      std::string scenePath, std::shared_ptr<SceneUpload> upload = {});
    void releaseSceneDocumentTextures();
    virtual bool isTextureBorrowed(const Backend::Texture*) const {
        return false;
    }
    virtual std::string sceneOpenWarning() const { return {}; }
    virtual void onSceneReplaced(const std::shared_ptr<Scene::SceneBackend>&,
                                 const Scene::SceneDocument*) {}

    Scene::Prim* defaultDirectionalLightPrim();
    Backend::Texture* renderCameraPreview(Camera camera, int width, int height,
                                          float aspect, bool includeDebug,
                                          bool transparent = false,
                                          RenderImage* capture = nullptr);
    Scene::Prim* activeSceneCameraPrim() const;
    bool syncActiveSceneCameraView();
    void updateExternalRenderSize();
    void registerCallbacks();
    bool writeScreenshotFrame(const RenderImage* camera = nullptr);
    void renderRecordingIndicator();
    void renderViewMenu();
    SceneColliders* sceneColliders();
    void renderSceneColliders(ImVec2 origin, ImVec2 size, ImDrawList* drawList);
    enum class PlaybackMode { Disabled, Motion, Simulation, Preview };
    PlaybackMode playbackMode();
    void renderShortcutHelp();
    void renderExitConfirmation();
    Scene::Prim* manipulationTarget(const RayPickResult& result) const;
    void renderSelectionGizmo();
    void renderSelectionGizmo(Camera& camera, const ImVec2& rectMin,
                              const ImVec2& rectSize, ImDrawList* drawList);
    void renderSelectedLightOverlay();
    void renderSelectedCameraOverlay();
    bool isEditorViewportInputActive() const;
    bool shouldBlockMouseInput() const;
    glm::vec2 getMouseNDC() const;
    void processPlaybackHotkeys();
    void registerBuiltinRenderResources();

  public:
    // Windowed CUDA-image backends use OpenGL only for presentation and UI.
    void initialize(
        int width, int height, bool hideUi, UpAxis upAxis = UpAxis::Y,
        Backend::BackendType graphicsBackendType = Backend::GraphicsFactory::getDefaultBackend(),
        Scene::BackendType sceneBackendType = Scene::BackendType::Native,
        bool headless = false,
        std::unique_ptr<RenderBackend> renderBackend = nullptr);
    void processInput();
    void checkError();
    void coreRender();
    void rebuildSceneRenderTarget();
    void rebuildSceneClearTarget(const glm::vec4& clearColor);

    App();
    virtual ~App();

    int getWidth() { return _width; }
    int getHeight() { return _height; }
    int getRenderWidth() const { return _renderWidth; }
    int getRenderHeight() const { return _renderHeight; }
    int getLogicalWidth() { return _logicalWidth; }
    int getLogicalHeight() { return _logicalHeight; }
    // Resize a windowless session between frames; camera aspect follows size.
    void resizeHeadless(int width, int height);
    // Windowless UI output includes panels. Scene-only capture stays on Renderer.
    std::optional<uint64_t> requestUIImage();
    std::optional<RenderImageCapture> pollUIImage();
    // Pixel coordinates; button bits: left=1, right=2, middle=4. App thread only.
    void sendPointerEvent(double x, double y, unsigned buttons,
                          double wheelX = 0, double wheelY = 0);
    void sendKeyEvent(int key, bool down);
    void sendTextInput(const std::string& text);
    void resetRemoteInput();
    bool isKeyPressed(int key);
    const UIScale& getUiScale() const { return _uiScale; }
    UIScale& getUiScale() { return _uiScale; }

    struct IO;
    struct RenderVariable;
    std::unique_ptr<App::IO> _io;
    std::unique_ptr<App::RenderVariable> _renderVariable;

    InputController& inputController() { return *_input; }
    void setInputController(std::unique_ptr<InputController> input);
    Camera& getCamera() { return _camera; }
    Renderer& getRenderer() { return _renderer; }
    const Renderer& getRenderer() const { return _renderer; }
    Scene::SceneRenderSystem& getSceneRenderSystem() {
        return _sceneRenderSystem;
    }
    const Scene::SceneRenderSystem& getSceneRenderSystem() const {
        return _sceneRenderSystem;
    }
    Scene::SceneResourceManager& getSceneResourceManager() {
        return _sceneResourceManager;
    }
    const Scene::SceneResourceManager& getSceneResourceManager() const {
        return _sceneResourceManager;
    }
    // The caller retains the Native texture. External renderers use the handle.
    std::pair<std::unique_ptr<Backend::Texture>, Scene::ResourceHandle>
    createSceneTexture(Scene::TextureSourceResource source);
    // Retain imported resources until close(), after renderer registrations end.
    Backend::Texture* loadTexture(const std::string& path, bool flip = true,
                                  bool srgb = false);
    std::shared_ptr<Asset::AssetJobFor<Backend::Texture*>>
    loadTextureAsync(const std::string& path, bool flip = true,
                     bool srgb = false, TaskPriority priority = TaskPriority::Normal);
    Material* rememberMaterial(std::unique_ptr<Material> material);
    void setLight(const DirectionalLight& light) {
        getRenderer().setLight(light);
    }
    const DirectionalLight& getLight() const { return getRenderer().light(); }
    GLFWwindow* getWindow() { return _window.getGlfwWindow(); }
    const glm::mat4& getViewMatrix() const { return _viewMatrix; }
    const glm::mat4& getProjectionMatrix() const { return _projectionMatrix; }
    // Window/UI device; an external scene renderer owns its device separately.
    Backend::GraphicsDevice* getGraphicsDevice() {
        return _graphicsDevice.get();
    }
    Backend::Texture* getPresentedTexture();
    // Register for this UI frame; keep the texture alive through UI rendering.
    // Do not cache the returned ID across frames.
    ImTextureID uiTextureId(Backend::Texture* texture) {
        return _panelManager.textureId(texture);
    }
    bool presentedImageTopDown() const {
        return _imagePresenter != nullptr ||
               (_graphicsDevice && _graphicsDevice->renderTargetTopDown());
    }
    Rasterizer* getRasterizer() { return getRenderer().rasterizer(); }
    const Rasterizer* getRasterizer() const {
        return getRenderer().rasterizer();
    }
    SelectionOutlineProcessor* getSelectionOutlineProcessor() {
        return getRenderer().selectionOutline();
    }
    InteractionMode getInteractionMode() const { return _interaction.mode(); }
    void setInteractionMode(InteractionMode mode) {
        _interaction.setMode(mode);
    }
    UILayoutMode getUILayoutMode() const {
        return _panelManager.getLayoutMode();
    }
    void setUILayoutMode(UILayoutMode mode) {
        _panelManager.setLayoutMode(mode);
    }
    GizmoOperation getGizmoOperation() const { return _gizmo.operation(); }
    void setGizmoOperation(GizmoOperation operation) {
        _gizmo.setOperation(operation);
    }
    GizmoSpace getGizmoSpace() const { return _gizmo.space(); }
    void setGizmoSpace(GizmoSpace space) { _gizmo.setSpace(space); }
    void setExternalForceDragEnabled(bool enabled) {
        _externalForceDragEnabled = enabled;
    }
    bool getExternalForceDragEnabled() const {
        return _externalForceDragEnabled;
    }
    void selectPrim(Scene::Prim* prim);
    bool setActiveSceneCamera(Scene::Prim* prim);
    void clearActiveSceneCamera();
    bool hasActiveSceneCamera() const {
        return !_activeSceneCameraPath.empty();
    }
    const std::string& activeSceneCameraPath() const {
        return _activeSceneCameraPath;
    }
    bool isPrimSelected(const Scene::Prim* prim) const {
        return prim && _interaction.selection().prim == prim;
    }
    bool getPrimTransformSource(const Scene::Prim* prim,
                                TransformSource& outSource) const {
        return getRasterizer() &&
               getRasterizer()->getPrimTransformSource(prim, outSource);
    }
    bool hasSelection() const { return _interaction.hasSelection(); }
    const RayPickResult& getSelection() const {
        return _interaction.selection();
    }
    void clearSelection() {
        _colliders.clearInspection();
        _colliders.pickedShapeIdx = -1;
        _renderer.cancelPick();
        _interaction.clearSelection();
    }
    void renderSceneToFramebuffer(Camera& camera, Backend::Framebuffer* target,
                                  int width, int height, bool clear = true);
    Backend::Texture*
    renderActiveSceneCameraPreview(int width, int height,
                                   float aspectOverride = 0.0f,
                                   RenderImage* capture = nullptr);
    bool writeActiveSceneCameraPreviewPNG(int width, int height,
                                          float aspectOverride = 0.0f);

    //////
    void start(bool closeOnExit = true);
    Asset::AssetManager& assets();
    void close();
    bool isInitialized() const { return _initialized; }
    bool isClosed() const { return _closed; }
    bool isInFrame() const { return _inFrame; }
    // Full application iteration; start() uses this same path.
    void updateAndDraw();
    // Poll window events and handle input without scheduling updates.
    void processEvents();
    // Run render callbacks, capture, and present without polling or updating.
    void drawFrame();
    RenderImage captureUIFrame();
    bool shouldClose();
    void requestClose();
    virtual void setup() {}     // 처음에 사용
    virtual void preUpdate() {} // input/state changes before fixed updates
    virtual void fixedUpdate(double fixedDt) {}
    virtual void preRender() {}  // 루프 안에서 사용됨. 렌더 전에 사용
    virtual void render() {}     // overrideable 실제 렌더링
    virtual void postRender() {} // 렌더링 이후 마무리
    // Internal services run independently of user lifecycle overrides.
    virtual void onFrameStartedInternal() {}
    virtual void onFrameRenderedInternal() {}
    virtual void onRayPicked(const RayPickResult& result) {}
    virtual void onRayPickHover(const RayPickResult& result) {}
    virtual void onForceDragBegin(const RayPickResult& result,
                                  const glm::vec3& target) {}
    virtual void onForceDragUpdate(const RayPickResult& result,
                                   const glm::vec3& target) {}
    virtual void onForceDragEnd() {}
    //////

    // Frame rate control
    float getDeltaTime() const;
    uint64_t getFrameIndex() const { return _frameIndex; }
    float getMeasuredRenderFPS() const { return _measuredRenderFPS; }
    float getFrameCPUTimeMs() const { return _frameCPUTimeMs; }
    float getUpdateCPUTimeMs() const { return _updateCPUTimeMs; }
    float getRenderCPUTimeMs() const { return _renderCPUTimeMs; }
    float getPresentCPUTimeMs() const { return _presentCPUTimeMs; }
    void setVSync(bool enabled);
    bool getVSync() const;
    void setRenderHz(float renderHz);
    float getRenderHz() const { return _renderHz; }
    void setFrameCaptureActive(bool active) { _frameCaptureActive = active; }
    bool getFrameCaptureActive() const { return _frameCaptureActive; }
    // Workers may signal demand; engine access stays on the owner thread.
    void requestAutomationFrame() {
        _automationRequested.store(true, std::memory_order_relaxed);
    }
    bool consumeVideoRecordingToggleRequested() {
        const bool requested = _videoRecordingToggleRequested;
        _videoRecordingToggleRequested = false;
        return requested;
    }
    void setFixedUpdateHz(double updateHz);
    double getFixedUpdateHz() const;
    void setMaxCatchUpSteps(int count);
    int getMaxCatchUpSteps() const;
    void setMaxFrameDelta(double seconds);
    double getMaxFrameDelta() const;
    // Scene tools opt in independently of the viewport layout.
    using EditorAction = std::function<bool(const std::string&, const std::string&)>;
    using EditorReparent = std::function<std::string(const std::string&, const std::string&)>;
    void setEditorAction(EditorAction callback, EditorReparent reparent = {}) {
        _editorAction = std::move(callback);
        _editorReparent = std::move(reparent);
    }
    bool editorNavigation() const { return bool(_editorAction); }
    void requestProjectStep() { _projectStep = true; }
    void trackSceneEdits();
    std::unordered_set<std::string> takeSceneEdits();
    void acceptSceneEdit(const std::string& path) { _sceneEdits.erase(path); }
    void enableSceneAuthoring(bool defaultLight = true) {
        _sceneAuthoring = true;
        _createDefaultLight = defaultLight;
    }
    std::pair<double, bool> sceneViewportInfo() const;
    Geometry::AABB sceneBounds(bool selection) const;
    void setViewportLighting(bool automatic, const DirectionalLight* key,
                             const std::vector<PointLight>& points);
    void viewSceneCamera(const std::string& path);
    PanelLayout& panelLayout() { return _panelManager; }
    Preferences& preferences();
    bool physicsPreviewActive() const { return _physicsPreview.active(); }
    std::string motionPreviewRoot();
    bool isPreviewPrim(const Scene::Prim* prim) const;
    Scene::Prim& editablePrim(const std::string& path);
    struct EditorSubtree {
        std::shared_ptr<Scene::SceneDocument> document;
        std::weak_ptr<Scene::TransformComponent> identity;
        std::string path, parent, selected, camera;
        size_t index = 0;
        std::unique_ptr<Scene::Prim> root;
        Scene::SceneEditorState metadata;
        std::vector<std::shared_ptr<Scene::RenderComponent>> renders;
    };
    std::shared_ptr<EditorSubtree> editorSubtree(const std::string& path);
    void setSubtreePresent(EditorSubtree& tree, bool present);
    size_t reparentScenePrim(const std::string& path, const std::string& parent,
                             std::optional<size_t> index);
    bool drawPhysicsInspector();
    void setPhysicsPreviewFactory(Scene::ScenePhysicsPreview::Factory factory) {
        requireOwnerThread();
        _physicsPreview.setFactory(std::move(factory));
    }
    void setSimulationPaused(bool paused);
    bool isSimulationPaused() const;
    void requestSimulationStep();
    // External simulation loops consume a paused single-step request once.
    bool consumeSimulationStep();
    void setSimulationHotkeysEnabled(bool enabled);
    // A registered playback controller owns Space instead of simulation hotkeys.
    void setPlaybackToggleCallback(std::function<void()> callback) {
        _playbackToggle = std::move(callback);
    }
    void setPhysicsInspectorCallback(std::function<void()> callback,
                                     InspectionCallback selection) {
        if (callback && _physicsInspector)
            throw std::logic_error("An App can have only one physics inspector");
        _physicsInspector = std::move(callback);
        _inspectSelection = std::move(selection);
        _colliders.clearInspection();
    }
    void setPhysicsInspectorPickCallback(
        std::function<bool(glm::vec3, glm::vec3, float)> callback);
    void setPhysicsInspectorSyncCallback(std::function<void()> callback) {
        _physicsInspectorSync = std::move(callback);
    }
    bool getSimulationHotkeysEnabled() const {
        return _simulationHotkeysEnabled;
    }
    double getDroppedWallTime() const;
    void setCameraMoveSpeed(float speed);
    float getCameraMoveSpeed() const { return _input->moveSpeed; }
    void setCameraKeyboardEnabled(bool enabled) {
        _input->keyboardEnabled = enabled;
    }
    bool getCameraKeyboardEnabled() const { return _input->keyboardEnabled; }
    bool isKeyboardInputCaptured() const;

  private:
    void executeFrame(bool update, bool displayPaced = false);
    double _lastUpdateTime = -1.0;
    double _lastEventTime = -1.0;
    float _eventDeltaTime = 0.0f;
    float _renderHz = 0.0f;
    FixedStepClock _fixedStepClock;
    bool _sceneAuthoring = false;
    bool _sceneAutoKey = false;
    bool _timelineFromKeys = false;
    bool _createDefaultLight = true;
    EditorAction _editorAction;
    EditorReparent _editorReparent;
    bool _projectStep = false;
    bool _simulationHotkeysEnabled = false;
    std::function<void()> _playbackToggle;
    bool _simulationPauseKeyWasDown = false;
    bool _simulationStepKeyWasDown = false;
    bool _previewResetKeyWasDown = false;
    float _measuredRenderFPS = 0.0f;
    float _frameCPUTimeMs = 0.0f;
    float _updateCPUTimeMs = 0.0f;
    float _renderCPUTimeMs = 0.0f;
    float _presentCPUTimeMs = 0.0f;
    double _fpsWindowStart = 0.0;
    int _fpsWindowFrames = 0;

  public:
    virtual void framebufferSizeCallback(GLFWwindow* window, int width,
                                         int height);
    virtual void scrollCallback(GLFWwindow* window, double xoffset,
                                double yoffset);
    virtual void cursorPositionCallback(GLFWwindow* window, double xpos,
                                        double ypos);
    virtual void mouseButtonCallback(GLFWwindow* window, int button, int action,
                                     int mods);

    Scene::SceneBackend* getScene() { return _scene.get(); }
    const std::string& scenePath() const { return _scenePath; }
    // Capture YAML for the destination directory without committing a save.
    std::string captureScene(const std::string& directory);

    // Decode independently and install once on the App's owner thread.
    struct PreparedScene {
        std::unique_ptr<Scene::SceneDocument> document;
        // After the first upload, release or install on the App thread.
        std::shared_ptr<SceneUpload> upload;
    };
    static PreparedScene prepareScene(const std::string& text,
                                      const std::string& directory);
    static PreparedScene prepareUsdScene(
        const std::string& path, const std::optional<std::string>& edits,
        const std::optional<Scene::SceneViewport>& viewport);
    bool hasLinkedStage() const;
    const Scene::SceneTimeline* sceneTimeline() const;
    std::optional<Scene::TransformKey> editableLocalTRS(
        const Scene::Prim& prim, const glm::mat4& local, bool& sampled) const;
    bool sceneAutoKey() const { return _sceneAutoKey; }
    void setSceneAutoKey(bool enabled) { _sceneAutoKey = enabled; }
    void restoreSceneTrack(Scene::Prim& prim, const Scene::SceneTimeline::SharedTrack& keys);
    bool hasSceneTransformKeys(const std::string& path) const;
    bool canEditScenePrim(const std::string& path, bool transform) const;
#ifdef KANGENGINE_USE_USD
    Scene::USDSceneIO::LinkedStage& linkedStage();
    std::tuple<std::string, std::string, Scene::SceneViewport> captureUsd();
    void exportUsdLayer(const std::string& path);
#endif
    // Advance between frames until no work remains, then call installScene.
    std::optional<TaskProgress> advanceScene(PreparedScene& candidate,
                                             BackgroundTasks& tasks);
    void installScene(PreparedScene& candidate);

    void loadScene(const std::string& path);
    void saveScene(const std::string& path);
    void exportScene(const std::string& path);
    void bakeMotion(
        const std::string& path, const Animation::SkeletonMotion& motion,
        const std::vector<std::shared_ptr<Scene::RenderComponent>>& parts,
        const Bridge::SkeletalVisualConfig* config, double duration, bool loop);
    int sceneFrame() const;
    int sceneEndFrame() const;
    void setSceneFrame(int frame);
    Backend::Framebuffer* getShadowFbo() { return getRenderer().shadowFbo(); }

    RenderableHandle addRenderable(
        Material* material, Scene::Prim* prim,
        TransformSource transformSource = TransformSource::SceneGraph);
    RenderableHandle addSkinnedRenderable(
        Material* material, Scene::Prim* prim,
        const Scene::SkinnedMeshData& skinnedMesh,
        TransformSource transformSource = TransformSource::SceneGraph);
    void removePrim(RenderableHandle handle, Scene::Prim* prim);
    bool removePrim(Scene::Prim* prim);
    bool removePrim(const std::string& path);

    struct MeshPrimDesc {
        Material* material = nullptr;
        std::string path;
        Scene::MeshData meshData;
        glm::vec3 position = glm::vec3(0.0f);
        glm::quat orientation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        glm::vec3 scale = glm::vec3(1.0f);
        glm::vec4 color = glm::vec4(1.0f);
        bool doubleSided = false;
        bool castsShadow = true;
    };

    struct MeshPrimResult {
        Scene::Prim* prim = nullptr;
        RenderableHandle handle = InvalidHandle;
    };

    MeshPrimResult addMeshPrim(MeshPrimDesc desc);
    MeshPrimResult addSkinnedMeshPrim(Material* material,
                                      const std::string& path,
                                      Scene::SkinnedMeshData skinnedMesh,
                                      glm::vec3 position = glm::vec3(0.0f),
                                      glm::vec4 color = glm::vec4(1.0f),
                                      bool castsShadow = true);
    Animation::SkeletonMotion loadBVHMotion(const std::string& bvhPath,
                                            float scale = 1.0f,
                                            const std::string& scenePath = "");

    // Preferred renderable API. RenderableHandle identifies a renderable
    // batch/instancer; only instance transform APIs address one instance.
    void
    updateRenderableTransforms(RenderableHandle handle,
                               const std::vector<glm::mat4>& transforms,
                               const std::vector<glm::vec4>* colors = nullptr);
    bool getRenderableInstanceTransform(RenderableHandle handle,
                                        int instanceIndex,
                                        glm::mat4& outTransform) const;
    bool setRenderableInstanceTransform(RenderableHandle handle,
                                        int instanceIndex,
                                        const glm::mat4& transform);
    // std::vector -> * functions for pybind
    void updateRenderableTransforms(RenderableHandle handle,
                                    const float* transforms,
                                    const float* colors, size_t count,
                                    size_t colorCount);
    void setRenderableExternalBuffer(RenderableHandle handle,
                                     const ExternalBufferDesc& desc);
    void setRenderableColors(RenderableHandle handle,
                             const std::vector<glm::vec4>& colors);
    void setRenderableColors(RenderableHandle handle, const float* colors,
                             size_t colorCount);
    void setRenderableDoubleSided(RenderableHandle handle,
                                  bool doubleSided = true);
    void setRenderableCastsShadow(RenderableHandle handle,
                                  bool castsShadow = true);
    void setRenderableAlphaMode(RenderableHandle handle, AlphaMode mode,
                                float cutoff = 0.5f);
    void setRenderableTexture(RenderableHandle handle, Backend::Texture* tex,
                              TextureRole role);
    void setRenderableTexture(RenderableHandle handle, Backend::Texture* tex,
                              int slot = 0);
    void updateRenderableGeometry(RenderableHandle handle,
                                  const std::vector<glm::vec3>& positions,
                                  const std::vector<glm::vec3>& normals);
    void updateRenderableGeometry(RenderableHandle handle,
                                  const float* positions, const float* normals,
                                  size_t count, size_t normalCount);
    void updateRenderableSkinningMatrices(
        RenderableHandle handle, const std::vector<glm::mat4>& boneMatrices);
    void updateRenderableSkinningMatrices(RenderableHandle handle,
                                          const float* rowMajorMatrices,
                                          size_t count);

    // Debug Renderer //
    void logDebugLines(const std::string& path,
                       const std::vector<glm::vec3>& starts,
                       const std::vector<glm::vec3>& ends,
                       const std::vector<glm::vec4>& colors = {},
                       float width = 1.0f, bool hidden = false,
                       bool overlay = false);
    void logDebugAxes(const std::string& path, const glm::mat4& transform,
                      float length = 1.0f, float width = 1.0f,
                      bool hidden = false, bool overlay = false);
    void logDebugAxes(const std::string& path, const glm::vec3& origin,
                      const glm::vec3& xAxis, const glm::vec3& yAxis,
                      const glm::vec3& zAxis, float length = 1.0f,
                      float width = 1.0f, bool hidden = false,
                      bool overlay = false);
    void clearDebugLines(const std::string& path);
    void logDebugPoints(const std::string& path,
                        const std::vector<glm::vec3>& points,
                        const std::vector<glm::vec4>& colors = {},
                        float size = 6.0f, bool hidden = false,
                        bool overlay = false);
    void clearDebugPoints(const std::string& path);
    void setDebugVisible(const std::string& path, bool visible);
    void removeDebug(const std::string& path);
    void removeAllDebug();
    ///////

    // Text Renderer //
    void setWorldText(const std::string& path, const WorldTextDesc& desc);
    void setWorldTextString(const std::string& path, std::string text);
    void setWorldTextPosition(const std::string& path,
                              const glm::vec3& position);
    void setWorldTextHidden(const std::string& path, bool hidden);
    void removeWorldText(const std::string& path);
    void clearWorldText();
    void setScreenText(const std::string& path, const ScreenTextDesc& desc);
    void setScreenTextString(const std::string& path, std::string text);
    void setScreenTextPosition(const std::string& path,
                               const glm::vec2& position);
    void setScreenTextHidden(const std::string& path, bool hidden);
    void removeScreenText(const std::string& path);
    void clearScreenText();
    ///////

    void setSkybox(const std::string& path);
    void setSkybox(const std::vector<std::string>& paths);

    glm::vec2 getScreenToNDC(float x, float y);

    // 마우스 위치로부터 3D 월드 공간의 Ray 객체 생성
    Geometry::Ray getMouseRay();
    // Query undeformed CPU-addressable mesh surfaces without changing selection.
    RayPickResult raycast(const Geometry::Ray& ray) const;
    RayPickResult rayPick(const Geometry::Ray& ray) const {
        return raycast(ray);
    }
    RayPickResult pickMouse();
    const RayPickResult& getLastRayPickResult() const {
        return _interaction.lastPick();
    }

    // Coordinate Conversion Utilities
    glm::vec3 upPos(glm::vec3 pos, UpAxis from = UpAxis::Z) const;
    glm::vec3 upPos(float x, float y, float z, UpAxis from = UpAxis::Z) const;
    glm::quat upQuat(glm::quat ori, UpAxis from = UpAxis::Z) const;
    glm::quat upQuat(float w, float x, float y, float z,
                     UpAxis from = UpAxis::Z) const;
    glm::vec3 axisPos(glm::vec3 pos, UpAxis from, UpAxis to) const;
    glm::vec3 axisPos(float x, float y, float z, UpAxis from, UpAxis to) const;
    glm::quat axisQuat(glm::quat ori, UpAxis from, UpAxis to) const;
    glm::quat axisQuat(float w, float x, float y, float z, UpAxis from,
                       UpAxis to) const;

    // Debug Drawing Helpers
    // Lighting & Environment Controls
    // Local direction of emitted rays on /lights/default_directional.
    void setLightDirection(const glm::vec3& dir);
    void setLightColor(const glm::vec3& color);
    void setLightIntensity(float intensity);
    void setLightAmbient(const glm::vec3& ambient);

    // Record
    RenderImage readImage(bool flipY = true);
    void renderViews(const std::vector<std::string>& cameraPaths, int width,
                     int height, uint8_t* pixels, size_t bytes,
                     const std::vector<int>& envIds = {}, bool shadows = true,
                     bool withAlpha = false, CameraSurfaces surfaces = {},
                     CameraCudaStream cuda = {}, bool tiled = false,
                     const float* opticalPoses = nullptr,
                     bool msaa = true, bool postprocess = true);
    std::vector<uint8_t> readRgbPixels(bool flipY = true);
    std::vector<uint8_t> readRgbPixelsResized(int width, int height,
                                              bool flipY = true);
    static bool writeImagePNG(const RenderImage& image, const std::string& path);
    bool writePixelsPNG(const std::string& path, bool flipY = true);
};

} // namespace KE

#endif
