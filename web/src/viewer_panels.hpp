#pragma once

#include "engine/core/ui/editor_theme.hpp"
#include "engine/core/ui/panel_layout.hpp"
#include "engine/core/ui/sequencer_widget.hpp"
#include "engine/core/ui/scene_tree.hpp"
#include "engine/core/ui/scene_colliders.hpp"
#include "engine/core/ui/camera_view_controls.hpp"
#include "engine/core/app/interaction_controller.hpp"
#include "engine/core/app/input_controller.hpp"
#include "engine/core/ui/imgui_rhi_renderer.hpp"
#include "scene_input.hpp"
#include "scene_playback.hpp"
#include <array>

namespace KE::Web {

class PhysicsRuntime;

// Browser platform input plus ImGui panels; draw commands use the shared RHI
// renderer.
class ViewerPanels : public Panel {
  public:
    ViewerPanels(Backend::GraphicsDevice& device, Renderer& renderer,
                 SceneInput& scene, ScenePlayback& playback, Camera& camera,
                 InputController& input);
    ~ViewerPanels();
    void draw(int width, int height, float delta, float scale);
    void buildPanel() override;
    glm::vec2 screenToNdc(float x, float y) const;
    bool editorViewport() const {
        return isOpen() && _layout.getLayoutMode() == UILayoutMode::Editor;
    }
    std::optional<glm::vec2> pickPosition;
    void navigate(float seconds);
    void pointer(float x, float y, int button, bool down, int modifiers);
    void wheel(float x, float y, float dx, float dy);
    bool key(const std::string& code, bool down, int modifiers);
    void text(const char* value);
    void focus(bool focused);
    void beginState(int mode, bool paused, bool reset, bool hotkeys,
                    bool truncated);
    void addNode(std::string path, std::string type, int depth, unsigned flags,
                 const float* local, const float* world, uint64_t batch,
                 uint64_t owner, const float* properties, const char* details,
                 const char* role);
    void picked(SceneInput::Selection selection);
    void endState(const char* selected, const char* target);
    void disconnected();
    void setError(const char* error) { _error = error; }
    void setPending(bool value);
    void setLocalMode(bool value) { _local = value; }
    bool isLocal() const { return _local; }
    void setPhysics(PhysicsRuntime* physics) { _physics = physics; }
#ifdef KANGENGINE_USE_PHYSX
    void pickPhysics(const RenderPickHit& hit);
#endif
    bool forceMode() const {
        return editorViewport() && _interaction == InteractionMode::Force;
    }
    void resetLocal();
    void reloadInspector() { _editPath.clear(); }
    bool takeNewSceneRequest();
    void addAssetChoice(const char* path) { _assetChoices.emplace_back(path); }

  private:
    // Values 0..3 are sent by SceneControls._state. Disconnect is local.
    enum class ControlState {
        Disconnected = -1,
        ReadOnly,
        Available,
        Owned,
        Busy
    };

    // panelState in scene_input.js packs these groups after the two matrices.
    struct Properties {
        std::array<float, 9> material{};
        std::array<float, 4> light{};
        std::array<float, 3> camera{};
    };

    struct Node {
        std::string path, type;
        int depth;
        unsigned flags;
        glm::mat4 local, world;
        uint64_t batch, owner;
        Properties properties{};
        std::string details;
        std::string role;
        // Borrowed only for a local scene, until its hierarchy changes.
        Scene::Prim* prim = nullptr;
        int manipulation = -1;
        const char* caption() const { return role.empty() ? type.c_str() : role.c_str(); }
    };
    void command(const char* action, const std::string& path = {},
                 bool visible = true);
    bool contains(float x, float y) const;
    void selectPath(const std::string& path, int pickedShapeIdx = -1);
    void requestSelection(const std::string& path);
    EditorTheme _theme = editorThemes[brandThemeIndex];
    std::unique_ptr<Backend::Texture> _logo;
    std::unique_ptr<ImGuiRhiRenderer> _ui;
    PanelLayout _layout;
    Renderer& _renderer;
    SceneInput& _scene;
    ScenePlayback& _playback;
    Camera& _camera;
    InputController& _input;
    InputController::Pointer _pointer;
    bool _overView = false, _help = false, _screenshot = false,
         _reading = false;
    void cancelPointer();
    void togglePlayback();
    bool shortcut(char code, bool shift);
    bool physicsPreviewAvailable();
    PhysicsRuntime* _physics = nullptr;
    bool previewActive() const {
        return _scene.editor() && _scene.editor()->simulating();
    }
    bool simulating() const { return _physics || previewActive(); }
#ifdef KANGENGINE_USE_PHYSX
    void applyPreviewAction(Scene::ScenePhysicsPreview::Action action);
    glm::mat4 _dragInverse{1.f};
    float _dragDepth = 0;
    void forcePointer(glm::vec2 ndc, bool down);
#endif
    GizmoController _gizmo;
    void updateSelection();
    const Node* gizmoTarget() const;
    void drawGizmo(ImDrawList* drawList);
    void drawAssetChoices();
    std::vector<std::string> _assetChoices;
    InteractionMode _interaction = InteractionMode::Inspect;
    bool _overGizmo = false;
    std::string _target, _dragPath;
    glm::mat4 _dragWorld{1};
    ImVec2 _imageMin{}, _imageSize{};
    bool _focusInspector = false;
    int _profileStatistic = 0, _profileWindow = 120;
    bool _local = false;
    void buildMenus(SceneEditor* editor, bool& newScene);
    void buildScene();
    void collectSceneNodes(AssetScene& assets);
    void movePrim(SceneEditor& editor, const std::string& path, const std::string& parent);
    void buildParentMenu(const Node& node, SceneEditor& editor);
    bool _newScene = false;
    std::optional<uint64_t> _panelRevision;
    void buildInspector();
    void buildSimulation();
    void buildPerformance();
    void buildRendererDebug();
    void buildLighting();
    void buildViewport();
    void buildCameraView();
    void buildTimeline(SceneEditor& editor);
    bool _timeline = false;
    UI::TimelineShortcuts _frameShortcuts;
    UI::KeyTrack _transformKeys{"Transform", 0, {}};
    std::string _trackPath;
    SceneColliders _colliders;
    CameraViewControls _cameraControls;
    std::string _previewPath;
    // The renderer owns this texture until the next preview render.
    Backend::Texture* _previewTexture = nullptr;
    uint64_t _previewRevision = 0;
    glm::mat4 _previewView{1}, _previewProjection{1};
    std::unique_ptr<Backend::ImageReadback> _capture;
    Backend::GraphicsDevice& _device;
    void drawSceneRow(size_t& row);
    bool canSetVisible() const;
    void setVisible(const Node& node, bool visible);
    const char* deleteReason(const Node& node) const;
    void buildLocalInspector();
    void buildTransformEditor(const Node& node);
    void edit(const char* action, const float* values, size_t count);
    std::string _editPath;
    glm::vec3 _translation{}, _rotation{}, _scaleEdit{1};
    Properties _properties{};
    bool _decomposed = false, _showWorld = false;
    std::vector<Node> _nodes, _pendingNodes;
    Node* _selectedNode = nullptr;
    Node* _gizmoNode = nullptr;
    std::string _selected, _error;
    std::optional<std::string> _queuedSelection;
    SceneTree _tree;
    bool _canAdd = true;
    ControlState _mode = ControlState::Disconnected;
    bool _paused = false, _reset = false, _hotkeys = false, _truncated = false,
         _pending = false;
    float _scale = 0;
};

} // namespace KE::Web
