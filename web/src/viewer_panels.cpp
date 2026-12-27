#include "viewer_panels.hpp"
#ifdef KANGENGINE_USE_PHYSX
#include "physics_runtime.hpp"
#endif
#include "engine/core/ui/imgui_theme.hpp"
#include "engine/core/ui/scene_widgets.hpp"
#include "engine/core/ui/renderer_widgets.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/resource_component.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/types/camera.hpp"
#include <imgui_internal.h>
#include <emscripten.h>
#include <ImGuizmo.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace KE::Web {

namespace {

enum Modifiers { Ctrl = 1, Shift = 2, Alt = 4, Super = 8 };
constexpr int commandModifiers = Ctrl | Alt | Super;

struct TransformTrack final : UI::SequenceInterface {
    int last;
    const UI::KeyTrack& track;

    TransformTrack(int end, const UI::KeyTrack& keys) : last(end), track(keys) {}

    int GetFrameMin() const override { return 0; }
    int GetFrameMax() const override { return last; }
    int GetItemCount() const override { return 1; }
    const char* GetItemLabel(int) const override { return track.label.c_str(); }
    const UI::KeyTrack* GetKeyTrack(int) const override { return &track; }
    void Get(int, int**, int**, int*, unsigned*) override {}
};

// Bit order matches panelState in scene_input.js.
enum NodeFlag : unsigned {
    Visible = 1u << 0,
    Active = 1u << 1,
    Effective = 1u << 2,
    External = 1u << 3,
    HasMaterial = 1u << 4,
    HasLight = 1u << 5,
    Removable = 1u << 6,
    HasRender = 1u << 7,
    DoubleSided = 1u << 8,
    CastsShadow = 1u << 9,
    HasCamera = 1u << 10,
    Orthographic = 1u << 11,
    UnusedResource = 1u << 12,
};

// ScaleWindowsInViewport scales floating windows. Docking keeps a separate
// pixel size for each split next to the central node.
void scaleDockSizes(ImGuiDockNode* node, float ratio) {
    if (!node)
        return;
    node->SizeRef.x *= ratio;
    node->SizeRef.y *= ratio;
    for (auto* child : node->ChildNodes)
        scaleDockSizes(child, ratio);
}

class BrowserWindow final : public Panel {
  public:
    BrowserWindow(const char* name, std::function<void()> draw)
        : Panel(name), _draw(std::move(draw)) {}

    void buildPanel() override {
        if (EditorWidgets::beginPanel(windowName(), openPtr()))
            _draw();
        ImGui::End();
    }

  private:
    std::function<void()> _draw;
};

} // namespace

ViewerPanels::ViewerPanels(Backend::GraphicsDevice& device, Renderer& renderer,
                           SceneInput& scene, ScenePlayback& playback,
                           Camera& camera, InputController& input)
    : Panel("Scene viewer"), _renderer(renderer), _scene(scene),
      _playback(playback), _camera(camera), _input(input), _device(device) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.UserData = &_theme;
    io.ConfigFlags |=
        ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    io.BackendPlatformName = "kangengine_browser";
    _ui = std::make_unique<ImGuiRhiRenderer>(device);
    _logo = device.createTexture(getAssetPath("branding/favicon-512.png"));

    _layout.addPanel(std::make_unique<BrowserWindow>(
        PanelLayout::PANEL_VIEWPORT, [this] { buildViewport(); }));
    _layout.addPanel(std::make_unique<BrowserWindow>(PanelLayout::PANEL_SCENE,
                                                     [this] { buildScene(); }));
    _layout.addPanel(std::make_unique<BrowserWindow>(
        PanelLayout::PANEL_PERFORMANCE, [this] { buildPerformance(); }));
    _layout.addPanel(std::make_unique<BrowserWindow>(
        PanelLayout::PANEL_RENDERER_DEBUG, [this] { buildRendererDebug(); }));
    _layout.addPanel(std::make_unique<BrowserWindow>(
        PanelLayout::PANEL_INSPECTOR, [this] { buildInspector(); }));
    auto preview = std::make_unique<BrowserWindow>(
        PanelLayout::PANEL_CAMERA_VIEW, [this] { buildCameraView(); });
    preview->setOpen(false);
    _layout.addPanel(std::move(preview));
    _layout.addToolPanel("Controls", [this] { buildSimulation(); });
}

ViewerPanels::~ViewerPanels() {
    _ui.reset();
    ImGui::DestroyContext();
}

void ViewerPanels::draw(int width, int height, float delta, float scale) {
    if (_reading) {
        if (auto capture = _renderer.pollImage()) {
            const auto& image = capture->image;
            EM_ASM(
                { sceneInput.savePNG($0, $1, $2, 'viewport.png'); },
                image.pixels.data(), image.width, image.height);
            _reading = false;
        }
    }
    if (_screenshot && !_reading) {
        _reading = _renderer.requestImage().has_value();
        _screenshot = false;
    }
    if (_capture) {
        if (auto image = _capture->poll()) {
            EM_ASM(
                { sceneInput.savePNG($0, $1, $2); }, image->pixels.data(),
                image->width, image->height);
            _capture.reset();
        }
    }
    auto& io = ImGui::GetIO();
    if (_scale != scale) {
        if (_scale > 0) {
            ImGui::ScaleWindowsInViewport(
                static_cast<ImGuiViewportP*>(ImGui::GetMainViewport()),
                scale / _scale);
            if (_layout.dockSpaceId())
                scaleDockSizes(ImGui::DockBuilderGetNode(_layout.dockSpaceId()),
                               scale / _scale);
        }
        _scale = scale;
        auto& style = ImGui::GetStyle();
        style = ImGuiStyle{};
        applyBrandStyle(style);
        applyGizmoColors(_theme);
        style.ScaleAllSizes(scale);
        _ui->invalidateFontAtlas();
        if (!loadPanelFonts(*io.Fonts, _theme, panelFontSize * scale, 1.f))
            throw std::runtime_error("Could not build the UI font atlas");
    }
    // Use framebuffer pixels throughout input and clipping, including HiDPI.
    io.DisplaySize = ImVec2(float(width), float(height));
    io.DisplayFramebufferScale = ImVec2(1, 1);
    io.DeltaTime = delta > 0 ? std::min(delta, 0.1f) : 1.0f / 60;
    _imageMin = {};
    _imageSize = io.DisplaySize;
    _ui->newFrame();
    ImGui::NewFrame();
    _overView = _overGizmo = false;
    if (isOpen()) {
        ImGuizmo::BeginFrame();
        buildPanel();
        if (!_assetChoices.empty())
            drawAssetChoices();
        else if (!editorViewport())
            drawGizmo(nullptr);
        RendererWidgets::shortcutHelp(
            _help, _input.keyboardEnabled,
            _playback.loaded() ||
                (_timeline && _scene.editor() && !simulating()),
            _physics || (_mode == ControlState::Owned && _hotkeys) ||
                physicsPreviewAvailable(),
            simulating(), false);
    }
    ImGui::Render();
    _ui->render(ImGui::GetDrawData());
}

void ViewerPanels::drawAssetChoices() {
    const auto size = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowPos({size.x / 2, size.y / 2}, ImGuiCond_Always,
                            {0.5f, 0.5f});
    ImGui::SetNextWindowSize(
        {std::min(size.x, 420 * _scale), std::min(size.y, 270 * _scale)});
    if (!ImGui::IsPopupOpen("Choose a model"))
        ImGui::OpenPopup("Choose a model");
    if (!ImGui::BeginPopupModal("Choose a model", nullptr,
                                ImGuiWindowFlags_NoSavedSettings))
        return;
    int chosen = -1;
    ImGui::BeginChild("Models", {0, -ImGui::GetFrameHeightWithSpacing()},
                      ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_HorizontalScrollbar);
    for (size_t i = 0; i < _assetChoices.size(); ++i) {
        ImGui::PushID(int(i));
        if (ImGui::Selectable(_assetChoices[i].c_str()))
            chosen = int(i);
        ImGui::PopID();
    }
    ImGui::EndChild();
    if (ImGui::Button("Cancel") || chosen >= 0) {
        ImGui::CloseCurrentPopup();
        _assetChoices.clear();
        EM_ASM({ sceneInput.selectModel($0); }, chosen);
    }
    ImGui::EndPopup();
}

// Selection and gizmo ownership can differ. Resolve both once per selection
// or replacement of the row storage, including a fresh server response.
void ViewerPanels::updateSelection() {
    const auto find = [&](const std::string& path) -> Node* {
        if (!path.empty())
            for (auto& node : _nodes)
                if (node.path == path)
                    return &node;
        return nullptr;
    };
    _selectedNode = find(_selected);
    _gizmoNode = nullptr;
    if (!_selectedNode || SceneTree::isResource(_selected))
        return;
    if (!_local) {
        _gizmoNode = _target == _selected ? _selectedNode : find(_target);
    } else if (auto* prim = _selectedNode->prim) {
        if (_physics || !Scene::isManipulatablePrim(prim) || !prim->isActiveInHierarchy())
            return;
        auto* target = prim->resolveManipulationTarget();
        if (Scene::isManipulatablePrim(target))
            _gizmoNode = target == prim ? _selectedNode : find(target->getPath());
    } else if (!_selectedNode->batch) {
        _gizmoNode = _selectedNode;
    }
}

const ViewerPanels::Node* ViewerPanels::gizmoTarget() const {
    if (!_gizmoNode || simulating() || (!_local && _mode != ControlState::Owned) ||
        !(_gizmoNode->flags & NodeFlag::Effective) || (_gizmoNode->flags & NodeFlag::External))
        return nullptr;
    return _gizmoNode;
}

void ViewerPanels::drawGizmo(ImDrawList* drawList) {
    const auto* target = gizmoTarget();
    if (!target || _imageSize.x <= 0 || _imageSize.y <= 0) {
        ImGuizmo::Enable(false);
        _dragPath.clear();
        return;
    }
    const auto& path = target->path;

    // Keep the drag independent of delayed server echoes. Cancel on target
    // change.
    if (_dragPath != path)
        ImGuizmo::Enable(false);
    _dragPath = path;
    ImGuizmo::Enable(_interaction == InteractionMode::Edit);
    if (_interaction != InteractionMode::Edit || _overView)
        return;
    if (!_gizmo.isUsing())
        _dragWorld = target->prim ? target->prim->computeWorldMatrix() : target->world;
    if (_gizmo.manipulateTransform(_camera, _dragWorld, _imageMin.x,
                                   _imageMin.y, _imageSize.x, _imageSize.y,
                                   drawList)) {
        if (_local)
            _scene.editTransform(path, _dragWorld);
        else
            edit("gizmo", &_dragWorld[0][0], 16);
        _editPath.clear();
    }
    _overGizmo = _gizmo.isUsing() || _gizmo.isOver();
    // A press can arrive before the first frame that hovers a handle.
    if (_gizmo.isUsing() && !_pointer.rightButton &&
        _pointer.action != InputController::Action::None)
        _pointer.begin(InputController::Action::Gizmo);
}

void ViewerPanels::command(const char* action, const std::string& path,
                           bool visible) {
    EM_ASM(
        { sceneInput.command(UTF8ToString($0), UTF8ToString($1), !!$2); },
        action, path.c_str(), visible);
}

void ViewerPanels::resetLocal() {
    cancelPointer();
    _nodes.clear();
    _previewPath.clear();
    _trackPath.clear();
    selectPath("");
    _error.clear();
    _panelRevision.reset();
    _truncated = false;
    _editPath.clear();
    _tree = {};
    _interaction = InteractionMode::Inspect;
    _dragPath.clear();
}

bool ViewerPanels::takeNewSceneRequest() {
    const bool requested = _newScene;
    _newScene = false;
    return requested;
}

void ViewerPanels::collectSceneNodes(AssetScene& assets) {
    _truncated = false;
    auto append = [&](auto& self, Scene::Prim* prim, int depth, bool parentVisible) -> void {
        if (_nodes.size() == SceneEditor::maxItems ||
            depth >= SceneEditor::maxDepth) {
            _truncated = true;
            return;
        }
        const bool visible = parentVisible && prim->isVisible() && prim->isActive();
        const auto& path = prim->getPath();
        const bool mirror = SceneTree::isResource(path);
        const bool removable = path != "/camera" && !mirror;
        unsigned flags = 0;
        if (prim->isVisible())
            flags |= NodeFlag::Visible;
        if (prim->isActive())
            flags |= NodeFlag::Active;
        if (visible)
            flags |= NodeFlag::Effective;
        if (removable)
            flags |= NodeFlag::Removable;
        // Read changing poses and properties only for the inspected object.
        Node node{path, SceneWidgets::primTypeLabel(prim->getType()), depth,
                  flags, glm::mat4(1), glm::mat4(1), 0, 0};
        node.prim = prim;
        node.role = SceneWidgets::sceneRole(*prim);
        node.manipulation = static_cast<int>(prim->getManipulationPolicy());
        if (auto resource = prim->getResourceComponent()) {
            const auto count =
                assets.resources.usageCount(resource->handle());
            if (!count)
                node.flags |= NodeFlag::UnusedResource;
            node.details = "Usage: " + std::to_string(count);
        }
        if (prim->hasCameraComponent())
            node.flags |= NodeFlag::HasCamera;
        if (prim->hasLightComponent())
            node.flags |= NodeFlag::HasLight;
        _nodes.push_back(std::move(node));
        prim->forEachChild([&](Scene::Prim& child) {
            self(self, &child, depth + 1, visible);
        });
    };
    // Diagnostic mirrors must not displace authored objects or exhaust the Add
    // budget.
    auto* root = assets.scene.getRootPrim();
    const bool visible = root->isActive() && root->isVisible();
    root->forEachChild([&](Scene::Prim& prim) {
        if (prim.getPath() != "/.Resources")
            append(append, &prim, 0, visible);
    });
    _canAdd = _nodes.size() < SceneEditor::maxItems;
    if (auto* resources = root->getChild(".Resources"))
        append(append, resources, 0, visible);
    EM_ASM(
        {
            viewer.objects = $0;
            viewer.batches = 0;
        },
        _scene.objectCount());
}

void ViewerPanels::buildMenus(SceneEditor* editor, bool& newScene) {
    if (_local && ImGui::BeginMenu("File")) {
        if (ImGui::MenuItem("Open files..."))
            EM_ASM({ sceneInput.chooseFiles(false); });
        if (ImGui::MenuItem("Open folder..."))
            EM_ASM({ sceneInput.chooseFiles(true); });
        if (!_physics)
            newScene = ImGui::MenuItem("New scene...");
        if (editor && ImGui::MenuItem("Save scene...", nullptr, false,
                                      !editor->simulating())) {
            try {
                const auto bytes = editor->save(
                    {_camera.getCameraPos(), _camera.getTargetPos(),
                     _camera.getFarPlane() / 100.f, _camera.getFoV(),
                     _camera.getNearPlane(), _camera.getFarPlane()});
                EM_ASM(
                    { sceneInput.saveEditor($0, $1); }, bytes.data(),
                    bytes.size());
            } catch (const std::exception& error) {
                EM_ASM(
                    {
                        viewer.showStatus(UTF8ToString($0), true);
                    },
                    error.what());
            }
        }
        ImGui::EndMenu();
    }
    if (editor) {
        if (const char* kind =
                SceneWidgets::addMenu(_canAdd && !editor->simulating(), true)) {
            auto* added = editor->create(kind, _camera.getTargetPos(),
                                         _camera.getInvViewMatrix());
            if (added->hasCameraComponent())
                _previewPath = added->getPath();
            _tree.clearFilter();
            selectPath(added->getPath());
        }
    } else if (!_local) {
        if (const char* kind = SceneWidgets::addMenu(
                _mode == ControlState::Owned && !_pending)) {
            _tree.clearFilter();
            if (SceneTree::isResource(_selected))
                selectPath("");
            command("add", kind);
        }
    }
    _layout.viewMenu();
    if (editor && ImGui::MenuItem("Timeline", nullptr, &_timeline) &&
        !_timeline)
        editor->playing = false;
    if (ImGui::BeginMenu("Help")) {
        ImGui::MenuItem("Keyboard & Mouse Help", "?", &_help);
        if (_physics)
            ImGui::TextUnformatted("Shift + drag to pull a body.");
        if (_local)
            ImGui::TextUnformatted(
                _physics
                    ? "Open MJCF or URDF with its meshes."
                    : "Drop a model and its dependencies or use File.");
        ImGui::EndMenu();
    }
}

void ViewerPanels::buildPanel() {
    auto* editor = _scene.editor();
    auto* assets = editor ? &editor->assets : nullptr;
#ifdef KANGENGINE_USE_PHYSX
    if (_physics && _physics->hasRobot())
        assets = &_physics->assets();
#endif
    // Timeline and physics poses change independently of the hierarchy.
    // Imported scenes and visibility edits explicitly invalidate the rows.
    const auto revision = assets ? assets->scene.getRootPrim()->structureVersion()
                                 : _physics ? _scene.objectCount() : _scene.revision();
    if (_local && _panelRevision != revision) {
        _panelRevision = revision;
        _nodes.clear();
        if (assets) {
            collectSceneNodes(*assets);
        } else {
            const size_t count = _scene.objectCount() + _scene.batchCount();
            _truncated = count > SceneEditor::maxItems;
            _nodes.reserve(std::min(SceneEditor::maxItems, count));
            _scene.visitLocalRows(
                SceneEditor::maxItems, [&](const SceneInput::LocalRow& row) {
                    unsigned flags = NodeFlag::Active;
                    if (row.visible)
                        flags |= NodeFlag::Visible | NodeFlag::Effective;
                    if (row.batch && !row.skinned)
                        flags |= NodeFlag::External;
                    _nodes.push_back(
                        {row.path, row.skinned ? "Skinned" : "Mesh", 0, flags,
                         row.world, row.world, row.batch, row.owner});
#ifdef KANGENGINE_USE_PHYSX
                    if (_physics) {
                        auto& node = _nodes.back();
                        node.prim = _physics->assets().scene.getPrimAtPath(row.path);
                        if (node.prim)
                            node.manipulation = static_cast<int>(node.prim->getManipulationPolicy());
                    }
#endif
                });
        }
        updateSelection();
    }
    // DockSpace updates tab selection before the panel windows are drawn.
    // Queue the tab directly so a scene click cannot take focus back first.
    if (_focusInspector && _layout.isPanelOpen(PanelLayout::PANEL_INSPECTOR)) {
        auto* inspector = ImGui::FindWindowByName(PanelLayout::PANEL_INSPECTOR);
        if (inspector && inspector->DockNode && inspector->DockNode->TabBar)
            inspector->DockNode->TabBar->NextSelectedTabId = inspector->TabId;
        else
            ImGui::SetWindowFocus(PanelLayout::PANEL_INSPECTOR);
    }
    _focusInspector = false;
    _layout.setStandaloneLeftTool("Controls", _physics || _playback.loaded() || !_local);
    _layout.beginDockSpace(_scale);
    bool newScene = false;
    if (EditorWidgets::beginToolbar(_theme.brand)) {
        if (EditorWidgets::beginApplicationMenu(_ui->textureId(_logo.get()))) {
            buildMenus(editor, newScene);
            ImGui::EndPopup();
        }
        if (!editorViewport() && gizmoTarget())
            _interaction =
                RendererWidgets::transformMenuBar(_interaction, _gizmo);
        const bool controlled = !_local && _mode == ControlState::Owned;
        const bool previewAvailable = physicsPreviewAvailable();
        _layout.layoutButtons([&](float right) {
            auto* gap = &_layout.toolbarGaps.playback;
            using Action = Scene::ScenePhysicsPreview::Action;
            if (controlled) {
                ImGui::BeginDisabled(_pending);
                const auto action =
                    SceneWidgets::physicsControls(right, !_paused, _reset, nullptr, gap);
                ImGui::EndDisabled();
                if (action == Action::Toggle)
                    command(_paused ? "resume" : "pause");
                else if (action == Action::Step)
                    command(_paused ? "step" : "pause_step");
                else if (action == Action::Reset || action == Action::Stop)
                    command(action == Action::Stop ? "reset" : "restart");
            }
#ifdef KANGENGINE_USE_PHYSX
            else if (_physics) {
                const auto action = SceneWidgets::physicsControls(
                    right, !_physics->paused(), true, nullptr, gap);
                if (action == Action::Toggle)
                    _physics->togglePause();
                else if (action == Action::Step)
                    _physics->step();
                else if (action == Action::Reset || action == Action::Stop)
                    _physics->reset(action == Action::Stop);
            } else if (previewAvailable) {
                auto& preview = editor->physics;
                if (auto action = SceneWidgets::physicsControls(
                        right, preview.running(), preview.active(),
                        preview.error().c_str(), gap))
                    applyPreviewAction(*action);
            }
#endif
        }, true, controlled || _physics || previewAvailable);
        ImGui::EndMainMenuBar();
    }
    if (newScene)
        ImGui::OpenPopup("New scene");
    if (ImGui::BeginPopupModal("New scene", nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted("Replace this scene and discard local edits?");
        if (ImGui::Button("Cancel"))
            ImGui::CloseCurrentPopup();
        ImGui::SameLine();
        if (ImGui::Button("New scene")) {
            _newScene = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    if (editorViewport())
        _imageSize = {};
    _layout.render();
    const auto deletion = _tree.confirmDelete();
    if (!deletion.empty()) {
        const auto node =
            std::find_if(_nodes.begin(), _nodes.end(), [&](const Node& item) {
                return item.path == deletion;
            });
        if (node != _nodes.end() && !deleteReason(*node)) {
            if (editor) {
                if (editor->remove(deletion)) {
                    // Rows borrow prims, including all descendants of the deleted item.
                    _nodes.clear();
                    _panelRevision.reset();
                    if (_selected == deletion || _selected.rfind(deletion + "/", 0) == 0)
                        selectPath("");
                    else
                        updateSelection();
                }
            } else
                command("delete", deletion);
        }
    }
    if (editor && _timeline && !simulating())
        buildTimeline(*editor);
}

void ViewerPanels::buildTimeline(SceneEditor& editor) {
    ImGui::SetNextWindowPos({12 * _scale, 58 * _scale}, ImGuiCond_FirstUseEver);
    if (EditorWidgets::beginPanel("Timeline", &_timeline,
                                  ImGuiWindowFlags_AlwaysAutoResize)) {
        auto* prim = _selectedNode ? _selectedNode->prim : nullptr;
        const auto* keys = editor.track(prim);
        auto seek = [&](int frame) {
            editor.playing = false;
            editor.seek(frame);
            reloadInspector();
        };
        // Space is dispatched by the browser input adapter, including when
        // a playback panel is collapsed. Only the timeline owns frame keys.
        if (auto frame =
                _frameShortcuts.read(editor.frame, editor.endFrame, true))
            seek(*frame);
        const auto action =
            UI::playbackButtons(editor.playing, editor.loop, 0, true);
        if (action == UI::PlaybackAction::Toggle)
            togglePlayback();
        else if (action == UI::PlaybackAction::Step)
            seek(editor.frame + 1);
        else if (action == UI::PlaybackAction::Reset)
            seek(0);

        int index = editor.frame;
        ImGui::SetNextItemWidth(70 * _scale);
        if (ImGui::InputInt("Frame", &index, 0, 0,
                            ImGuiInputTextFlags_EnterReturnsTrue))
            seek(index);
        ImGui::SameLine();
        ImGui::Text("/ %d    %.3f s at %d Hz", editor.endFrame,
                    editor.frame / float(SceneEditor::fps), SceneEditor::fps);
        ImGui::SetNextItemWidth(120 * _scale);
        if (ImGui::DragInt("End", &editor.endFrame, 1, 1,
                           SceneEditor::lastFrame, "%d",
                           ImGuiSliderFlags_AlwaysClamp) &&
            editor.frame > editor.endFrame)
            seek(editor.endFrame);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(90 * _scale);
        ImGui::DragFloat("Speed", &editor.speed, 0.01f, 0.1f, 4, "%.2fx",
                         ImGuiSliderFlags_AlwaysClamp);
        ImGui::BeginDisabled(!prim || editor.playing);
        if (ImGui::Button("Set key")) {
            _error = editor.key(*prim)
                         ? ""
                         : "Cannot key a singular or sheared transform.";
            keys = editor.track(prim);
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(!keys || !keys->count(editor.frame));
        if (ImGui::Button("Remove key")) {
            editor.eraseKey(*prim);
            reloadInspector();
            keys = editor.track(prim);
        }
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        ImGui::SameLine();
        const size_t count = keys ? keys->size() : 0;
        ImGui::Text("%zu keys", count);

        // Key edits above insert, overwrite or erase one frame. Overwriting
        // a pose leaves its marker unchanged. Scene replacement clears the path.
        auto& intervals = _transformKeys.intervals;
        if (_trackPath != _selected || intervals.size() != count) {
            _trackPath = _selected;
            intervals.clear();
            if (keys) {
                intervals.reserve(count);
                for (const auto& key : *keys)
                    intervals.push_back({key.first, key.first});
            }
        }
        _transformKeys.color = ImGui::GetColorU32(ImGuiCol_CheckMark);
        TransformTrack track(editor.endFrame, _transformKeys);
        UI::SequencerConfig config;
        config.fitToContent = true;
        config.legendWidth = int(85 * _scale);
        config.itemHeight = int(ImGui::GetFrameHeight());
        config.minTickSpacing = 70 * _scale;
        config.cursorWidth *= _scale;
        int first = 0;
        index = editor.frame;
        if (ImGui::BeginChild("Ruler", {390 * _scale, 2.f * config.itemHeight +
                                                          18 * _scale})) {
            if (UI::sequencer(&track, &index, nullptr, nullptr, &first,
                              UI::SequencerChangeFrame, config))
                seek(index);
        }
        ImGui::EndChild();
        if (keys) {
            if (ImGui::BeginCombo("Keys", "Jump to frame")) {
                for (const auto& [frame, pose] : *keys) {
                    if (ImGui::Selectable(std::to_string(frame).c_str(),
                                          frame == editor.frame)) {
                        editor.endFrame = std::max(editor.endFrame, frame);
                        seek(frame);
                    }
                }
                ImGui::EndCombo();
            }
        } else
            ImGui::TextDisabled("Select a Prim and set a local transform key.");
    }
    ImGui::End();
    if (!_timeline)
        editor.playing = false;
}

void ViewerPanels::buildSimulation() {
#ifdef KANGENGINE_USE_PHYSX
    if (_physics)
        _physics->drawPanel(_selected);
#endif
    if (_playback.loaded() &&
        EditorWidgets::disclosure(_playback.isFbx() ? "FBX animation" : "Recorded motion",
                                  "", true)) {
        const auto action =
            UI::playbackButtons(_playback.playing, _playback.loop, 0, true);
        if (action == UI::PlaybackAction::Toggle) {
            togglePlayback();
        } else if (action != UI::PlaybackAction::None) {
            _playback.playing = false;
            _playback.seek(
                action == UI::PlaybackAction::Step
                    ? std::min(_playback.frame() + 1, _playback.count() - 1)
                    : 0);
        }
        int frame = int(_playback.frame());
        ImGui::SetNextItemWidth(-1);
        if (ImGui::SliderInt("##frame", &frame, 0, int(_playback.count() - 1),
                             "Frame %d")) {
            _playback.playing = false;
            _playback.seek(size_t(frame));
        }
        ImGui::Text("%.2f / %.2f s (%.0f Hz)",
                    _playback.frame() / _playback.fps(),
                    _playback.count() / _playback.fps(), _playback.fps());
        ImGui::SliderFloat(EditorWidgets::fieldId("##Speed"), &_playback.speed, 0.1f, 4, "%.2fx",
                           ImGuiSliderFlags_AlwaysClamp);
    }
    if (!_local &&
        EditorWidgets::disclosure("Simulation", "", true)) {
        if (_mode == ControlState::Disconnected)
            ImGui::TextUnformatted("No server control session");
        else if (_mode == ControlState::ReadOnly)
            ImGui::TextUnformatted("Read-only: controls disabled by App");
        else if (_mode == ControlState::Busy)
            ImGui::TextUnformatted("Another viewer has control");
        else
            ImGui::TextUnformatted(_paused ? "Paused" : "Running");
        ImGui::BeginDisabled(_pending || (_mode != ControlState::Available &&
                                          _mode != ControlState::Owned));
        if (_mode == ControlState::Owned) {
            if (EditorWidgets::button("Release control"))
                command("release");
        } else if (EditorWidgets::button("Take control", "primary"))
            command("claim");
        ImGui::EndDisabled();
    }
    if (!_error.empty())
        ImGui::TextWrapped("%s", _error.c_str());
}

void ViewerPanels::buildViewport() {
    ImVec2 contentMin, contentSize;
    RendererWidgets::viewport(_renderer.presentedTexture(), true, contentMin,
                              contentSize, _imageMin, _imageSize);
    auto* editor = _scene.editor();
    auto* root = editor ? editor->assets.scene.getRootPrim() : nullptr;
    PhysicsWorld* world = nullptr;
#ifdef KANGENGINE_USE_PHYSX
    if (_physics)
        _physics->drawInspection(
            _colliders, _camera.getProjMatrix() * _camera.getViewMatrix(),
            _imageMin, _imageSize, _selectedNode ? _selectedNode->prim : nullptr);
    else if (editor)
        world = editor->physics.world();
#endif
    if (root && !_physics)
        SceneWidgets::drawColliders(_colliders, *root,
                                    _selectedNode ? _selectedNode->prim : nullptr,
                                    _camera.getProjMatrix() *
                                        _camera.getViewMatrix(),
                                    _imageMin, _imageSize, world);

    // Keep the tools accessible below floating playback and simulation
    // controls.
    ImVec2 origin = _imageMin;
    ImVec2 size = _imageSize;
    const auto* controls = ImGui::FindWindowByName("Controls");
    if (controls && controls->WasActive && !controls->DockIsActive) {
        const auto rect = controls->Rect();
        const float left = origin.x + ImGui::GetStyle().ItemSpacing.x;
        if (rect.Min.x <= left && left < rect.Max.x && rect.Min.y <= origin.y &&
            origin.y < rect.Max.y) {
            size.y -= rect.Max.y - origin.y;
            origin.y = rect.Max.y;
        }
    }
    RendererWidgets::ViewportTools tools{
        true, !simulating() && (_local || _mode == ControlState::Owned), simulating()};
    if (_physics)
        tools.editRestriction = "PhysX controls poses. Pause to edit a body or apply a joint pose.";
    else if (!_local)
        tools.editRestriction = _mode == ControlState::Available
            ? "Choose Take control in the Controls panel to edit transforms."
            : "Editing requires control of the live App.";
    _interaction = RendererWidgets::viewportToolbox(origin, size, _interaction, _gizmo, tools);
    if (_physics || (root && !_colliders.bodies(*root).empty()))
        RendererWidgets::viewMenu(origin, size, true, &_colliders);
    _overView =
        RendererWidgets::viewGizmo(_camera, _imageMin, _imageSize, _scale);
    // ImGuizmo hit-tests the window that owns its draw list, like the native
    // viewport.
    if (_assetChoices.empty())
        drawGizmo(ImGui::GetWindowDrawList());
}

void ViewerPanels::buildCameraView() {
    auto* editor = _scene.editor();
    if (!editor) {
        ImGui::TextWrapped(
            "Open a static model or create a new scene to preview a camera.");
        return;
    }
    auto* prim = editor->find(_previewPath);
    if (!prim || !prim->hasCameraComponent())
        _previewPath = "/camera";
    ImGui::SetNextItemWidth(
        std::min(240 * _scale, ImGui::GetContentRegionAvail().x * 0.4f));
    if (ImGui::BeginCombo("Camera", _previewPath.c_str())) {
        for (const auto& node : _nodes)
            if ((node.flags & NodeFlag::HasCamera) &&
                ImGui::Selectable(node.path.c_str(), _previewPath == node.path))
                _previewPath = node.path;
        ImGui::EndCombo();
    }
    const bool save = _cameraControls.draw(bool(_capture));
    prim = editor->find(_previewPath);
    if (!prim || !prim->hasCameraComponent())
        return;
    const auto world = prim->computeWorldMatrix();
    if (std::abs(glm::determinant(world)) < 1e-8f) {
        ImGui::TextDisabled("Camera transform is singular");
        return;
    }
    ImVec2 origin, size;
    _cameraControls.fit(origin, size);
    if (size.x < 2 || size.y < 2)
        return;
    Camera camera;
    const auto lens = prim->getCameraComponent()->projection();
    auto render = [&](ImVec2 extent) {
        const float aspect = _cameraControls.aspect();
        camera.setSceneView(world, lens, aspect > 0 ? aspect : extent.x / extent.y);
        const auto view = camera.getViewMatrix();
        const auto projection = camera.getProjMatrix();
        const int width = int(extent.x), height = int(extent.y);
        if (_previewTexture && _previewRevision == _scene.revision() &&
            _previewTexture->getWidth() == width &&
            _previewTexture->getHeight() == height && view == _previewView &&
            projection == _previewProjection)
            return _previewTexture;

        _previewTexture = _renderer.renderCameraPreview(
            camera, _camera.getUpAxis(), width, height, true);
        _previewView = view;
        _previewProjection = projection;
        _previewRevision = _scene.revision();
        return _previewTexture;
    };
    if (save) {
        const auto resolution = _cameraControls.captureSize(size);
        if (resolution.x > 4096 || resolution.y > 4096 ||
            resolution.x * resolution.y > 3840 * 2160) {
            EM_ASM({
                viewer.showStatus('Capture exceeds 4K pixel budget', true);
            });
        } else {
            auto* texture = render(resolution);
            _capture = _device.createImageReadback();
            if (!_capture->request(texture, 1, true))
                _capture.reset();
        }
    }
    ImGui::SetCursorScreenPos(origin);
    ImGui::Image(_ui->textureId(render(size)), size);
}

void ViewerPanels::buildPerformance() {
    ImGui::Text("Displayed FPS: %.2f", ImGui::GetIO().Framerate);
    ImGui::Text("%zu objects, %zu batches", _scene.objectCount(),
                _scene.batchCount());
    RendererWidgets::performance(
        _renderer, _profileStatistic, _profileWindow,
        [this] {
            const auto frame = _renderer.latestFrameProfile();
            for (const auto& sample : frame->samples) {
                if (sample.path == "frame" && sample.durationMs) {
                    ImGui::Text("CPU frame: %.3f ms", *sample.durationMs);
                    break;
                }
            }
        },
        {});
}

void ViewerPanels::buildRendererDebug() {
    ImGui::BeginGroup();
    RendererWidgets::debug(
        _renderer, true, nullptr,
        [this] {
            ImGui::SeparatorText("Interaction");
            if (_physics)
                ImGui::TextWrapped("Shift + drag a body to pull.");
            else {
                bool editing = _interaction == InteractionMode::Edit;
                ImGui::BeginDisabled(previewActive() || (!_local && _mode != ControlState::Owned));
                if (EditorWidgets::option("Edit transform", &editing))
                    _interaction = editing ? InteractionMode::Edit
                                           : InteractionMode::Inspect;
                ImGui::EndDisabled();
            }
            RendererWidgets::cameraMoveSpeed(_input.moveSpeed);
        },
        [this] {
            if (_local)
                buildLighting();
        });
    ImGui::EndGroup();
    if (ImGui::IsItemEdited() || ImGui::IsItemActive() ||
        ImGui::IsItemDeactivated())
        _previewRevision = 0;
}

void ViewerPanels::buildScene() {
    // The server includes the root in snapshots. Both panels start at its
    // children.
    size_t row = !_nodes.empty() && _nodes.front().path == "/" ? 1 : 0;
    const char* notice =
        _truncated ? "Showing the first 200 prims (up to 16 levels)."
        : row == _nodes.size() ? "No scene objects are available."
                               : nullptr;
    auto* editor = _scene.editor();
    const bool movable = editor && !editor->simulating();
    if (_tree.begin(notice, movable, _theme.brand)) {
        _tree.revealSelection(_selected);
        while (row < _nodes.size())
            drawSceneRow(row);
        ImGui::EndTable();
    }
    auto [source, parent] = _tree.takeMove();
    if (!source.empty() && movable)
        movePrim(*editor, source, parent);
}

void ViewerPanels::movePrim(SceneEditor& editor, const std::string& path,
                            const std::string& parent) {
    auto* prim = editor.find(path);
    if (!editor.move(path, parent)) {
        _error = "Choose a group and check the name, parent scale and 16-level limit.";
        return;
    }
    if (_previewPath == path || _previewPath.rfind(path + "/", 0) == 0)
        _previewPath = prim->getPath() + _previewPath.substr(path.size());
    _tree.revealParent(parent);
    selectPath(prim->getPath());
}

void ViewerPanels::buildParentMenu(const Node& node, SceneEditor& editor) {
    if (editor.track(node.prim)) {
        ImGui::TextDisabled("Remove keys to change parent.");
        return;
    }
    const auto slash = node.path.rfind('/');
    const auto current = slash == 0 ? "/" : node.path.substr(0, slash);
    if (!ImGui::BeginCombo(EditorWidgets::fieldId("##Parent"), current.c_str()))
        return;
    const auto option = [&](const std::string& path) {
        if (path == node.path || path.rfind(node.path + "/", 0) == 0)
            return;
        if (!ImGui::Selectable(path.c_str(), path == current) ||
            path == current)
            return;
        movePrim(editor, node.path, path);
    };
    option("/");
    for (const auto& candidate : _nodes)
        if (candidate.type == "Xform" && !SceneTree::isResource(candidate.path))
            option(candidate.path);
    ImGui::EndCombo();
}

void ViewerPanels::buildInspector() {
    const auto* found = _selectedNode;
    if (!found) {
        EditorWidgets::heading("No selection", EditorTheme::sectionScale);
        ImGui::TextWrapped("Select an object in the viewport or Scene Graph to inspect it.");
    } else {
        const auto& path = found->path;
        const auto slash = path.rfind('/');
        const char* label = path.c_str() + (slash + 1);
        const bool resource = SceneTree::isResource(path);
        SceneWidgets::inspectorHeader(label, path.c_str(), found->caption(), resource);
        const auto details = [&] {
            const auto parent = slash == 0 ? "/" : path.substr(0, slash);
            const bool renderable = (_local && found->type == "Mesh") || found->batch ||
                                    (found->flags & NodeFlag::HasRender);
            SceneWidgets::primSummary(label, path.c_str(), found->type.c_str(),
                                      found->flags & NodeFlag::External, parent.c_str(),
                                      renderable ? "Yes" : "No");
            if (!found->details.empty()) {
                EditorWidgets::section("Resources and components");
                ImGui::TextWrapped("%s", found->details.c_str());
            }
        };
        if (resource) {
            details();
            return;
        }
        bool editingBody = false;
#ifdef KANGENGINE_USE_PHYSX
        if (_physics)
            editingBody = _physics->drawBodyEditor(path);
#endif
        if (!editingBody)
            buildTransformEditor(*found);
        if (EditorWidgets::disclosure("State", "", true)) {
            bool active = found->flags & NodeFlag::Active;
            SceneWidgets::activeOption(active, false);
            bool visible = found->flags & NodeFlag::Visible;
            ImGui::BeginDisabled(!canSetVisible());
            if (SceneWidgets::visibleOption(visible))
                setVisible(*found, visible);
            ImGui::EndDisabled();
            if (found->manipulation >= 0) {
                int policy = found->manipulation;
                SceneWidgets::manipulationOption(policy, false);
            }
        }
#ifdef KANGENGINE_USE_PHYSX
        if (_physics && found->prim)
            _physics->drawInspector(*found->prim, _colliders);
#endif
        if (EditorWidgets::disclosure("Object details"))
            details();
        if ((found->flags & NodeFlag::HasRender) &&
            EditorWidgets::disclosure("Rendering", "", true)) {
            ImGui::BeginDisabled(_mode != ControlState::Owned || _pending ||
                                 (found->flags & NodeFlag::External));
            bool twoSided = found->flags & NodeFlag::DoubleSided,
                 shadow = found->flags & NodeFlag::CastsShadow;
            if (EditorWidgets::option("Double sided", &twoSided))
                command("double_sided", found->path, twoSided);
            if (EditorWidgets::option("Casts shadow", &shadow))
                command("casts_shadow", found->path, shadow);
            ImGui::EndDisabled();
        }
        auto* editor = _scene.editor();
        if (editor && !editor->simulating() &&
            (found->flags & NodeFlag::Removable))
            buildParentMenu(*found, *editor);
        if (editor && !_error.empty())
            ImGui::TextWrapped("%s", _error.c_str());
        if (!deleteReason(*found) && EditorWidgets::button("Delete...", "quiet"))
            _tree.requestDelete(found->path);
    }
    if (_local && !SceneTree::isResource(_selected))
        buildLocalInspector();
    if (auto* editor = _scene.editor()) {
        if (auto* prim = found ? found->prim : nullptr) {
            PhysicsWorld* world = nullptr;
#ifdef KANGENGINE_USE_PHYSX
            world = editor->physics.world();
#endif
            SceneWidgets::inspectSceneBody(_colliders, *prim, world);
            SceneWidgets::runtimeDetails(*prim);
            SceneWidgets::physicsSummary(
                *prim, editorViewport() ? &_colliders.showSelected : nullptr,
                _colliders.pickedShapeIdx, editor->simulating());
        }
    }
}

const char* ViewerPanels::deleteReason(const Node& node) const {
    if (simulating())
        return "Stop physics before editing the scene.";
    if (_scene.editor())
        return (node.flags & NodeFlag::Removable)
                   ? nullptr
                   : "This item is managed by the editor.";
    if (_local)
        return "This scene does not support deletion.";
    if (_mode != ControlState::Owned)
        return "Take control before deleting.";
    if (!(node.flags & NodeFlag::Removable))
        return "Only childless browser-created cameras and lights can be "
               "deleted.";
    if (_pending || _selected != node.path)
        return "Select this item and wait for the server.";
    return nullptr;
}

bool ViewerPanels::canSetVisible() const {
    return _local ? !previewActive() : !_pending && _mode == ControlState::Owned;
}

void ViewerPanels::setVisible(const Node& node, bool visible) {
    if (_local)
        _panelRevision.reset();
#ifdef KANGENGINE_USE_PHYSX
    if (_physics && _physics->hasRobot() && node.prim) {
        _physics->setVisible(*node.prim, visible);
        return;
    }
#endif
    if (_local)
        _scene.editVisibility(node.path, visible);
    else
        command("visibility", node.path, visible);
}

void ViewerPanels::drawSceneRow(size_t& row) {
    const auto& node = _nodes[row++];
    if (!_tree.matches(node.path))
        return;
    auto hasChild = [&] {
        return row < _nodes.size() && _nodes[row].depth > node.depth;
    };
    const bool visible = node.flags & NodeFlag::Visible;
    auto* editor = _scene.editor();
    const char* lock = nullptr;
    if (SceneTree::isResource(node.path))
        lock = "The scene manages this resource.";
    else if (_physics)
        lock = "The simulation manages this object.";
    else if (editor || _local || !(node.flags & NodeFlag::Removable))
        lock = deleteReason(node);
    const bool canMove = editor && !lock;
    const bool movable = canMove && !editor->track(node.prim);
    const bool parent = canMove && node.prim->getType() == Scene::PrimType::Xform;
    const auto action = SceneWidgets::drawRow(
        _tree,
        {node.path, node.caption(), hasChild(),
         _selected == node.path, visible, bool(node.flags & NodeFlag::Effective),
         canSetVisible(), bool(node.flags & NodeFlag::External),
         bool(node.flags & NodeFlag::UnusedResource), 0, movable, nullptr, parent},
        [&] { return deleteReason(node); }, lock);
    if (action.toggleVisibility)
        setVisible(node, !visible);
    if (action.select) {
        selectPath(node.path);
        if (!SceneTree::isResource(node.path))
            requestSelection(node.path);
    }
    if (action.open) {
        while (hasChild())
            drawSceneRow(row);
        ImGui::TreePop();
    } else if (!_tree.filtering()) {
        while (hasChild())
            ++row;
    }
}

void ViewerPanels::buildLocalInspector() {
    const auto node = _scene.selectedMesh();
    if (node && EditorWidgets::disclosure("Material", "PBR")) {
        auto material = node->material;
        ImGui::BeginDisabled(previewActive());
        const bool changed =
            SceneWidgets::pbr(&material.baseColor.x, material.metallic,
                              material.roughness, &material.emissiveColor.x);
        ImGui::EndDisabled();
        if (changed) {
            material.emissiveStrength = 1;
            _scene.editMaterial(_selected, material);
        }
        EditorWidgets::hint("Edits affect objects sharing this material.");
    }
    if (!simulating() && EditorWidgets::button("Reset local edits", "quiet")) {
        _scene.resetEdits();
        _panelRevision.reset();
        _editPath.clear();
    }
    if (!node || !EditorWidgets::disclosure("Mesh"))
        return;
    ImGui::Text("Vertices: %zu   Triangles: %zu", node->vertices,
                node->triangles);
    if (node->bones)
        ImGui::Text("Skin bones: %zu", node->bones);
    ImGui::BeginDisabled(_scene.selected().batch != 0 || simulating());
    bool twoSided = node->doubleSided, shadow = node->castsShadow;
    const bool changed = EditorWidgets::option("Double sided", &twoSided);
    if (EditorWidgets::option("Casts shadow", &shadow) || changed)
        _scene.editRenderState(_selected, twoSided, shadow);
    ImGui::EndDisabled();
}

void ViewerPanels::buildLighting() {
    if (EditorWidgets::disclosure("Lighting")) {
        const auto lights = _scene.localLights();
        ImGui::BeginDisabled(previewActive());
        for (size_t i = 0; i < lights.lights.size(); ++i) {
            ImGui::PushID(int(i));
            ImGui::Text("Light %zu", i + 1);
            std::visit(
                [&](const auto& light) {
                    glm::vec3 color = light.color;
                    float intensity = light.intensity;
                    if (SceneWidgets::light(&color.x, intensity, 0.02f))
                        _scene.editLight(i, color, intensity);
                },
                lights.lights[i].light);
            ImGui::PopID();
        }
        ImGui::EndDisabled();
    }
}

void ViewerPanels::edit(const char* action, const float* values, size_t count) {
    EM_ASM(
        {
            sceneInput.command(
                UTF8ToString($0), UTF8ToString($1), true,
                Array.from(HEAPF32.subarray($2 >> 2, ($2 >> 2) + $3)),
                UTF8ToString($4));
        },
        action, _selected.c_str(), values, count, _target.c_str());
}

void ViewerPanels::buildTransformEditor(const Node& node) {
    if (node.path == "/" || SceneTree::isResource(node.path))
        return;
    const bool locked = simulating() || (node.flags & NodeFlag::External) ||
                        (_local && node.batch);
    const bool snapshot = _local && !_scene.editor();
    const bool owned = _local || _mode == ControlState::Owned;
    const bool editable = !locked && owned;
    auto* editor = _scene.editor();
    auto* prim = node.prim;
    if (editable && !snapshot)
        SceneWidgets::transformSpace(_showWorld);

    const auto reload = [&] {
        _editPath = node.path;
        const auto local = prim ? prim->computeLocalMatrix() : node.local;
        _decomposed = SceneWidgets::decomposeTransform(local, _translation, _rotation, _scaleEdit);
        _properties = node.properties;
        if (prim && (node.flags & NodeFlag::HasCamera)) {
            const auto lens = SceneEditor::projection(*prim);
            _properties.camera = {lens.x, lens.y, lens.z};
        }
        if (prim && (node.flags & NodeFlag::HasLight)) {
            const auto light = SceneEditor::emission(*prim);
            _properties.light = {light.x, light.y, light.z, light.w};
        }
    };
    if (_editPath != node.path && !simulating())
        reload();
    if (!editable || (!snapshot && _showWorld)) {
        SceneWidgets::worldTransformHeader();
        if (_physics)
            EditorWidgets::hint("PhysX controls this transform.");
        if (node.flags & NodeFlag::External)
            EditorWidgets::hint("Owner prim coordinates only. Instance poses are external.");
        glm::vec3 translation, rotation, scale;
        const auto world = prim ? prim->computeWorldMatrix() : node.world;
        if (SceneWidgets::decomposeTransform(world, translation, rotation, scale))
            SceneWidgets::transformFields(translation, rotation, scale, true);
        else
            EditorWidgets::hint("Transform decomposition unavailable");
    } else {
        EditorWidgets::section(snapshot ? "Snapshot world transform" : "Local transform");
        if (_decomposed) {
            ImGui::BeginDisabled(_pending);
            SceneWidgets::transformFields(_translation, _rotation, _scaleEdit, false);
            if (EditorWidgets::button("Apply TRS", "primary")) {
                const glm::mat4 matrix =
                    glm::translate(glm::mat4(1), _translation) *
                    glm::mat4_cast(glm::quat(glm::radians(_rotation))) *
                    glm::scale(glm::mat4(1), _scaleEdit);
                if (prim)
                    editor->edit(*prim).setLocalMatrix(matrix);
                else if (_local)
                    _scene.editTransform(node.path, matrix);
                else
                    edit("transform", &matrix[0][0], 16);
            }
            ImGui::EndDisabled();
        } else {
            EditorWidgets::hint("Transform decomposition unavailable");
        }
    }
    if (simulating())
        return;
    constexpr unsigned properties = NodeFlag::HasCamera | NodeFlag::HasLight | NodeFlag::HasMaterial;
    if (editable || (node.flags & properties)) {
        if (editable && _decomposed && (snapshot || !_showWorld))
            EditorWidgets::alignEnd(ImGui::CalcTextSize("Reload values").x +
                                    2 * ImGui::GetStyle().FramePadding.x);
        if (EditorWidgets::button("Reload values", "quiet"))
            reload();
    }
    ImGui::BeginDisabled(!owned || _pending);
    if ((node.flags & NodeFlag::HasCamera) &&
        EditorWidgets::disclosure("Camera", "", true)) {
        auto& camera = _properties.camera;
        auto& [sizeOrFov, nearPlane, farPlane] = camera;
        ImGui::DragFloat(EditorWidgets::fieldId(node.flags & NodeFlag::Orthographic
                                                   ? "##Size" : "##FOV (deg)"),
                         &sizeOrFov, 0.1f);
        ImGui::DragFloat(EditorWidgets::fieldId("##Near"), &nearPlane, 0.01f);
        ImGui::DragFloat(EditorWidgets::fieldId("##Far"), &farPlane, 1.0f);
        const bool valid =
            sizeOrFov > 0 &&
            ((node.flags & NodeFlag::Orthographic) || sizeOrFov < 180) &&
            nearPlane > 0 && farPlane > nearPlane;
        ImGui::BeginDisabled(!valid);
        if (EditorWidgets::button("Apply camera", "primary")) {
            if (prim) {
                editor->edit(*prim).getCameraComponent()->setPerspective(
                    sizeOrFov, nearPlane, farPlane);
                _editPath.clear();
            } else
                edit("camera", camera.data(), camera.size());
        }
        ImGui::EndDisabled();
    }
    if (!_local && (node.flags & NodeFlag::HasMaterial) &&
        EditorWidgets::disclosure("Material", "PBR")) {
        auto& material = _properties.material;
        // The wire layout is base RGBA, metallic, roughness, emissive RGB.
        constexpr size_t metallic = 4, roughness = 5, emissive = 6;
        SceneWidgets::pbr(material.data(), material[metallic],
                          material[roughness], &material[emissive]);
        if (EditorWidgets::button("Apply material", "primary"))
            edit("material", material.data(), material.size());
        ImGui::TextWrapped("Shared material: all its users change together.");
    }
    if ((node.flags & NodeFlag::HasLight) &&
        EditorWidgets::disclosure("Light", "", true)) {
        auto& light = _properties.light;
        auto& [red, green, blue, intensity] = light;
        SceneWidgets::light(light.data(), intensity, 0.02f);
        if (EditorWidgets::button("Apply light", "primary")) {
            if (prim)
                SceneEditor::setEmission(editor->edit(*prim),
                                         {red, green, blue, intensity});
            else
                edit("light", light.data(), light.size());
        }
    }
    ImGui::EndDisabled();
}

glm::vec2 ViewerPanels::screenToNdc(float x, float y) const {
    return {2 * (x - _imageMin.x) / std::max(1.f, _imageSize.x) - 1,
            1 - 2 * (y - _imageMin.y) / std::max(1.f, _imageSize.y)};
}

bool ViewerPanels::contains(float x, float y) const {
    if (!isOpen())
        return false;
    auto* context = ImGui::GetCurrentContext();
    if (!_assetChoices.empty() || !context->OpenPopupStack.empty())
        return true;
    // Query at the actual event position. Clicks may arrive between UI frames.
    ImGuiWindow *hovered = nullptr, *under = nullptr;
    ImGui::FindHoveredWindowEx({x, y}, true, &hovered, &under);
    if (_layout.getLayoutMode() != UILayoutMode::Editor)
        return hovered != nullptr;
    return !hovered ||
           std::strcmp(hovered->Name, PanelLayout::PANEL_VIEWPORT) != 0 ||
           x < _imageMin.x || y < _imageMin.y ||
           x >= _imageMin.x + _imageSize.x || y >= _imageMin.y + _imageSize.y;
}

#ifdef KANGENGINE_USE_PHYSX
void ViewerPanels::pickPhysics(const RenderPickHit& hit) {
    const auto vp = _camera.getProjMatrix() * _camera.getViewMatrix();
    if (_physics) {
        _physics->pick(hit, _scene.selectedPath(), vp);
        return;
    }
    if (!hit.hit || !simulating() ||
        _pointer.action != InputController::Action::Force)
        return;
    auto* editor = _scene.editor();
    RayPickResult pick;
    static_cast<RenderPickHit&>(pick) = hit;
    pick.prim = editor->find(_scene.selectedPath());
    const auto clip = vp * glm::vec4(hit.position, 1);
    _dragDepth = clip.z / clip.w;
    _dragInverse = glm::inverse(vp);
    editor->physics.beginDrag(pick, _camera.getCameraPos());
}

void ViewerPanels::forcePointer(glm::vec2 ndc, bool down) {
    if (_physics)
        _physics->pointer(ndc, down);
    else if (auto* editor = _scene.editor(); editor && editor->simulating()) {
        if (!down)
            editor->physics.endDrag();
        else {
            const auto point = _dragInverse * glm::vec4(ndc, _dragDepth, 1);
            if (std::abs(point.w) > 1e-6f)
                editor->physics.updateDrag(glm::vec3(point) / point.w,
                                           _camera.getCameraPos());
        }
    }
}
#endif

void ViewerPanels::cancelPointer() {
#ifdef KANGENGINE_USE_PHYSX
    forcePointer({}, false);
#endif
    _pointer.begin(InputController::Action::None);
    pickPosition.reset();
    _renderer.cancelPick();
}

void ViewerPanels::navigate(float seconds) {
    auto& io = ImGui::GetIO();
    glm::vec2 axes(0);
    if (!io.WantTextInput && !io.KeyCtrl && !io.KeyAlt && !io.KeySuper) {
        axes = _input.movement([](char key) {
            return ImGui::IsKeyDown(ImGuiKey(ImGuiKey_A + key - 'A'));
        });
    }
    if (axes == glm::vec2(0) && _pointer.delta == glm::dvec2(0))
        return;
    const bool blocked =
        _overView || _overGizmo || contains(io.MousePos.x, io.MousePos.y);
    _input.navigate(_camera, _pointer, axes, seconds, io.KeyShift, blocked);
}

void ViewerPanels::pointer(float x, float y, int button, bool down,
                           int modifiers) {
    using Action = InputController::Action;
    auto& io = ImGui::GetIO();
    io.AddMousePosEvent(x, y);
    if (button >= 0 && button < 5)
        io.AddMouseButtonEvent(button, down);
    // ImGui and picking use framebuffer pixels. Navigation uses CSS pixels.
    if (!_scale)
        return;
    _pointer.move(glm::dvec2(x, y) / double(_scale));
    if (button < 0) {
#ifdef KANGENGINE_USE_PHYSX
        if (_pointer.action == Action::Force)
            forcePointer(screenToNdc(x, y), true);
#endif
        return;
    }
    if (button > 1)
        return;
    const bool right = button == 1;
    const bool captured = contains(x, y) || _overView || _overGizmo;
    if (down) {
        if (_pointer.action != Action::None)
            return;
        cancelPointer();
        if (captured) {
            _pointer.begin(Action::Panel, right);
            return;
        }
        // The standalone PhysX viewer has no mode toolbar outside Editor.
        const bool force = simulating() && (!editorViewport() || forceMode());
        _pointer.begin(_input.press(right, modifiers & Shift,
                                    modifiers & commandModifiers, force),
                       right);
#ifdef KANGENGINE_USE_PHYSX
        if (simulating() && _pointer.action == Action::Force) {
            pickPosition = screenToNdc(x, y);
            forcePointer(*pickPosition, true);
        }
#endif
        return;
    }
    if (right != _pointer.rightButton)
        return;
#ifdef KANGENGINE_USE_PHYSX
    if (_pointer.action == Action::Force)
        forcePointer({}, false);
#endif
    if (_input.release(_camera, _pointer, right, modifiers & Shift, captured)) {
        const auto ndc = screenToNdc(x, y);
        if (_colliders.picking() && editorViewport() &&
            _interaction == InteractionMode::Inspect &&
            (_physics || _scene.editor())) {
            const auto vp = _camera.getProjMatrix() * _camera.getViewMatrix();
            _renderer.cancelPick();
#ifdef KANGENGINE_USE_PHYSX
            if (_physics) {
                auto path = _physics->pickCollider(_colliders, vp, ndc);
                selectPath(path, _colliders.pickedShapeIdx);
                return;
            }
#endif
            auto* hit = _colliders.pickBody(
                *_scene.editor()->assets.scene.getRootPrim(), vp, ndc);
            selectPath(hit ? hit->getPath() : "", _colliders.pickedShapeIdx);
        } else
            pickPosition = ndc;
    }
}

void ViewerPanels::wheel(float x, float y, float dx, float dy) {
    if (contains(x, y)) {
        ImGui::GetIO().AddMouseWheelEvent(dx, dy);
        return;
    }
    // A panel can still own the drag after the cursor has left its bounds.
    if (_pointer.action != InputController::Action::Panel && !_overView &&
        !_overGizmo)
        _input.scroll(_camera, dy);
}

void ViewerPanels::togglePlayback() {
    if (_playback.loaded()) {
        _playback.playing = !_playback.playing;
    } else if (auto* editor = _scene.editor();
               editor && _timeline && !simulating()) {
        if (editor->frame == editor->endFrame) {
            editor->seek(0);
            reloadInspector();
        }
        editor->playing = !editor->playing;
    }
}

bool ViewerPanels::physicsPreviewAvailable() {
#ifdef KANGENGINE_USE_PHYSX
    auto* editor = _scene.editor();
    if (!editor)
        return false;
    return editor->simulating() ||
           (editorViewport() &&
            !_colliders.bodies(*editor->assets.scene.getRootPrim()).empty());
#else
    return false;
#endif
}

#ifdef KANGENGINE_USE_PHYSX
void ViewerPanels::applyPreviewAction(
    Scene::ScenePhysicsPreview::Action action) {
    auto& editor = *_scene.editor();
    if (editor.physics.apply(action, *editor.assets.scene.getRootPrim(),
                             editor.assets.document->upAxis)) {
        editor.playing = false;
        editor.dirty = true;
        cancelPointer();
        reloadInspector();
    }
}
#endif

bool ViewerPanels::shortcut(char code, bool shift) {
    using Shortcut = InputController::Shortcut;
    const bool playback =
        _playback.loaded() || (_timeline && _scene.editor() && !simulating());
    bool paused = _paused;
#ifdef KANGENGINE_USE_PHYSX
    const bool preview = !playback && physicsPreviewAvailable();
    if (_physics)
        paused = _physics->paused();
    else if (preview)
        paused = !_scene.editor()->physics.running();
#endif
    const auto action = _input.shortcut(code, shift, playback, paused);
#ifdef KANGENGINE_USE_PHYSX
    if (preview) {
        if (auto command = _scene.editor()->physics.actionForShortcut(action)) {
            applyPreviewAction(*command);
            return true;
        }
    }
#endif
    switch (action) {
    case Shortcut::ToggleUI:
        setOpen(!isOpen());
        break;
    case Shortcut::Help:
        _help = !_help;
        if (_help)
            setOpen(true);
        break;
    case Shortcut::Cancel:
        cancelPointer();
        if (_help)
            _help = false;
        else
            picked({});
        break;
    case Shortcut::Screenshot:
        _screenshot = true;
        break;
    case Shortcut::Play:
        togglePlayback();
        break;
    case Shortcut::Pause:
    case Shortcut::Step:
#ifdef KANGENGINE_USE_PHYSX
        if (_physics) {
            if (action == Shortcut::Step)
                _physics->step();
            else
                _physics->togglePause();
            break;
        }
#endif
        if (!_hotkeys || _mode != ControlState::Owned || _pending)
            return false;
        command(action == Shortcut::Step ? "step"
                : paused                 ? "resume"
                                         : "pause");
        break;
    default:
        return false;
    }
    return true;
}

bool ViewerPanels::key(const std::string& code, bool down, int modifiers) {
    auto& io = ImGui::GetIO();
    io.AddKeyEvent(ImGuiMod_Ctrl, modifiers & Ctrl);
    io.AddKeyEvent(ImGuiMod_Shift, modifiers & Shift);
    io.AddKeyEvent(ImGuiMod_Alt, modifiers & Alt);
    io.AddKeyEvent(ImGuiMod_Super, modifiers & Super);
    ImGuiKey key = ImGuiKey_None;
    if (code.size() == 4 && code.rfind("Key", 0) == 0 && code[3] >= 'A' &&
        code[3] <= 'Z')
        key = ImGuiKey(ImGuiKey_A + code[3] - 'A');
    else if (code.size() == 6 && code.rfind("Digit", 0) == 0 &&
             code[5] >= '0' && code[5] <= '9')
        key = ImGuiKey(ImGuiKey_0 + code[5] - '0');
    else {
        const std::pair<const char*, ImGuiKey> named[] = {
            {"Enter", ImGuiKey_Enter},
            {"NumpadEnter", ImGuiKey_KeypadEnter},
            {"Slash", ImGuiKey_Slash},
            {"Space", ImGuiKey_Space},
            {"Tab", ImGuiKey_Tab},
            {"Escape", ImGuiKey_Escape},
            {"Backspace", ImGuiKey_Backspace},
            {"Delete", ImGuiKey_Delete},
            {"ArrowLeft", ImGuiKey_LeftArrow},
            {"ArrowRight", ImGuiKey_RightArrow},
            {"ArrowUp", ImGuiKey_UpArrow},
            {"ArrowDown", ImGuiKey_DownArrow},
            {"Home", ImGuiKey_Home},
            {"End", ImGuiKey_End},
            {"PageUp", ImGuiKey_PageUp},
            {"PageDown", ImGuiKey_PageDown},
        };
        for (const auto& [name, value] : named)
            if (code == name)
                key = value;
    }
    const bool editing =
        isOpen() && (io.WantTextInput || ImGui::IsAnyItemActive() ||
                     !ImGui::GetCurrentContext()->OpenPopupStack.empty());
    if (down && !editing && !(modifiers & commandModifiers)) {
        char symbol = 0;
        if (key >= ImGuiKey_A && key <= ImGuiKey_Z)
            symbol = code[3];
        if (key == ImGuiKey_Slash)
            symbol = '/';
        if (key == ImGuiKey_Escape)
            symbol = 27;
        if (key == ImGuiKey_Space)
            symbol = ' ';
        if (key == ImGuiKey_Enter || key == ImGuiKey_KeypadEnter)
            symbol = '\r';
        if (symbol && shortcut(symbol, modifiers & Shift))
            return true;
    }
    if (key != ImGuiKey_None)
        io.AddKeyEvent(key, down);
    return isOpen() && io.WantCaptureKeyboard;
}

void ViewerPanels::text(const char* value) {
    ImGui::GetIO().AddInputCharactersUTF8(value);
}
void ViewerPanels::focus(bool focused) {
    if (!focused)
        cancelPointer();
    ImGui::GetIO().AddFocusEvent(focused);
}
void ViewerPanels::beginState(int mode, bool paused, bool reset, bool hotkeys,
                              bool truncated) {
    _mode = static_cast<ControlState>(mode);
    if (_mode != ControlState::Owned)
        _interaction = InteractionMode::Inspect;
    _paused = paused;
    _reset = reset;
    _hotkeys = hotkeys;
    _truncated = truncated;
    _pendingNodes.clear();
}
void ViewerPanels::addNode(std::string path, std::string type, int depth,
                           unsigned flags, const float* local,
                           const float* world, uint64_t batch, uint64_t owner,
                           const float* properties, const char* details,
                           const char* role) {
    Node node{std::move(path), std::move(type), depth, flags,
              glm::mat4(1),    glm::mat4(1),    batch, owner};
    auto& fields = node.properties;
    std::copy_n(properties, fields.material.size(), fields.material.begin());
    properties += fields.material.size();
    std::copy_n(properties, fields.light.size(), fields.light.begin());
    properties += fields.light.size();
    std::copy_n(properties, fields.camera.size(), fields.camera.begin());

    node.manipulation = static_cast<int>(properties[fields.camera.size()]);
    node.details = details;
    node.role = role;
    // Inspector JSON is row-major. GLM indexes matrices by column first.
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col) {
            node.local[col][row] = local[row * 4 + col];
            node.world[col][row] = world[row * 4 + col];
        }
    _pendingNodes.push_back(std::move(node));
}
void ViewerPanels::endState(const char* selected, const char* target) {
    _nodes.swap(_pendingNodes);
    if (_pending && _interaction == InteractionMode::Edit)
        _editPath.clear();
    _target = target;
    updateSelection();
    // Resource inspection is local. Status polling echoes the last editable
    // server selection even while the browser is inspecting a resource.
    if (SceneTree::isResource(_selected) && _selectedNode)
        return;
    if (_mode == ControlState::Owned && !_queuedSelection &&
        (_selected != selected || _scene.selectedPath() != selected))
        selectPath(selected);
}
void ViewerPanels::selectPath(const std::string& path, int pickedShapeIdx) {
    _colliders.clearInspection();
    _colliders.pickedShapeIdx = pickedShapeIdx;
    if (_local)
        _error.clear();
    if (_selected != path && !path.empty())
        _focusInspector = true;
    _selected = path;
    updateSelection();
    SceneInput::Selection selection{path};
    if (_selectedNode) {
        selection.batch = _selectedNode->batch;
        selection.owner = _selectedNode->owner;
    }
    _scene.select(std::move(selection));
}
void ViewerPanels::picked(SceneInput::Selection selection) {
    _colliders.clearInspection();
    _colliders.pickedShapeIdx = -1;
    if (selection.batch) {
        for (const auto& node : _nodes) {
            if (node.batch == selection.batch &&
                (!selection.owner || node.owner == selection.owner)) {
                selection.path = node.path;
                break;
            }
        }
    }
    _focusInspector = !selection.path.empty();
    _selected = selection.path;
    updateSelection();
    const bool notify = !selection.batch || !selection.path.empty();
    _scene.select(std::move(selection));
    if (notify)
        requestSelection(_selected);
}
void ViewerPanels::requestSelection(const std::string& path) {
    if (_mode != ControlState::Owned)
        return;
    if (_pending)
        _queuedSelection = path;
    else
        command("select", path);
}
void ViewerPanels::setPending(bool value) {
    _pending = value;
    if (!value && _queuedSelection) {
        const auto path = std::move(*_queuedSelection);
        _queuedSelection.reset();
        requestSelection(path);
    }
}
void ViewerPanels::disconnected() {
    _tree = {};
    _interaction = InteractionMode::Inspect;
    _target.clear();
    _gizmoNode = nullptr;
    _editPath.clear();
    _mode = ControlState::Disconnected;
    _pending = false;
    _hotkeys = false;
    _queuedSelection.reset();
}

} // namespace KE::Web
