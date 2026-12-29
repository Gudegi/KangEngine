#include "panel_layout.hpp"
#include "editor_widgets.hpp"
#include "editor_icons.hpp"
#include <IconsFontAwesome7.h>
#include <imgui_internal.h>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string_view>

namespace KE {

namespace {
constexpr float MinSidebarWidth = 280.0f;
constexpr float MaxSidebarWidth = 480.0f;
constexpr float MaxSidebarRatio = 0.5f;
constexpr float ToolSidebarRatio = 0.20f;
constexpr float InspectorHeightRatio = 0.58f;
constexpr float CameraViewHeightRatio = 0.32f;
constexpr float TimelineHeightRatio = 0.27f;
constexpr float MaxTimelineHeightRatio = 0.40f;
constexpr float BottomPanelHeightEm = 20.0f;
constexpr float TimelineHeightEm = 25.0f;
constexpr float ToolAreaHeightEm = 41.0f;
constexpr float RetargetToolAreaHeightEm = 50.0f;
constexpr float MinRetargetTimelineHeightEm = 10.0f;
constexpr float MaxRetargetTimelineHeightEm = 17.0f;

bool isViewportPanel(const Panel& panel) {
    return panel.name() == PanelLayout::PANEL_VIEWPORT ||
           panel.name() == PanelLayout::PANEL_CAMERA_VIEW;
}

const char* panelCaption(const Panel& panel) {
    if (panel.name() == PanelLayout::PANEL_SCENE)
        return PanelLayout::SCENE_CAPTION;
    if (panel.name() == PanelLayout::PANEL_PERFORMANCE)
        return PanelLayout::PERFORMANCE_CAPTION;
    return nullptr;
}

// A saved window's ID includes its caption. Carry its placement and active tab
// across the rename before ImGui creates the first window for this workspace.
bool restoreCaption(ImGuiID previous, const char* caption) {
    const auto* saved = ImGui::FindWindowSettingsByID(previous);
    if (!saved || saved->WantDelete || ImGui::FindWindowByID(previous))
        return false;
    // Allocating an entry can move the settings buffer.
    auto placement = *saved;
    placement.ID = ImHashStr(caption);
    *ImGui::CreateNewWindowSettings(caption) = placement;
    if (auto* dock = ImGui::DockBuilderGetNode(placement.DockId);
        dock && dock->SelectedTabId == ImHashStr("#TAB", 0, previous))
        dock->SelectedTabId = ImHashStr("#TAB", 0, placement.ID);
    return true;
}

EditorWidgets::Icon workspaceIcon(const std::string& name) {
    using EditorWidgets::Icon;
    if (name == "Layout") return Icon::Layout;
    if (name == "Animation") return Icon::Motion;
    if (name == "Retarget") return Icon::Retarget;
    if (name == "Simulation") return Icon::Bolt;
    if (name == "Rendering") return Icon::Camera;
    return Icon::Layers;
}

class ToolPanel final : public Panel {
  public:
    ToolPanel(std::string name, std::function<void()> draw)
        : Panel(std::move(name)), _draw(std::move(draw)) {
        setOpen(false);
    }

    void buildPanel() override {
        ImVec2 size{480, 300};
        if (editorTheme().brand) {
            const auto available = ImGui::GetMainViewport()->WorkSize;
            size.x = std::min(size.x * panelScale(), available.x);
            size.y = std::min(12 * ImGui::GetFrameHeightWithSpacing(), available.y);
        }
        ImGui::SetNextWindowSize(size, ImGuiCond_FirstUseEver);
        // Returning to a workspace must not select the last submitted tool tab.
        const bool visible = EditorWidgets::beginPanel(windowName(), openPtr(),
                                          ImGuiWindowFlags_HorizontalScrollbar |
                                          ImGuiWindowFlags_NoFocusOnAppearing);
        if (!visible) {
            ImGui::End();
            return;
        }

        // A full-height sidebar should keep the same controls as a wide panel.
        const float em = ImGui::GetFontSize();
        const bool compact = editorTheme().brand &&
            (ImGui::GetWindowWidth() < BrandStyle::compactWidthEm * em ||
             (name() == "Timeline" && ImGui::GetWindowHeight() <
                  (BrandStyle::timelineHeight - 2 * BrandStyle::padding) * panelScale()) ||
             (ImGui::GetWindowWidth() < BrandStyle::toolWidth * panelScale() &&
              ImGui::GetWindowHeight() < BrandStyle::compactHeightEm * em));
        struct WindowGuard {
            bool compact;
            ~WindowGuard() {
                if (compact)
                    ImGui::PopStyleVar(2);
                ImGui::End();
            }
        } window{compact};
        if (compact) {
            const auto& style = ImGui::GetStyle();
            const float pad = (BrandStyle::compactHeight - panelFontSize) * .5f * panelScale();
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {style.FramePadding.x, pad});
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {style.ItemSpacing.x, style.ItemInnerSpacing.y});
        }
        _draw();
    }

  private:
    std::function<void()> _draw;
};
} // namespace

std::string PanelLayout::Workspace::windowScope() const {
    // Retain the original editor IDs in existing layout.ini files.
    if (mode == UILayoutMode::Editor)
        return name;
    return name + (mode == UILayoutMode::Viewer ? "##Viewer" : "##Overlay");
}

bool PanelLayout::Workspace::isOpen(const std::string& panel) const {
    auto it = visibility.find(panel);
    return it != visibility.end() ? it->second : defaults.count(panel) != 0;
}

void PanelLayout::Workspace::setOpen(const std::string& panel, bool open) {
    if (isOpen(panel) == open)
        return;
    if (open == (defaults.count(panel) != 0))
        visibility.erase(panel);
    else
        visibility[panel] = open;
    ImGui::MarkIniSettingsDirty();
}

void PanelLayout::addPanel(std::unique_ptr<Panel> panel) {
    // ImGui draws all dock tabs with one font. Check add-on labels once at registration.
    _needsMergedTabFont |= EditorWidgets::needsMergedFont(panel->name().c_str());
    if (panel->isOpen())
        for (auto* tab : _tabs)
            tab->defaults.insert(panel->name());
    if (_active >= 0) {
        panel->setWorkspace(current().windowScope());
        panel->setOpen(current().isOpen(panel->name()));
    }
    _panels.push_back(std::move(panel));
}

void PanelLayout::clearPanels() {
    _needsMergedTabFont = false;
    _folded = {};
    _initialTabs.clear();
    _tools.clear();
    _panels.clear();
    _tabs.clear();
    _settings.clear();
    _standalone = {};
    _standaloneTool = nullptr;
    _autoFoldLeft = false;
    _active = _requested = -1;
    _applyPending = false;
}

void PanelLayout::addToolPanel(std::string name, std::function<void()> draw) {
    auto panel = std::make_unique<ToolPanel>(std::move(name), std::move(draw));
    _tools.push_back(panel.get());
    addPanel(std::move(panel));
}

void PanelLayout::setStandaloneLeftTool(const char* name, bool available) {
    if (!_standaloneTool) {
        _standaloneTool = findPanel(name);
        if (!_standaloneTool)
            return;
    }
    if (available == !_standalone.left.empty())
        return;
    if (available)
        _standalone.left.emplace_back(name);
    else
        _standalone.left.clear();
    _autoFoldLeft = false;
    setPanelOpen(name, available);
    _standalone.dock().initialized = false;
}

void PanelLayout::addWorkspace(std::string name, std::vector<std::string> left,
                               std::string bottom, std::vector<std::string> preview,
                               const std::vector<std::string>& hidden,
                               std::vector<std::string> right, std::vector<std::string> inspector) {
    auto& workspace = _settings[name];
    workspace.name = std::move(name);
    workspace.bottom = std::move(bottom);
    workspace.left = std::move(left);
    workspace.preview = std::move(preview);
    workspace.right = std::move(right);
    workspace.inspector = std::move(inspector);
    workspace.mode = UILayoutMode::Editor;
    for (const auto& panel : _panels)
        if (panel->isOpen())
            workspace.defaults.insert(panel->name());

    const auto setDefault = [&](const std::string& id, bool open) {
        if (!findPanel(id.c_str()))
            throw std::invalid_argument("Unknown workspace panel: " + id);
        if (open)
            workspace.defaults.insert(id);
        else
            workspace.defaults.erase(id);
    };
    for (const auto& id : hidden)
        setDefault(id, false);
    for (auto* tabs : {&workspace.left, &workspace.preview, &workspace.right, &workspace.inspector})
        for (const auto& id : *tabs)
            setDefault(id, true);
    if (!workspace.bottom.empty())
        setDefault(workspace.bottom, true);
    _tabs.push_back(&workspace);
}

void PanelLayout::loadWorkspaceSettings() {
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    if (_workspaceIni.empty())
        return;
    std::error_code error;
    std::filesystem::create_directories(std::filesystem::u8path(_workspaceIni).parent_path(), error);
    if (error) {
        std::fprintf(stderr, "Cannot create workspace settings directory: %s\n", error.message().c_str());
        return;
    }
    // ImGui already persists geometry, tab order and dock trees. Store only
    // the editor state needed to reuse them, keyed by workspace and panel name.
    ImGuiSettingsHandler handler;
    handler.TypeName = "Workspace";
    handler.TypeHash = ImHashStr(handler.TypeName);
    handler.UserData = this;
    handler.ReadOpenFn = [](ImGuiContext*, ImGuiSettingsHandler* h, const char* name) -> void* {
        auto& settings = static_cast<PanelLayout*>(h->UserData)->_settings;
        return &settings[name];
    };
    handler.ReadLineFn = [](ImGuiContext*, ImGuiSettingsHandler*, void* entry, const char* line) {
        auto& workspace = *static_cast<Workspace*>(entry);
        int mode, open, offset = 0;
        float ratio;
        ImGuiID sidebar;
        const bool selected = std::sscanf(line, "Layout=%d,%X,%f", &mode, &sidebar, &ratio) == 3;
        if (selected || std::sscanf(line, "Dock=%d,%X,%f", &mode, &sidebar, &ratio) == 3) {
            if (mode < 0 || mode > int(UILayoutMode::Overlay) || !(ratio > 0 && ratio < 1))
                return;
            if (selected)
                workspace.mode = static_cast<UILayoutMode>(mode);
            workspace.docks[mode] = {0, sidebar, ratio, true};
        } else if (std::sscanf(line, "Panel=%d,%n", &open, &offset) == 1 && offset) {
            // A temporarily disabled add-on may also own a panel in a built-in tab.
            workspace.visibility[line + offset] = open != 0;
        }
    };
    handler.WriteAllFn = [](ImGuiContext*, ImGuiSettingsHandler* h, ImGuiTextBuffer* out) {
        const auto& settings = static_cast<PanelLayout*>(h->UserData)->_settings;
        for (const auto& [name, workspace] : settings) {
            if (!workspace.docks[int(workspace.mode)].initialized)
                continue;
            out->appendf("[Workspace][%s]\n", name.c_str());
            for (int i = 0; i < int(workspace.docks.size()); ++i) {
                const auto& dock = workspace.docks[i];
                if (dock.initialized)
                    out->appendf("%s=%d,%08X,%.9g\n", i == int(workspace.mode) ? "Layout" : "Dock",
                                 i, dock.sidebar, dock.ratio);
            }
            for (const auto& [panel, open] : workspace.visibility)
                out->appendf("Panel=%d,%s\n", int(open), panel.c_str());
            out->append("\n");
        }
    };
    ImGui::AddSettingsHandler(&handler);
    io.IniFilename = _workspaceIni.c_str();
    ImGui::LoadIniSettingsFromDisk(io.IniFilename);
}

void PanelLayout::selectWorkspace(const std::string& name) {
    for (size_t i = 0; i < _tabs.size(); ++i) {
        if (_tabs[i]->name == name) {
            // Restore after all panels register, before a tool explicitly opens
            // a panel during startup (e.g. the motion editor's timeline).
            if (!hasWorkspace())
                loadWorkspaceSettings();
            _requested = static_cast<int>(i);
            return;
        }
    }
    throw std::invalid_argument("Unknown workspace: " + name);
}

std::string PanelLayout::workspace() const {
    return current().name;
}

void PanelLayout::applyWorkspace() {
    _folded = {};
    _active = _requested;
    _applyPending = false;
    auto& workspace = current();
    const auto scope = workspace.windowScope();
    auto& dock = workspace.dock();
    if (!dock.id)
        dock.id = ImGui::GetID(scope.c_str());
    const auto* node = dock.initialized ? ImGui::DockBuilderGetNode(dock.id) : nullptr;
    dock.initialized = node != nullptr;
    // Only a viewport resize should clamp a manually adjusted sidebar.
    _lastWidth = node ? node->Size.x : 0;
    for (auto& panel : _panels) {
        panel->setWorkspace(scope);
        // Built-in panel names stay consistent when changing themes at runtime.
        const char* standardCaption = panelCaption(*panel);
        const char* caption = standardCaption;
        // Avoid two indistinguishable "Render..." tabs in compact docks.
        // Menu entries and registered panel names retain the full labels.
        if (workspace.name == "Rendering") {
            if (panel->name() == "Render Settings")
                caption = "Settings";
            else if (panel->name() == "Render Output")
                caption = "Output";
            else if (panel->name() == "Render Result")
                caption = "Result";
        } else if (workspace.name == "Retarget") {
            if (panel->name() == "Pair Inspector")
                caption = "Pairs";
            else if (panel->name() == "Motion Output")
                caption = "Output";
        }
        if (caption && !findPanel(caption)) {
            const auto knownWindow = [](ImGuiID id) {
                return ImGui::FindWindowByID(id) || ImGui::FindWindowSettingsByID(id);
            };
            const auto original = ImHashStr(panel->windowName());
            panel->setWorkspace(scope, caption);
            // A layout reset can leave both IDs in the settings file.
            // Prefer the new tab once it has been docked in this workspace.
            if (!knownWindow(ImHashStr(panel->windowName()))) {
                const bool saved = node && knownWindow(original);
                if (standardCaption) {
                    if (saved && !restoreCaption(original, panel->windowName()))
                        panel->setWorkspace(scope);
                } else if (saved || !editorTheme().brand) {
                    panel->setWorkspace(scope);
                }
            }
        }
        panel->setOpen(workspace.isOpen(panel->name()));
    }

    // Attach newly introduced tabs to the user's existing dock, leaving saved
    // placements (including floating panels) untouched.
    if (dock.initialized && workspace.mode == UILayoutMode::Editor) {
        const auto attach = [&](const auto& tabs, const char* anchor) {
            auto* host = findPanel(anchor);
            if (!host || tabs.empty())
                return;
            const auto* saved = ImGui::FindWindowSettingsByID(ImHashStr(host->windowName()));
            if (!saved || !saved->DockId)
                return;
            const auto id = saved->DockId;
            for (const auto& tab : tabs) {
                const auto* window = findPanel(tab.c_str())->windowName();
                const auto windowId = ImHashStr(window);
                if (!ImGui::FindWindowSettingsByID(windowId)) {
                    ImGui::DockBuilderDockWindow(window, id);
                    if (&tab == &tabs.front() && isPanelOpen(tab.c_str()))
                        if (auto* node = ImGui::DockBuilderGetNode(id))
                            node->SelectedTabId = ImHashStr("#TAB", 0, windowId);
                }
            }
        };
        attach(workspace.right, PANEL_SCENE);
        attach(workspace.inspector, PANEL_INSPECTOR);
    }
}

void PanelLayout::workspaceBar() {
    if (_active < 0 || editorTheme().brand)
        return;
    const float height = ImGui::GetFrameHeightWithSpacing();
    const auto& style = ImGui::GetStyle();
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,
                        {style.WindowPadding.x, style.ItemSpacing.y * 0.5f});
    if (ImGui::BeginViewportSideBar("##Workspaces", ImGui::GetMainViewport(),
                                    ImGuiDir_Up, height, ImGuiWindowFlags_NoDecoration |
                                    ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove)) {
        for (int i = 0; i < static_cast<int>(_tabs.size()); ++i) {
            if (i)
                ImGui::SameLine();
            const auto& label = _tabs[i]->name;
            const float width = ImGui::CalcTextSize(label.c_str()).x + 3 * style.ItemSpacing.x;
            const float more = i + 1 < static_cast<int>(_tabs.size())
                                   ? ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.x
                                   : 0.f;
            if (width + more > ImGui::GetContentRegionAvail().x) {
                const char* preview = _active >= i ? _tabs[_active]->name.c_str() : "More";
                ImGui::SetNextItemWidth(-1);
                if (ImGui::BeginCombo("##MoreWorkspaces", preview)) {
                    for (int j = i; j < static_cast<int>(_tabs.size()); ++j) {
                        if (ImGui::Selectable(_tabs[j]->name.c_str(), j == _active))
                            _requested = j;
                        if (j == _active)
                            ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
                break;
            }
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(
                i == _active ? ImGuiCol_TabSelected : ImGuiCol_WindowBg));
            ImGui::PushStyleColor(ImGuiCol_Text, style.Colors[
                i == _active ? ImGuiCol_Text : ImGuiCol_TextDisabled]);
            if (ImGui::Button(label.c_str(), {width, 0}))
                _requested = i;
            ImGui::PopStyleColor(2);
            if (i == _active) {
                const auto end = ImGui::GetItemRectMax();
                ImGui::GetWindowDrawList()->AddRectFilled(
                    {ImGui::GetItemRectMin().x, end.y - .15f * ImGui::GetFontSize()},
                    end, ImGui::GetColorU32(ImGuiCol_CheckMark));
            }
        }
    }
    ImGui::End();
    ImGui::PopStyleVar();
}

void PanelLayout::setLayoutMode(UILayoutMode mode) {
    auto& workspace = current();
    if (workspace.mode == mode)
        return;
    workspace.mode = mode;
    _folded = {};
    if (_active >= 0) {
        // Use the mode's own dock tree at the next frame boundary.
        _applyPending = true;
        ImGui::MarkIniSettingsDirty();
    } else {
        setPanelOpen(PANEL_VIEWPORT, mode == UILayoutMode::Editor);
        setPanelOpen(PANEL_CAMERA_VIEW, false);
        workspace.dock().initialized = false;
    }
}

Panel* PanelLayout::findPanel(const char* name) const {
    for (const auto& panel : _panels) {
        if (panel->name() == name)
            return panel.get();
    }
    return nullptr;
}

bool PanelLayout::isPanelOpen(const char* name) const {
    const Panel* panel = findPanel(name);
    return panel && panel->isOpen() && !folded(*panel) && (_active < 0 || canShow(*panel));
}

void PanelLayout::setPanelOpen(const char* name, bool open) {
    auto* panel = findPanel(name);
    if (!panel)
        return;
    // A tool can request a workspace and open its timeline in the same frame.
    const bool pending = _requested != _active && !isViewportPanel(*panel);
    if (_active >= 0 || pending) {
        auto& workspace = pending ? *_tabs[_requested] : current();
        workspace.setOpen(panel->name(), open);
        if (pending)
            return;
    } else if (panel->isOpen() != open && getLayoutMode() == UILayoutMode::Editor &&
               isViewportPanel(*panel)) {
        current().dock().initialized = false;
    }
    for (auto& group : _folded)
        if (auto it = std::find(group.begin(), group.end(), panel); it != group.end())
            group.erase(it);
    panel->setOpen(open);
}

void PanelLayout::resetLayout() {
    _folded = {};
    auto& workspace = current();
    workspace.docks = {};
    if (_active >= 0) {
        workspace.visibility.clear();
        workspace.mode = UILayoutMode::Editor;
        _applyPending = true;
        ImGui::MarkIniSettingsDirty();
    }
}

void PanelLayout::beginDockSpace(float scale) {
    if (!editorTheme().brand)
        for (auto& group : _folded)
            group.clear();
    const ImGuiIO& io = ImGui::GetIO();
    if (!(io.ConfigFlags & ImGuiConfigFlags_DockingEnable))
        return;

    const auto* viewport = ImGui::GetMainViewport();
    const float width = viewport->Size.x;
    if (width <= 0.0f)
        return;

    if (_requested != _active || _applyPending) {
        applyWorkspace();
        _lastScale = scale;
    }
    auto& dock = current().dock();
    if (_active < 0) {
        dock.id = ImGui::GetID("MainDockSpace");
        if (!dock.initialized) {
            for (const auto& panel : _panels)
                if (const char* caption = panelCaption(*panel); caption && !findPanel(caption))
                    panel->setWorkspace({}, caption);
        }
    }
    for (const auto* tab : _tabs)
        for (const auto& other : tab->docks)
            if (other.id && other.id != dock.id)
                ImGui::DockSpace(other.id, {}, ImGuiDockNodeFlags_KeepAliveOnly);
    const bool resized = width != _lastWidth || scale != _lastScale;
    // On a narrow standalone canvas, leave room for the viewport between
    // the two sidebars. A manual fold stays folded when the canvas grows.
    if (_active < 0 && !_standalone.left.empty() && getLayoutMode() != UILayoutMode::Overlay) {
        const float narrowWidth = BrandStyle::toolWidth + MinSidebarWidth + BrandStyle::inspectorWidth;
        const bool narrow = width < narrowWidth * scale;
        const bool shrinking = width * _lastScale < _lastWidth * scale;
        if (narrow && (!dock.initialized || shrinking) &&
            _folded[0].empty() && _standaloneTool->isOpen()) {
            _folded[0].push_back(_standaloneTool);
            _autoFoldLeft = true;
        } else if (!narrow && _autoFoldLeft) {
            _folded[0].clear();
            _autoFoldLeft = false;
        }
    }
    const bool trackDrag = dock.initialized && !resized && io.MouseDown[0];

    // Leave custom arrangements alone if the original right split moved.
    const auto sidebar = [&dock]() -> ImGuiDockNode* {
        auto* node = ImGui::DockBuilderGetNode(dock.sidebar);
        auto* parent = node ? node->ParentNode : nullptr;
        if (!parent || parent->ID != dock.id ||
            parent->SplitAxis != ImGuiAxis_X || parent->ChildNodes[1] != node)
            return nullptr;
        return node;
    };

    // ImGui keeps the non-central dock fixed in pixels. Adjust its reference
    // before layout, preserving the preferred ratio through width clamps.
    float sidebarWidth = 0.0f;
    if (!dock.initialized || resized) {
        // Use the same initial width in Viewer and Editor. Keep restored and dragged splits.
        if (!dock.ratio) {
            if (editorTheme().brand && current().preview.empty())
                dock.ratio = std::clamp(BrandStyle::inspectorWidth * scale / width, .15f, .25f);
            else if (getLayoutMode() == UILayoutMode::Editor && current().preview.empty() &&
                     !current().left.empty())
                dock.ratio = ToolSidebarRatio;
            else
                dock.ratio = DefaultSidebarRatio;
        }
        // With tools on both sides, scaling the minimum must leave room
        // for the viewport. Preserve a wider split chosen by the user.
        const bool twoSides = getLayoutMode() == UILayoutMode::Editor && !current().left.empty();
        const float minimum = twoSides ? std::min(width / 3, MinSidebarWidth * scale)
                                       : MinSidebarWidth * scale;
        sidebarWidth = std::min(width * MaxSidebarRatio,
                                std::clamp(width * dock.ratio, minimum, MaxSidebarWidth * scale));
        _lastWidth = width;
        _lastScale = scale;
    }

    float previousWidth = 0.0f;
    if (dock.sidebar && dock.initialized && (resized || trackDrag)) {
        if (auto* right = sidebar()) {
            previousWidth = right->SizeRef.x;
            if (resized)
                right->SizeRef.x = sidebarWidth;
        }
    }

    const bool brand = editorTheme().brand;
    auto* tabFont = brand && !_needsMergedTabFont ? editorTheme().bold : nullptr;
    if (brand)
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, EditorWidgets::dockPadding());
    if (tabFont)
        ImGui::PushFont(tabFont);
    ImGuiDockNodeFlags flags = ImGuiDockNodeFlags_PassthruCentralNode;
    if (brand)
        flags |= ImGuiDockNodeFlags_NoCloseButton;
    ImGui::DockSpaceOverViewport(dock.id, viewport, flags);
    if (tabFont)
        ImGui::PopFont();
    if (brand)
        ImGui::PopStyleVar();
    // Closing the reset menu restores focus to the last submitted window.
    // If it belongs to a rebuilt tab group, focus its primary tab instead.
    for (auto id : _initialTabs) {
        auto* window = ImGui::FindWindowByID(id);
        const auto* focus = GImGui->NavWindow;
        if (window && focus && focus != window && window->DockNode &&
            focus->DockNode == window->DockNode)
            ImGui::FocusWindow(window);
    }
    _initialTabs.clear();
    if (!dock.initialized) {
        initLayout(viewport->Size, sidebarWidth);
        dock.initialized = true;
        ImGui::MarkIniSettingsDirty();
    } else if (trackDrag && previousWidth > 0.0f) {
        if (auto* right = sidebar(); right && right->SizeRef.x != previousWidth)
            dock.ratio = right->SizeRef.x / width;
    }
}

void PanelLayout::initLayout(ImVec2 viewportSize, float sidebarWidth) {
    auto& dock = current().dock();
    dock.sidebar = 0;
    ImGui::DockBuilderRemoveNode(dock.id);
    if (_active >= 0) {
        // Floating windows are outside the dock tree removed above.
        for (const auto& panel : _panels)
            ImGui::ClearWindowSettings(panel->windowName());
    }
    ImGui::DockBuilderAddNode(dock.id, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dock.id, viewportSize);

    if (getLayoutMode() == UILayoutMode::Overlay) {
        ImGui::DockBuilderFinish(dock.id);
        return;
    }

    ImGuiID mainDock = dock.id;
    dock.sidebar = ImGui::DockBuilderSplitNode(mainDock, ImGuiDir_Right,
                                             sidebarWidth / viewportSize.x,
                                             nullptr, &mainDock);
    const auto place = [this](const char* name, ImGuiID node, bool select = false,
                              bool beforeBuiltins = false) {
        if (!*name)
            return;
        const auto* panel = findPanel(name);
        const char* window = panel ? panel->windowName() : name;
        ImGui::DockBuilderDockWindow(window, node);
        // Only change fresh layouts. The native corner grip restores the tab
        // for dragging, and a second docked window always shows the tab bar.
        if (_active >= 0 && editorTheme().brand &&
            (std::string_view(name) == PANEL_VIEWPORT || std::string_view(name) == "Timeline")) {
            auto* dockNode = ImGui::DockBuilderGetNode(node);
            dockNode->SetLocalFlags(dockNode->LocalFlags | ImGuiDockNodeFlags_HiddenTabBar);
        }
        if (select) {
            // Built-in panels are submitted first. Keep the primary tool ahead
            // of those tabs on a fresh layout without sorting restored docks.
            const auto id = ImHashStr(window);
            if (beforeBuiltins) {
                if (auto* live = ImGui::FindWindowByID(id))
                    live->DockOrder = 0;
                else if (auto* saved = ImGui::FindWindowSettingsByID(id))
                    saved->DockOrder = 0;
            }
            ImGui::DockBuilderGetNode(node)->SelectedTabId = ImHashStr("#TAB", 0, id);
            if (editorTheme().brand)
                _initialTabs.push_back(id);
        }
    };
    // Keep the scene hierarchy and selection properties in the same right column.
    const bool editor = getLayoutMode() == UILayoutMode::Editor;
    const Workspace* workspace = editor && _active >= 0 ? &current() : nullptr;
    const auto dockTabs = [&](const auto& tabs, ImGuiID node, bool beforeBuiltins = false) {
        bool selected = false;
        for (const auto& tab : tabs) {
            const bool active = !selected && isPanelOpen(tab.c_str());
            place(tab.c_str(), node, active, beforeBuiltins);
            selected |= active;
        }
        return selected;
    };
    ImGuiID sceneDock;
    const float lower = workspace && !workspace->right.empty()
        ? 1.f - InspectorHeightRatio : InspectorHeightRatio;
    const auto inspectorDock = ImGui::DockBuilderSplitNode(
        dock.sidebar, ImGuiDir_Down, lower, nullptr, &sceneDock);
    const bool hasRight = workspace && dockTabs(workspace->right, sceneDock, true);
    const bool hasInspector = workspace && dockTabs(workspace->inspector, inspectorDock, true);
    place(PANEL_SCENE, sceneDock, workspace && !hasRight);
    place(PANEL_PERFORMANCE, sceneDock);
    place(PANEL_INSPECTOR, inspectorDock, workspace && !hasInspector);
    place(PANEL_RENDERER_DEBUG, inspectorDock);

    const bool cameraSidebar = workspace && !workspace->preview.empty();
    const float tools = editorTheme().brand && !cameraSidebar
        ? std::min(sidebarWidth, BrandStyle::toolWidth * panelScale()) : sidebarWidth;
    const auto splitLeft = [&] {
        const float ratio = tools / (viewportSize.x - sidebarWidth);
        return ImGui::DockBuilderSplitNode(
            mainDock, ImGuiDir_Left, std::min(0.40f, ratio), nullptr, &mainDock);
    };
    if (_active < 0 && !_standalone.left.empty())
        dockTabs(_standalone.left, splitLeft());
    if (editor) {
        // Motion timelines span the tools and viewport. The camera column
        // needs its full height, so its timeline only spans the viewport.
        const auto timeline = [&]() {
            const float em = ImGui::GetFontSize();
            float ratio = TimelineHeightRatio;
            if (editorTheme().brand && workspace->bottom == "Timeline" &&
                (workspace->name == "Retarget" || cameraSidebar)) {
                // A pair of tracks and transport controls fit in four rows.
                const bool wrap = viewportSize.x - sidebarWidth < 42 * em;
                const float rows = workspace->name == "Retarget" && !wrap ? 4.f : 5.f;
                ratio = std::min(rows * ImGui::GetFrameHeightWithSpacing() / viewportSize.y,
                                 MaxTimelineHeightRatio);
            } else if (editorTheme().brand && workspace->bottom == "Timeline") {
                // Allow the graph toolbar to wrap without pushing the tracks out of view.
                const bool wrap = viewportSize.x - sidebarWidth < 76 * em;
                const float height = BrandStyle::timelineHeight * panelScale() +
                                     (wrap ? ImGui::GetFrameHeightWithSpacing() : 0.f);
                ratio = std::min(height / viewportSize.y, MaxTimelineHeightRatio);
            } else if (workspace->name == "Retarget") {
                // Only source and result tracks share space with the joint map.
                const float height = std::clamp(viewportSize.y - RetargetToolAreaHeightEm * em,
                                                MinRetargetTimelineHeightEm * em,
                                                MaxRetargetTimelineHeightEm * em);
                ratio = std::min(height / viewportSize.y, MaxTimelineHeightRatio);
            } else if (!cameraSidebar) {
                // Leave room for contacts and the curve without crowding the tool column.
                const float height = workspace->bottom == "Timeline"
                    ? std::clamp(viewportSize.y - ToolAreaHeightEm * em,
                                 BottomPanelHeightEm * em, TimelineHeightEm * em)
                    : BottomPanelHeightEm * em;
                ratio = std::clamp(height / viewportSize.y, TimelineHeightRatio, MaxTimelineHeightRatio);
            }
            const auto bottom = ImGui::DockBuilderSplitNode(
                mainDock, ImGuiDir_Down, ratio, nullptr, &mainDock);
            place(workspace->bottom.c_str(), bottom);
        };
        const bool hasTimeline = workspace && !workspace->bottom.empty();
        if (hasTimeline && !cameraSidebar)
            timeline();
        if (workspace && !workspace->left.empty()) {
            auto left = splitLeft();
            if (std::any_of(workspace->preview.begin(), workspace->preview.end(),
                            [&](const auto& tab) { return isPanelOpen(tab.c_str()); })) {
                // Leave the output settings the space not needed by a 16:9 preview
                // and its camera and framing controls. Only applies to a new dock.
                float previewRatio = editorTheme().brand ? .46f : .55f;
                if (editorTheme().brand && workspace->name == "Rendering") {
                    const float padding = 2 * ImGui::GetStyle().WindowPadding.y;
                    const float height = (tools - padding) * 9.f / 16.f + padding +
                        BrandStyle::tabHeight * panelScale() + 2 * ImGui::GetFrameHeightWithSpacing();
                    const float dockHeight = ImMax(1.f, ImGui::GetMainViewport()->WorkSize.y);
                    previewRatio = std::clamp(height / dockHeight, .34f, .46f);
                }
                const auto preview = ImGui::DockBuilderSplitNode(
                    left, ImGuiDir_Down, previewRatio, nullptr, &left);
                dockTabs(workspace->preview, preview);
            }
            dockTabs(workspace->left, left);
        }
        if (hasTimeline && cameraSidebar)
            timeline();
        // Reserve a collapsible camera split only inside the remaining viewport.
        // Splitting earlier would shrink the timeline even with the camera closed.
        if (!cameraSidebar && (workspace ? findPanel(PANEL_CAMERA_VIEW) != nullptr
                                        : isPanelOpen(PANEL_CAMERA_VIEW))) {
            const auto camera = ImGui::DockBuilderSplitNode(
                mainDock, ImGuiDir_Down, CameraViewHeightRatio, nullptr, &mainDock);
            place(PANEL_CAMERA_VIEW, camera);
        }
        place(PANEL_VIEWPORT, mainDock);
    }
    ImGui::DockBuilderFinish(dock.id);
}

void PanelLayout::setRetargetReview(bool review) {
    if (_retargetReview == review)
        return;
    _retargetReview = review;
    _selectRetargetTabs = true;
}

bool PanelLayout::canShow(const Panel& panel) const {
    if (&panel == _standaloneTool && _standalone.left.empty())
        return false;
    // Keep the mapping tabs docked and preserve the user's saved visibility.
    if (_retargetReview && current().name == "Retarget" &&
        (panel.name() == "Pair Inspector" || panel.name() == "Motion Output"))
        return false;
    return getLayoutMode() == UILayoutMode::Editor || !isViewportPanel(panel);
}

void PanelLayout::render() {
    for (const auto& panel : _panels) {
        if (panel->isOpen() && canShow(*panel) && !folded(*panel)) {
            panel->buildPanel();
            // Draw a baseline on the active dock tab without replacing native
            // tab selection, dragging, close buttons or overflow handling.
            if (editorTheme().brand) {
                const auto* window = ImGui::FindWindowByName(panel->windowName());
                const auto* node = window ? window->DockNode : nullptr;
                const auto* bar = node ? node->TabBar : nullptr;
                if (bar && bar->Tabs.Size > 1 && bar->VisibleTabId == window->TabId && !node->IsHiddenTabBar() &&
                    bar->CurrFrameVisible == ImGui::GetFrameCount()) {
                    const auto& rect = bar->BarRect;
                    auto* draw = bar->Window->DrawList;
                    draw->PushClipRect(rect.Min, rect.Max, false);
                    for (const auto& tab : bar->Tabs) {
                        if (tab.ID != window->TabId)
                            continue;
                        const float start = rect.Min.x + tab.Offset - bar->ScrollingAnim;
                        const float inset = ImMin(tab.Width * .15f, BrandStyle::gap * panelScale());
                        draw->AddRectFilled({start + inset, rect.Max.y - 2 * panelScale()},
                                            {start + tab.Width - inset, rect.Max.y},
                                            ImGui::GetColorU32(ImGuiCol_CheckMark));
                        break;
                    }
                    draw->PopClipRect();
                }
            }
            // A panel's close button bypasses setPanelOpen().
            if (!panel->isOpen() && _active >= 0)
                current().setOpen(panel->name(), false);
        }
    }

    if (_selectRetargetTabs && current().name == "Retarget") {
        // A returning tab only rejoins its dock after Begin(). Queue selection
        // here so keyboard focus stays with the viewport or the timeline.
        for (const auto* name : {_retargetReview ? PANEL_SCENE : "Pair Inspector",
                                 _retargetReview ? PANEL_INSPECTOR : "Motion Output"}) {
            if (!isPanelOpen(name))
                continue;
            auto* window = ImGui::FindWindowByName(findPanel(name)->windowName());
            if (window && window->DockNode && window->DockNode->TabBar)
                window->DockNode->TabBar->NextSelectedTabId = window->TabId;
        }
        _selectRetargetTabs = false;
    }
}

PanelLayout::PanelMenuItem PanelLayout::menuItem(const Panel& panel) const {
    const char* name = panel.name().c_str();
    const char* caption = panelCaption(panel);
    if (caption && findPanel(caption))
        caption = nullptr;
    return {name, caption ? caption : name, panel.isOpen() && !folded(panel)};
}

void PanelLayout::visitViewPanels(const std::function<void(PanelMenuItem)>& visit) const {
    for (const char* name :
         {PANEL_VIEWPORT, PANEL_CAMERA_VIEW, PANEL_SCENE, PANEL_RENDERER_DEBUG,
          PANEL_PERFORMANCE, PANEL_INSPECTOR}) {
        if (const auto* panel = findPanel(name); panel && canShow(*panel))
            visit(menuItem(*panel));
    }
    bool first = true;
    for (const auto* tool : _tools) {
        if (!canShow(*tool))
            continue;
        auto item = menuItem(*tool);
        item.firstTool = first;
        visit(item);
        first = false;
    }
}

void PanelLayout::togglePanel(const char* name) {
    if (const auto* panel = findPanel(name); panel && canShow(*panel))
        setPanelOpen(name, !panel->isOpen() || folded(*panel));
}

void PanelLayout::panelMenuItem(const Panel& panel) {
    const auto item = menuItem(panel);
    if (canShow(panel) && ImGui::MenuItem(item.label, nullptr, item.visible))
        togglePanel(item.name);
}

void PanelLayout::viewMenu() {
    if (!ImGui::BeginMenu("View"))
        return;
    if (ImGui::BeginMenu("Layout Mode")) {
        for (size_t i = 0; i < layoutModeNames.size(); ++i) {
            const auto mode = static_cast<UILayoutMode>(i);
            if (ImGui::MenuItem(layoutModeNames[i], nullptr, getLayoutMode() == mode))
                setLayoutMode(mode);
        }
        ImGui::EndMenu();
    }
    ImGui::Separator();
    visitViewPanels([&](PanelMenuItem item) {
        if (item.firstTool)
            ImGui::Separator();
        // The KE menu already exposes Add-ons under Settings.
        if (std::string_view(item.name) != PANEL_ADDONS &&
            ImGui::MenuItem(item.label, nullptr, item.visible))
            togglePanel(item.name);
    });
    ImGui::Separator();
    if (ImGui::MenuItem("Reset Dock Layout"))
        resetLayout();
    ImGui::EndMenu();
}

static float menuButtonWidth(const char* label) {
    return std::max(ImGui::GetFrameHeight(), ImGui::CalcTextSize(label, nullptr, true).x +
                                                2 * ImGui::GetStyle().FramePadding.x);
}

bool PanelLayout::menuBarButton(const char* icon, const char* tooltip,
                                bool selected) {
    const auto color = selected ? ImGuiCol_HeaderHovered : ImGuiCol_MenuBarBg;
    ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(color));
    const bool pressed = ImGui::Button(icon, {menuButtonWidth(icon), 0.0f});
    ImGui::PopStyleColor();
    if (selected)
        EditorWidgets::markSelected();
    EditorWidgets::itemTooltip(tooltip);
    return pressed;
}

bool PanelLayout::folded(const Panel& panel) const {
    for (const auto& group : _folded)
        if (std::find(group.begin(), group.end(), &panel) != group.end())
            return true;
    return false;
}

void PanelLayout::dockButtons() {
    const auto* root = ImGui::DockBuilderGetNode(dockSpaceId());
    if (!root || getLayoutMode() == UILayoutMode::Overlay)
        return;
    const auto* viewport = findPanel(PANEL_VIEWPORT);
    const auto* window = viewport && isPanelOpen(PANEL_VIEWPORT)
        ? ImGui::FindWindowByName(viewport->windowName()) : nullptr;
    const auto* anchor = window && window->DockNode ? window->DockNode : root->CentralNode;
    if (!anchor)
        return;

    // Group actual dock siblings of the viewport, including custom splits.
    // Floating windows and tabs sharing the viewport stay where they are.
    const float side = ImGui::GetFrameHeight();
    const float unit = side / 28.f;
    const char* tips[] = {"Toggle left panels", "Toggle bottom panels", "Toggle right panels"};
    for (int i = 0; i < 3; ++i) {
        auto& group = _folded[i];
        const auto* sibling = [anchor, i]() -> const ImGuiDockNode* {
            for (auto* child = anchor; child->ParentNode; child = child->ParentNode) {
                const auto* parent = child->ParentNode;
                const int other = child == parent->ChildNodes[0] ? 1 : 0;
                if (parent->SplitAxis == (i == 1 ? ImGuiAxis_Y : ImGuiAxis_X) &&
                    other == (i == 0 ? 0 : 1) && parent->ChildNodes[other]->IsVisible)
                    return parent->ChildNodes[other];
            }
            return nullptr;
        }();
        const bool expanded = group.empty() && sibling;
        if (i)
            ImGui::SameLine();
        ImGui::PushID(i);
        ImGui::BeginDisabled(!expanded && group.empty());
        if (EditorWidgets::iconButton("##Dock", tips[i], side)) {
            if (i == 0)
                _autoFoldLeft = false;
            if (!group.empty()) {
                group.clear();
            } else {
                for (const auto& panel : _panels) {
                    if (!panel->isOpen() || folded(*panel))
                        continue;
                    const auto* tab = ImGui::FindWindowByName(panel->windowName());
                    for (auto* node = tab ? tab->DockNode : nullptr; node; node = node->ParentNode)
                        if (node == sibling) {
                            group.push_back(panel.get());
                            break;
                        }
                }
            }
        }
        const auto min = ImGui::GetItemRectMin();
        const float x = min.x + 5 * unit, y = min.y + 7 * unit;
        const auto color = ImGui::GetColorU32(expanded ? ImGuiCol_Text : ImGuiCol_TextDisabled);
        auto* draw = ImGui::GetWindowDrawList();
        draw->AddRect({x, y}, {x + 18 * unit, y + 14 * unit}, color, 2 * unit);
        draw->AddRectFilled({x + (i == 2 ? 12 : 2) * unit, y + (i == 1 ? 8 : 2) * unit},
                            {x + (i == 0 ? 6 : 16) * unit, y + 12 * unit}, color, unit);
        ImGui::EndDisabled();
        ImGui::PopID();
    }
}

void PanelLayout::toolbar(const std::function<void(float)>& center, bool showFPS,
                          bool transport) {
    toolbarGaps = {};
    const auto& style = ImGui::GetStyle();
    const float gap = style.ItemSpacing.x;
    const float side = ImGui::GetFrameHeight();
    const float width = ImGui::GetWindowWidth();
    const float left = ImGui::GetCursorPosX();
    const float reserve = transport ? 4 * (side + gap) : 0;
    const float modeWidth = menuButtonWidth("Overlay") + side;
    const float groups = getLayoutMode() == UILayoutMode::Overlay ? 0 : 3 * (side + gap);
    const float end = width - style.WindowPadding.x;
    // At large font sizes even the compact workspace and transport selectors
    // can crowd the dock buttons. Keep all layout actions in one popup then.
    const float minimum = (_active >= 0 ? side + gap : 0) + (transport ? 2 * side + gap : 0);
    const bool compact = left + minimum + groups + modeWidth > end;
    float right = end - (compact ? side : groups + modeWidth);
    const float fpsWidth = ImGui::CalcTextSize("FPS  0000").x + gap;
    showFPS = showFPS && !compact && right - fpsWidth >= left + reserve + 5 * side;
    if (showFPS)
        right -= fpsWidth;

    if (_active >= 0) {
        float tabs = 0;
        const auto tabWidth = [gap](const Workspace& tab) {
            return ImGui::CalcTextSize(tab.name.c_str()).x +
                   BrandStyle::icon * panelScale() + 4 * gap;
        };
        for (auto* tab : _tabs)
            tabs += tabWidth(*tab) + gap;
        // Keep the workspace tabs when playback can move to their right.
        // The transport clamps its own center to the remaining interval.
        const float tabEnd = transport ? right - reserve - 2 * gap : right;
        if (tabs <= tabEnd - left) {
            ImGui::SetCursorPosX(std::clamp((width - tabs - reserve) * .5f, left, tabEnd - tabs));
            toolbarGaps.workspaces = {left, ImGui::GetCursorPosX()};
            for (int i = 0; i < static_cast<int>(_tabs.size()); ++i) {
                const auto& tab = *_tabs[i];
                ImGui::PushID(i);
                if (EditorWidgets::lineButton("##workspace", workspaceIcon(tab.name),
                        tab.name.c_str(), {tabWidth(tab), side}, i == _active, true))
                    _requested = i;
                ImGui::PopID();
            }
        } else {
            const auto* label = current().name.c_str();
            const float room = std::max(side, right - left - reserve - gap);
            const float preferred = menuButtonWidth(label) + side;
            const float size = std::min(preferred, room);
            const bool icon = room < std::min(preferred, 3 * side);
            ImGui::SetNextItemWidth(size);
            if (ImGui::BeginCombo("##Workspace", icon ? nullptr : label,
                                  icon ? ImGuiComboFlags_NoPreview : ImGuiComboFlags_None)) {
                for (int i = 0; i < static_cast<int>(_tabs.size()); ++i) {
                    if (ImGui::Selectable(_tabs[i]->name.c_str(), i == _active))
                        _requested = i;
                    if (i == _active)
                        ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            EditorWidgets::itemTooltip(current().name.c_str());
        }
    }
    if (center)
        center(right - gap);
    toolbarGaps.layout = {ImGui::GetCursorPosX(), right};
    if (right > ImGui::GetCursorPosX())
        ImGui::SetCursorPosX(right);
    if (showFPS) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled("FPS  %d", int(ImGui::GetIO().Framerate));
        ImGui::SetCursorPosX(right + fpsWidth);
    }
    const auto mode = static_cast<size_t>(getLayoutMode());
    if (compact) {
        if (EditorWidgets::iconButton(ICON_FA_LAYER_GROUP "##LayoutMode", "Layout and docks", side))
            ImGui::OpenPopup("##Layouts");
    } else {
        ImGui::SetNextItemWidth(modeWidth);
    }
    if (compact ? ImGui::BeginPopup("##Layouts") : ImGui::BeginCombo("##LayoutMode", layoutModeNames[mode])) {
        for (size_t i = 0; i < layoutModeNames.size(); ++i)
            if (ImGui::Selectable(layoutModeNames[i], mode == i))
                setLayoutMode(static_cast<UILayoutMode>(i));
        if (compact) {
            dockButtons();
            ImGui::EndPopup();
        } else {
            ImGui::EndCombo();
        }
    }
    if (!compact) {
        EditorWidgets::itemTooltip("Layout mode");
        dockButtons();
    }
}

void PanelLayout::layoutButtons(const std::function<void(float)>& center,
                                bool showFPS, bool transport) {
    if (editorTheme().brand) {
        toolbar(center, showFPS, transport);
        return;
    }
    char fpsText[32];
    std::snprintf(fpsText, sizeof(fpsText), "FPS: %d",
                  int(ImGui::GetIO().Framerate));
    const ImGuiStyle& style = ImGui::GetStyle();
    const float textWidth = showFPS ? ImGui::CalcTextSize(fpsText).x : 0.0f;
    const float rightPadding = style.FramePadding.x;
    const float buttonSpacing = style.ItemSpacing.x;
    const float fpsSpacing = style.ItemSpacing.x * 2.0f;
    constexpr auto viewer = ICON_FA_EYE "  Viewer";
    constexpr auto editor = ICON_FA_PEN_TO_SQUARE "  Editor";
    constexpr auto overlay = ICON_FA_LAYER_GROUP "  Overlay";
    const float fullWidth = menuButtonWidth(viewer) + menuButtonWidth(editor) +
                            menuButtonWidth(overlay);
    // Leave the middle of the menu bar available for transport controls.
    const bool labeled = _active >= 0 && ImGui::GetWindowWidth() >= 5 * fullWidth;
    float buttons = labeled ? fullWidth : 3 * ImGui::GetFrameHeight();
    buttons += buttonSpacing * 2;
    float cursorX = ImGui::GetWindowWidth() - buttons - rightPadding;
    showFPS = showFPS && cursorX - fpsSpacing - textWidth >= ImGui::GetCursorPosX();
    if (showFPS)
        cursorX -= fpsSpacing + textWidth;

    // ImGui clips the top border of the main menu but includes the bottom one.
    auto* draw = ImGui::GetWindowDrawList();
    auto clipMax = draw->GetClipRectMax();
    clipMax.y -= style.WindowBorderSize;
    draw->PushClipRect(draw->GetClipRectMin(), clipMax);
    if (center)
        center(cursorX - buttonSpacing);
    if (cursorX > ImGui::GetCursorPosX()) {
        ImGui::SetCursorPosX(cursorX);
    }

    {
        auto layoutButton = [&](const char* label, const char* tooltip,
                                UILayoutMode mode) {
            if (menuBarButton(label, tooltip, getLayoutMode() == mode))
                setLayoutMode(mode);
        };

        layoutButton(labeled ? viewer : ICON_FA_EYE "##ViewerLayout", "Viewer Mode",
                     UILayoutMode::Viewer);
        ImGui::SameLine(0.0f, buttonSpacing);
        layoutButton(labeled ? editor : ICON_FA_PEN_TO_SQUARE "##EditorLayout", "Editor Mode",
                     UILayoutMode::Editor);
        ImGui::SameLine(0.0f, buttonSpacing);
        layoutButton(labeled ? overlay : ICON_FA_LAYER_GROUP "##OverlayLayout", "Overlay Mode",
                     UILayoutMode::Overlay);
        if (showFPS)
            ImGui::SameLine(0.0f, fpsSpacing);
    }
    draw->PopClipRect();
    if (showFPS)
        ImGui::TextDisabled("%s", fpsText);
    ImGui::Spacing();
}

} // namespace KE
