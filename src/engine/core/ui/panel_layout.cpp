#include "panel_layout.hpp"
#include <IconsFontAwesome7.h>
#include <imgui_internal.h>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace KE {

namespace {
constexpr float MinSidebarWidth = 280.0f;
constexpr float MaxSidebarWidth = 480.0f;
constexpr float MaxSidebarRatio = 0.5f;
constexpr float InspectorHeightRatio = 0.58f;
constexpr float CameraViewHeightRatio = 0.32f;
constexpr float TimelineHeightRatio = 0.27f;
constexpr float MaxTimelineHeightRatio = 0.40f;
constexpr float TimelineHeightEm = 20.0f;

bool isViewportPanel(const Panel& panel) {
    return panel.name() == PanelLayout::PANEL_VIEWPORT ||
           panel.name() == PanelLayout::PANEL_CAMERA_VIEW;
}

class ToolPanel final : public Panel {
  public:
    ToolPanel(std::string name, std::function<void()> draw)
        : Panel(std::move(name)), _draw(std::move(draw)) {
        setOpen(false);
    }

    void buildPanel() override {
        ImGui::SetNextWindowSize({480, 300}, ImGuiCond_FirstUseEver);
        // Returning to a workspace must not select the last submitted tool tab.
        const bool visible = ImGui::Begin(windowName(), openPtr(),
                                          ImGuiWindowFlags_HorizontalScrollbar |
                                          ImGuiWindowFlags_NoFocusOnAppearing);
        struct WindowGuard {
            bool spacious = false;
            ~WindowGuard() {
                if (spacious)
                    ImGui::PopStyleVar(2);
                ImGui::End();
            }
        } window;
        if (!visible)
            return;

        // Keep short panels such as the timeline and split sidebars compact.
        constexpr int spaciousRows = 18;
        window.spacious = ImGui::GetWindowHeight() >=
                          spaciousRows * ImGui::GetFrameHeightWithSpacing();
        if (window.spacious) {
            const float em = ImGui::GetFontSize();
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {0.5f * em, 0.3f * em});
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.5f * em, 0.45f * em});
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
    _tools.clear();
    _panels.clear();
    _tabs.clear();
    _settings.clear();
    _standalone = {};
    _active = _requested = -1;
    _applyPending = false;
}

void PanelLayout::addToolPanel(std::string name, std::function<void()> draw) {
    auto panel = std::make_unique<ToolPanel>(std::move(name), std::move(draw));
    _tools.push_back(panel.get());
    addPanel(std::move(panel));
}

void PanelLayout::addWorkspace(std::string name, std::vector<std::string> left,
                               std::string bottom, std::vector<std::string> preview,
                               const std::vector<std::string>& hidden) {
    auto& workspace = _settings[name];
    workspace.name = std::move(name);
    workspace.bottom = std::move(bottom);
    workspace.left = std::move(left);
    workspace.preview = std::move(preview);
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
    for (const auto& id : workspace.left)
        setDefault(id, true);
    for (const auto& id : workspace.preview)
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
            if (_requested < 0)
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
        panel->setOpen(workspace.isOpen(panel->name()));
    }
}

void PanelLayout::workspaceBar() {
    if (_active < 0)
        return;
    const float height = ImGui::GetFrameHeightWithSpacing();
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8, 2));
    if (ImGui::BeginViewportSideBar("##Workspaces", ImGui::GetMainViewport(),
                                    ImGuiDir_Up, height, ImGuiWindowFlags_NoDecoration |
                                    ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove)) {
        for (int i = 0; i < static_cast<int>(_tabs.size()); ++i) {
            if (i)
                ImGui::SameLine();
            const auto& label = _tabs[i]->name;
            const float width = ImGui::CalcTextSize(label.c_str()).x + 24;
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
            const auto& colors = ImGui::GetStyle().Colors;
            ImGui::PushStyleColor(ImGuiCol_Text, i == _active ? colors[ImGuiCol_Text] :
                                  ImLerp(colors[ImGuiCol_WindowBg], colors[ImGuiCol_Text], 0.78f));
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
    return panel && panel->isOpen() && (_active < 0 || canShow(*panel));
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
    panel->setOpen(open);
}

void PanelLayout::resetLayout() {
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
    if (_active < 0)
        dock.id = ImGui::GetID("MainDockSpace");
    for (const auto* tab : _tabs)
        for (const auto& other : tab->docks)
            if (other.id && other.id != dock.id)
                ImGui::DockSpace(other.id, {}, ImGuiDockNodeFlags_KeepAliveOnly);
    const bool resized = width != _lastWidth || scale != _lastScale;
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
        sidebarWidth =
            std::min(width * MaxSidebarRatio,
                     std::clamp(width * dock.ratio, MinSidebarWidth * scale,
                                MaxSidebarWidth * scale));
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

    ImGui::DockSpaceOverViewport(dock.id, viewport,
                                 ImGuiDockNodeFlags_PassthruCentralNode);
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
    const auto place = [this](const char* name, ImGuiID node, bool select = false) {
        if (!*name)
            return;
        const auto* panel = findPanel(name);
        const char* window = panel ? panel->windowName() : name;
        ImGui::DockBuilderDockWindow(window, node);
        if (select)
            ImGui::DockBuilderGetNode(node)->SelectedTabId =
                ImHashStr("#TAB", 0, ImHashStr(window));
    };
    // Keep the scene hierarchy and selection properties in the same right column.
    const bool editor = getLayoutMode() == UILayoutMode::Editor;
    const Workspace* workspace = editor && _active >= 0 ? &current() : nullptr;
    ImGuiID sceneDock;
    const auto inspectorDock = ImGui::DockBuilderSplitNode(
        dock.sidebar, ImGuiDir_Down, InspectorHeightRatio, nullptr, &sceneDock);
    place(PANEL_SCENE, sceneDock, workspace != nullptr);
    place(PANEL_PERFORMANCE, sceneDock);
    place(PANEL_INSPECTOR, inspectorDock, workspace != nullptr);
    place(PANEL_RENDERER_DEBUG, inspectorDock);

    if (editor) {
        const bool cameraSidebar = workspace && !workspace->preview.empty();
        // Motion timelines span the tools and viewport. The camera column
        // needs its full height, so its timeline only spans the viewport.
        const auto timeline = [&]() {
            // Keep keys visible below the motion editing and playback controls.
            const float ratio = cameraSidebar ? TimelineHeightRatio :
                std::clamp(TimelineHeightEm * ImGui::GetFontSize() / viewportSize.y,
                           TimelineHeightRatio, MaxTimelineHeightRatio);
            const auto bottom = ImGui::DockBuilderSplitNode(
                mainDock, ImGuiDir_Down, ratio, nullptr, &mainDock);
            place(workspace->bottom.c_str(), bottom);
        };
        const bool hasTimeline = workspace && !workspace->bottom.empty();
        if (hasTimeline && !cameraSidebar)
            timeline();
        if (workspace && !workspace->left.empty()) {
            const auto dockTabs = [&](const auto& tabs, ImGuiID node) {
                bool select = true;
                for (const auto& tab : tabs) {
                    const bool active = select && isPanelOpen(tab.c_str());
                    place(tab.c_str(), node, active);
                    if (active)
                        select = false;
                }
            };
            const float ratio = sidebarWidth / (viewportSize.x - sidebarWidth);
            auto left = ImGui::DockBuilderSplitNode(
                mainDock, ImGuiDir_Left, std::min(0.40f, ratio), nullptr, &mainDock);
            if (std::any_of(workspace->preview.begin(), workspace->preview.end(),
                            [&](const auto& tab) { return isPanelOpen(tab.c_str()); })) {
                const auto preview = ImGui::DockBuilderSplitNode(
                    left, ImGuiDir_Down, 0.55f, nullptr, &left);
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

bool PanelLayout::canShow(const Panel& panel) const {
    return getLayoutMode() == UILayoutMode::Editor || !isViewportPanel(panel);
}

void PanelLayout::render() {
    struct ColorGuard {
        int count = 0;
        void push(ImGuiCol color, const ImVec4& value) {
            ImGui::PushStyleColor(color, value);
            ++count;
        }
        ~ColorGuard() {
            if (count)
                ImGui::PopStyleColor(count);
        }
    } palette;

    // Distinguish editable fields, buttons and headers even on the neutral theme.
    if (_active >= 0) {
        const auto* colors = ImGui::GetStyle().Colors;
        const auto surface = colors[ImGuiCol_WindowBg];
        const auto text = colors[ImGuiCol_Text];
        const auto accent = colors[ImGuiCol_CheckMark];
        palette.push(ImGuiCol_FrameBg, ImLerp(surface, text, 0.09f));
        palette.push(ImGuiCol_FrameBgHovered, ImLerp(surface, accent, 0.26f));
        palette.push(ImGuiCol_HeaderActive, ImLerp(surface, accent, 0.62f));
        palette.push(ImGuiCol_HeaderHovered, ImLerp(surface, accent, 0.36f));
        palette.push(ImGuiCol_TabSelected, ImLerp(surface, accent, 0.20f));
        palette.push(ImGuiCol_Button, ImLerp(surface, text, 0.13f));
        palette.push(ImGuiCol_ButtonHovered, ImLerp(surface, accent, 0.38f));
        palette.push(ImGuiCol_ButtonActive, ImLerp(surface, accent, 0.52f));
        palette.push(ImGuiCol_Header, ImLerp(surface, accent, 0.14f));
        palette.push(ImGuiCol_TextDisabled, ImLerp(surface, text, 0.65f));
        palette.push(ImGuiCol_Separator, ImLerp(surface, text, 0.24f));
    }

    for (const auto& panel : _panels) {
        if (panel->isOpen() && canShow(*panel)) {
            panel->buildPanel();
            // A panel's close button bypasses setPanelOpen().
            if (!panel->isOpen() && _active >= 0)
                current().setOpen(panel->name(), false);
        }
    }
}

void PanelLayout::panelMenuItem(const Panel& panel) {
    const char* name = panel.name().c_str();
    if (canShow(panel) && ImGui::MenuItem(name, nullptr, panel.isOpen()))
        setPanelOpen(name, !panel.isOpen());
}

void PanelLayout::viewMenu() {
    if (!ImGui::BeginMenu("View"))
        return;
    if (ImGui::BeginMenu("Layout Mode")) {
        if (ImGui::MenuItem("Viewer", nullptr,
                            getLayoutMode() == UILayoutMode::Viewer))
            setLayoutMode(UILayoutMode::Viewer);
        if (ImGui::MenuItem("Editor", nullptr,
                            getLayoutMode() == UILayoutMode::Editor))
            setLayoutMode(UILayoutMode::Editor);
        if (ImGui::MenuItem("Overlay", nullptr,
                            getLayoutMode() == UILayoutMode::Overlay))
            setLayoutMode(UILayoutMode::Overlay);
        ImGui::EndMenu();
    }
    ImGui::Separator();
    for (const char* name :
         {PANEL_VIEWPORT, PANEL_CAMERA_VIEW, PANEL_SCENE, PANEL_RENDERER_DEBUG,
          PANEL_PERFORMANCE, PANEL_INSPECTOR}) {
        if (const Panel* panel = findPanel(name))
            panelMenuItem(*panel);
    }
    if (!_tools.empty()) {
        ImGui::Separator();
        for (const auto* tool : _tools)
            if (tool->name() != PANEL_ADDONS)
                panelMenuItem(*tool);
    }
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
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
        ImGui::SetTooltip("%s", tooltip);
    return pressed;
}

void PanelLayout::layoutButtons(const std::function<void(float)>& center,
                                bool showFPS) {
    char fpsText[32];
    std::snprintf(fpsText, sizeof(fpsText), "FPS: %d",
                  int(ImGui::GetIO().Framerate));
    const ImGuiStyle& style = ImGui::GetStyle();
    const float textWidth = showFPS ? ImGui::CalcTextSize(fpsText).x : 0.0f;
    const float rightPadding = style.FramePadding.x;
    const float buttonSpacing = style.ItemSpacing.x;
    const float fpsSpacing = showFPS ? style.ItemSpacing.x * 2.0f : 0.0f;
    constexpr auto viewer = ICON_FA_EYE "  Viewer";
    constexpr auto editor = ICON_FA_PEN_TO_SQUARE "  Editor";
    constexpr auto overlay = ICON_FA_LAYER_GROUP "  Overlay";
    const float fullWidth = menuButtonWidth(viewer) + menuButtonWidth(editor) +
                            menuButtonWidth(overlay);
    // Leave the middle of the menu bar available for transport controls.
    const bool labeled = _active >= 0 && ImGui::GetWindowWidth() >= 5 * fullWidth;
    const float controlsWidth = (labeled ? fullWidth : 3 * ImGui::GetFrameHeight()) +
                                buttonSpacing * 2 + fpsSpacing + textWidth;
    const float cursorX =
        ImGui::GetWindowWidth() - controlsWidth - rightPadding;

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
