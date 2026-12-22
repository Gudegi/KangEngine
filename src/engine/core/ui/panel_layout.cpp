#include "panel_layout.hpp"
#include <IconsFontAwesome7.h>
#include <imgui_internal.h>
#include <algorithm>
#include <cstdio>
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

void PanelLayout::addPanel(std::unique_ptr<Panel> panel) {
    for (auto& workspace : _workspaces)
        workspace.open.push_back(panel->isOpen());
    if (_active >= 0)
        panel->setWorkspace(_workspaces[_active].name);
    _panels.push_back(std::move(panel));
}

void PanelLayout::clearPanels() {
    _tools.clear();
    _panels.clear();
    _workspaces.clear();
    _active = _requested = -1;
    _layoutInitialized = false;
}

void PanelLayout::addToolPanel(std::string name, std::function<void()> draw) {
    auto panel = std::make_unique<ToolPanel>(std::move(name), std::move(draw));
    _tools.push_back(panel.get());
    addPanel(std::move(panel));
}

void PanelLayout::addWorkspace(std::string name, std::vector<std::string> left,
                               std::string bottom, std::vector<std::string> preview,
                               const std::vector<std::string>& hidden) {
    Workspace workspace{std::move(name), std::move(bottom), std::move(left),
                        std::move(preview)};
    for (const auto& panel : _panels)
        workspace.open.push_back(panel->isOpen());

    const auto setOpen = [&](const std::string& id, bool open) {
        const auto it = std::find_if(_panels.begin(), _panels.end(),
            [&](const auto& panel) { return panel->name() == id; });
        if (it == _panels.end())
            throw std::invalid_argument("Unknown workspace panel: " + id);
        workspace.open[std::distance(_panels.begin(), it)] = open;
    };
    for (const auto& id : hidden)
        setOpen(id, false);
    for (const auto& id : workspace.left)
        setOpen(id, true);
    for (const auto& id : workspace.preview)
        setOpen(id, true);
    if (!workspace.bottom.empty())
        setOpen(workspace.bottom, true);
    _workspaces.push_back(std::move(workspace));
}

void PanelLayout::selectWorkspace(const std::string& name) {
    for (size_t i = 0; i < _workspaces.size(); ++i) {
        if (_workspaces[i].name == name) {
            _requested = static_cast<int>(i);
            return;
        }
    }
    throw std::invalid_argument("Unknown workspace: " + name);
}

std::string PanelLayout::workspace() const {
    return _active < 0 ? "" : _workspaces[_active].name;
}

void PanelLayout::switchWorkspace() {
    // Switch before submitting any windows. Each dock tree keeps its own splits.
    auto* old = _active >= 0 ? &_workspaces[_active] : nullptr;
    if (old) {
        old->mode = _layoutMode;
        old->sidebar = _sidebarId;
        old->ratio = _sidebarRatio;
    }
    _active = _requested;
    auto& next = _workspaces[_active];
    _layoutMode = next.mode;
    _sidebarId = next.sidebar;
    _sidebarRatio = next.ratio;
    _layoutInitialized = next.dock != 0;
    _lastWidth = 0;
    if (!next.dock)
        next.dock = ImGui::GetID(next.name.c_str());
    size_t i = 0;
    for (auto& panel : _panels) {
        if (old)
            old->open.at(i) = panel->isOpen();
        panel->setWorkspace(next.name);
        panel->setOpen(next.open.at(i));
        ++i;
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
        for (int i = 0; i < static_cast<int>(_workspaces.size()); ++i) {
            if (i)
                ImGui::SameLine();
            const auto& label = _workspaces[i].name;
            const float width = ImGui::CalcTextSize(label.c_str()).x + 24;
            const float more = i + 1 < static_cast<int>(_workspaces.size())
                                   ? ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.x
                                   : 0.f;
            if (width + more > ImGui::GetContentRegionAvail().x) {
                const char* preview = _active >= i ? _workspaces[_active].name.c_str() : "More";
                ImGui::SetNextItemWidth(-1);
                if (ImGui::BeginCombo("##MoreWorkspaces", preview)) {
                    for (int j = i; j < static_cast<int>(_workspaces.size()); ++j) {
                        if (ImGui::Selectable(_workspaces[j].name.c_str(), j == _active))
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
    if (_layoutMode == mode)
        return;
    _layoutMode = mode;
    setPanelOpen(PANEL_VIEWPORT, _layoutMode == UILayoutMode::Editor);
    setPanelOpen(PANEL_CAMERA_VIEW, false);
    _layoutInitialized = false;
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
    return panel ? panel->isOpen() : false;
}

void PanelLayout::setPanelOpen(const char* name, bool open) {
    size_t i = 0;
    for (const auto& panel : _panels) {
        if (panel->name() != name) {
            ++i;
            continue;
        }
        // A tool can request a workspace and open its timeline in the same frame.
        // The old layout stays live until the next dock space begins.
        if (_requested != _active && !isViewportPanel(*panel)) {
            _workspaces[_requested].open.at(i) = open;
            return;
        }
        const bool changed = panel->isOpen() != open;
        panel->setOpen(open);
        if (changed && _layoutMode == UILayoutMode::Editor && isViewportPanel(*panel)) {
            _layoutInitialized = false;
        }
        return;
    }
}

void PanelLayout::resetLayout() {
    // Only an explicit reset discards the user's preferred split.
    _sidebarRatio = DefaultSidebarRatio;
    _layoutInitialized = false;
}

void PanelLayout::beginDockSpace(float scale) {
    const ImGuiIO& io = ImGui::GetIO();
    if (!(io.ConfigFlags & ImGuiConfigFlags_DockingEnable))
        return;

    const auto* viewport = ImGui::GetMainViewport();
    const float width = viewport->Size.x;
    if (width <= 0.0f)
        return;

    if (_requested != _active)
        switchWorkspace();
    _dockSpaceId = _active < 0 ? ImGui::GetID("MainDockSpace") : _workspaces[_active].dock;
    for (const auto& workspace : _workspaces) {
        if (workspace.dock && workspace.dock != _dockSpaceId)
            ImGui::DockSpace(workspace.dock, {}, ImGuiDockNodeFlags_KeepAliveOnly);
    }
    const bool resized = width != _lastWidth || scale != _lastScale;
    const bool trackDrag = _layoutInitialized && !resized && io.MouseDown[0];

    // Leave custom arrangements alone if the original right split moved.
    const auto sidebar = [this]() -> ImGuiDockNode* {
        auto* node = ImGui::DockBuilderGetNode(_sidebarId);
        auto* parent = node ? node->ParentNode : nullptr;
        if (!parent || parent->ID != _dockSpaceId ||
            parent->SplitAxis != ImGuiAxis_X || parent->ChildNodes[1] != node)
            return nullptr;
        return node;
    };

    // ImGui keeps the non-central dock fixed in pixels. Adjust its reference
    // before layout, preserving the preferred ratio through width clamps.
    float sidebarWidth = 0.0f;
    if (!_layoutInitialized || resized) {
        sidebarWidth =
            std::min(width * MaxSidebarRatio,
                     std::clamp(width * _sidebarRatio, MinSidebarWidth * scale,
                                MaxSidebarWidth * scale));
        _lastWidth = width;
        _lastScale = scale;
    }

    float previousWidth = 0.0f;
    if (_sidebarId && _layoutInitialized && (resized || trackDrag)) {
        if (auto* right = sidebar()) {
            previousWidth = right->SizeRef.x;
            if (resized)
                right->SizeRef.x = sidebarWidth;
        }
    }

    ImGui::DockSpaceOverViewport(_dockSpaceId, viewport,
                                 ImGuiDockNodeFlags_PassthruCentralNode);
    if (!_layoutInitialized) {
        initLayout(viewport->Size, sidebarWidth);
        _layoutInitialized = true;
    } else if (trackDrag && previousWidth > 0.0f) {
        if (auto* right = sidebar(); right && right->SizeRef.x != previousWidth)
            _sidebarRatio = right->SizeRef.x / width;
    }
}

void PanelLayout::initLayout(ImVec2 viewportSize, float sidebarWidth) {
    _sidebarId = 0;
    ImGui::DockBuilderRemoveNode(_dockSpaceId);
    ImGui::DockBuilderAddNode(_dockSpaceId, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(_dockSpaceId, viewportSize);

    if (_layoutMode == UILayoutMode::Overlay) {
        ImGui::DockBuilderFinish(_dockSpaceId);
        return;
    }

    ImGuiID mainDock = _dockSpaceId;
    _sidebarId = ImGui::DockBuilderSplitNode(mainDock, ImGuiDir_Right,
                                             sidebarWidth / viewportSize.x,
                                             nullptr, &mainDock);
    const auto dock = [this](const char* name, ImGuiID node, bool select = false) {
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
    const bool editor = _layoutMode == UILayoutMode::Editor;
    const Workspace* workspace = editor && _active >= 0 ? &_workspaces[_active] : nullptr;
    ImGuiID sceneDock;
    const auto inspectorDock = ImGui::DockBuilderSplitNode(
        _sidebarId, ImGuiDir_Down, InspectorHeightRatio, nullptr, &sceneDock);
    dock(PANEL_SCENE, sceneDock, workspace != nullptr);
    dock(PANEL_PERFORMANCE, sceneDock);
    dock(PANEL_INSPECTOR, inspectorDock, workspace != nullptr);
    dock(PANEL_RENDERER_DEBUG, inspectorDock);

    if (editor) {
        const bool cameraSidebar = workspace && !workspace->preview.empty();
        if (!cameraSidebar && isPanelOpen(PANEL_CAMERA_VIEW)) {
            const auto camera = ImGui::DockBuilderSplitNode(
                mainDock, ImGuiDir_Down, CameraViewHeightRatio, nullptr, &mainDock);
            dock(PANEL_CAMERA_VIEW, camera);
        }
        // Motion timelines span the tools and viewport. The camera column
        // needs its full height, so its timeline only spans the viewport.
        const auto timeline = [&]() {
            // Keep keys visible below the motion editing and playback controls.
            const float ratio = cameraSidebar ? TimelineHeightRatio :
                std::clamp(TimelineHeightEm * ImGui::GetFontSize() / viewportSize.y,
                           TimelineHeightRatio, MaxTimelineHeightRatio);
            const auto bottom = ImGui::DockBuilderSplitNode(
                mainDock, ImGuiDir_Down, ratio, nullptr, &mainDock);
            dock(workspace->bottom.c_str(), bottom);
        };
        const bool hasTimeline = workspace && !workspace->bottom.empty();
        if (hasTimeline && !cameraSidebar)
            timeline();
        if (workspace && !workspace->left.empty()) {
            const auto dockTabs = [&](const auto& tabs, ImGuiID node) {
                bool select = true;
                for (const auto& tab : tabs) {
                    const bool active = select && isPanelOpen(tab.c_str());
                    dock(tab.c_str(), node, active);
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
        dock(PANEL_VIEWPORT, mainDock);
    }
    ImGui::DockBuilderFinish(_dockSpaceId);
}

bool PanelLayout::canShow(const Panel& panel) const {
    return _layoutMode == UILayoutMode::Editor || !isViewportPanel(panel);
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

    for (const auto& panel : _panels)
        if (panel->isOpen() && canShow(*panel))
            panel->buildPanel();
}

void PanelLayout::viewMenu() {
    if (!ImGui::BeginMenu("View"))
        return;
    if (ImGui::BeginMenu("Layout Mode")) {
        if (ImGui::MenuItem("Viewer", nullptr,
                            _layoutMode == UILayoutMode::Viewer))
            setLayoutMode(UILayoutMode::Viewer);
        if (ImGui::MenuItem("Editor", nullptr,
                            _layoutMode == UILayoutMode::Editor))
            setLayoutMode(UILayoutMode::Editor);
        if (ImGui::MenuItem("Overlay", nullptr,
                            _layoutMode == UILayoutMode::Overlay))
            setLayoutMode(UILayoutMode::Overlay);
        ImGui::EndMenu();
    }
    const auto menuItem = [this](const Panel& panel) {
        const char* name = panel.name().c_str();
        if (canShow(panel) && ImGui::MenuItem(name, nullptr, panel.isOpen()))
            setPanelOpen(name, !panel.isOpen());
    };
    ImGui::Separator();
    for (const char* name :
         {PANEL_VIEWPORT, PANEL_CAMERA_VIEW, PANEL_SCENE, PANEL_RENDERER_DEBUG,
          PANEL_PERFORMANCE, PANEL_INSPECTOR}) {
        if (const Panel* panel = findPanel(name))
            menuItem(*panel);
    }
    if (!_tools.empty()) {
        ImGui::Separator();
        for (const auto* tool : _tools)
            menuItem(*tool);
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
