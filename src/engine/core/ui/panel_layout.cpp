#include "panel_layout.hpp"
#include <IconsFontAwesome7.h>
#include <imgui_internal.h>
#include <algorithm>
#include <cstdio>

namespace KE {

namespace {
constexpr float MinSidebarWidth = 280.0f;
constexpr float MaxSidebarWidth = 480.0f;
constexpr float MaxSidebarRatio = 0.5f;
constexpr float InspectorHeightRatio = 0.58f;
constexpr float CameraViewHeightRatio = 0.32f;
} // namespace

void PanelLayout::addPanel(std::unique_ptr<Panel> panel) {
    _panels.push_back(std::move(panel));
}

void PanelLayout::setLayoutMode(UILayoutMode mode) {
    if (_layoutMode == mode)
        return;
    _layoutMode = mode;
    setPanelOpen(PANEL_VIEWPORT, _layoutMode == UILayoutMode::Editor);
    setPanelOpen(PANEL_CAMERA_VIEW, false);
    _layoutInitialized = false;
}

Panel* PanelLayout::findPanel(const char* name) {
    for (auto& panel : _panels) {
        if (panel->name() == name)
            return panel.get();
    }
    return nullptr;
}

const Panel* PanelLayout::findPanel(const char* name) const {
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
    if (Panel* panel = findPanel(name)) {
        const bool changed = panel->isOpen() != open;
        panel->setOpen(open);
        if (changed && _layoutMode == UILayoutMode::Editor &&
            (panel->name() == PANEL_CAMERA_VIEW ||
             panel->name() == PANEL_VIEWPORT)) {
            _layoutInitialized = false;
        }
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

    _dockSpaceId = ImGui::GetID("MainDockSpace");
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
    ImGuiID sceneDock = 0;
    const ImGuiID inspectorDock = ImGui::DockBuilderSplitNode(
        _sidebarId, ImGuiDir_Down, InspectorHeightRatio, nullptr, &sceneDock);
    ImGui::DockBuilderDockWindow(PANEL_SCENE, sceneDock);
    ImGui::DockBuilderDockWindow(PANEL_PERFORMANCE, sceneDock);
    ImGui::DockBuilderDockWindow(PANEL_RENDERER_DEBUG, inspectorDock);
    ImGui::DockBuilderDockWindow(PANEL_INSPECTOR, inspectorDock);

    if (_layoutMode == UILayoutMode::Editor) {
        if (isPanelOpen(PANEL_CAMERA_VIEW)) {
            const ImGuiID cameraDock = ImGui::DockBuilderSplitNode(
                mainDock, ImGuiDir_Down, CameraViewHeightRatio, nullptr,
                &mainDock);
            ImGui::DockBuilderDockWindow(PANEL_CAMERA_VIEW, cameraDock);
        }
        ImGui::DockBuilderDockWindow(PANEL_VIEWPORT, mainDock);
    }
    ImGui::DockBuilderFinish(_dockSpaceId);
}

void PanelLayout::render() {
    for (auto& panel : _panels) {
        if (!panel->isOpen())
            continue;
        if (panel->name() == PANEL_VIEWPORT &&
            _layoutMode != UILayoutMode::Editor)
            continue;
        if (panel->name() == PANEL_CAMERA_VIEW &&
            _layoutMode != UILayoutMode::Editor)
            continue;
        panel->buildPanel();
    }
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
    ImGui::Separator();
    for (const char* name :
         {PANEL_VIEWPORT, PANEL_CAMERA_VIEW, PANEL_SCENE, PANEL_RENDERER_DEBUG,
          PANEL_PERFORMANCE, PANEL_INSPECTOR}) {
        if ((name == PANEL_VIEWPORT || name == PANEL_CAMERA_VIEW) &&
            _layoutMode != UILayoutMode::Editor)
            continue;
        if (const Panel* panel = findPanel(name)) {
            if (ImGui::MenuItem(name, nullptr, panel->isOpen()))
                setPanelOpen(name, !panel->isOpen());
        }
    }
    ImGui::Separator();
    if (ImGui::MenuItem("Reset Dock Layout"))
        resetLayout();
    ImGui::EndMenu();
}

bool PanelLayout::menuBarButton(const char* icon, const char* tooltip,
                                bool selected) {
    const auto color = selected ? ImGuiCol_HeaderHovered : ImGuiCol_MenuBarBg;
    ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(color));
    const bool pressed = ImGui::Button(icon, {ImGui::GetFrameHeight(), 0.0f});
    ImGui::PopStyleColor();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
        ImGui::SetTooltip("%s", tooltip);
    return pressed;
}

void PanelLayout::layoutButtons(const std::function<void(float)>& center) {
    char fpsText[32];
    std::snprintf(fpsText, sizeof(fpsText), "FPS: %d",
                  int(ImGui::GetIO().Framerate));
    const ImGuiStyle& style = ImGui::GetStyle();
    const float textWidth = ImGui::CalcTextSize(fpsText).x;
    const float rightPadding = style.FramePadding.x;
    const float buttonWidth = ImGui::GetFrameHeight();
    const float buttonSpacing = style.ItemSpacing.x;
    const float fpsSpacing = style.ItemSpacing.x * 2.0f;
    const float controlsWidth =
        buttonWidth * 3.0f + buttonSpacing * 2.0f + fpsSpacing + textWidth;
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

        layoutButton(ICON_FA_EYE "##ViewerLayout", "Viewer Mode",
                     UILayoutMode::Viewer);
        ImGui::SameLine(0.0f, buttonSpacing);
        layoutButton(ICON_FA_PEN_TO_SQUARE "##EditorLayout", "Editor Mode",
                     UILayoutMode::Editor);
        ImGui::SameLine(0.0f, buttonSpacing);
        layoutButton(ICON_FA_LAYER_GROUP "##OverlayLayout", "Overlay Mode",
                     UILayoutMode::Overlay);
        ImGui::SameLine(0.0f, fpsSpacing);
    }
    draw->PopClipRect();
    ImGui::TextDisabled("%s", fpsText);
    ImGui::Spacing();
}

} // namespace KE
