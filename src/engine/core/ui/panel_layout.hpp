#pragma once

#include "panel.hpp"
#include <imgui.h>
#include <functional>
#include <list>
#include <memory>
#include <vector>

namespace KE {

enum class UILayoutMode {
    Viewer,  // Full-window scene view + docked panels
    Editor,  // Scene view in an interactive viewport panel.
    Overlay, // Full-window scene view + floating panels
};

// Shared docking, panel visibility and menu state. Each host owns its ImGui
// context and registers panels backed by its own scene and input sources.
class PanelLayout {
  public:
    PanelLayout() = default;
    PanelLayout(const PanelLayout&) = delete;
    PanelLayout& operator=(const PanelLayout&) = delete;

    static constexpr const char* PANEL_SCENE = "Scene";
    static constexpr const char* PANEL_RENDERER_DEBUG = "Renderer Debug";
    static constexpr const char* PANEL_PERFORMANCE = "Performance";
    static constexpr const char* PANEL_INSPECTOR = "Inspector";
    static constexpr const char* PANEL_VIEWPORT = "Viewport";
    static constexpr const char* PANEL_CAMERA_VIEW = "Camera View";

    void addPanel(std::unique_ptr<Panel> panel);
    void addToolPanel(std::string name, std::function<void()> draw);
    void addWorkspace(std::string name, std::vector<std::string> left,
                      std::string bottom, std::vector<std::string> preview,
                      const std::vector<std::string>& hidden);
    void selectWorkspace(const std::string& name);
    std::string workspace() const;
    void workspaceBar();
    UILayoutMode getLayoutMode() const { return _layoutMode; }
    void setLayoutMode(UILayoutMode mode);
    Panel* findPanel(const char* name) const;
    bool isPanelOpen(const char* name) const;
    void setPanelOpen(const char* name, bool open);
    void resetLayout();
    ImGuiID dockSpaceId() const { return _dockSpaceId; }
    void beginDockSpace(float scale = 1.0f);
    void render();
    void viewMenu();
    static bool menuBarButton(const char* icon, const char* tooltip,
                              bool selected = false);
    void layoutButtons(const std::function<void(float)>& center = {},
                       bool showFPS = true);

  protected:
    void clearPanels();
    std::list<std::unique_ptr<Panel>> _panels;

  private:
    static constexpr float DefaultSidebarRatio = 0.24f;
    struct Workspace {
        std::string name, bottom;
        std::vector<std::string> left, preview;
        ImGuiID dock = 0, sidebar = 0;
        float ratio = DefaultSidebarRatio;
        UILayoutMode mode = UILayoutMode::Editor;
        std::vector<bool> open;
    };
    std::vector<Workspace> _workspaces;
    std::vector<Panel*> _tools;
    int _active = -1, _requested = -1;
    void switchWorkspace();
    UILayoutMode _layoutMode = UILayoutMode::Viewer;
    ImGuiID _dockSpaceId = 0;
    ImGuiID _sidebarId = 0;
    float _sidebarRatio = DefaultSidebarRatio;
    float _lastWidth = 0, _lastScale = 0;
    bool _layoutInitialized = false;
    bool canShow(const Panel& panel) const;
    void initLayout(ImVec2 viewportSize, float sidebarWidth);
};

} // namespace KE
