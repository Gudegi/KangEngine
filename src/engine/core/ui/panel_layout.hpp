#pragma once

#include "panel.hpp"
#include <imgui.h>
#include <array>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <set>
#include <vector>

namespace KE {

enum class UILayoutMode {
    Viewer,  // Full-window scene view + docked panels
    Editor,  // Scene view in an interactive viewport panel.
    Overlay, // Full-window scene view + floating panels
};

inline constexpr std::array<const char*, 3> layoutModeNames = {"Viewer", "Editor", "Overlay"};

struct ProjectMenuItem {
    const char* action;
    const char* title;
};

inline constexpr ProjectMenuItem projectFileMenu[] = {
    {"new", "New Project"}, {"project", "Open Project..."}, {"scene", "Open Scene..."},
    {"save", "Save Project"}, {"save_as", "Save Project As..."}, {"export", "Export Scene..."},
};

// Empty spans between toolbar groups, in window-local logical points.
struct ToolbarGaps {
    struct Span {
        float left = 0, right = 0;
        bool contains(float x) const { return left <= x && x < right; }
    };
    Span workspaces, playback, layout;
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
    static constexpr const char* PANEL_ADDONS = "Add-ons";
    static constexpr const char* SCENE_CAPTION = "Scene Graph";
    static constexpr const char* PERFORMANCE_CAPTION = "Profiler";

    void addPanel(std::unique_ptr<Panel> panel);
    void addToolPanel(std::string name, std::function<void()> draw);
    void setStandaloneLeftTool(const char* name, bool available);
    void addWorkspace(std::string name, std::vector<std::string> left,
                      std::string bottom, std::vector<std::string> preview,
                      const std::vector<std::string>& hidden,
                      std::vector<std::string> right, std::vector<std::string> inspector);
    void selectWorkspace(const std::string& name);
    std::string workspace() const;
    bool hasWorkspace() const { return _requested >= 0; }
    void workspaceBar();
    UILayoutMode getLayoutMode() const { return current().mode; }
    void setLayoutMode(UILayoutMode mode);
    Panel* findPanel(const char* name) const;
    bool isPanelOpen(const char* name) const;
    void setPanelOpen(const char* name, bool open);
    void setRetargetReview(bool review);
    void resetLayout();
    ImGuiID dockSpaceId() const { return current().dock().id; }
    void beginDockSpace(float scale = 1.0f);
    void render();
    void viewMenu();
    struct PanelMenuItem {
        const char* name;
        const char* label;
        bool visible;
        bool firstTool = false;
    };
    void visitViewPanels(const std::function<void(PanelMenuItem)>& visit) const;
    void togglePanel(const char* name);
    void panelMenuItem(const Panel& panel);
    static bool menuBarButton(const char* icon, const char* tooltip,
                              bool selected = false);
    void layoutButtons(const std::function<void(float)>& center = {},
                       bool showFPS = true, bool transport = false);
    ToolbarGaps toolbarGaps;

  protected:
    void clearPanels();
    std::string _workspaceIni;
    std::list<std::unique_ptr<Panel>> _panels;

  private:
    bool _needsMergedTabFont = false;
    static constexpr float DefaultSidebarRatio = 0.24f;
    struct Dock {
        ImGuiID id = 0, sidebar = 0;
        // Choose a default once the viewport and the active theme are known.
        float ratio = 0;
        bool initialized = false;
    };
    struct Workspace {
        std::string name, bottom;
        std::vector<std::string> left, preview, right, inspector;
        UILayoutMode mode = UILayoutMode::Viewer;
        std::array<Dock, 3> docks;
        std::set<std::string> defaults;
        std::map<std::string, bool> visibility;

        size_t dockIndex() const { return name.empty() ? 0 : static_cast<size_t>(mode); }
        Dock& dock() { return docks[dockIndex()]; }
        const Dock& dock() const { return docks[dockIndex()]; }
        std::string windowScope() const;
        bool isOpen(const std::string& panel) const;
        void setOpen(const std::string& panel, bool open);
    };
    Workspace _standalone;
    Panel* _standaloneTool = nullptr;
    bool _autoFoldLeft = false;
    // Only registered workspaces get tabs. Disabled add-ons keep their settings.
    std::map<std::string, Workspace> _settings;
    std::vector<Workspace*> _tabs;
    std::vector<Panel*> _tools;
    // Hiding a dock temporarily must not overwrite the user's open tabs.
    std::array<std::vector<Panel*>, 3> _folded;
    bool folded(const Panel& panel) const;
    void dockButtons();
    void toolbar(const std::function<void(float)>& center, bool showFPS, bool transport);
    int _active = -1, _requested = -1;
    bool _applyPending = false;
    bool _retargetReview = false;
    bool _selectRetargetTabs = false;
    // Docking may auto-select the last tab when a reset introduces new windows.
    std::vector<ImGuiID> _initialTabs;
    Workspace& current() { return _active < 0 ? _standalone : *_tabs[_active]; }
    const Workspace& current() const { return _active < 0 ? _standalone : *_tabs[_active]; }
    void loadWorkspaceSettings();
    void applyWorkspace();
    float _lastWidth = 0, _lastScale = 0;
    bool canShow(const Panel& panel) const;
    PanelMenuItem menuItem(const Panel& panel) const;
    void initLayout(ImVec2 viewportSize, float sidebarWidth);
};

} // namespace KE
