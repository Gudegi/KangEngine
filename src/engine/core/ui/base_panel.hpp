///
/// Author Kyungwon Kang, 2024/11
///

#ifndef _BASE_PANEL_HPP_
#define _BASE_PANEL_HPP_
#include "imgui.h"
#include "panel_layout.hpp"
#include "scene_tree.hpp"
#include "camera_view_controls.hpp"
#include "engine/core/diagnostics/resource_monitor.hpp"
#include "engine/scene/native/token.hpp"
#include "engine/scene/types/camera.hpp"
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <string>
#include <map>

namespace KE {

class App;
class Camera;
struct RenderImage;
struct RayPickResult;
namespace Backend { class Texture; }
namespace Scene { class Prim; }

class PerformancePanel : public Panel {
  private:
    App* _app;
    int _profileStatistic = 0;
    int _profileWindow = 120;
    float _profileTargetFps = 0.0f;
    bool _profileTargetInitialized = false;
    ResourceMonitor _resourceMonitor;
    struct MemoryPeaks {
        std::optional<uint64_t> system, process;
    };
    std::map<std::string, MemoryPeaks> _memoryPeaks;
    void buildTimingPlot();
    void buildResourceUsage();
    void buildMemoryUsage(const char* label, const std::string& key,
                          std::optional<uint64_t> system,
                          std::optional<uint64_t> process,
                          std::optional<uint64_t> capacity,
                          const char* tooltip);

  public:
    PerformancePanel(App* app = nullptr);
    ~PerformancePanel();
    void buildProfiler();
    virtual void buildPanel();
};

class RendererDebugPanel : public Panel {
  private:
    App* _app;

  public:
    RendererDebugPanel(App* app);
    ~RendererDebugPanel();
    virtual void buildPanel();
};

class InspectorPanel : public Panel {
  private:
    App* _app;
    bool _showWorld = false;
    std::vector<Scene::Token> _attributeNames;

  public:
    explicit InspectorPanel(App* app);
    std::function<bool(Scene::Prim*)> drawPreviewInspector;
    ~InspectorPanel();
    virtual void buildPanel();
};

class MenuBarPanel : public Panel {
  private:
    App* _app;
    std::unique_ptr<Backend::Texture> _logo;
    void loadLogo();
    std::vector<std::string> _recentFiles;
    std::string _sceneDialog;
    std::string _sceneToOpen;
    void openSceneDialog();
    void saveSceneFile(const std::string& path);

  public:
    MenuBarPanel(App* app);
    std::function<void()> drawFileTools;
    std::pair<std::string, std::string> welcome();
    static std::string addScenePrim(App& app, const std::string& kind);
    ~MenuBarPanel();
    virtual void buildPanel();
};

class ViewportPanel : public Panel {
  private:
    App* _app = nullptr;
    Camera* _camera = nullptr;
    std::string _cameraLabel;
    ImVec2 _contentMin = {0.0f, 0.0f};
    ImVec2 _contentSize = {0.0f, 0.0f};
    ImVec2 _imageMin = {0.0f, 0.0f};
    ImVec2 _imageSize = {0.0f, 0.0f};
    ImVec2 _bottomToolSize = {};
    bool _hovered = false;
    bool _focused = false;
    bool _viewGuizmoCapturesMouse = false;

  public:
    // Linear scene color shared by the editor stage and the viewport margins.
    static constexpr glm::vec4 defaultBackground{.012f, .014f, .018f, 1.f};
    std::function<std::string(const RayPickResult&)> describeHover;
    std::function<bool()> toolOwnsInput;
    std::function<void()> drawHeader, drawOverlay;
    std::string hoverLabel;
    explicit ViewportPanel(App* app, Camera* camera,
                           std::string name = PanelLayout::PANEL_VIEWPORT,
                           std::string cameraLabel = "Main Camera");
    ~ViewportPanel();
    virtual void buildPanel();
    const std::string& cameraLabel() const { return _cameraLabel; }
    void setCameraLabel(std::string cameraLabel);
    Camera* camera() { return _camera; }
    const Camera* camera() const { return _camera; }
    void setCamera(Camera* camera) { _camera = camera; }
    ImVec2 contentMin() const { return _contentMin; }
    ImVec2 contentSize() const { return _contentSize; }
    ImVec2 imageMin() const { return _imageMin; }
    ImVec2 imageSize() const { return _imageSize; }
    ImVec2 bottomToolSize() const { return _bottomToolSize; }
    std::pair<ImVec2, ImVec2> toolBounds() const;
    bool isHovered() const { return _hovered; }
    bool isFocused() const { return _focused; }
    bool viewGuizmoCapturesMouse() const { return _viewGuizmoCapturesMouse; }
};

class CameraViewPanel : public Panel {
  private:
    App* _app = nullptr;
    ImVec2 _imageMin = {0.0f, 0.0f};
    ImVec2 _imageSize = {0.0f, 0.0f};
    CameraViewControls _controls;
    // An output size is configured only by the desktop authoring workspace.
    int _outputWidth = 0, _outputHeight = 0;
    bool _includeDebug = false, _thirds = false, _matchOutput = true;
    struct LockedView {
        Camera camera;
        std::string path;
    };
    std::optional<LockedView> _locked;
    const Camera& currentView() const;
    Backend::Texture* renderPreview(int width, int height, float aspect,
                                    bool transparent = false, RenderImage* capture = nullptr);
    void drawFraming(Scene::Prim*& activeCamera);
    std::string _lastSaveStatus;

  public:
    explicit CameraViewPanel(App* app,
                             std::string name = PanelLayout::PANEL_CAMERA_VIEW);
    ~CameraViewPanel();
    void configureOutput(int width, int height, bool includeDebug);
    void unlock() { _locked.reset(); }
    RenderImage captureOutput(bool transparent);
    virtual void buildPanel();
};

class ScenePanel : public Panel {
  private:
    App* _app;
    SceneTree _tree;
    std::string _moveError;

  public:
    ScenePanel(App* app);
    ~ScenePanel();
    void revealGroup(const std::string& path) {
        if (!_tree.filtering())
            _tree.revealParent(path);
    }
    virtual void buildPanel();
};

} // namespace KE

#endif
