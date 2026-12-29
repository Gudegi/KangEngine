#pragma once

#include <functional>
#include <imgui.h>
#include <string>

namespace KE {
class Camera;
class GizmoController;
class Renderer;
class SceneColliders;
struct PhysicsDisplayOptions;
struct SelectionOutlineConfig;
enum class InteractionMode;
namespace Backend {
class Texture;
}

namespace RendererWidgets {

void physicsInspector(PhysicsDisplayOptions& options);
void physicsInspectorContents(SceneColliders* colliders, const std::function<void()>& inspector);
void viewMenu(ImVec2 origin, ImVec2 size, bool editor, SceneColliders* colliders,
              const std::function<void()>& inspector = {},
              const std::function<void()>& renderOutput = {},
              const std::function<void()>& viewControls = {});

bool viewGizmo(Camera& camera, ImVec2 imageMin, ImVec2 imageSize,
               float scale = 1.f);
void shortcutHelp(bool& open, bool keyboard, bool playback, bool simulation,
                  bool force, bool recording, bool editor = false);

struct ViewportTools {
    bool inspect;
    bool edit;
    bool force;
    bool scale = true;
    const char* editRestriction = "Stop the physics preview before editing";
};

InteractionMode transformMenuBar(InteractionMode mode, GizmoController& gizmo,
                                 bool allowScale = true);
InteractionMode viewportToolbox(ImVec2 origin, ImVec2 size,
                                InteractionMode mode, GizmoController& gizmo,
                                ViewportTools enabled,
                                const char* cameraLabel = nullptr,
                                ImVec2* bottomToolSize = nullptr);

// The host supplies platform metrics and scene commands. Renderer settings,
// counters and their ImGui controls have the same owner on both platforms.
void performance(Renderer& renderer, int& statistic, int& window,
                 const std::function<void()>& timingPlot,
                 const std::function<void()>& resourceUsage);
constexpr float maxMoveSpeed = 500.f;
constexpr float minOutlineRadius = 1.f;
constexpr float maxOutlineRadius = 8.f;
// Use a hidden ImGui label ("##Name") so the caption can move above narrow inputs.
const char* debugField(const char* id, float minWidthEm = 6.f);
bool cameraMoveSpeed(float& speed, const char* label = nullptr, bool relative = false);
void selectionOutline(SelectionOutlineConfig& config,
                      const char* (*label)(const char*) = nullptr);
void renderSettings(Renderer& renderer);
bool openFolder(const char* folderUri);

class RenderResultView {
  public:
    bool select(bool hasPrevious);
    void draw(Backend::Texture* texture, std::string path, const char* folderUri,
              int frame, bool hasAlpha);

  private:
    bool _previous = false;
    float _zoom = 1.f;
    // Fraction of the scaled image shared by both results.
    ImVec2 _pan{};
    const char* _status = nullptr;
};

void debug(Renderer& renderer, bool topDown, bool* wireframe,
           const std::function<void()>& interaction,
           const std::function<void()>& lighting,
           bool separateSettings = false);
void viewport(Backend::Texture* texture, bool topDown, ImVec2& contentMin,
              ImVec2& contentSize, ImVec2& imageMin, ImVec2& imageSize);

} // namespace RendererWidgets
} // namespace KE
