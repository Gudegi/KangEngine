#pragma once

#include <functional>
#include <imgui.h>

namespace KE {
class Camera;
class GizmoController;
class Renderer;
class SceneColliders;
struct PhysicsDisplayOptions;
enum class InteractionMode;
namespace Backend {
class Texture;
}

namespace RendererWidgets {

void physicsInspector(PhysicsDisplayOptions& options);
void viewMenu(ImVec2 origin, ImVec2 size, bool editor, SceneColliders* colliders,
              const std::function<void()>& inspector = {},
              const std::function<void()>& renderOutput = {});

bool viewGizmo(Camera& camera, ImVec2 imageMin, ImVec2 imageSize,
               float scale = 1.f);
void shortcutHelp(bool& open, bool keyboard, bool playback, bool simulation,
                  bool force, bool recording);

struct ViewportTools {
    bool inspect;
    bool edit;
    bool force;
};

InteractionMode transformMenuBar(InteractionMode mode, GizmoController& gizmo);
InteractionMode viewportToolbox(ImVec2 origin, ImVec2 size,
                                InteractionMode mode, GizmoController& gizmo,
                                ViewportTools enabled,
                                const char* cameraLabel = nullptr);

// The host supplies platform metrics and scene commands. Renderer settings,
// counters and their ImGui controls have the same owner on both platforms.
void performance(Renderer& renderer, int& statistic, int& window,
                 const std::function<void()>& timingPlot,
                 const std::function<void()>& resourceUsage);
void debug(Renderer& renderer, bool topDown, bool* wireframe,
           const std::function<void()>& interaction,
           const std::function<void()>& lighting);
void viewport(Backend::Texture* texture, bool topDown, ImVec2& contentMin,
              ImVec2& contentSize, ImVec2& imageMin, ImVec2& imageSize);

} // namespace RendererWidgets
} // namespace KE
