#pragma once

#include <functional>
#include <imgui.h>

namespace KE {
class Renderer;
enum class InteractionMode;
namespace Backend {
class Texture;
}

namespace RendererWidgets {

struct ViewportTools {
    bool inspect;
    bool edit;
    bool force;
};

InteractionMode viewportToolbox(ImVec2 origin, ImVec2 size,
                                InteractionMode mode, ViewportTools enabled,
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
