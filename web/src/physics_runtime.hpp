#pragma once

#include "scene_input.hpp"
#include "engine/core/app/fixed_step_clock.hpp"

namespace KE {
class PhysicsWorld;
}

namespace KE::Web {

struct ImportedAsset;

// One PhysX foundation per page. Scene actors and bridge bindings die first.
class PhysicsRuntime {
  public:
    PhysicsRuntime();
    ~PhysicsRuntime();
    ImportedAsset load(const std::string& robotPath = {});
    bool advance(double delta, SceneInput& scene, Renderer& renderer,
                 RenderBackend& backend);
    void drawPanel(const std::string& selection);
    void drawInspector(const std::string& selection);
    void pause();
    bool paused() const { return _clock.isPaused(); }
    void togglePause() { _clock.setPaused(!paused()); }
    void step() {
        _clock.setPaused(true);
        _clock.requestSingleStep();
    }
    void pointer(glm::vec2 ndc, bool down);
    void pick(const RenderPickHit& hit, const std::string& path,
              const glm::mat4& viewProjection);

  private:
    struct State;
    std::unique_ptr<PhysicsWorld> _world;
    std::unique_ptr<State> _state;
    FixedStepClock _clock;
    bool _reset = false;
    bool _fixedBase = true;
    bool _dragging = false;
    glm::vec2 _pointer{};
};

} // namespace KE::Web
