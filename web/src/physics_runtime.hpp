#pragma once

#include "scene_input.hpp"
#include "engine/core/app/fixed_step_clock.hpp"

struct ImVec2;

namespace KE {
class Camera;
struct PhysicsConfig;
class PhysicsWorld;
class SceneColliders;
} // namespace KE

namespace KE::Web {

class AssetScene;
struct ImportedAsset;
struct PhysicsActors;

// One PhysX foundation per page. Scene actors and bridge bindings die first.
class PhysicsRuntime {
  public:
    PhysicsRuntime();
    virtual ~PhysicsRuntime();
    void loadScene(SceneInput& scene, Renderer& renderer,
                   RenderBackend& backend);
    ImportedAsset load(const std::string& robotPath = {});
    bool advance(double delta, SceneInput& scene, Renderer& renderer,
                 RenderBackend& backend);
    void drawInspection(SceneColliders& display, const glm::mat4& vp,
                        ImVec2 origin, ImVec2 size,
                        const Scene::Prim* selection) const;
    std::string pickCollider(SceneColliders& display, const glm::mat4& vp,
                             glm::vec2 ndc) const;
    AssetScene& assets() const;
    bool hasRobot() const;
    virtual bool setDriveTarget(const std::string& name, float value);
    void setVisible(Scene::Prim& prim, bool visible);
    void drawPanel(const std::string& selection);
    void drawInspector(Scene::Prim& prim, SceneColliders& display);
    bool drawBodyEditor(const std::string& selection);
    void pause();
    void reset(bool stop) {
        if (stop)
            pause();
        _reset = true;
    }
    bool paused() const { return _clock.isPaused(); }
    void togglePause() { _clock.setPaused(!paused()); }
    void step() {
        _clock.setPaused(true);
        _clock.requestSingleStep();
    }
    void pointer(glm::vec2 ndc, bool down);
    void pick(const RenderPickHit& hit, const std::string& path,
              const glm::mat4& viewProjection);

  protected:
    PhysicsRuntime(PhysicsConfig config, double stepHz);
    PhysicsWorld& world() { return *_world; }
    double stepHz() const { return _clock.getStepHz(); }
    virtual void setup(PhysicsActors& actors);
    virtual void beforeStep(PhysicsActors&) {}
    virtual void afterStep(PhysicsActors&) {}
    virtual void publish(const PhysicsActors&) const {}

  private:
    struct State;
    std::unique_ptr<PhysicsWorld> _world;
    std::unique_ptr<State> _state;
    FixedStepClock _clock;
    bool _embedded = true;
    bool _reset = false;
    bool _fixedBase = true;
    bool _dragging = false;
    glm::vec2 _pointer{};
};

using PhysicsFactory = std::unique_ptr<PhysicsRuntime> (*)(Camera&);
int openPhysics(PhysicsFactory create);
PhysicsRuntime* activePhysics();

} // namespace KE::Web
