#include "scene_physics_preview.hpp"

#include "fixed_step_clock.hpp"
#include "engine/scene/component/scene_physics_system.hpp"
#include "engine/scene/component/scene_physics_session.hpp"
#include "engine/scene/native/prim.hpp"
#include "physics/force_drag_controller.hpp"

namespace KE::Scene {

struct ScenePhysicsPreview::Session {
    explicit Session(PhysicsConfig config)
        : world(config), system(world.getScenePhysicsSystem()) {
        clock.setStepHz(1.0 / config.dt);
    }

    PhysicsWorld world;
    ScenePhysicsSystem& system;
    FixedStepClock clock;
    ForceDragController drag;
    glm::vec3 target{0.f};
    size_t registered = 0;
    ScenePhysicsSession poses;
};

ScenePhysicsPreview::ScenePhysicsPreview() = default;
ScenePhysicsPreview::~ScenePhysicsPreview() { stop(); }

PhysicsWorld* ScenePhysicsPreview::world() const {
    return _session ? &_session->world : nullptr;
}

bool ScenePhysicsPreview::paused() const {
    return _session && _session->clock.isPaused();
}

bool ScenePhysicsPreview::apply(Action action, Prim& root, UpAxis axis) {
    _error.clear();
    try {
        switch (action) {
        case Action::Toggle:
            if (running())
                pause();
            else
                play(root, axis);
            break;
        case Action::Step:
            if (!active())
                play(root, axis);
            pause();
            _session->clock.requestSingleStep();
            break;
        case Action::Reset:
            reset();
            break;
        case Action::Stop:
            stop();
            break;
        }
    } catch (const std::exception& e) {
        _error = e.what();
        return false;
    }
    return true;
}

void ScenePhysicsPreview::play(Prim& root, UpAxis axis) {
    if (_session) {
        _session->clock.setPaused(false);
        return;
    }
    if (axis != UpAxis::Z && axis != UpAxis::Y)
        throw std::invalid_argument("Scene physics requires Z-up or Y-up");
    auto config =
        axis == UpAxis::Z ? PhysicsConfig::zUp() : PhysicsConfig::yUp();
    // Small editor scenes use the calling thread. WASM has no worker pool.
    config.cpuDispatcherThreads = 0;
    config.dt = 1.f / 240;
    auto session = std::make_unique<Session>(config);
    session->system.registerSubtree(root);
    session->registered = session->system.registrationCount();
    if (!session->registered)
        throw std::invalid_argument("No authored physics bodies in this scene");

    session->poses.captureRegistered(root);
    _session = std::move(session);
    _session->system.syncAfterSimulation();
}

void ScenePhysicsPreview::pause() {
    if (_session) {
        endDrag();
        _session->clock.setPaused(true);
    }
}

void ScenePhysicsPreview::reset() {
    if (_session) {
        endDrag();
        _session->clock.reset();
        _session->system.reset();
    }
}

void ScenePhysicsPreview::stop() {
    _error.clear();
    if (!_session)
        return;
    _session->drag.clearBindings();
    _session->system.clear();
    _session.reset();
}

bool ScenePhysicsPreview::advance(double elapsed) {
    if (!_session)
        return false;
    auto& s = *_session;
    // A removed body also invalidates any active force binding.
    if (s.system.registrationCount() != s.registered) {
        stop();
        return true;
    }
    int steps = s.clock.advance(elapsed);
    if (!steps)
        return false;
    s.system.syncBeforeSimulation();
    for (int i = 0; i < steps; ++i) {
        if (s.drag.active())
            s.drag.update(s.target);
        s.world.step();
    }
    s.system.syncAfterSimulation();
    return true;
}

void ScenePhysicsPreview::beginDrag(const RayPickResult& pick) {
    if (running()) {
        _session->target = pick.position;
        _session->system.beginDrag(_session->drag, pick, pick.position);
    }
}

void ScenePhysicsPreview::updateDrag(glm::vec3 target) {
    if (_session)
        _session->target = target;
}

void ScenePhysicsPreview::endDrag() {
    if (_session)
        _session->drag.clearBindings();
}

} // namespace KE::Scene
