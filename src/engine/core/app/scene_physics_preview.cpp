#include "scene_physics_preview.hpp"

#include "engine/scene/component/scene_physics_system.hpp"
#include "engine/scene/component/scene_physics_session.hpp"
#include "engine/scene/native/prim.hpp"
#include "physics/force_drag_controller.hpp"

namespace KE::Scene {

namespace {
class PhysXPreview final : public ScenePhysicsPreview::Session {
  public:
    PhysXPreview(Prim& root, PhysicsConfig config)
        : _world(config), _system(_world.getScenePhysicsSystem()) {
        _system.registerSubtree(root);
        _registered = _system.registrationCount();
        if (!_registered)
            throw std::invalid_argument("No authored physics bodies in this scene");
        _poses.captureRegistered(root);
        _system.syncAfterSimulation();
    }

    ~PhysXPreview() override {
        endDrag();
        _system.clear();
    }

    PhysicsWorld* world() override { return &_world; }

    bool advance(int steps) override {
        // A removed body also invalidates any active force binding.
        if (_system.registrationCount() != _registered)
            return false;
        if (steps) {
            _system.syncBeforeSimulation();
            for (int i = 0; i < steps; ++i) {
                if (_drag.active())
                    _drag.update(_target);
                _world.step();
            }
            _system.syncAfterSimulation();
        }
        return true;
    }

    void reset() override { _system.reset(); }
    void beginDrag(const RayPickResult& pick, glm::vec3) override {
        _target = pick.position;
        _system.beginDrag(_drag, pick, _target);
    }
    void updateDrag(glm::vec3 target, glm::vec3) override { _target = target; }
    void endDrag() override { _drag.clearBindings(); }

  private:
    PhysicsWorld _world;
    ScenePhysicsSystem& _system;
    ForceDragController _drag;
    glm::vec3 _target{0.f};
    size_t _registered = 0;
    ScenePhysicsSession _poses;
};
} // namespace

void ScenePhysicsPreview::setFactory(Factory factory) {
    if (active())
        throw std::logic_error("Stop scene physics before changing the backend");
    _error.clear();
    _factory = std::move(factory);
}

ScenePhysicsPreview::ScenePhysicsPreview() = default;
ScenePhysicsPreview::~ScenePhysicsPreview() { stop(); }

PhysicsWorld* ScenePhysicsPreview::world() const {
    return _session ? _session->world() : nullptr;
}

bool ScenePhysicsPreview::paused() const {
    return _session && _clock.isPaused();
}

std::optional<ScenePhysicsPreview::Action>
ScenePhysicsPreview::actionForShortcut(InputController::Shortcut shortcut) const {
    using Shortcut = InputController::Shortcut;
    switch (shortcut) {
    case Shortcut::Pause:
        return Action::Toggle;
    case Shortcut::Step:
        return Action::Step;
    case Shortcut::ResetPreview:
        if (active())
            return Action::ResetAndPause;
        break;
    default:
        break;
    }
    return std::nullopt;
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
            _clock.requestSingleStep();
            break;
        case Action::ResetAndPause:
            // R holds the initial pose. The toolbar reset keeps playing.
            _clock.setPaused(true);
            [[fallthrough]];
        case Action::Reset:
            reset();
            break;
        case Action::Stop:
            stop();
            break;
        }
    } catch (const std::exception& e) {
        stop();
        _error = e.what();
        return false;
    }
    return true;
}

void ScenePhysicsPreview::play(Prim& root, UpAxis axis) {
    if (_session) {
        _clock.setPaused(false);
        return;
    }
    if (axis != UpAxis::Z && axis != UpAxis::Y)
        throw std::invalid_argument("Scene physics requires Z-up or Y-up");
    constexpr double dt = 1.0 / 240;
    _changingSession = true;
    if (_factory) {
        _session = _factory(root, axis, dt);
        if (!_session)
            throw std::runtime_error("Failed to start scene physics");
    } else {
        auto config =
            axis == UpAxis::Z ? PhysicsConfig::zUp() : PhysicsConfig::yUp();
        // Small editor scenes use the calling thread. WASM has no worker pool.
        config.cpuDispatcherThreads = 0;
        config.dt = float(dt);
        _session = std::make_unique<PhysXPreview>(root, config);
    }
    _changingSession = false;
    _clock.setStepHz(1.0 / dt);
    _clock.setPaused(false);
}

void ScenePhysicsPreview::pause() {
    if (_session) {
        _session->endDrag();
        _clock.setPaused(true);
    }
}

void ScenePhysicsPreview::reset() {
    if (_session) {
        _session->endDrag();
        _clock.reset();
        _session->reset();
    }
}

void ScenePhysicsPreview::stop() {
    _error.clear();
    // The session destructor restores authored transforms after reset clears the pointer.
    _changingSession = true;
    _session.reset();
    _changingSession = false;
    _clock.reset();
}

bool ScenePhysicsPreview::advance(double elapsed) {
    if (!_session)
        return false;
    const int steps = _clock.advance(elapsed);
    try {
        if (_session->advance(steps))
            return steps != 0;
        stop();
    } catch (const std::exception& e) {
        stop();
        _error = e.what();
    }
    return true;
}

// Pointer events run outside apply() and advance(). Release failed bindings
// before returning control to the editor and keep the toolbar error visible.
template <class Callback>
bool ScenePhysicsPreview::dispatchDrag(Callback callback) {
    if (!_session)
        return false;
    try {
        callback(*_session);
        return true;
    } catch (const std::exception& e) {
        stop();
        _error = e.what();
        return false;
    }
}

bool ScenePhysicsPreview::beginDrag(const RayPickResult& pick, glm::vec3 origin) {
    return running() && dispatchDrag([&](Session& session) {
        session.beginDrag(pick, origin);
    });
}

bool ScenePhysicsPreview::updateDrag(glm::vec3 target, glm::vec3 origin) {
    return running() && dispatchDrag([&](Session& session) {
        session.updateDrag(target, origin);
    });
}

void ScenePhysicsPreview::endDrag() {
    dispatchDrag([](Session& session) { session.endDrag(); });
}

} // namespace KE::Scene
