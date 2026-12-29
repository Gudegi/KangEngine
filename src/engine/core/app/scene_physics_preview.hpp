#pragma once

#include "fixed_step_clock.hpp"
#include "input_controller.hpp"
#include "utils/types.hpp"
#include <functional>
#include <glm/vec3.hpp>
#include <memory>
#include <optional>
#include <string>

namespace KE {
struct RayPickResult;
class PhysicsWorld;

namespace Scene {
class Prim;

// Play or Step borrows the authored poses until Stop restores them.
class ScenePhysicsPreview {
  public:
    enum class Action { Toggle, Step, Reset, ResetAndPause, Stop };

    // The editor schedules fixed ticks. A backend publishes poses once per frame.
    struct Session {
        virtual ~Session() = default;
        virtual PhysicsWorld* world() { return nullptr; }
        virtual bool advance(int steps) = 0;
        virtual void reset() = 0;
        virtual void beginDrag(const RayPickResult& pick, glm::vec3 origin) = 0;
        virtual void updateDrag(glm::vec3 target, glm::vec3 origin) = 0;
        virtual void endDrag() = 0;
    };
    using Factory = std::function<std::unique_ptr<Session>(Prim&, UpAxis, double)>;
    void setFactory(Factory factory);

    ScenePhysicsPreview();
    ~ScenePhysicsPreview();

    bool active() const { return bool(_session); }
    // Construction and destruction can both write poses without a live session.
    bool ownsPoses() const { return active() || _changingSession; }
    PhysicsWorld* world() const;
    bool paused() const;
    bool running() const { return active() && !paused(); }
    std::optional<Action> actionForShortcut(InputController::Shortcut shortcut) const;
    bool apply(Action action, Prim& root, UpAxis axis);
    const std::string& error() const { return _error; }

    void play(Prim& root, UpAxis axis);
    void pause();
    void reset();
    void stop();
    bool advance(double elapsed);

    bool beginDrag(const RayPickResult& pick, glm::vec3 origin);
    bool updateDrag(glm::vec3 target, glm::vec3 origin);
    void endDrag();

  private:
    template <class Callback> bool dispatchDrag(Callback callback);

    FixedStepClock _clock;
    Factory _factory;
    std::unique_ptr<Session> _session;
    bool _changingSession = false;
    std::string _error;
};
} // namespace Scene
} // namespace KE
