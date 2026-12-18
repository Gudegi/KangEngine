#pragma once

#include "utils/types.hpp"
#include <glm/vec3.hpp>
#include <memory>
#include <string>

namespace KE {
struct RayPickResult;
class PhysicsWorld;

namespace Scene {
class Prim;

// Play or Step creates one temporary CPU world for the editor session.
class ScenePhysicsPreview {
  public:
    enum class Action { Toggle, Step, Reset, Stop };

    ScenePhysicsPreview();
    ~ScenePhysicsPreview();

    bool active() const { return bool(_session); }
    PhysicsWorld* world() const;
    bool paused() const;
    bool running() const { return active() && !paused(); }
    bool apply(Action action, Prim& root, UpAxis axis);
    const std::string& error() const { return _error; }

    void play(Prim& root, UpAxis axis);
    void pause();
    void reset();
    void stop();
    bool advance(double elapsed);

    void beginDrag(const RayPickResult& pick);
    void updateDrag(glm::vec3 target);
    void endDrag();

  private:
    struct Session;
    std::unique_ptr<Session> _session;
    std::string _error;
};
} // namespace Scene
} // namespace KE
