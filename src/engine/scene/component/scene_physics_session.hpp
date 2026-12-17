#pragma once

#include <functional>
#include <memory>
#include <vector>

namespace KE::Scene {

class PhysicsComponentBase;
class Prim;
class RigidBodyComponent;

// Shared registration rules for native actors and external simulation models.
RigidBodyComponent& requireStandaloneBody(const Prim& prim);
void requireArticulationRoot(const Prim& root);

// Temporary simulation owns pose publication until the authored scene resumes.
class ScenePhysicsSession {
  public:
    ScenePhysicsSession() = default;
    ~ScenePhysicsSession() { release(); }
    ScenePhysicsSession(const ScenePhysicsSession&) = delete;
    ScenePhysicsSession& operator=(const ScenePhysicsSession&) = delete;

    void captureRegistered(Prim& root);
    std::vector<Prim*> bindExternal(Prim& root);
    bool valid() const { return _valid; }
    void release();

  private:
    struct Binding {
        std::shared_ptr<PhysicsComponentBase> external;
        std::function<void()> restore;
    };
    void bind(const std::shared_ptr<PhysicsComponentBase>& component);
    std::vector<Binding> _bindings;
    bool _valid = true;
};

} // namespace KE::Scene
