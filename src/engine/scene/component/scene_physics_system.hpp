#pragma once

#include "physics_inspection_component.hpp"
#include <optional>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <glm/mat4x4.hpp>
#include <glm/gtc/quaternion.hpp>

namespace physx {
class PxRigidActor;
class PxRigidDynamic;
} // namespace physx

namespace KE {
class PhysicsWorld;
class ForceDragController;
struct RayPickResult;

namespace Scene {

class Prim;
class ArticulationComponent;
class RigidBodyComponent;
class TransformComponent;

// Optional CPU scene synchronization. The owning world controls lifetime,
// but its ordinary step() never scans the registry or calls this system.
class ScenePhysicsSystem {
  public:
    ~ScenePhysicsSystem();
    ScenePhysicsSystem(const ScenePhysicsSystem&) = delete;
    ScenePhysicsSystem& operator=(const ScenePhysicsSystem&) = delete;

    void registerRigidBody(Prim& prim);
    void registerArticulation(Prim& root);
    void registerSubtree(Prim& root);
    bool unregister(RigidBodyComponent& component);
    bool unregister(ArticulationComponent& component);
    static void detachSubtree(Prim& root);
    void clear();
    size_t registrationCount() const;

    // Snapshot on demand only. Positions refer to body frames, velocities to
    // COM.
    struct State {
        glm::vec3 position;
        glm::quat rotation;
        glm::vec3 linearVelocity{0.f}, angularVelocity{0.f};
        std::vector<float> dofPositions, dofVelocities;
    };
    State getState(const Prim& prim) const;
    std::optional<BodyMotion> inspectMotion(const Prim& prim) const;
    void reset();
    bool beginDrag(ForceDragController& drag, const RayPickResult& pick,
                   glm::vec3 target);

    void syncBeforeSimulation();
    void syncAfterSimulation();
    void step();

  private:
    friend class KE::PhysicsWorld;
    explicit ScenePhysicsSystem(PhysicsWorld& world);
    void discardContacts(bool includeStatic);

    // Keep the hot loop homogeneous. Only registration and removal look up
    // indices. Other simulation types can own separate batches.
    struct RigidBinding {
        RigidBodyComponent* component;
        TransformComponent* transform;
        physx::PxRigidActor* actor;
        physx::PxRigidDynamic* dynamic;
        uint64_t transformVersion;
        bool active;
        bool sleeping = false;
        void detach();
    };

    struct ArticulationBinding;
    // Reset data stays outside the per-step arrays.
    struct Registration {
        size_t idx;
        glm::mat4 initialPose;
    };
    PhysicsWorld& _world;
    std::vector<RigidBinding> _rigids;
    std::unordered_map<RigidBodyComponent*, Registration>
        _rigidIndexByComponent;
    std::vector<ArticulationBinding> _articulations;
    std::unordered_map<ArticulationComponent*, Registration>
        _articulationIndexByComponent;
};

} // namespace Scene
} // namespace KE
