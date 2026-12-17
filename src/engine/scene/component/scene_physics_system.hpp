#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace physx {
class PxRigidActor;
class PxRigidDynamic;
} // namespace physx

namespace KE {
class PhysicsWorld;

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

    void syncBeforeSimulation();
    void syncAfterSimulation();
    void step();

  private:
    friend class KE::PhysicsWorld;
    explicit ScenePhysicsSystem(PhysicsWorld& world);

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
    };

    struct ArticulationBinding;
    PhysicsWorld& _world;
    std::vector<RigidBinding> _rigids;
    std::unordered_map<RigidBodyComponent*, size_t> _rigidIndexByComponent;
    std::vector<ArticulationBinding> _articulations;
    std::unordered_map<ArticulationComponent*, size_t>
        _articulationIndexByComponent;
};

} // namespace Scene
} // namespace KE
