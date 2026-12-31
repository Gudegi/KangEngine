#pragma once

#include "asset_input.hpp"
#include "bridge/physics_bridge.hpp"
#include "physics/articulation.hpp"

namespace KE::Web {

// Rebuilt on reset. Keep the source assets so a reset needs no file access.
struct PhysicsActors {
    struct Box {
        Scene::Prim* prim;
        physx::PxRigidDynamic* actor;
    };
    AssetScene assets;
    std::vector<Box> boxes;
    std::shared_ptr<ArticulationTemplate> model;
    // Imported visual files are removed from MEMFS immediately after loading.
    std::shared_ptr<Bridge::ArticulationVisualBridgeAsset> visualAsset;
    Articulation robot;
    Bridge::PhysicsBridge bridge;
    std::map<std::string, int> linkByPath;
    std::vector<std::string> names;
    std::vector<float> targets;
    std::vector<std::array<float, 2>> limits;
    float kp = 60, kd = 4;
    bool driveChanged = false;
    unsigned steps = 0;

    void addBox(PhysicsWorld& world);
    void prepareRobot(const Asset::ArticulationDesc& data);
    Bridge::ArticulationVisualBridge addRobot(PhysicsWorld& world,
                                              bool fixedBase);
};

} // namespace KE::Web
