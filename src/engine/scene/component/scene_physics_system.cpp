#include "scene_physics_system.hpp"

#include "engine/scene/component/articulation_component.hpp"
#include "engine/scene/component/scene_physics_session.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/component/transform_component.hpp"
#include "engine/scene/native/prim.hpp"
#include "physics/articulation.hpp"
#include "physics/force_drag_controller.hpp"
#include <algorithm>
#include <unordered_set>

namespace KE {

Scene::ScenePhysicsSystem& PhysicsWorld::getScenePhysicsSystem() {
    if (isGpuEnabled())
        throw std::logic_error("Scene physics requires a CPU world");
    if (!_scenePhysics)
        _scenePhysics.reset(new Scene::ScenePhysicsSystem(*this));
    return *_scenePhysics;
}

namespace {
void applyVelocity(PxRigidDynamic& actor,
                   const Scene::RigidBodyComponent& body) {
    actor.setLinearVelocity(toPxVec3(body.linearVelocity()));
    actor.setAngularVelocity(toPxVec3(body.angularVelocity()));
}

void applyInitialState(Articulation& robot, const glm::mat4& pose,
                       const Scene::RigidBodyComponent& base,
                       const Scene::ArticulationComponent& component) {
    const auto [positions, velocities] = component.initialDofState();
    robot.setRootState(toPxTransform(pose), toPxVec3(base.linearVelocity()),
                       toPxVec3(base.angularVelocity()));
    robot.setDofState(positions, velocities);
}

PxRigidActor* createActor(PhysicsWorld& world,
                          const Scene::RigidBodyComponent& body,
                          const glm::mat4& pose) {
    const auto& prim = *body.owner();
    const glm::vec3 pos(pose[3]);
    const auto rot = glm::normalize(glm::quat_cast(pose));
    PxRigidActor* actor;
    if (body.isDynamic())
        actor = world.createDynamicRigid(body.data(), pos, rot);
    else
        actor = world.createStaticRigid(body.data(), pos, rot);
    if (!actor)
        throw std::runtime_error(prim.getPath() +
                                 ": PhysX failed to create a rigid actor");
    if (auto* dynamic = actor->is<PxRigidDynamic>())
        applyVelocity(*dynamic, body);
    return actor;
}

} // namespace

PxRigidActor* PhysicsWorld::createRigidFromPrim(const Scene::Prim& prim) {
    if (!prim.isActiveInHierarchy())
        throw std::invalid_argument(prim.getPath() + ": inactive rigid body");
    const auto& body = requireStandaloneBody(prim);
    return createActor(*this, body, prim.computeRigidBodyPose());
}

namespace Scene {

struct ScenePhysicsSystem::ArticulationBinding {
    struct Link {
        RigidBodyComponent* body;
        TransformComponent* transform;
        PxArticulationLink* actor;
        uint64_t version = 0;
    };

    ArticulationComponent* component;
    TransformComponent* root;
    Articulation articulation;
    std::vector<Link> links;
    bool active;
    bool sleeping = false;

    void detach() {
        component->_onDetach = {};
        for (const auto& link : links)
            link.body->_onDetach = {};
    }
};

void ScenePhysicsSystem::RigidBinding::detach() {
    component->_onDetach = {};
    actor->release();
}

ScenePhysicsSystem::ScenePhysicsSystem(PhysicsWorld& world) : _world(world) {}
ScenePhysicsSystem::~ScenePhysicsSystem() { clear(); }

size_t ScenePhysicsSystem::registrationCount() const {
    return _rigids.size() + _articulations.size();
}

void ScenePhysicsSystem::registerRigidBody(Prim& prim) {
    auto* body = &requireStandaloneBody(prim);
    const auto pose = prim.computeRigidBodyPose();
    auto* transform = prim.getTransformComponent().get();
    const bool active = prim.isActiveInHierarchy();

    // Prepare the slot before allocating the actor. Failed registration
    // must leave both the component and world available for another attempt.
    _rigids.push_back(
        {body, transform, nullptr, nullptr, transform->version(), active});
    auto& entry = _rigids.back();
    try {
        _rigidIndexByComponent.emplace(body,
                                       Registration{_rigids.size() - 1, pose});
        entry.actor = createActor(_world, *body, pose);
        entry.dynamic = entry.actor->is<PxRigidDynamic>();
        body->_onDetach = [this, body] { unregister(*body); };
        if (!active)
            _world.getScene()->removeActor(*entry.actor);
    } catch (...) {
        if (entry.actor)
            entry.actor->release();
        body->_onDetach = {};
        _rigidIndexByComponent.erase(body);
        _rigids.pop_back();
        throw;
    }
}

void ScenePhysicsSystem::registerArticulation(Prim& root) {
    requireArticulationRoot(root);
    auto component = root.getArticulationComponent();
    if (_world.getUpAxis() != UpAxis::Z)
        throw std::invalid_argument(root.getPath() +
                                    ": articulations require a Z-up world");
    const auto pose = root.computeRigidPose();
    const auto config = ArticulationConfig::freeBase();
    auto model = ArticulationTemplate::create(
        component->buildArticulationDesc(true), config);

    std::vector<ArticulationBinding::Link> links;
    links.reserve(model->numLinks());
    for (int i = 0; i < model->numLinks(); ++i) {
        const auto& name = model->bodyNames()[i];
        auto* link = root.getChild(name);
        if (!link)
            throw std::invalid_argument(root.getPath() + ": missing link " +
                                        name);
        auto* transform = link->getTransformComponent().get();
        links.push_back(
            {link->getRigidBodyComponent().get(), transform, nullptr});
    }

    auto articulation = Articulation::build(_world, std::move(model), config);
    applyInitialState(articulation, pose, *links.front().body, *component);
    for (int i = 0; i < articulation.numLinks(); ++i)
        links[i].actor = articulation.link(i);
    const bool active = root.isActiveInHierarchy();
    if (!active)
        _world.getScene()->removeArticulation(*articulation.raw());

    // Removing any link invalidates the whole PhysX articulation.
    _articulations.push_back(
        {component.get(), root.getTransformComponent().get(),
         std::move(articulation), std::move(links), active});
    try {
        _articulationIndexByComponent.emplace(
            component.get(), Registration{_articulations.size() - 1, pose});
        component->_onDetach = [this, key = component.get()] {
            unregister(*key);
        };
        for (const auto& link : _articulations.back().links)
            link.body->_onDetach = component->_onDetach;
    } catch (...) {
        for (const auto& link : _articulations.back().links)
            link.body->_onDetach = {};
        component->_onDetach = {};
        _articulationIndexByComponent.erase(component.get());
        _articulations.pop_back();
        throw;
    }
}

void ScenePhysicsSystem::registerSubtree(Prim& root) {
    const auto rigidCount = _rigids.size();
    const auto articulationCount = _articulations.size();
    const auto visit = [this](auto& self, Prim& prim) -> void {
        const auto component = prim.getArticulationComponent();
        if (component && component->hasJointTree()) {
            registerArticulation(prim);
            return;
        }
        if (prim.hasRigidBodyComponent())
            registerRigidBody(prim);
        prim.forEachChild([&](Prim& child) { self(self, child); });
    };
    try {
        visit(visit, root);
    } catch (...) {
        // Roll back this subtree only. Other registrations may already be live.
        while (_articulations.size() > articulationCount)
            unregister(*_articulations.back().component);
        while (_rigids.size() > rigidCount)
            unregister(*_rigids.back().component);
        throw;
    }
}

bool ScenePhysicsSystem::unregister(ArticulationComponent& component) {
    const auto it = _articulationIndexByComponent.find(&component);
    if (it == _articulationIndexByComponent.end())
        return false;
    const size_t idx = it->second.idx;
    auto& entry = _articulations[idx];
    if (_world.hasContactSamples()) {
        const auto& links = entry.articulation.links();
        _world.discardContacts({links.begin(), links.end()});
    }
    entry.detach();
    if (idx != _articulations.size() - 1) {
        _articulations[idx] = std::move(_articulations.back());
        _articulationIndexByComponent.at(_articulations[idx].component).idx =
            idx;
    }
    _articulations.pop_back();
    _articulationIndexByComponent.erase(it);
    return true;
}

bool ScenePhysicsSystem::unregister(RigidBodyComponent& component) {
    const auto it = _rigidIndexByComponent.find(&component);
    if (it == _rigidIndexByComponent.end())
        return false;
    const size_t idx = it->second.idx;
    if (_world.hasContactSamples())
        _world.discardContacts({_rigids[idx].actor});
    _rigids[idx].detach();
    if (idx != _rigids.size() - 1) {
        _rigids[idx] = _rigids.back();
        _rigidIndexByComponent.at(_rigids[idx].component).idx = idx;
    }
    _rigids.pop_back();
    _rigidIndexByComponent.erase(it);
    return true;
}

void ScenePhysicsSystem::detachSubtree(Prim& root) {
    // Retired graphs may remain readable through Python references. Release
    // their actors even for inactive branches skipped by Prim::traverse().
    if (auto component = root.getArticulationComponent())
        component->unregister();
    if (auto body = root.getRigidBodyComponent())
        body->unregister();
    root.forEachChild(detachSubtree);
}

void ScenePhysicsSystem::discardContacts(bool includeStatic) {
    if (!_world.hasContactSamples() || !registrationCount())
        return;
    // Filter once for the whole batch. Reset leaves static colliders in place,
    // including ground shared with actors outside the scene registry.
    std::unordered_set<const PxActor*> actors;
    actors.reserve(_rigids.size() + _articulations.size());
    for (const auto& entry : _rigids)
        if (includeStatic || entry.dynamic)
            actors.insert(entry.actor);
    for (const auto& entry : _articulations) {
        const auto& links = entry.articulation.links();
        actors.insert(links.begin(), links.end());
    }
    _world.discardContacts(actors);
}

void ScenePhysicsSystem::clear() {
    discardContacts(true);
    for (auto& entry : _articulations)
        entry.detach();
    _articulations.clear();
    _articulationIndexByComponent.clear();
    for (auto& entry : _rigids)
        entry.detach();
    _rigids.clear();
    _rigidIndexByComponent.clear();
}

std::optional<BodyMotion>
ScenePhysicsSystem::inspectMotion(const Prim& prim) const {
    auto* body = prim.getRigidBodyComponent().get();
    if (!body || !body->isDynamic())
        return std::nullopt;

    // A selected link needs only its own velocity, not the robot's DOF arrays.
    const PxRigidBody* actor = nullptr;
    if (auto it = _rigidIndexByComponent.find(body);
        it != _rigidIndexByComponent.end()) {
        const auto& entry = _rigids[it->second.idx];
        if (entry.active)
            actor = entry.dynamic;
    } else if (auto* parent = prim.getParent()) {
        auto it = _articulationIndexByComponent.find(
            parent->getArticulationComponent().get());
        if (it != _articulationIndexByComponent.end()) {
            const auto& entry = _articulations[it->second.idx];
            if (entry.active)
                for (const auto& link : entry.links)
                    if (link.body == body) {
                        actor = link.actor;
                        break;
                    }
        }
    }
    if (!actor)
        return std::nullopt;
    return BodyMotion{actor->getMass(), pxToGlm(actor->getLinearVelocity()),
                      pxToGlm(actor->getAngularVelocity())};
}

ScenePhysicsSystem::State ScenePhysicsSystem::getState(const Prim& prim) const {
    State state;
    if (auto it = _articulationIndexByComponent.find(
            prim.getArticulationComponent().get());
        it != _articulationIndexByComponent.end()) {
        const auto& entry = _articulations[it->second.idx];
        if (!entry.active)
            throw std::logic_error(prim.getPath() + ": inactive articulation");
        const auto& robot = entry.articulation;
        auto* base = robot.link(0);
        const auto pose = base->getGlobalPose();
        state.position = pxToGlm(pose.p);
        state.rotation = pxToGlm(pose.q);
        state.linearVelocity = pxToGlm(base->getLinearVelocity());
        state.angularVelocity = pxToGlm(base->getAngularVelocity());
        state.dofPositions = robot.getDofPositions();
        state.dofVelocities = robot.getDofVelocities();
    } else {
        const auto body =
            _rigidIndexByComponent.find(prim.getRigidBodyComponent().get());
        if (body == _rigidIndexByComponent.end())
            throw std::invalid_argument(prim.getPath() +
                                        ": unregistered body or root");
        const auto& entry = _rigids[body->second.idx];
        const auto pose = entry.actor->getGlobalPose();
        state.position = pxToGlm(pose.p);
        state.rotation = pxToGlm(pose.q);
        if (entry.dynamic) {
            state.linearVelocity = pxToGlm(entry.dynamic->getLinearVelocity());
            state.angularVelocity =
                pxToGlm(entry.dynamic->getAngularVelocity());
        }
    }
    return state;
}

bool ScenePhysicsSystem::beginDrag(ForceDragController& drag,
                                   const RayPickResult& pick,
                                   glm::vec3 target) {
    drag.clearBindings();
    // Mesh children can share a batch. Resolve ownership from the picked
    // prim and bind only this hit, never all instances of its render handle.
    auto* prim = pick.prim;
    while (prim && !prim->hasRigidBodyComponent())
        prim = prim->getParent();
    if (!prim)
        return false;
    auto* body = prim->getRigidBodyComponent().get();
    if (auto it = _rigidIndexByComponent.find(body);
        it != _rigidIndexByComponent.end()) {
        auto& entry = _rigids[it->second.idx];
        if (!entry.active || !entry.dynamic)
            return false;
        drag.registerRigid(*entry.dynamic, pick.handle);
    } else {
        auto* parent = prim->getParent();
        if (!parent)
            return false;
        const auto root = _articulationIndexByComponent.find(
            parent->getArticulationComponent().get());
        if (root == _articulationIndexByComponent.end())
            return false;
        auto& entry = _articulations[root->second.idx];
        if (!entry.active)
            return false;
        std::vector<RenderableHandle> handles(entry.links.size(),
                                              InvalidHandle);
        for (size_t i = 0; i < entry.links.size(); ++i)
            if (entry.links[i].body == body)
                handles[i] = pick.handle;
        drag.registerArticulation(entry.articulation, handles);
    }
    return drag.begin(pick, target);
}

void ScenePhysicsSystem::reset() {
    discardContacts(false);
    for (const auto& [body, slot] : _rigidIndexByComponent) {
        auto& entry = _rigids[slot.idx];
        if (!entry.dynamic)
            continue;
        entry.dynamic->setGlobalPose(toPxTransform(slot.initialPose));
        if (entry.active) {
            entry.dynamic->clearForce();
            entry.dynamic->clearTorque();
        }
        applyVelocity(*entry.dynamic, *body);
        entry.sleeping = false;
    }
    for (const auto& [component, slot] : _articulationIndexByComponent) {
        auto& entry = _articulations[slot.idx];
        // PhysX only permits reduced-coordinate updates in a scene.
        auto& robot = entry.articulation;
        if (!entry.active)
            _world.getScene()->addArticulation(*robot.raw());
        applyInitialState(robot, slot.initialPose, *entry.links.front().body,
                          *component);
        if (!entry.active)
            _world.getScene()->removeArticulation(*robot.raw());
        entry.sleeping = false;
    }
    syncAfterSimulation();
}

void ScenePhysicsSystem::syncBeforeSimulation() {
    for (auto& entry : _rigids) {
        auto& prim = *entry.component->owner();
        const bool active = prim.isActiveInHierarchy();
        if (entry.active != active) {
            if (active)
                _world.getScene()->addActor(*entry.actor);
            else
                _world.getScene()->removeActor(*entry.actor);
            entry.active = active;
            entry.sleeping = false;
        }
        if (!active || entry.dynamic ||
            entry.transform->version() == entry.transformVersion)
            continue;
        if (_world.hasContactSamples())
            _world.discardContacts({entry.actor});
        entry.actor->setGlobalPose(toPxTransform(prim.computeRigidBodyPose()));
        entry.transformVersion = entry.transform->version();
    }

    for (auto& entry : _articulations) {
        // A reduced-coordinate tree cannot simulate a subset of its links.
        const bool active =
            entry.component->owner()->isActiveInHierarchy() &&
            std::all_of(entry.links.begin(), entry.links.end(),
                        [](const auto& link) {
                            return link.body->owner()->isActive();
                        });
        if (active == entry.active)
            continue;
        if (active)
            _world.getScene()->addArticulation(*entry.articulation.raw());
        else
            _world.getScene()->removeArticulation(*entry.articulation.raw());
        entry.active = active;
        entry.sleeping = false;
    }
}

void ScenePhysicsSystem::syncAfterSimulation() {
    for (auto& entry : _rigids) {
        if (!entry.dynamic || !entry.active)
            continue;
        const bool sleeping = entry.dynamic->isSleeping();
        // Publish the final pose on sleep, and restore it after a parent edit.
        if (sleeping && entry.sleeping &&
            entry.transformVersion == entry.transform->version())
            continue;
        entry.transform->setWorldMatrix(
            pxToMat4(entry.dynamic->getGlobalPose()));
        if (sleeping)
            entry.transform->computeWorldMatrix();
        entry.transformVersion = entry.transform->version();
        entry.sleeping = sleeping;
    }

    for (auto& entry : _articulations) {
        if (!entry.active)
            continue;
        const bool sleeping = entry.articulation.raw()->isSleeping();
        if (sleeping && entry.sleeping &&
            std::all_of(entry.links.begin(), entry.links.end(),
                        [](const auto& link) {
                            return link.version == link.transform->version();
                        }))
            continue;

        // The placement prim follows the free base. All links are siblings.
        const auto rootWorld =
            pxToMat4(entry.articulation.raw()->getRootGlobalPose());
        entry.root->setWorldMatrix(rootWorld);
        const auto inverseRoot = glm::inverse(rootWorld);
        for (auto& link : entry.links) {
            link.transform->setWorldMatrixWithParentInverse(
                pxToMat4(link.actor->getGlobalPose()), inverseRoot);
            if (sleeping)
                link.transform->computeWorldMatrix();
            link.version = link.transform->version();
        }
        entry.sleeping = sleeping;
    }
}

void ScenePhysicsSystem::step() {
    syncBeforeSimulation();
    _world.step();
    syncAfterSimulation();
}

} // namespace Scene
} // namespace KE
