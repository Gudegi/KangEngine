#include "scene_physics_system.hpp"

#include "engine/scene/component/articulation_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/component/transform_component.hpp"
#include "engine/scene/native/prim.hpp"
#include "physics/articulation.hpp"
#include <algorithm>

namespace KE {

Scene::ScenePhysicsSystem& PhysicsWorld::getScenePhysicsSystem() {
    if (isGpuEnabled())
        throw std::logic_error("Scene physics requires a CPU world");
    if (!_scenePhysics)
        _scenePhysics.reset(new Scene::ScenePhysicsSystem(*this));
    return *_scenePhysics;
}

namespace {
void requireSceneTransform(const Scene::Prim& prim) {
    if (const auto render = prim.getRenderComponent();
        render && render->transformSource() != TransformSource::SceneGraph)
        throw std::invalid_argument(
            prim.getPath() + ": external transforms cannot be synchronized");
}

void rejectArticulationAncestor(const Scene::Prim& prim,
                                const Scene::Prim* parent) {
    for (auto* p = parent; p; p = p->getParent())
        if (p->hasArticulationComponent() ||
            p->hasArticulationBindingComponent())
            throw std::invalid_argument(
                prim.getPath() + ": cannot create an independent articulation "
                                 "link or nested articulation");
}

Scene::RigidBodyComponent& requireStandaloneBody(const Scene::Prim& prim) {
    auto body = prim.getRigidBodyComponent();
    if (!body)
        throw std::invalid_argument(prim.getPath() + ": missing rigid body");
    if (body->isRegistered())
        throw std::invalid_argument(prim.getPath() +
                                    ": already registered with scene physics");
    requireSceneTransform(prim);
    rejectArticulationAncestor(prim, &prim);
    return *body;
}

PxRigidActor* createActor(PhysicsWorld& world,
                          const Scene::RigidBodyComponent& body) {
    const auto& prim = *body.owner();
    const auto pose = prim.computeRigidBodyPose();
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
    return actor;
}

// Only direct rigid children belong to the joint tree. Subtree registration
// must not silently skip other physics objects hidden below visual prims.
void validateDescendants(const Scene::Prim& root, const Scene::Prim& parent) {
    parent.forEachChild([&](const Scene::Prim& child) {
        const auto component = child.getArticulationComponent();
        if ((component && component->hasJointTree()) ||
            (&parent != &root && child.hasRigidBodyComponent()))
            throw std::invalid_argument(
                child.getPath() + ": nested physics under " + root.getPath());
        validateDescendants(root, child);
    });
}
} // namespace

PxRigidActor* PhysicsWorld::createRigidFromPrim(const Scene::Prim& prim) {
    if (!prim.isActiveInHierarchy())
        throw std::invalid_argument(prim.getPath() + ": inactive rigid body");
    return createActor(*this, requireStandaloneBody(prim));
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
};

ScenePhysicsSystem::ScenePhysicsSystem(PhysicsWorld& world) : _world(world) {}
ScenePhysicsSystem::~ScenePhysicsSystem() { clear(); }

size_t ScenePhysicsSystem::registrationCount() const {
    return _rigids.size() + _articulations.size();
}

void ScenePhysicsSystem::registerRigidBody(Prim& prim) {
    auto* body = &requireStandaloneBody(prim);
    auto* transform = prim.getTransformComponent().get();
    const bool active = prim.isActiveInHierarchy();

    // Prepare the slot before allocating the actor. Failed registration
    // must leave both the component and world available for another attempt.
    _rigids.push_back(
        {body, transform, nullptr, nullptr, transform->version(), active});
    auto& entry = _rigids.back();
    try {
        _rigidIndexByComponent.emplace(body, _rigids.size() - 1);
        entry.actor = createActor(_world, *body);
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
    auto component = root.getArticulationComponent();
    if (!component || !component->hasJointTree() || component->isRegistered())
        throw std::invalid_argument(root.getPath() +
                                    ": expected an unregistered joint tree");
    if (_world.getUpAxis() != UpAxis::Z)
        throw std::invalid_argument(root.getPath() +
                                    ": articulations require a Z-up world");
    requireSceneTransform(root);
    rejectArticulationAncestor(root, root.getParent());
    validateDescendants(root, root);
    const auto pose = root.computeRigidPose();
    const auto config = ArticulationConfig::freeBase();
    auto model = ArticulationTemplate::create(
        component->buildArticulationDesc(), config);

    // PhysX starts at zero joint positions. Reject edited link poses before
    // allocating an actor rather than snapping them back on the first sync.
    std::vector<ArticulationBinding::Link> links;
    links.reserve(model->numLinks());
    for (int i = 0; i < model->numLinks(); ++i) {
        const auto& name = model->bodyNames()[i];
        auto* link = root.getChild(name);
        if (!link)
            throw std::invalid_argument(root.getPath() + ": missing link " +
                                        name);
        requireSceneTransform(*link);
        auto* transform = link->getTransformComponent().get();
        const auto local = transform->computeLocalMatrix();
        const auto rest = pxToMat4(model->restTransform(i));
        for (int column = 0; column < 4; ++column)
            if (!(glm::length(local[column] - rest[column]) <= 1e-4f))
                throw std::invalid_argument(link->getPath() +
                                            ": expected the zero joint pose");
        links.push_back(
            {link->getRigidBodyComponent().get(), transform, nullptr});
    }

    auto articulation = Articulation::build(_world, std::move(model), config);
    articulation.resetRoot(toPxTransform(pose));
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
        _articulationIndexByComponent.emplace(component.get(),
                                              _articulations.size() - 1);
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
    const size_t idx = it->second;
    component._onDetach = {};
    for (const auto& link : _articulations[idx].links)
        link.body->_onDetach = {};
    if (idx != _articulations.size() - 1) {
        _articulations[idx] = std::move(_articulations.back());
        _articulationIndexByComponent.at(_articulations[idx].component) = idx;
    }
    _articulations.pop_back();
    _articulationIndexByComponent.erase(it);
    return true;
}

bool ScenePhysicsSystem::unregister(RigidBodyComponent& component) {
    const auto it = _rigidIndexByComponent.find(&component);
    if (it == _rigidIndexByComponent.end())
        return false;
    const size_t idx = it->second;
    component._onDetach = {};
    if (auto* actor = _rigids[idx].actor)
        actor->release();
    if (idx != _rigids.size() - 1) {
        _rigids[idx] = _rigids.back();
        _rigidIndexByComponent.at(_rigids[idx].component) = idx;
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

void ScenePhysicsSystem::clear() {
    while (!_articulations.empty())
        unregister(*_articulations.back().component);
    while (!_rigids.empty())
        unregister(*_rigids.back().component);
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
