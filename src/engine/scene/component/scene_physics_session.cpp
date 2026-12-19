#include "scene_physics_session.hpp"

#include "articulation_component.hpp"
#include "render_component.hpp"
#include "rigid_body_component.hpp"
#include "transform_component.hpp"
#include "engine/scene/native/prim.hpp"

namespace KE::Scene {

namespace {
void requireSceneTransform(const Prim& prim) {
    if (const auto render = prim.getRenderComponent();
        render && render->transformSource() != TransformSource::SceneGraph)
        throw std::invalid_argument(
            prim.getPath() + ": external transforms cannot be synchronized");
}

void rejectArticulationAncestor(const Prim& prim, const Prim* parent) {
    for (auto* p = parent; p; p = p->getParent())
        if (p->hasArticulationComponent() ||
            p->hasArticulationBindingComponent())
            throw std::invalid_argument(
                prim.getPath() + ": cannot create an independent articulation "
                                 "link or nested articulation");
}

// Only direct rigid children belong to the joint tree. Subtree registration
// must not silently skip other physics objects hidden below visual prims.
void validateDescendants(const Prim& root, const Prim& parent) {
    parent.forEachChild([&](const Prim& child) {
        const auto component = child.getArticulationComponent();
        if ((component && component->hasJointTree()) ||
            (&parent != &root && child.hasRigidBodyComponent()))
            throw std::invalid_argument(
                child.getPath() + ": nested physics under " + root.getPath());
        if (child.hasRigidBodyComponent())
            requireSceneTransform(child);
        validateDescendants(root, child);
    });
}
} // namespace

RigidBodyComponent& requireStandaloneBody(const Prim& prim) {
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

void requireArticulationRoot(const Prim& root) {
    const auto component = root.getArticulationComponent();
    if (!component || !component->hasJointTree() || component->isRegistered())
        throw std::invalid_argument(root.getPath() +
                                    ": expected an unregistered joint tree");
    requireSceneTransform(root);
    rejectArticulationAncestor(root, root.getParent());
    validateDescendants(root, root);
}

void ScenePhysicsSession::captureRegistered(Prim& root) {
    const auto body = root.getRigidBodyComponent();
    const auto tree = root.getArticulationComponent();
    if ((body && body->isRegistered() && body->isDynamic()) ||
        (tree && tree->isRegistered() && tree->hasJointTree()))
        _bindings.push_back(
            {nullptr, root.getTransformComponent()->captureLocalTransform()});
    root.forEachChild([this](Prim& child) { captureRegistered(child); });
}

void ScenePhysicsSession::bind(
    const std::shared_ptr<PhysicsComponentBase>& component) {
    const auto idx = _bindings.size();
    auto* prim = component->owner();
    auto& entry = _bindings.emplace_back();
    entry.external = component;
    if (prim->isDynamicRigidBody() || prim->hasArticulationComponent())
        entry.restore = prim->getTransformComponent()->captureLocalTransform();
    // A detached component may be registered again before this model is
    // released. Never clear its new registration or restore a stale pose.
    component->_onDetach = [this, idx] {
        _bindings[idx] = {};
        _valid = false;
    };
}

std::vector<Prim*> ScenePhysicsSession::bindExternal(Prim& root) {
    std::vector<Prim*> roots;
    const auto visit = [&](auto& self, Prim& prim) -> void {
        if (!prim.isActiveInHierarchy())
            return;
        const auto tree = prim.getArticulationComponent();
        if (tree && tree->hasJointTree()) {
            requireArticulationRoot(prim);
            tree->validate();
            bind(tree);
            prim.forEachChild([&](Prim& child) {
                if (const auto body = child.getRigidBodyComponent())
                    bind(body);
            });
            roots.push_back(&prim);
            return;
        }
        if (const auto body = prim.getRigidBodyComponent()) {
            requireStandaloneBody(prim);
            bind(body);
            roots.push_back(&prim);
        }
        prim.forEachChild([&](Prim& child) { self(self, child); });
    };
    try {
        visit(visit, root);
    } catch (...) {
        release();
        throw;
    }
    return roots;
}

void ScenePhysicsSession::release() {
    for (auto& entry : _bindings) {
        if (entry.external)
            entry.external->_onDetach = {};
        if (entry.restore)
            entry.restore();
    }
    _bindings.clear();
    _valid = false;
}

} // namespace KE::Scene
