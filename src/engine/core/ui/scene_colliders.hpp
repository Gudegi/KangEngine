#pragma once

#include "engine/scene/native/prim.hpp"
#include "engine/scene/component/physics_inspection_component.hpp"
#include "asset/rigid_desc.hpp"
#include <functional>
#include <glm/gtc/matrix_transform.hpp>
#include <unordered_set>

namespace KE {
struct ContactDisplayData;

// The same menu drives scene overlays and provider-owned CPU/GPU displays.
struct PhysicsDisplayOptions {
    bool showStatic = false, showDynamic = false, pick = false;
    bool simpleStatic = false, simpleDynamic = false;
    bool contacts = false, normal = true, force = true, mode = true;
    bool bodyCOM = false, robotCOM = false, bodyAxes = false, jointAxes = false;
    float scale = 1.f, forceScale = 1.f, thickness = 1.f;
    bool hasDynamic = true, hasContacts = false, hasForce = true;
    bool hasCOM = true, hasFrames = true;
    size_t contactCount = 0, sleepingCount = 0;

    bool staticVisible() const { return showStatic || simpleStatic; }
    bool dynamicVisible() const { return showDynamic || simpleDynamic; }
    bool collidersVisible() const {
        return staticVisible() || dynamicVisible();
    }
    bool visible() const {
        return collidersVisible() || contacts || bodyCOM || robotCOM ||
               bodyAxes || jointAxes;
    }
};

// Restrict collider queries to the viewport's near and far planes.
struct InspectionRay {
    glm::vec3 origin, direction;
    float length;

    InspectionRay(const glm::mat4& viewProjection, glm::vec2 ndc) {
        const auto inverse = glm::inverse(viewProjection);
        const auto a = inverse * glm::vec4(ndc, -1, 1);
        const auto b = inverse * glm::vec4(ndc, 1, 1);
        origin = glm::vec3(a) / a.w;
        const auto delta = glm::vec3(b) / b.w - origin;
        length = glm::length(delta);
        direction = delta / length;
    }
};

struct InspectionContact {
    glm::vec3 position, normal, force, velocity;
    float separation;
};

inline glm::mat4 inspectionFrame(const glm::mat4& parent,
                                 const Eigen::Vector3f& p,
                                 const Eigen::Quaternionf& q) {
    return glm::translate(parent, glm::vec3(p.x(), p.y(), p.z())) *
           glm::mat4_cast(glm::quat(q.w(), q.x(), q.y(), q.z()));
}

class SceneColliders : public PhysicsDisplayOptions {
  public:
    bool showSelected = false;
    int pickedShapeIdx = -1;
    std::function<std::optional<Scene::BodyMotion>(const Scene::Prim&)>
        readMotion;

    // Retain only the selected snapshot. A deleted owner detaches it first.
    void clearInspection() {
        if (auto current = _inspection.lock(); current && current->isAttached())
            current->owner()->removePhysicsInspectionComponent();
        _inspection.reset();
    }

    void inspect(Scene::Prim& target,
                 std::shared_ptr<const Scene::InspectedBody> body,
                 std::optional<Scene::BodyMotion> motion) {
        auto current = _inspection.lock();
        if (!current || current->owner() != &target) {
            clearInspection();
            current = target.addPhysicsInspectionComponent();
            _inspection = current;
        }
        current->update(std::move(body), motion);
    }

    std::shared_ptr<ContactDisplayData> contactDisplay;
    std::function<void(SceneColliders&, bool)> readContacts;
    std::vector<InspectionContact> points;

    bool picking() const { return pick && collidersVisible(); }
    Scene::Prim* pickBody(Scene::Prim& root, const glm::mat4& viewProjection,
                          glm::vec2 ndc);

    const std::vector<Scene::Prim*>& robots() const { return _robots; }

    // A visual below a body can scale independently. Its parent frames cannot.
    bool requiresRigidTransform(Scene::Prim* target) {
        if (!target || !target->hasChildren())
            return target && target->hasRigidBodyComponent();
        auto* root = target;
        while (root->getParent())
            root = root->getParent();
        bodies(*root);
        return _rigidFrames.count(target) != 0;
    }

    const std::vector<Scene::Prim*>& bodies(Scene::Prim& root) {
        // Poses and static/dynamic edits do not change membership.
        if (_version != root.structureVersion() ||
            _root.lock() != root.getTransformComponent()) {
            _bodies.clear();
            _robots.clear();
            _rigidFrames.clear();
            collect(root);
            _root = root.getTransformComponent();
            _version = root.structureVersion();
        }
        return _bodies;
    }

  private:
    void collect(Scene::Prim& prim) {
        if (prim.hasArticulationComponent())
            _robots.push_back(&prim);
        if (prim.hasRigidBodyComponent()) {
            _bodies.push_back(&prim);
            for (auto* frame = &prim; frame; frame = frame->getParent()) {
                if (!_rigidFrames.insert(frame).second)
                    break;
            }
        }
        prim.forEachChild([this](Scene::Prim& child) { collect(child); });
    }

    std::weak_ptr<Scene::PhysicsInspectionComponent> _inspection;
    std::weak_ptr<Scene::TransformComponent> _root;
    uint64_t _version = 0;
    std::vector<Scene::Prim*> _bodies, _robots;
    std::unordered_set<Scene::Prim*> _rigidFrames;
};

} // namespace KE
