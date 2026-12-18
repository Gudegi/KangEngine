#pragma once

#include "engine/scene/component/component.hpp"
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <memory>
#include <optional>
#include <vector>

namespace KE {
class SceneColliders;
}

namespace KE::Scene {

// Runtime-only metadata for the inspected body. Never owns simulation objects,
// mesh buffers, or authored initial values.
struct InspectedShape {
    int idx = -1;
    std::string type;
    glm::vec3 localPosition{0};
    glm::quat localRotation{1, 0, 0, 0};
    // Box full extents, or radius and cylindrical length for capsules.
    glm::vec3 size{0};
    glm::vec3 meshScale{1};
    size_t vertices = 0, triangles = 0;
};

struct InspectedBody {
    std::string kind;
    int envId = -1, objId = -1, bodyId = -1, instanceIdx = -1;
    int pickedShapeIdx = -1;
    bool available = true;
    std::vector<InspectedShape> shapes;
};

struct BodyMotion {
    float mass;
    // World-space COM velocity (m/s) and angular velocity (rad/s).
    glm::vec3 linear, angular;
};

// The inspector refreshes one snapshot on demand, outside the physics step.
class PhysicsInspectionComponent final : public ComponentBase {
  public:
    const std::shared_ptr<const InspectedBody>& body() const { return _body; }
    const std::optional<BodyMotion>& motion() const { return _motion; }

  private:
    friend class Prim;
    friend class KE::SceneColliders;

    void update(std::shared_ptr<const InspectedBody> body,
                std::optional<BodyMotion> motion) {
        requireAttached();
        if (_body == body && _motion.has_value() == motion.has_value() &&
            (!motion || (_motion->mass == motion->mass &&
                         _motion->linear == motion->linear &&
                         _motion->angular == motion->angular)))
            return;
        _body = std::move(body);
        _motion = motion;
        markChanged();
    }

    explicit PhysicsInspectionComponent(Prim* owner)
        : ComponentBase(owner, "PhysicsInspectionComponent") {}

    void detach() {
        _body.reset();
        _motion.reset();
        detachBase();
    }

    std::shared_ptr<const InspectedBody> _body;
    std::optional<BodyMotion> _motion;
};

} // namespace KE::Scene
