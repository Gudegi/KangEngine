#pragma once

#include "asset/rigid_desc.hpp"
#include "engine/scene/component/physics_component_base.hpp"
#include <glm/vec3.hpp>

namespace KE::Scene {

// One authored body and its compound colliders. Runtime actors belong to
// the simulation system, visual meshes to the scene's normal resources.
class RigidBodyComponent : public PhysicsComponentBase {
  public:
    const Asset::RigidDesc& data() const { return _data; }
    bool isDynamic() const { return _dynamic; }
    void setData(const Asset::RigidDesc& data, bool dynamic);

    // World-space center-of-mass velocity (m/s) and angular velocity (rad/s).
    glm::vec3 linearVelocity() const { return _linearVelocity; }
    glm::vec3 angularVelocity() const { return _angularVelocity; }
    void setInitialVelocity(glm::vec3 linear, glm::vec3 angular);

  private:
    friend class Prim;

    RigidBodyComponent(Prim* owner, const Asset::RigidDesc& data, bool dynamic);

    Asset::RigidDesc _data;
    bool _dynamic = false;
    glm::vec3 _linearVelocity{0.f};
    glm::vec3 _angularVelocity{0.f};
};

} // namespace KE::Scene
