#pragma once

#include "asset/rigid_desc.hpp"
#include "engine/scene/component/physics_component_base.hpp"

namespace KE::Scene {

// One authored body and its compound colliders. Runtime actors belong to
// the simulation system, visual meshes to the scene's normal resources.
class RigidBodyComponent : public PhysicsComponentBase {
  public:
    const Asset::RigidDesc& data() const { return _data; }
    bool isDynamic() const { return _dynamic; }
    void setData(const Asset::RigidDesc& data, bool dynamic);

  private:
    friend class Prim;

    RigidBodyComponent(Prim* owner, const Asset::RigidDesc& data, bool dynamic);

    Asset::RigidDesc _data;
    bool _dynamic = false;
};

} // namespace KE::Scene
