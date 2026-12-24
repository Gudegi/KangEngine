#include "rigid_body_component.hpp"
#include "engine/scene/native/prim.hpp"

namespace KE::Scene {

RigidBodyComponent::RigidBodyComponent(Prim* owner,
                                       const Asset::RigidDesc& data,
                                       bool dynamic)
    : PhysicsComponentBase(owner, "RigidBodyComponent") {
    setData(data, dynamic);
}

void RigidBodyComponent::setData(const Asset::RigidDesc& data, bool dynamic) {
    requireAttached();
    const auto& path = owner()->getPath();
    if (isRegistered())
        throw std::logic_error(path +
                               ": unregister the rigid body before editing it");
    if (data.collisionGeoms.empty())
        throw std::invalid_argument(path + ": missing rigid body colliders");
    if (data.inertial &&
        (!dynamic || !Asset::validRigidInertia(*data.inertial)))
        throw std::invalid_argument(path + ": invalid rigid body inertia");

    using Type = Asset::CollisionGeomDesc::Type;
    for (const auto& shape : data.collisionGeoms) {
        if ((shape.type != Type::Box && shape.type != Type::Sphere &&
             shape.type != Type::Capsule) ||
            shape.hasFromTo || shape.isFallback || shape.condim != -1 ||
            shape.margin != -1)
            throw std::invalid_argument(path + ": unsupported rigid collider");
        const int dimensions = shape.type == Type::Box       ? 3
                               : shape.type == Type::Capsule ? 2
                                                             : 1;
        for (int i = 0; i < dimensions; ++i)
            if (!std::isfinite(shape.size[i]) || shape.size[i] <= 0)
                throw std::invalid_argument(path + ": invalid collider size");
        if (!shape.pos.allFinite() || !shape.quat.coeffs().allFinite() ||
            std::abs(shape.quat.squaredNorm() - 1.f) > 1e-3f)
            throw std::invalid_argument(path + ": invalid collider pose");
        Physics::validateMaterial(shape.physicsMaterial, path);
    }

    // Copy only physical data. A failed edit leaves the existing body intact.
    Asset::RigidDesc next;
    next.name = data.name;
    next.inertial = data.inertial;
    next.collisionGeoms = data.collisionGeoms;
    _data = std::move(next);
    _dynamic = dynamic;
    if (!dynamic)
        _linearVelocity = _angularVelocity = glm::vec3(0.f);
    markChanged();
    _owner->notifyEdit();
}

void RigidBodyComponent::setInitialVelocity(glm::vec3 linear,
                                            glm::vec3 angular) {
    requireAttached();
    if (isRegistered() || !_dynamic)
        throw std::logic_error(owner()->getPath() +
                               ": expected an unregistered dynamic body");
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(linear[i]) || !std::isfinite(angular[i]))
            throw std::invalid_argument(owner()->getPath() +
                                        ": invalid initial velocity");
    _linearVelocity = linear;
    _angularVelocity = angular;
    markChanged();
    _owner->notifyEdit();
}

} // namespace KE::Scene
