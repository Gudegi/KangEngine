#ifndef _RIGID_DESC_HPP_
#define _RIGID_DESC_HPP_

#include "asset/geometry_desc.hpp"

#include <cmath>
#include <optional>
#include <vector>

namespace KE {
namespace Asset {

inline bool validRigidInertia(const InertialDesc& inertia) {
    const auto& moments = inertia.diagInertia;
    return std::isfinite(inertia.mass) && inertia.mass > 0 &&
           moments.allFinite() && (moments.array() > 0).all() &&
           2.f * moments.maxCoeff() <= moments.sum() + 1e-6f &&
           inertia.com.allFinite() && inertia.quat.coeffs().allFinite() &&
           std::abs(inertia.quat.squaredNorm() - 1.f) <= 1e-3f;
}

// One rigid body with independent appearance and compound collision shapes.
struct RigidDesc {
    std::string name = "rigid";
    std::string assetDir;
    std::vector<VisualGeomDesc> visualGeoms;
    std::vector<CollisionGeomDesc> collisionGeoms;
    std::optional<InertialDesc> inertial;
};

} // namespace Asset
} // namespace KE

#endif
