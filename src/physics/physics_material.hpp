#ifndef _PHYSICS_MATERIAL_HPP_
#define _PHYSICS_MATERIAL_HPP_

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace KE {
namespace Physics {

enum class MaterialCombineMode { Average, Min, Multiply, Max };

struct PhysicsMaterialDesc {
    float staticFriction = 1.f;
    float dynamicFriction = 1.f;
    float restitution = 0.f;
    MaterialCombineMode frictionCombineMode = MaterialCombineMode::Min;
    MaterialCombineMode restitutionCombineMode = MaterialCombineMode::Average;
};

// Scene files and the runtime material cache must accept the same range.
inline void validateMaterial(const PhysicsMaterialDesc& material,
                             std::string_view path = {}) {
    const auto reject = [path](const char* reason) {
        throw std::invalid_argument(path.empty()
                                        ? std::string(reason)
                                        : std::string(path) + ": " + reason);
    };
    // The material cache quantizes friction to signed integers at 1e-4.
    constexpr double maxFriction =
        (std::numeric_limits<int>::max() - 1.) / 10000.;
    for (float friction : {material.staticFriction, material.dynamicFriction})
        if (!std::isfinite(friction) || friction < 0.f ||
            friction > maxFriction)
            reject("friction must be finite, non-negative, and below 214748");
    if (!std::isfinite(material.restitution) || material.restitution < 0.f ||
        material.restitution > 1.f)
        reject("restitution must be finite and in [0, 1]");
    for (auto mode :
         {material.frictionCombineMode, material.restitutionCombineMode})
        if (mode < MaterialCombineMode::Average ||
            mode > MaterialCombineMode::Max)
            reject("unknown material combine mode");
}

struct CollisionMaterialOverride {
    // Match by index when non-negative. Names are intended for Python/user
    // facing APIs and are resolved against imported ArticulationDesc/SkeletonTree
    // at build time. Empty body name and bodyIndex < 0 means "all bodies".
    int bodyIndex = -1;
    std::string bodyName;

    // Match one geom by index/name, or every collision geom on the matched body
    // when both are unspecified.
    int geomIndex = -1;
    std::string geomName;

    PhysicsMaterialDesc material;
};

inline PhysicsMaterialDesc mjcfFrictionToPhysX(
    const std::vector<float>& friction,
    const PhysicsMaterialDesc& fallback = PhysicsMaterialDesc()) {
    PhysicsMaterialDesc material = fallback;
    if (friction.empty())
        return material;

    // MuJoCo friction[0] is sliding friction. PhysX exposes separate static
    // and dynamic friction coefficients, so KangEngine maps sliding friction
    // to both for now. MuJoCo torsional/rolling friction are intentionally not
    // mapped yet because PhysX material properties do not have direct scalar
    // equivalents.
    material.staticFriction = friction[0];
    material.dynamicFriction = friction[0];
    material.restitution = 0.f;
    return material;
}

} // namespace Physics
} // namespace KE

#endif
