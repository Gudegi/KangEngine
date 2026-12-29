#pragma once

#include "articulation.hpp"
#include "physics.hpp"
#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace KE::Physics {

// A snapshot needs only the sum. A sensor retains both components so
// substep publications can read them without refreshing the whole state.
template <typename Lookup>
void accumulateContactForces(const PhysicsWorld& world, bool groundOnly, Lookup lookup,
                             float* output, float* friction = nullptr, float* ground = nullptr) {
    auto add = [](float* dst, const PxVec3& force) {
        dst[0] += force.x;
        dst[1] += force.y;
        dst[2] += force.z;
    };
    const float dt = world.contactDt();
    if (dt <= 0.f)
        return;
    const auto apply = [&](const PxActor* actor, const PxActor* other,
                           const ContactPairImpulse& pair, float scale) {
        const auto slot = lookup(actor);
        if (slot < 0 || (groundOnly && !world.isGroundActor(other)))
            return;
        if (friction) {
            add(output + slot * 3, pair.normal * scale);
            add(friction + slot * 3, pair.friction * scale);
            if (ground && world.isGroundActor(other))
                add(ground + slot * 3, (pair.normal + pair.friction) * scale);
        } else {
            add(output + slot * 3, (pair.normal + pair.friction) * scale);
        }
    };
    for (const auto& pair : world.contactPairImpulses()) {
        apply(pair.actor0, pair.actor1, pair, 1.f / dt);
        apply(pair.actor1, pair.actor0, pair, -1.f / dt);
    }
}

// One actor lookup table for the requested [environment, link] order.
// Keys are borrowed identities only, never dereferenced while sampling.
class ArticulationContactBatch {
    std::unordered_map<const PxActor*, std::ptrdiff_t> _outputs;

  public:
    ArticulationContactBatch(const PhysicsWorld& world,
                             const std::vector<Articulation*>& robots,
                             const std::vector<int>& bodies) {
        if (world.isGpuEnabled() || !world.contactReportsEnabled())
            throw std::invalid_argument("Contact sensors require CPU contact reports");
        _outputs.reserve(robots.size() * bodies.size());
        for (const auto* robot : robots) {
            for (const int body : bodies) {
                if (!robot || body < 0 || body >= robot->numLinks() || !robot->link(body))
                    throw std::out_of_range("Invalid contact sensor link");
                _outputs.emplace(robot->link(body), _outputs.size());
            }
        }
    }

    void sample(const PhysicsWorld& world, float* force, size_t count, bool groundOnly = false) const {
        const size_t plane = 3 * _outputs.size();
        if (groundOnly ? count != plane : (count != 2 * plane && count != 3 * plane))
            throw std::invalid_argument("Incorrect contact force output size");
        std::fill_n(force, count, 0.f);
        const auto lookup = [&](const PxActor* actor) {
            const auto it = _outputs.find(actor);
            return it == _outputs.end() ? -1 : it->second;
        };
        // Scheduled samples optionally include the ground force in a third plane.
        // An on-demand ground query leaves the published components untouched.
        accumulateContactForces(world, groundOnly, lookup, force,
                                groundOnly ? nullptr : force + plane,
                                count == 3 * plane ? force + 2 * plane : nullptr);
    }
};

} // namespace KE::Physics
