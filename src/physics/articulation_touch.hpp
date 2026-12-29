#pragma once

#include "articulation.hpp"
#include "physics.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace KE::Physics {

// Reduce the CPU contact report without copying contacts or exporting actors.
// Actors are lookup keys only. Read poses from the current report's endpoints.
class ArticulationTouchBatch {
    struct Site {
        PxVec3 offset;
        float radiusSquared;
        size_t output;
    };
    std::unordered_multimap<const PxActor*, Site> _sites;

  public:
    ArticulationTouchBatch(const PhysicsWorld& world,
                           const std::vector<Articulation*>& robots,
                           const std::vector<int>& bodies,
                           const std::vector<std::array<float, 4>>& spheres) {
        if (world.isGpuEnabled() || !world.contactReportsEnabled())
            throw std::invalid_argument("Touch requires CPU contact reports");
        if (bodies.size() != spheres.size())
            throw std::invalid_argument("Expected one sphere per touch site");
        _sites.reserve(robots.size() * bodies.size());
        for (const auto* robot : robots) {
            for (size_t i = 0; i < bodies.size(); ++i) {
                const int body = bodies[i];
                if (!robot || body < 0 || body >= robot->numLinks() || !robot->link(body))
                    throw std::out_of_range("Invalid touch link");
                const auto& s = spheres[i];
                _sites.emplace(robot->link(body), Site{PxVec3(s[0], s[1], s[2]),
                                                       s[3] * s[3], _sites.size()});
            }
        }
    }

    void sample(const PhysicsWorld& world, float* force, size_t count) const {
        if (count != _sites.size())
            throw std::invalid_argument("Incorrect touch output size");
        std::fill_n(force, count, 0.f);
        for (const auto& point : world.getContacts()) {
            const PxVec3 p(point.position.x, point.position.y, point.position.z);
            const float load = glm::length(point.impulse) / world.contactDt();
            for (const auto* actor : {point.actor0, point.actor1}) {
                auto [it, end] = _sites.equal_range(actor);
                if (it == end)
                    continue;
                const auto* link = actor->is<PxArticulationLink>();
                if (!link)
                    continue;
                const PxVec3 local = link->getGlobalPose().transformInv(p);
                for (; it != end; ++it) {
                    const auto& site = it->second;
                    if ((local - site.offset).magnitudeSquared() <= site.radiusSquared)
                        force[site.output] += load;
                }
            }
        }
    }
};

} // namespace KE::Physics
