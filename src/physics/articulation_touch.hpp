#pragma once

#include "articulation.hpp"
#include "physics.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace KE::Physics {

// Reduce the CPU contact report without copying contacts or exporting actors.
// Actors are lookup keys only. Read poses from the current report's endpoints.
class ArticulationTouchBatch {
    struct Site {
        PxVec3 offset;
        float radiusSquaredOrHalfDepth;
        size_t index;
        size_t output;
    };
    struct Pad {
        PxQuat rotation;
        int rows, cols;
        float halfWidth, halfHeight;
        float scaleX, scaleY;
    };
    std::unordered_multimap<const PxActor*, Site> _sites;
    std::vector<Pad> _pads;
    size_t _spheres, _count;

  public:
    // Pad-to-link XYZW rotation, grid shape, half extents (m) and cells per meter.
    using PadDesc = std::tuple<std::array<float, 4>, std::array<int, 2>,
                               std::array<float, 2>, std::array<float, 2>>;

    ArticulationTouchBatch(const PhysicsWorld& world,
                           const std::vector<Articulation*>& robots,
                           const std::vector<int>& bodies,
                           const std::vector<std::array<float, 4>>& regions,
                           const std::vector<PadDesc>& pads) {
        if (world.isGpuEnabled() || !world.contactReportsEnabled())
            throw std::invalid_argument("Touch requires CPU contact reports");
        if (bodies.size() != regions.size() || pads.size() > bodies.size())
            throw std::invalid_argument("Expected one region per contact site, with pads last");
        _spheres = regions.size() - pads.size();
        size_t stride = _spheres;
        _pads.reserve(pads.size());
        constexpr size_t limit = std::numeric_limits<size_t>::max();
        for (const auto& [q, shape, half, scale] : pads) {
            if (shape[0] <= 0 || shape[1] <= 0 || size_t(shape[0]) > (limit - stride) / shape[1])
                throw std::invalid_argument("Invalid tactile grid size");
            stride += size_t(shape[0]) * shape[1];
            _pads.push_back({PxQuat(q[0], q[1], q[2], q[3]), shape[0], shape[1],
                             half[0], half[1], scale[0], scale[1]});
        }
        if (stride && robots.size() > limit / stride)
            throw std::overflow_error("Tactile output size overflow");
        _count = robots.size() * stride;
        _sites.reserve(robots.size() * bodies.size());
        size_t output = 0;
        for (const auto* robot : robots) {
            for (size_t i = 0; i < bodies.size(); ++i) {
                const int body = bodies[i];
                if (!robot || body < 0 || body >= robot->numLinks() || !robot->link(body))
                    throw std::out_of_range("Invalid touch link");
                const auto& s = regions[i];
                _sites.emplace(robot->link(body), Site{PxVec3(s[0], s[1], s[2]),
                                                       i < _spheres ? s[3] * s[3] : s[3], i, output});
                output += i < _spheres ? 1 : size_t(_pads[i - _spheres].rows) * _pads[i - _spheres].cols;
            }
        }
    }

    void sample(const PhysicsWorld& world, float* values, size_t count) const {
        if (count != _count)
            throw std::invalid_argument("Incorrect touch output size");
        std::fill_n(values, count, 0.f);
        if (world.contactDt() <= 0.f)
            return;
        const float invDt = 1.f / world.contactDt();
        for (const auto& point : world.getContacts()) {
            const PxVec3 p(point.position.x, point.position.y, point.position.z);
            const float load = _spheres ? glm::length(point.impulse) / world.contactDt() : 0.f;
            for (const auto* actor : {point.actor0, point.actor1}) {
                auto [it, end] = _sites.equal_range(actor);
                if (it == end)
                    continue;
                const auto* link = actor->is<PxArticulationLink>();
                if (!link)
                    continue;
                const auto pose = link->getGlobalPose();
                const PxVec3 local = pose.transformInv(p);
                PxVec3 normalForce(0.f);
                bool haveNormalForce = false;
                for (; it != end; ++it) {
                    const auto& site = it->second;
                    const auto delta = local - site.offset;
                    if (site.index < _spheres) {
                        if (delta.magnitudeSquared() <= site.radiusSquaredOrHalfDepth)
                            values[site.output] += load;
                        continue;
                    }
                    const Pad& pad = _pads[site.index - _spheres];
                    const auto pos = pad.rotation.rotateInv(delta);
                    // An interior coordinate can round to the grid width in cell units.
                    if (!(std::abs(pos.z) <= site.radiusSquaredOrHalfDepth &&
                          pos.x >= -pad.halfWidth && pos.x < pad.halfWidth &&
                          pos.y >= -pad.halfHeight && pos.y < pad.halfHeight))
                        continue;
                    if (!haveNormalForce) {
                        const auto& j = point.impulse;
                        normalForce = pose.q.rotateInv(PxVec3(j.x, j.y, j.z)) *
                                      (actor == point.actor0 ? invDt : -invDt);
                        haveNormalForce = true;
                    }
                    const float compression = -pad.rotation.rotateInv(normalForce).z;
                    if (compression > 0.f) {
                        const auto col = cellIndex(pos.x, pad.scaleX, pad.cols);
                        const auto row = cellIndex(pos.y, pad.scaleY, pad.rows);
                        values[site.output + row * pad.cols + col] += compression * pad.scaleX * pad.scaleY;
                    }
                }
            }
        }
    }

  private:
    static size_t cellIndex(float position, float scale, int count) {
        const float cell = position * scale + 0.5f * count;
        if (!(cell > 0.f))
            return 0;
        return cell >= count ? size_t(count - 1) : size_t(cell);
    }
};

} // namespace KE::Physics
