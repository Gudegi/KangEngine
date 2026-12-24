#pragma once

#include <chrono>
#include <cstddef>

namespace KE {

// Check time between indivisible GPU mesh uploads. A manager can share one
// allowance across requests without charging time spent waiting for workers.
struct MeshUploadBudget {
    using Clock = std::chrono::steady_clock;
    static constexpr size_t MaxMeshes = 12;
    size_t meshes = MaxMeshes;
    Clock::duration remaining = std::chrono::milliseconds(3);

    bool available() const {
        return meshes && remaining > Clock::duration::zero();
    }

    void consume(Clock::time_point start) {
        --meshes;
        remaining -= Clock::now() - start;
    }
};

} // namespace KE
