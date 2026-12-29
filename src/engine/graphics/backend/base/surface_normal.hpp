#pragma once

#include <cmath>
#include <cstdint>
#include <glm/geometric.hpp>
#include <glm/vec3.hpp>

namespace KE::Backend {

// Two octahedral 16-bit coordinates. The all-zero attachment clear is background.
#ifdef __CUDACC__
__host__ __device__
#endif
inline glm::vec3 decodeSurfaceNormal(uint32_t bits) {
    glm::vec3 n(0);
    if (bits) {
        n.x = (float(bits & 65535u) - 32768.f) / 32767.f;
        n.y = (float(bits >> 16) - 32768.f) / 32767.f;
        n.z = 1.f - fabsf(n.x) - fabsf(n.y);
        if (n.z < 0.f) {
            n.x -= copysignf(-n.z, n.x);
            n.y -= copysignf(-n.z, n.y);
        }
#ifdef __CUDA_ARCH__
        const float scale = rsqrtf(n.x * n.x + n.y * n.y + n.z * n.z);
        n.x *= scale;
        n.y *= scale;
        n.z *= scale;
#else
        n = glm::normalize(n);
#endif
    }
    return n;
}

} // namespace KE::Backend
