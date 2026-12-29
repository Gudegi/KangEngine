#pragma once

#include <PxContact.h>

namespace KE::Physics {

// Friction anchors belong to patches. A patch can have more contacts than
// anchors, so accumulate its world impulse once per shape pair.
PX_CUDA_CALLABLE PX_FORCE_INLINE physx::PxVec3 pairFrictionImpulse(
    const physx::PxU8* patches, const physx::PxU8* friction, physx::PxU32 count) {
    physx::PxFrictionAnchorStreamIterator it(patches, friction, count);
    physx::PxVec3 impulse(0.f);
    while (it.hasNextPatch()) {
        it.nextPatch();
        while (it.hasNextFrictionAnchor()) {
            it.nextFrictionAnchor();
            impulse += it.getImpulse();
        }
    }
    return impulse;
}

} // namespace KE::Physics
