#ifndef _PHYSICS_GPU_SYSTEM_KERNELS_HPP_
#define _PHYSICS_GPU_SYSTEM_KERNELS_HPP_

#include "sim/gpu_array_view.hpp"

#include <cstddef>
#include <cstdint>

namespace KE {
class PhysicsGpuSystem;
namespace PhysicsGpuKernels {

// Scatter packed PhysX endpoint-0 force/torque into dense endpoint-1 wrenches.
void scatterD6WrenchesCUDA(const void* forces, const void* torques,
                          const uint32_t* rows, float* output,
                          uint32_t count, uint64_t streamHandle);

// Return the temporary CUB storage size required to compact a mask.
size_t compactMaskWorkspaceSizeCUDA(uint32_t capacity,
                                    uint64_t streamHandle);

// Compact mask [0, 1, 0, 1] into indices [1, 3] and return their count.
uint32_t compactMaskIndicesCUDA(const Sim::GpuArrayView& mask,
                                void* compactIndices, void* countBuffer,
                                void* workspace, size_t workspaceBytes,
                                uint32_t capacity, uint64_t streamHandle);

void packSparseRigidCommandCUDA(const Sim::GpuArrayView& logicalIndices,
                                const void* physxGpuIndices,
                                const void* denseCommand,
                                void* packedPhysxGpuIndices,
                                void* packedCommand, uint32_t rigidCount,
                                uint64_t streamHandle);

void packSparseRigidStateCUDA(const Sim::GpuArrayView& logicalIndices,
                              const void* physxGpuIndices,
                              const void* denseRigidState,
                              void* packedPhysxGpuIndices, void* packedPose,
                              void* packedLinearVelocity,
                              void* packedAngularVelocity,
                              uint32_t rigidCount, uint64_t streamHandle,
                              size_t poseStride, size_t posePositionOffset,
                              size_t poseRotationOffset, size_t vec3Stride);

void packSparseArticulationDofCommandCUDA(
    const Sim::GpuArrayView& logicalIndices, const void* physxGpuIndices,
    const void* denseDofCommand, void* packedPhysxGpuIndices,
    void* packedDofCommand, uint32_t articulationCount, uint32_t maxDofs,
    uint64_t streamHandle);

void packSparseArticulationRootStateCUDA(
    const Sim::GpuArrayView& logicalIndices, const void* physxGpuIndices,
    const void* denseLinkState, void* packedPhysxGpuIndices, void* packedPose,
    void* packedLinearVelocity, void* packedAngularVelocity,
    uint32_t articulationCount, uint32_t maxLinks, uint64_t streamHandle,
    size_t poseStride, size_t posePositionOffset, size_t poseRotationOffset,
    size_t vec3Stride);

void clearSparseRigidCommandsCUDA(const Sim::GpuArrayView& logicalIndices,
                                  void* denseForce, void* denseTorque,
                                  uint32_t rigidCount,
                                  uint64_t streamHandle);

void clearSparseArticulationCommandsCUDA(
    const Sim::GpuArrayView& logicalIndices, const void* jointPositions,
    void* jointForces, void* targetJointPositions, void* targetJointVelocities,
    uint32_t articulationCount, uint32_t maxDofs, uint64_t streamHandle);

void flattenContactPairsCUDA(const void* contactPairs, const void* pairCount,
                             void* contactPairHeaders,
                             const void* contactNodeBodyRefs,
                             uint32_t contactNodeBodyRefCapacity,
                             const void* contactActorKeys,
                             const void* contactActorBodyRefs,
                             uint32_t contactActorHashCapacity,
                             void* contactPairBodyRefs, void* contactPoints,
                             void* contactPointCount,
                             void* contactPointPairIndices, uint32_t maxPairs,
                             uint32_t maxContactPoints,
                             uint64_t streamHandle);

void aggregateContactSensorsCUDA(
    const Sim::GpuArrayView& contactPairBodyRefs,
    const Sim::GpuArrayView& contactPairCount,
    const Sim::GpuArrayView& contactPoints,
    const Sim::GpuArrayView& contactPointCount,
    const Sim::GpuArrayView& contactPointPairIndices,
    const Sim::GpuArrayView& sensorDescriptors,
    const Sim::GpuArrayView& rowToEnvironment,
    const Sim::GpuArrayView& bodyToSlot,
    Sim::GpuArrayView& contactCount, Sim::GpuArrayView& inContact,
    Sim::GpuArrayView& packedImpulses, const PhysicsGpuSystem* frictionSource = nullptr);

} // namespace PhysicsGpuKernels
} // namespace KE

#endif
