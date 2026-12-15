#ifndef _SKELETON_MATH_HPP_
#define _SKELETON_MATH_HPP_

#include "skeleton_state.hpp"
#include "quaternion_math.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vector>

namespace KE {
namespace Animation {

struct SkeletonBoneLines {
    std::vector<glm::vec3> starts;
    std::vector<glm::vec3> ends;
};

// --- Eigen <-> glm conversions ---

inline glm::vec3 toGlm(const Eigen::Vector3f& v) {
    return glm::vec3(v.x(), v.y(), v.z());
}

inline Eigen::Vector3f fromGlm(const glm::vec3& v) {
    return Eigen::Vector3f(v.x, v.y, v.z);
}

// Eigen: (w, x, y, z) internally, constructor Quaternionf(w, x, y, z)
// glm:   (w, x, y, z) internally, constructor quat(w, x, y, z)
inline glm::quat toGlm(const Eigen::Quaternionf& q) {
    return glm::quat(q.w(), q.x(), q.y(), q.z());
}

inline Eigen::Quaternionf fromGlm(const glm::quat& q) {
    return Eigen::Quaternionf(q.w, q.x, q.y, q.z);
}

// --- Transform utilities ---

/// Compose a non-root joint in the pose's precision. Skeleton offsets are
/// stored as floats, while IK uses double-precision matrices or quaternions.
template <typename Rotation, typename Scalar>
inline void computeGlobalJointTransform(
    const Rotation& parentRotation,
    const Eigen::Matrix<Scalar, 3, 1>& parentPosition,
    const Rotation& localRotation, const Eigen::Vector3f& localTranslation,
    Rotation& worldRotation, Eigen::Matrix<Scalar, 3, 1>& worldPosition) {
    worldRotation = parentRotation * localRotation;
    worldPosition =
        parentPosition + parentRotation * localTranslation.cast<Scalar>();
}

/// Write one parent-first pose directly into the caller's joint buffer.
template <typename LocalRotation>
inline void computeGlobalPose(const SkeletonTree& tree,
                              const Eigen::Vector3f& rootTranslation,
                              LocalRotation localRotation, Transform* global) {
    for (int jointIdx = 0; jointIdx < tree.numJoints(); ++jointIdx) {
        auto& joint = global[jointIdx];
        const int parentIdx = tree.parentIndex(jointIdx);
        if (parentIdx == -1) {
            joint.rotation = localRotation(jointIdx);
            joint.translation = rootTranslation;
            continue;
        }

        const auto& parent = global[parentIdx];
        computeGlobalJointTransform(
            parent.rotation, parent.translation, localRotation(jointIdx),
            tree.localTranslation(jointIdx), joint.rotation, joint.translation);
    }
}

inline Eigen::Vector3f quatRotate(const Eigen::Quaternionf& q,
                                  const Eigen::Vector3f& v) {
    return q * v;
}

// Convert rotation + translation to a 4x4 model matrix (for shaders)
inline glm::mat4 transformToMat4(const Eigen::Quaternionf& rot,
                                 const Eigen::Vector3f& trans) {
    glm::mat4 m(1.0f);
    m = glm::translate(m, toGlm(trans));
    m *= glm::mat4_cast(toGlm(rot));
    return m;
}

inline glm::mat4 transformToMat4(const Transform& transform) {
    return transformToMat4(transform.rotation.normalized(),
                           transform.translation);
}

// Convert rotation + translation + scale to a 4x4 model matrix
inline glm::mat4 transformToMat4(const Eigen::Quaternionf& rot,
                                 const Eigen::Vector3f& trans,
                                 const Eigen::Vector3f& scale) {
    glm::mat4 m(1.0f);
    m = glm::translate(m, toGlm(trans));
    m *= glm::mat4_cast(toGlm(rot));
    m = glm::scale(m, toGlm(scale));
    return m;
}

inline std::vector<glm::vec3> jointPositions(const SkeletonState& state) {
    std::vector<glm::vec3> out;
    auto global = state.computeGlobalTransforms();
    out.reserve(global.size());
    for (const auto& transform : global)
        out.push_back(toGlm(transform.translation));
    return out;
}

inline SkeletonBoneLines boneLines(const SkeletonState& state) {
    SkeletonBoneLines out;
    const std::vector<glm::vec3> joints = jointPositions(state);
    const SkeletonTree& tree = state.skeletonTree();
    out.starts.reserve(joints.size());
    out.ends.reserve(joints.size());
    for (int i = 0; i < tree.numJoints(); ++i) {
        const int parent = tree.parentIndex(i);
        if (parent < 0)
            continue;
        out.starts.push_back(joints[static_cast<size_t>(parent)]);
        out.ends.push_back(joints[static_cast<size_t>(i)]);
    }
    return out;
}

} // namespace Animation
} // namespace KE

#endif
