#pragma once

#include "skeleton_motion.hpp"

#include <optional>
#include <utility>
#include <vector>

namespace KE::Animation {

struct MotionIKGoal {
    int frameIdx;
    int jointIdx;
    Eigen::Vector3d localOffset;
    Eigen::Vector3d worldPosition;
    std::optional<Eigen::Quaterniond> worldRotation;
    /// World direction for the parent joint of a two-bone chain.
    std::optional<Eigen::Vector3d> worldBendDirection;
    /// Explicit targets carry more weight than interpolated guidance.
    bool authored;
};

struct MotionIKHinge {
    int jointIdx;
    /// The local rotation is bind * rotation(axis, angle), in radians.
    Eigen::Vector3d axis;
    double lower;
    double upper;
};

struct MotionIKResult {
    SkeletonMotion motion;
    std::vector<int> failedFrameIds;
};

/// Locked channels are (frame, joint), with -1 for root translation.
/// Zero smoothing solves frames independently with the same constraints.
MotionIKResult solveTemporalIK(const SkeletonMotion& seed,
                               const std::vector<MotionIKGoal>& goals,
                               const std::vector<MotionIKHinge>& hinges,
                               const std::vector<std::pair<int, int>>& locked,
                               bool lockRoot, double smoothing);

} // namespace KE::Animation
