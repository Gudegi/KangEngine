#include "temporal_ik.hpp"
#include "quaternion_math.hpp"
#include "skeleton_math.hpp"

#include <LBFGSB.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace KE::Animation {
namespace {

struct FrameConstraints {
    std::vector<const MotionIKGoal*> goals;
    std::vector<int> lockedJointIds;
};

struct ChannelState {
    // Negative indices are fixed samples. The temporal stencil sees zero
    // correction there, even across a pin or key boundary.
    int variableIdx = -1;
    Eigen::Quaterniond seed;
    double angle = 0;
};

struct JointPose {
    Eigen::Vector3d position;
    Eigen::Vector3d force;
    Eigen::Vector3d torque;
    Eigen::Quaterniond local;
    Eigen::Quaterniond world;
};

// A missing sample denotes a fixed zero correction. Two coefficients
// measure velocity changes, three measure acceleration changes.
void accumulateDifference(const Eigen::VectorXd& x, Eigen::VectorXd& gradient,
                          double& cost, int left, int center, int right,
                          int size, double weight, bool secondOrder) {
    if (left < 0 && center < 0 && right < 0)
        return;
    for (int i = 0; i < size; ++i) {
        const double a = left < 0 ? 0 : x[left + i];
        const double b = center < 0 ? 0 : x[center + i];
        const double c = right < 0 ? 0 : x[right + i];
        const double residual = secondOrder ? a - 2 * b + c : c - b;
        cost += 0.5 * weight * residual * residual;
        if (left >= 0)
            gradient[left + i] += weight * residual;
        if (center >= 0)
            gradient[center + i] -= (secondOrder ? 2 : 1) * weight * residual;
        if (right >= 0)
            gradient[right + i] += weight * residual;
    }
}

struct TemporalIKWindow {
    const SkeletonMotion& motion;
    const std::vector<FrameConstraints>& frames;
    const std::vector<const MotionIKHinge*>& hinges;
    double smoothing;
    int begin = 0;
    int end = 0;
    std::vector<ChannelState> channels;
    std::vector<JointPose> pose;
    std::vector<int> activeJointIds;
    std::vector<int> smoothChannels;
    std::vector<bool> hasRotationGoal;
    std::vector<bool> movable;

    TemporalIKWindow(const SkeletonMotion& motion,
                     const std::vector<FrameConstraints>& frames,
                     const std::vector<const MotionIKHinge*>& hinges,
                     double smoothing)
        : motion(motion), frames(frames), hinges(hinges), smoothing(smoothing) {
    }

    ChannelState& channel(int frameIdx, int jointIdx) {
        const size_t row =
            static_cast<size_t>(frameIdx - begin) * (pose.size() + 1);
        // Column zero stores translation, followed by joint rotations.
        return channels[row + (jointIdx + 1)];
    }

    int variableIndex(int frameIdx, int jointIdx) {
        return frameIdx < begin || frameIdx >= end
                   ? -1
                   : channel(frameIdx, jointIdx).variableIdx;
    }

    int width(int jointIdx) const {
        return jointIdx >= 0 && hinges[jointIdx] ? 1 : 3;
    }

    // Only ancestors of an active point or orientation need variables.
    void prepare(bool lockRoot, Eigen::VectorXd& lower,
                 Eigen::VectorXd& upper) {
        const int count = motion.numJoints();
        pose.resize(count);
        channels.clear();
        channels.resize(static_cast<size_t>(end - begin) * (count + 1));

        collectGoalChains();
        const int variables = assignVariables(lockRoot);
        collectSmoothChannels();
        setHingeBounds(variables, lower, upper);
    }

    void collectGoalChains() {
        const auto& tree = motion.skeletonTree();
        const int count = tree.numJoints();

        // A sparse orientation key needs freedom at the same effector on
        // neighboring guidance frames so its twist can ease in and out.
        hasRotationGoal.assign(count, false);
        movable.assign(count + 1, false);
        for (int frameIdx = begin; frameIdx < end; ++frameIdx) {
            for (const auto* goal : frames[frameIdx].goals) {
                if (goal->worldRotation)
                    hasRotationGoal[goal->jointIdx] = true;
                for (int idx = goal->jointIdx; idx >= 0 && !movable[idx + 1];
                     idx = tree.parentIndex(idx))
                    movable[idx + 1] = true;
            }
        }

        // FK and its reverse pass only need the union of goal chains.
        activeJointIds.clear();
        for (int idx = 0; idx < count; ++idx)
            if (movable[idx + 1])
                activeJointIds.push_back(idx);
    }

    int assignVariables(bool lockRoot) {
        const auto& tree = motion.skeletonTree();
        const int count = tree.numJoints();
        int variables = 0;
        for (int frameIdx = begin; frameIdx < end; ++frameIdx) {
            std::fill(movable.begin(), movable.end(), false);
            movable[0] = !lockRoot;
            for (const auto* goal : frames[frameIdx].goals) {
                int jointIdx = goal->jointIdx;
                if (!hasRotationGoal[jointIdx] && goal->localOffset.isZero())
                    jointIdx = tree.parentIndex(jointIdx);
                for (; jointIdx >= 0; jointIdx = tree.parentIndex(jointIdx))
                    movable[jointIdx + 1] = true;
            }
            for (int jointIdx : frames[frameIdx].lockedJointIds)
                movable[jointIdx + 1] = false;
            for (int jointIdx = -1; jointIdx < count; ++jointIdx) {
                auto& dof = channel(frameIdx, jointIdx);
                if (jointIdx >= 0)
                    dof.seed = motion.localRotation(frameIdx, jointIdx)
                                   .cast<double>()
                                   .normalized();
                if (!movable[jointIdx + 1])
                    continue;
                if (variables >
                    std::numeric_limits<int>::max() - width(jointIdx))
                    throw std::length_error(
                        "Temporal IK window exceeds solver index range");
                dof.variableIdx = variables;
                variables += width(jointIdx);
            }
        }

        return variables;
    }

    void collectSmoothChannels() {
        smoothChannels.clear();
        if (smoothing == 0)
            return;

        // Locked frames contribute zero, but wholly fixed tracks can be
        // skipped.
        for (int jointIdx = -1; jointIdx < motion.numJoints(); ++jointIdx) {
            for (int frameIdx = begin; frameIdx < end; ++frameIdx) {
                if (channel(frameIdx, jointIdx).variableIdx >= 0) {
                    smoothChannels.push_back(jointIdx);
                    break;
                }
            }
        }
    }

    void setHingeBounds(int variables, Eigen::VectorXd& lower,
                        Eigen::VectorXd& upper) {
        const auto& tree = motion.skeletonTree();
        const int count = tree.numJoints();
        // Convert hinge limits to bounds on corrections from the seed angle.
        upper = Eigen::VectorXd::Constant(
            variables, std::numeric_limits<double>::infinity());
        lower = -upper;
        for (int jointIdx = 0; jointIdx < count; ++jointIdx) {
            const auto* hinge = hinges[jointIdx];
            if (!hinge)
                continue;
            const Eigen::Quaterniond bind =
                unitQuaternion(tree.localRotation(jointIdx).cast<double>());
            for (int frameIdx = begin; frameIdx < end; ++frameIdx) {
                auto& dof = channel(frameIdx, jointIdx);
                if (dof.variableIdx < 0)
                    continue;

                // Extract twist about the bind-local axis. The bounded DOF
                // replaces any swing only on frames controlled by this solve.
                const Eigen::Quaterniond relative =
                    alignQuaternion(Eigen::Quaterniond::Identity(),
                                    bind.conjugate() * dof.seed);
                dof.angle = 2 * std::atan2(relative.vec().dot(hinge->axis),
                                           relative.w());
                dof.seed = bind;
                lower[dof.variableIdx] = hinge->lower - dof.angle;
                upper[dof.variableIdx] = hinge->upper - dof.angle;
            }
        }
    }

    void forwardKinematics(int frameIdx, const Eigen::VectorXd& x) {
        const auto& tree = motion.skeletonTree();
        for (int jointIdx : activeJointIds) {
            auto& joint = pose[jointIdx];
            joint.force.setZero();
            joint.torque.setZero();
            const auto& dof = channel(frameIdx, jointIdx);
            joint.local = dof.seed;
            if (dof.variableIdx >= 0) {
                if (const auto* hinge = hinges[jointIdx]) {
                    const double angle = dof.angle + x[dof.variableIdx];
                    joint.local =
                        dof.seed * Eigen::AngleAxisd(angle, hinge->axis);
                } else {
                    const Eigen::Quaterniond correction =
                        quatFromRotationVector<double>(
                            x.segment<3>(dof.variableIdx));
                    joint.local = correction * dof.seed;
                }
            }

            const int parentIdx = tree.parentIndex(jointIdx);
            if (parentIdx < 0) {
                joint.position =
                    motion.rootTranslation(frameIdx).cast<double>();
                const int rootIdx = variableIndex(frameIdx, -1);
                if (rootIdx >= 0)
                    joint.position += x.segment<3>(rootIdx);
                joint.world = joint.local;
            } else {
                const auto& parent = pose[parentIdx];
                computeGlobalJointTransform(parent.world, parent.position,
                                            joint.local,
                                            tree.localTranslation(jointIdx),
                                            joint.world, joint.position);
            }
        }
    }

    // Bias the elbow/knee toward the requested side of the shoulder-wrist
    // or hip-ankle line. The projection moves as either endpoint moves.
    double accumulateBendCost(const MotionIKGoal& goal) {
        const auto& tree = motion.skeletonTree();
        const int middleIdx = tree.parentIndex(goal.jointIdx);
        const int baseIdx = tree.parentIndex(middleIdx);
        auto& base = pose[baseIdx];
        auto& middle = pose[middleIdx];
        auto& tip = pose[goal.jointIdx];
        const Eigen::Vector3d line = tip.position - base.position;
        const double length = line.norm();
        if (length < 1e-8)
            return 0;

        const Eigen::Vector3d axis = line / length;
        const double reach =
            0.5 * std::min(tree.localTranslation(middleIdx).norm(),
                           tree.localTranslation(goal.jointIdx).norm());
        const Eigen::Vector3d displacement =
            middle.position - base.position -
            reach * goal.worldBendDirection.value();
        const Eigen::Vector3d error =
            displacement - axis * axis.dot(displacement);

        constexpr double weight = 0.008;
        const Eigen::Vector3d force = weight * error;
        const Eigen::Vector3d endForce =
            -(axis.dot(displacement) / length) * force;
        middle.force += force;
        tip.force += endForce;
        base.force -= force + endForce;
        return 0.5 * weight * error.squaredNorm();
    }

    double operator()(const Eigen::VectorXd& x, Eigen::VectorXd& gradient) {
        const auto& tree = motion.skeletonTree();
        constexpr double damping = 0.00004;
        double cost = 0.5 * damping * x.squaredNorm();
        gradient = damping * x;

        // Accumulate position, orientation and bend costs for each pose.
        for (int frameIdx = begin; frameIdx < end; ++frameIdx) {
            forwardKinematics(frameIdx, x);
            for (const auto* goal : frames[frameIdx].goals) {
                auto& joint = pose[goal->jointIdx];
                const Eigen::Vector3d arm = joint.world * goal->localOffset;
                const Eigen::Vector3d error =
                    joint.position + arm - goal->worldPosition;
                const double weight = goal->authored ? 8.0 : 0.08;
                cost += 0.5 * weight * error.squaredNorm();
                joint.force += weight * error;
                joint.torque += weight * arm.cross(error);

                if (goal->worldRotation) {
                    const Eigen::Vector3d angle = quatToRotationVector(
                        joint.world * goal->worldRotation->conjugate());
                    // One radian has the same cost as 0.4 m of position error.
                    cost += 0.5 * weight * 0.16 * angle.squaredNorm();
                    joint.torque += weight * 0.16 * angle;
                }
                if (goal->worldBendDirection)
                    cost += accumulateBendCost(*goal);
            }

            // Accumulate world-space gradients up the tree. Locked joints
            // still transmit forces and torques to their movable ancestors.
            for (auto it = activeJointIds.rbegin(); it != activeJointIds.rend();
                 ++it) {
                const int jointIdx = *it;
                const auto& joint = pose[jointIdx];
                const int parentIdx = tree.parentIndex(jointIdx);
                const int dofIdx = variableIndex(frameIdx, jointIdx);
                if (dofIdx >= 0) {
                    if (const auto* hinge = hinges[jointIdx]) {
                        gradient[dofIdx] +=
                            joint.torque.dot(joint.world * hinge->axis);
                    } else {
                        const Eigen::Vector3d torque =
                            parentIdx < 0 ? joint.torque
                                          : pose[parentIdx].world.conjugate() *
                                                joint.torque;
                        // J_left(v)^T = J_left(-v).
                        gradient.segment<3>(dofIdx) +=
                            leftJacobian<double>(-x.segment<3>(dofIdx), torque);
                    }
                }

                if (parentIdx >= 0) {
                    auto& base = pose[parentIdx];
                    base.force += joint.force;
                    base.torque +=
                        joint.torque +
                        (joint.position - base.position).cross(joint.force);
                } else {
                    const int rootIdx = variableIndex(frameIdx, -1);
                    if (rootIdx >= 0)
                        gradient.segment<3>(rootIdx) += joint.force;
                }
            }
        }

        if (smoothing > 0) {
            // Weights calibrated at 30 Hz. Include the fixed context on both
            // sides of an edit but never wrap between the clip endpoints.
            const double rate = motion.fps() / 30.0;
            const double velocity = smoothing * 0.0003 * rate * rate;
            const double acceleration = smoothing * 0.001 * std::pow(rate, 4);

            for (int frameIdx = std::max(1, begin);
                 frameIdx <= std::min(end, motion.numFrames() - 1); ++frameIdx)
                for (int jointIdx : smoothChannels)
                    accumulateDifference(x, gradient, cost, -1,
                                         variableIndex(frameIdx - 1, jointIdx),
                                         variableIndex(frameIdx, jointIdx),
                                         width(jointIdx), velocity, false);

            for (int frameIdx = std::max(1, begin - 1);
                 frameIdx <= std::min(end, motion.numFrames() - 2); ++frameIdx)
                for (int jointIdx : smoothChannels)
                    accumulateDifference(x, gradient, cost,
                                         variableIndex(frameIdx - 1, jointIdx),
                                         variableIndex(frameIdx, jointIdx),
                                         variableIndex(frameIdx + 1, jointIdx),
                                         width(jointIdx), acceleration, true);
        }
        return cost;
    }
};

} // namespace

MotionIKResult solveTemporalIK(const SkeletonMotion& seed,
                               const std::vector<MotionIKGoal>& goals,
                               const std::vector<MotionIKHinge>& hinges,
                               const std::vector<std::pair<int, int>>& locked,
                               bool lockRoot, double smoothing) {
    const int count = seed.numFrames();
    const int joints = seed.numJoints();
    if (!std::isfinite(smoothing) || smoothing < 0 ||
        !std::isfinite(seed.fps()) || seed.fps() <= 0)
        throw std::invalid_argument(
            "Temporal IK requires a positive FPS and nonnegative smoothing");

    // Validate indices before grouping constraints by frame and joint.
    std::vector<FrameConstraints> frames(count);
    std::vector<const MotionIKHinge*> limits(joints);
    for (const auto& hinge : hinges) {
        if (hinge.jointIdx < 0 || hinge.jointIdx >= joints ||
            limits[hinge.jointIdx] || !hinge.axis.allFinite() ||
            std::abs(hinge.axis.norm() - 1) > 1e-5 ||
            !std::isfinite(hinge.lower) || !std::isfinite(hinge.upper) ||
            hinge.lower >= hinge.upper)
            throw std::invalid_argument("Invalid or duplicate IK hinge");
        limits[hinge.jointIdx] = &hinge;
    }
    for (auto [frameIdx, jointIdx] : locked) {
        if (frameIdx < 0 || frameIdx >= count || jointIdx < -1 ||
            jointIdx >= joints)
            throw std::invalid_argument("Invalid locked IK channel");
        frames[frameIdx].lockedJointIds.push_back(jointIdx);
    }
    for (const auto& goal : goals) {
        if (goal.frameIdx < 0 || goal.frameIdx >= count || goal.jointIdx < 0 ||
            goal.jointIdx >= joints || !goal.localOffset.allFinite() ||
            !goal.worldPosition.allFinite())
            throw std::invalid_argument("Invalid temporal IK goal");
        if (goal.worldBendDirection) {
            const int middleIdx =
                seed.skeletonTree().parentIndex(goal.jointIdx);
            if (middleIdx < 0 ||
                seed.skeletonTree().parentIndex(middleIdx) < 0 ||
                !goal.worldBendDirection->allFinite() ||
                std::abs(goal.worldBendDirection->norm() - 1) > 1e-5)
                throw std::invalid_argument(
                    "Bend requires two bones and a unit direction");
        }
        if (goal.worldRotation)
            unitQuaternion(*goal.worldRotation);
        frames[goal.frameIdx].goals.push_back(&goal);
    }

    const auto& inputRoots = seed.rootTranslationsFlat();
    const auto& inputRotations = seed.localRotationsWxyzFlat();
    std::vector<float> roots;
    std::vector<float> rotations;
    std::vector<int> failedFrameIds;

    // Reuse solver buffers across disconnected windows.
    TemporalIKWindow window(seed, frames, limits, smoothing);
    Eigen::VectorXd lower, upper, x;
    LBFGSpp::LBFGSBParam<double> config;
    config.max_iterations = 150;
    config.epsilon = 1e-7;
    config.epsilon_rel = 0;
    config.past = 5;
    config.delta = 1e-12;
    config.max_linesearch = 40;
    LBFGSpp::LBFGSBSolver<double> solver(config);

    // Gaps between active goals separate independent solve windows.
    for (int start = 0; start < count;) {
        if (frames[start].goals.empty()) {
            ++start;
            continue;
        }
        int end = start + 1;
        while (smoothing > 0 && end < count && !frames[end].goals.empty())
            ++end;

        window.begin = start;
        window.end = end;
        window.prepare(lockRoot, lower, upper);
        if (lower.size()) {
            x.setZero(lower.size());
            double value = 0;
            bool success = false;
            try {
                solver.minimize(window, x, value, lower, upper);
                success = x.allFinite() && std::isfinite(value);
            } catch (const std::runtime_error&) {
                // Keep the seed throughout this window on line-search failure.
            }

            // Copy unchanged spans only when a solve produces new samples.
            if (success && rotations.empty() && roots.empty()) {
                roots.reserve(inputRoots.size());
                rotations.reserve(inputRotations.size());
            }
            for (int frameIdx = start; frameIdx < end; ++frameIdx) {
                if (!success) {
                    failedFrameIds.push_back(frameIdx);
                    continue;
                }
                window.forwardKinematics(frameIdx, x);
                const size_t row = static_cast<size_t>(frameIdx);
                if (window.variableIndex(frameIdx, -1) >= 0) {
                    roots.insert(roots.end(), inputRoots.begin() + roots.size(),
                                 inputRoots.begin() + row * 3);
                    const Eigen::Vector3f root =
                        window.pose[0].position.cast<float>();
                    roots.insert(roots.end(), {root.x(), root.y(), root.z()});
                }
                for (int jointIdx : window.activeJointIds) {
                    if (window.variableIndex(frameIdx, jointIdx) < 0)
                        continue;
                    const auto q =
                        window.pose[jointIdx].local.normalized().cast<float>();
                    const size_t offset = (row * joints + jointIdx) * 4;
                    rotations.insert(rotations.end(),
                                     inputRotations.begin() + rotations.size(),
                                     inputRotations.begin() + offset);
                    rotations.insert(rotations.end(),
                                     {q.w(), q.x(), q.y(), q.z()});
                }
            }
        }
        start = end;
    }

    if (roots.empty() && rotations.empty())
        return {seed, std::move(failedFrameIds)};
    roots.insert(roots.end(), inputRoots.begin() + roots.size(),
                 inputRoots.end());
    rotations.insert(rotations.end(), inputRotations.begin() + rotations.size(),
                     inputRotations.end());
    return {SkeletonMotion(seed.skeletonTreePtr(), seed.fps(),
                           seed.motionName(), std::move(roots),
                           std::move(rotations)),
            std::move(failedFrameIds)};
}

} // namespace KE::Animation
