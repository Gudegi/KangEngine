#include "skeleton_state.hpp"
#include "skeleton_math.hpp"

#include <fmt/core.h>
#include <utility>

namespace KE {
namespace Animation {

SkeletonState SkeletonState::fromRotationAndRootTranslation(
    std::shared_ptr<const SkeletonTree> tree,
    std::vector<Eigen::Quaternionf> rotations,
    const Eigen::Vector3f& rootTranslation, bool isLocal) {
    SkeletonState state;
    state._tree = std::move(tree);
    state._rotations = std::move(rotations);
    state._rootTranslation = rootTranslation;
    state._isLocal = isLocal;
    return state;
}

SkeletonState
SkeletonState::zeroPose(std::shared_ptr<const SkeletonTree> tree) {
    return fromRotationAndRootTranslation(tree, tree->localRotations(),
                                          tree->localTranslation(0), true);
}

std::vector<Transform> SkeletonState::computeGlobalTransforms() const {
    std::vector<Transform> global;
    computeGlobalTransformsInto(global);
    return global;
}

void SkeletonState::computeGlobalTransformsInto(
    std::vector<Transform>& global) const {
    global.resize(static_cast<size_t>(numJoints()));
    computeGlobalPose(
        *_tree, _rootTranslation,
        [this](int jointIdx) -> const Eigen::Quaternionf& {
            return _rotations[jointIdx];
        },
        global.data());
}

std::vector<Eigen::Vector3f> SkeletonState::computeGlobalPositions() const {
    auto transforms = computeGlobalTransforms();
    std::vector<Eigen::Vector3f> positions(transforms.size());
    for (size_t i = 0; i < transforms.size(); ++i) {
        positions[i] = transforms[i].translation;
    }
    return positions;
}

void SkeletonState::printGlobalPositions() const {
    auto positions = computeGlobalPositions();
    fmt::print("Global joint positions ({} joints):\n",
               static_cast<int>(positions.size()));
    for (int i = 0; i < static_cast<int>(positions.size()); ++i) {
        const auto& p = positions[i];
        fmt::print("  [{}] {}: ({:.4f}, {:.4f}, {:.4f})\n", i,
                   _tree->nodeName(i), p.x(), p.y(), p.z());
    }
}

} // namespace Animation
} // namespace KE
