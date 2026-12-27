#include "skeleton_motion.hpp"
#include "frame_time.hpp"
#include "quaternion_math.hpp"
#include "skeleton_math.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace KE {
namespace Animation {

namespace {

Eigen::Quaternionf readLocalRotation(const float* wxyz) {
    Eigen::Quaternionf rotation(wxyz[0], wxyz[1], wxyz[2], wxyz[3]);
    const float norm = rotation.norm();
    if (norm <= 1e-6f)
        return Eigen::Quaternionf::Identity();
    rotation.coeffs() /= norm;
    return rotation;
}

std::vector<Eigen::Vector3f>
differentiateVectors(const std::vector<Eigen::Vector3f>& values, int frames,
                     int width, float fps) {
    std::vector<Eigen::Vector3f> output(values.size(), Eigen::Vector3f::Zero());
    if (frames <= 1)
        return output;
    for (int frameIndex = 0; frameIndex < frames; ++frameIndex) {
        const int before = frameIndex == 0 ? 0 : frameIndex - 1;
        const int after =
            frameIndex == frames - 1 ? frames - 1 : frameIndex + 1;
        const float scale = fps / static_cast<float>(after - before);
        for (int item = 0; item < width; ++item) {
            output[static_cast<size_t>(frameIndex * width + item)] =
                (values[static_cast<size_t>(after * width + item)] -
                 values[static_cast<size_t>(before * width + item)]) *
                scale;
        }
    }
    return output;
}

Eigen::Vector3f angularDifference(const Eigen::Quaternionf& before,
                                  const Eigen::Quaternionf& after,
                                  float inverseDeltaTime) {
    Eigen::Quaternionf delta = after * before.conjugate();
    if (delta.w() < 0.0f)
        delta.coeffs() *= -1.0f;
    const float norm = delta.norm();
    if (norm <= 1e-8f)
        return Eigen::Vector3f::Zero();
    delta.coeffs() /= norm;
    Eigen::AngleAxisf angleAxis(delta);
    if (!std::isfinite(angleAxis.angle()))
        return Eigen::Vector3f::Zero();
    return angleAxis.axis() * angleAxis.angle() * inverseDeltaTime;
}

} // namespace

SkeletonMotion::SkeletonMotion(std::shared_ptr<const SkeletonTree> tree,
                               float fps, std::string motionName,
                               std::vector<float> rootTranslations,
                               std::vector<float> localRotationsWxyz)
    : _fps(fps), _tree(std::move(tree)), _motionName(std::move(motionName)) {
    if (!_tree)
        throw std::runtime_error("SkeletonMotion requires a SkeletonTree");
    if (_fps <= 0.0f)
        throw std::runtime_error("SkeletonMotion fps must be positive");
    if (rootTranslations.size() % 3 != 0)
        throw std::runtime_error(
            "SkeletonMotion rootTranslations must have shape [frames, 3]");

    const int frames = static_cast<int>(rootTranslations.size() / 3);
    const int joints = numJoints();
    if (static_cast<int>(localRotationsWxyz.size()) != frames * joints * 4) {
        throw std::runtime_error(
            "SkeletonMotion localRotationsWxyz must have shape "
            "[frames, joints, 4]");
    }
    _data = std::make_shared<const Data>(
        std::move(rootTranslations), std::move(localRotationsWxyz));
}

void SkeletonMotion::validateFrameData() const {
    const auto& frames = data();
    std::call_once(frames.validation, [&frames] {
        for (float value : frames.rootTranslations) {
            if (!std::isfinite(value))
                throw std::invalid_argument("motion requires finite root translations");
        }
        const auto& rotations = frames.localRotationsWxyz;
        for (size_t index = 0; index < rotations.size(); index += 4) {
            const Eigen::Quaternionf q(rotations[index], rotations[index + 1],
                                       rotations[index + 2], rotations[index + 3]);
            if (!q.coeffs().allFinite() || std::abs(q.norm() - 1.0f) > 1e-3f)
                throw std::invalid_argument("motion requires finite unit quaternions");
        }
    });
}

int SkeletonMotion::numFrames() const {
    return static_cast<int>(rootTranslationsFlat().size() / 3);
}

float SkeletonMotion::duration() const {
    if (numFrames() <= 0)
        return 0.0f;
    return static_cast<float>(lastSampleTime(numFrames(), _fps));
}

Eigen::Vector3f SkeletonMotion::rootTranslation(int frameIndex) const {
    if (frameIndex < 0 || frameIndex >= numFrames())
        throw std::out_of_range("SkeletonMotion root frame out of range");
    const float* p = rootTranslationsFlat().data() + frameIndex * 3;
    return Eigen::Vector3f(p[0], p[1], p[2]);
}

Eigen::Quaternionf SkeletonMotion::localRotation(int frameIndex,
                                                 int jointIndex) const {
    if (frameIndex < 0 || frameIndex >= numFrames())
        throw std::out_of_range("SkeletonMotion rotation frame out of range");
    if (jointIndex < 0 || jointIndex >= numJoints())
        throw std::out_of_range("SkeletonMotion rotation joint out of range");

    const size_t offset =
        (static_cast<size_t>(frameIndex) * static_cast<size_t>(numJoints()) +
         static_cast<size_t>(jointIndex)) *
        4;
    return readLocalRotation(localRotationsWxyzFlat().data() + offset);
}

SkeletonState SkeletonMotion::frame(int frameIndex) const {
    std::vector<Eigen::Quaternionf> rotations;
    rotations.reserve(static_cast<size_t>(numJoints()));
    for (int j = 0; j < numJoints(); ++j)
        rotations.push_back(localRotation(frameIndex, j));

    return SkeletonState::fromRotationAndRootTranslation(
        _tree, std::move(rotations), rootTranslation(frameIndex), true);
}

SkeletonMotion SkeletonMotion::slice(int start, int end, std::string name) const {
    if (start < 0 || start >= end || end > numFrames())
        throw std::out_of_range("Invalid SkeletonMotion frame range");
    if (start == 0 && end == numFrames()) {
        auto result = *this;
        result._motionName = std::move(name);
        return result;
    }

    const auto rows = [start, end](const std::vector<float>& data, size_t stride) {
        return std::vector<float>(data.begin() + start * stride,
                                  data.begin() + end * stride);
    };
    return SkeletonMotion(_tree, _fps, std::move(name),
                          rows(rootTranslationsFlat(), 3),
                          rows(localRotationsWxyzFlat(), size_t(numJoints()) * 4));
}

SkeletonState SkeletonMotion::sample(double time, bool loop) const {
    SkeletonState output;
    sampleInto(time, output, loop);
    return output;
}

void SkeletonMotion::sampleInto(double time, SkeletonState& output,
                                bool loop) const {
    sampleIntervalInto(time, output, loop);
}

FrameInterval SkeletonMotion::sampleIntervalInto(double time, SkeletonState& output,
                                                 bool loop) const {
    const int frames = numFrames();
    if (frames <= 0)
        throw std::runtime_error("Cannot sample empty SkeletonMotion");
    if (!std::isfinite(time) || !std::isfinite(_fps) || _fps <= 0.0f)
        throw std::invalid_argument("SkeletonMotion sampling requires finite time and positive finite fps");
    if (numJoints() <= 0 ||
        _tree->localTranslations().size() != static_cast<size_t>(numJoints()) ||
        _tree->localRotations().size() != static_cast<size_t>(numJoints()))
        throw std::invalid_argument("SkeletonMotion sampling requires a nonempty complete skeleton");

    const auto interval = frameInterval(time, _fps, frames, loop);
    const auto& [i0, i1, alpha] = interval;

    const Eigen::Vector3f root =
        rootTranslation(i0) * (1.0f - alpha) + rootTranslation(i1) * alpha;

    if (!output.skeletonTreePtr()) {
        output = SkeletonState::zeroPose(_tree);
    } else {
        if (!output.isLocal() || output.rotations().size() != static_cast<size_t>(numJoints()))
            throw std::invalid_argument("SkeletonMotion sampleInto requires a compatible local output state");
        if (output.skeletonTreePtr() != _tree) {
            const auto& other = output.skeletonTree();
            if (other.nodeNames() != _tree->nodeNames() ||
                other.parentIndices() != _tree->parentIndices() ||
                other.localTranslations().size() != _tree->localTranslations().size() ||
                other.localRotations().size() != _tree->localRotations().size())
                throw std::invalid_argument("SkeletonMotion sampleInto output skeleton is incompatible");
            for (int joint = 0; joint < numJoints(); ++joint) {
                const auto& a = _tree->localRotation(joint);
                const auto& b = other.localRotation(joint);
                const Eigen::Vector3f delta = other.localTranslation(joint) - _tree->localTranslation(joint);
                if (!delta.allFinite() || delta.norm() > 1e-5f ||
                    !a.coeffs().allFinite() || !b.coeffs().allFinite() ||
                    a.norm() <= 1e-6f || b.norm() <= 1e-6f ||
                    a.normalized().angularDistance(b.normalized()) > 1e-5f)
                    throw std::invalid_argument("SkeletonMotion sampleInto output rest transforms are incompatible");
            }
        }
    }
    output.setRootTranslation(root);
    // Integer-frame seeks need only the stored, normalized rotation.
    if (alpha == 0.0f) {
        for (int j = 0; j < numJoints(); ++j)
            output.setRotation(j, localRotation(i0, j));
        return interval;
    }
    for (int j = 0; j < numJoints(); ++j) {
        Eigen::Quaternionf q0 = localRotation(i0, j);
        Eigen::Quaternionf q1 = localRotation(i1, j);
        output.setRotation(j, q0.slerp(alpha, alignQuaternion(q0, q1)).normalized());
    }
    return interval;
}

std::vector<Transform> SkeletonMotion::globalTransforms() const {
    const int frames = numFrames();
    const size_t joints = static_cast<size_t>(numJoints());
    std::vector<Transform> output(frames * joints);
    if (output.empty())
        return output;

    // Both buffers are frame-major. Decode WXYZ only as each joint is visited.
    const auto& rotations = localRotationsWxyzFlat();
    for (int frameIdx = 0; frameIdx < frames; ++frameIdx) {
        const size_t offset = frameIdx * joints;
        const float* local = rotations.data() + offset * 4;
        computeGlobalPose(
            *_tree, rootTranslation(frameIdx),
            [local](int jointIdx) {
                return readLocalRotation(local + 4 * jointIdx);
            },
            output.data() + offset);
    }
    return output;
}

std::vector<Eigen::Vector3f> SkeletonMotion::globalPositions() const {
    const auto transforms = globalTransforms();
    std::vector<Eigen::Vector3f> output;
    output.reserve(transforms.size());
    for (const Transform& transform : transforms)
        output.push_back(transform.translation);
    return output;
}

std::vector<Eigen::Vector3f> SkeletonMotion::globalLinearVelocities() const {
    return differentiateVectors(globalPositions(), numFrames(), numJoints(),
                                fps());
}

std::vector<Eigen::Vector3f> SkeletonMotion::globalAngularVelocities() const {
    const auto transforms = globalTransforms();
    std::vector<Eigen::Vector3f> output(transforms.size(),
                                        Eigen::Vector3f::Zero());
    if (numFrames() <= 1)
        return output;
    for (int frameIndex = 0; frameIndex < numFrames(); ++frameIndex) {
        const int before = frameIndex == 0 ? 0 : frameIndex - 1;
        const int after =
            frameIndex == numFrames() - 1 ? numFrames() - 1 : frameIndex + 1;
        const float scale = fps() / static_cast<float>(after - before);
        for (int joint = 0; joint < numJoints(); ++joint) {
            output[static_cast<size_t>(frameIndex * numJoints() + joint)] =
                angularDifference(
                    transforms[static_cast<size_t>(before * numJoints() +
                                                   joint)]
                        .rotation,
                    transforms[static_cast<size_t>(after * numJoints() + joint)]
                        .rotation,
                    scale);
        }
    }
    return output;
}

std::vector<Eigen::Vector3f> SkeletonMotion::globalLinearAccelerations() const {
    return differentiateVectors(globalLinearVelocities(), numFrames(),
                                numJoints(), fps());
}

std::vector<Eigen::Vector3f>
SkeletonMotion::globalAngularAccelerations() const {
    return differentiateVectors(globalAngularVelocities(), numFrames(),
                                numJoints(), fps());
}

std::vector<Eigen::Vector3f> SkeletonMotion::rootLinearVelocities() const {
    std::vector<Eigen::Vector3f> roots;
    roots.reserve(static_cast<size_t>(numFrames()));
    for (int frameIndex = 0; frameIndex < numFrames(); ++frameIndex)
        roots.push_back(rootTranslation(frameIndex));
    return differentiateVectors(roots, numFrames(), 1, fps());
}

std::vector<Eigen::Vector3f> SkeletonMotion::rootLinearAccelerations() const {
    return differentiateVectors(rootLinearVelocities(), numFrames(), 1, fps());
}

} // namespace Animation
} // namespace KE
