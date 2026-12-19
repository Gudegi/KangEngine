#include "scene_motion_bridge.hpp"

#include "animation/skeleton_math.hpp"
#include "engine/scene/debug_draw.hpp"
#include "skeletal_visual_bridge.hpp"
#include <algorithm>
#include <glm/gtc/epsilon.hpp>
#include <stdexcept>

namespace KE::Bridge {

Scene::SceneSkeleton bakeSkeleton(const Animation::SkeletonMotion& motion,
                                  int endFrame, bool loop) {
    if (!motion.numFrames() || !motion.skeletonTreePtr())
        throw std::invalid_argument("Cannot bake an empty motion");
    motion.validateFrameData();
    const auto& tree = motion.skeletonTree();
    const auto count = tree.nodeNames().size();
    if (!count || count > Scene::MaxSkinningBones ||
        tree.parentIndices().size() != count ||
        tree.localTranslations().size() != count ||
        tree.localRotations().size() != count)
        throw std::invalid_argument("Invalid motion skeleton or joint count");
    for (int i = 0; i < tree.numJoints(); ++i)
        if (tree.parentIndex(i) < -1 || tree.parentIndex(i) >= i)
            throw std::invalid_argument("Expected parent-first skeleton order");

    Scene::SceneSkeleton skeleton;
    skeleton.joints.resize(count);
    const auto names = tree.nodePaths();
    for (int i = 0; i < tree.numJoints(); ++i) {
        auto& joint = skeleton.joints[i];
        joint.name = names[i];
        joint.parent = tree.parentIndex(i);
        joint.rest = Animation::transformToMat4(tree.localRotation(i),
                                                tree.localTranslation(i));
        joint.bind = joint.parent < 0
                         ? joint.rest
                         : skeleton.joints[joint.parent].bind * joint.rest;
    }

    // Sample in seconds so clips with different source rates stay in sync.
    Animation::SkeletonState state;
    for (int frame = 0; frame <= endFrame; ++frame) {
        motion.sampleInto(double(frame) / Scene::SceneTimeline::fps, state,
                          loop);
        for (int i = 0; i < tree.numJoints(); ++i) {
            auto& joint = skeleton.joints[i];
            const auto& offset = joint.parent < 0 ? state.rootTranslation()
                                                  : tree.localTranslation(i);
            joint.keys.emplace_hint(
                joint.keys.end(), frame,
                Scene::TransformKey{Animation::toGlm(offset), glm::vec3(1),
                                    Animation::toGlm(state.rotation(i))});
        }
    }
    return skeleton;
}

void bindMotionSkin(Scene::SceneSkeleton& skeleton, Scene::SceneSkin& skin,
                    std::vector<bool>& bound) {
    const auto& data = *skin.source;
    const auto& nodes = data.boneNodeIndices;
    if (!data.hasValidVertexSkinning() || nodes.empty() ||
        nodes.size() != data.inverseBindMatrices.size())
        throw std::invalid_argument("Expected a mesh with a bone palette");

    // All parts of one skeleton must agree on each joint's bind transform.
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto idx = size_t(nodes[i]);
        if (idx >= skeleton.joints.size())
            throw std::invalid_argument("Bone outside motion skeleton");
        auto& joint = skeleton.joints[idx];
        const auto bind = glm::inverse(data.inverseBindMatrices[i]);
        if (bound[idx]) {
            for (int col = 0; col < 4; ++col) {
                if (!glm::all(
                        glm::epsilonEqual(joint.bind[col], bind[col], 1e-4f)))
                    throw std::invalid_argument(joint.name +
                                                ": conflicting bind poses");
            }
        }
        joint.bind = bind;
        bound[idx] = true;
    }

    // Preserve the live GPU palette, including unused slots with index -1.
    skin.remappedIndices.resize(data.boneIndices.size(), glm::ivec4(0));
    for (size_t i = 0; i < data.boneIndices.size(); ++i) {
        for (int j = 0; j < 4; ++j) {
            if (!data.boneWeights[i][j])
                continue;
            const auto slot = size_t(data.boneIndices[i][j]);
            if (slot >= nodes.size())
                throw std::invalid_argument("Invalid bone palette index");
            skin.remappedIndices[i][j] = nodes[slot];
        }
    }
}

Scene::SkinnedMeshData skeletonMarkers(const Scene::SceneSkeleton& skeleton,
                                       const SkeletalVisualConfig& config,
                                       bool joints) {
    // Attach each capsule to its parent and each sphere to its own joint.
    if (!joints && config.segments < 3)
        throw std::invalid_argument(
            "Bone markers need at least three segments");
    const auto shape =
        joints
            ? Scene::Prim::createSphereData(std::max(config.jointRadius, 1e-5f),
                                            16, 8)
            : Scene::Prim::createCapsuleData(std::max(config.boneRadius, 1e-5f),
                                             1.f, UpAxis::Y, config.segments);
    Scene::SkinnedMeshData data;
    auto& mesh = data.mesh;
    for (size_t i = 0; i < skeleton.joints.size(); ++i) {
        const auto& joint = skeleton.joints[i];
        glm::mat4 transform(1);
        const glm::vec3 end(joint.bind[3]);
        if (joints) {
            transform[3] = glm::vec4(end, 1);
        } else if (joint.parent < 0 ||
                   !Scene::DebugDraw::makeLineTransform(
                       glm::vec3(skeleton.joints[joint.parent].bind[3]), end,
                       transform)) {
            continue;
        }

        const auto start = static_cast<unsigned>(mesh.vertices.size());
        const auto normal = glm::transpose(glm::inverse(glm::mat3(transform)));
        for (const auto& p : shape.vertices)
            mesh.vertices.emplace_back(transform * glm::vec4(p, 1));
        for (const auto& n : shape.normals)
            mesh.normals.push_back(glm::normalize(normal * n));
        for (auto idx : shape.indices)
            mesh.indices.push_back(start + idx);
        data.boneIndices.insert(
            data.boneIndices.end(), shape.vertices.size(),
            glm::ivec4(joints ? int(i) : joint.parent, 0, 0, 0));
    }
    data.boneWeights.resize(mesh.vertices.size(), glm::vec4(1, 0, 0, 0));
    return data;
}
} // namespace KE::Bridge
