#ifndef _SKIN_VISUAL_BRIDGE_HPP_
#define _SKIN_VISUAL_BRIDGE_HPP_

#include "animation/skeleton_motion.hpp"
#include "engine/graphics/renderer/rasterizer.hpp"
#include "engine/scene/scene_backend.hpp"
#include "utils/types.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace KE {

class App;
class Material;
namespace Asset {
class SceneImport;
struct FBXSkinnedMeshInfo;
}

namespace Scene {
class RenderComponent;
class TransformComponent;
}

namespace Bridge {

// Adapter for imported skinned character assets and skeleton motion playback.
//
// Asset/FBXLoader owns import and conversion. This bridge owns scene bindings
// and uses RenderComponent registration for per-frame skinning uploads.
// Long term, this should split into SkeletonState calculation and upload
// plumbing. Keep it as a convenience adapter while the runtime/render state
// boundary is still settling.
class SkinVisualBridge {
  public:
    struct MeshBinding {
        std::string name;
        Scene::Prim* prim = nullptr;
        std::vector<std::string> boneNames;
        std::vector<int> boneNodeIndices;
        std::vector<glm::mat4> inverseBindMatrices;
        std::vector<glm::mat4> boneMatrices;
        glm::vec4 baseColor = glm::vec4(1.0f);

      private:
        friend class SkinVisualBridge;
        std::shared_ptr<Scene::RenderComponent> component;
    };

    static SkinVisualBridge fromFBX(
        App* app, Material* material, const std::string& fbxPath,
        const std::string& primBasePath = "/fbx_character", int clipIndex = -1,
        float fps = -1.0f, std::optional<float> scale = std::nullopt,
        bool useMaterials = true,
        std::shared_ptr<const Animation::SkeletonTree> skeletonTree = nullptr,
        std::optional<UpAxis> upAxis = UpAxis::Y);

    static SkinVisualBridge fromFBXWithBind(
        App* app, Material* material, const std::string& motionFbxPath,
        const std::string& bindFbxPath,
        const std::string& primBasePath = "/fbx_character", int clipIndex = -1,
        float fps = -1.0f, std::optional<float> scale = std::nullopt,
        bool useMaterials = true,
        std::shared_ptr<const Animation::SkeletonTree> skeletonTree = nullptr,
        std::optional<UpAxis> upAxis = UpAxis::Y);

    Animation::SkeletonState applyTime(float time, bool loop = true);
    Animation::SkeletonState applyState(const Animation::SkeletonState& state);
    Animation::SkeletonState
    applyPose(const Eigen::Vector3f& rootTranslation,
              const std::vector<Eigen::Quaternionf>& localRotations);
    void setVisible(bool visible);
    void setPreviewOpacity(float opacity);
    void setPickable(bool pickable);
    void setColor(const glm::vec4& color);
    void setCastsShadow(bool castsShadow);
    bool remove();

    const Animation::SkeletonMotion& motion() const;
    const std::vector<MeshBinding>& meshes() const { return _meshes; }
    std::vector<MeshBinding>& meshes() { return _meshes; }

  private:
    friend class Asset::SceneImport;
    void beginImport(App& app, const std::string& path,
                     Animation::SkeletonMotion motion);
    void attach(Asset::FBXSkinnedMeshInfo& mesh, Material& material,
                const std::string& path, glm::vec4 color);
    std::shared_ptr<Scene::TransformComponent> _root;
    App* _app = nullptr;
    std::string _basePath;
    Animation::SkeletonMotion _motion;
    std::shared_ptr<const Animation::SkeletonTree> _tree;
    std::vector<MeshBinding> _meshes;
    std::vector<Animation::Transform> _globalTransforms;
    std::vector<glm::mat4> _globalMatrices;
};

} // namespace Bridge
} // namespace KE

#endif
