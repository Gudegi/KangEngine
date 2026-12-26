#ifndef _FBX_LOADER_HPP_
#define _FBX_LOADER_HPP_

#include "animation/skeleton_tree.hpp"
#include "animation/skeleton_motion.hpp"
#include "asset/import_diagnostics.hpp"
#include "engine/core/tasks/task_types.hpp"
#include "geometry/mesh_data.hpp"
#include "utils/types.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace KE {
namespace Asset {

struct FBXAnimationClipInfo {
    std::string name;
    double startTime = 0.0;
    double endTime = 0.0;
    double frameRate = 0.0;
};

struct FBXMaterialInfo {
    std::string name;
    std::array<float, 4> diffuseColor = {1.0f, 1.0f, 1.0f, 1.0f};
    std::string diffuseTexturePath;
    std::string normalTexturePath;
    std::string metallicTexturePath;
    std::string roughnessTexturePath;
    std::string emissiveTexturePath;
    std::string aoTexturePath;
    float metallic = 0.0f;
    float roughness = 0.5f;
    std::array<float, 3> emissiveColor{};
    std::string opacityTexturePath;
    bool hasDiffuseTexture = false;
    bool hasEmbeddedDiffuseTexture = false;
    bool hasNormalTexture = false;
    bool hasEmbeddedNormalTexture = false;
};

struct FBXMeshMetadata {
    std::string name;
    int vertexCount = 0;
    int indexCount = 0;
    int materialCount = 0;
    int primaryMaterialIndex = -1;
    bool hasNormals = false;
    bool hasUVs = false;
    bool hasSkin = false;
    std::vector<std::string> skinClusterNames;
    std::vector<FBXMaterialInfo> materials;
};

struct FBXStaticMeshInfo {
    FBXMeshMetadata metadata;
    Scene::MeshData meshData;
};

struct FBXSkinnedMeshInfo {
    FBXMeshMetadata metadata;
    Scene::SkinnedMeshData skinnedMeshData;
    std::vector<std::string> boneNames;
    // Cluster matrices: bone-local -> bind world, and
    // mesh-local -> bone-local respectively. Their product is mesh bind world.
    // skinnedMeshData vertices/normals/tangents are already baked into bind world.
    std::vector<std::array<float, 16>> bindBoneMatrices;
    std::vector<std::array<float, 16>> bindMeshMatrices;
    int overweightVertexCount = 0;
    int unweightedVertexCount = 0;
    // ufbx rejects inconsistent cluster array sizes during loading.
    int mismatchedClusterCount = 0;
};

struct FBXCharacterData {
    // Sampled animation clip converted to KangEngine skeleton motion.
    Animation::SkeletonMotion motion;
    // Skinned meshes with vertex data, weights, bind poses, and materials.
    std::vector<FBXSkinnedMeshInfo> skinnedMeshes;
};

struct FBXImportResult {
    // Runtime skinned character payload extracted from the source FBX.
    FBXCharacterData character;
    // Available animation clips/takes found in the source FBX.
    std::vector<FBXAnimationClipInfo> clips;
    // Non-fatal import warnings collected while parsing.
    ImportDiagnostics diagnostics;
};

namespace detail {
// A target rig can have skin without a clip. IK only needs motion and bind.
struct FbxClip {
    std::optional<Animation::SkeletonMotion> motion;
    std::shared_ptr<Animation::SkeletonTree> bindTree;
    std::vector<std::shared_ptr<FBXSkinnedMeshInfo>> meshes;
};
} // namespace detail

// Imports in meters and right-handed Y-up by default. A numeric scale
// replaces the file's unit conversion. A null upAxis keeps the source axes.
class FBXLoader {
  public:
    FBXLoader() = delete;

    static std::unique_ptr<BackgroundTask<Animation::SkeletonTree>>
    loadSkeletonAsync(BackgroundTasks& tasks, std::string fbxPath,
                      std::optional<float> scale = std::nullopt,
                      std::optional<UpAxis> upAxis = UpAxis::Y,
                      TaskOptions options = {}, bool bindPose = false);

    static std::unique_ptr<BackgroundTask<std::vector<FBXAnimationClipInfo>>>
    loadAnimationClipInfosAsync(BackgroundTasks& tasks, std::string fbxPath,
                                TaskOptions options = {});

    static std::unique_ptr<BackgroundTask<std::vector<FBXSkinnedMeshInfo>>>
    loadSkinnedMeshesAsync(
        BackgroundTasks& tasks, std::string fbxPath,
        std::optional<float> scale = std::nullopt,
        const Animation::SkeletonTree* skeletonTree = nullptr,
        std::optional<UpAxis> upAxis = UpAxis::Y, TaskOptions options = {});

    static std::unique_ptr<BackgroundTask<FBXCharacterData>> loadCharacterAsync(
        BackgroundTasks& tasks, std::string fbxPath, int clipIndex = -1,
        float fps = -1.f, std::optional<float> scale = std::nullopt,
        std::optional<UpAxis> upAxis = UpAxis::Y, TaskOptions options = {});

    static std::unique_ptr<BackgroundTask<FBXCharacterData>>
    loadCharacterWithBindAsync(BackgroundTasks& tasks,
                               std::string motionFbxPath,
                               std::string bindFbxPath, int clipIndex = -1,
                               float fps = -1.f,
                               std::optional<float> scale = std::nullopt,
                               std::optional<UpAxis> upAxis = UpAxis::Y,
                               TaskOptions options = {});

    // Opt in to skin/pose bind transforms instead of authored node defaults.
    static Animation::SkeletonTree
    loadSkeleton(const std::string& fbxPath,
                 std::optional<float> scale = std::nullopt,
                 std::optional<UpAxis> upAxis = UpAxis::Y, bool bindPose = false);

    static std::vector<FBXAnimationClipInfo>
    loadAnimationClipInfos(const std::string& fbxPath);

    static Animation::SkeletonMotion
    loadMotion(const std::string& fbxPath, int clipIndex = -1,
               float fps = -1.0f, std::optional<float> scale = std::nullopt,
               std::optional<UpAxis> upAxis = UpAxis::Y);

    static std::unique_ptr<BackgroundTask<Animation::SkeletonMotion>>
    loadMotionAsync(BackgroundTasks& tasks, std::string fbxPath,
                    int clipIndex = -1, float fps = -1.0f,
                    std::optional<float> scale = std::nullopt,
                    std::optional<UpAxis> upAxis = UpAxis::Y,
                    TaskOptions options = {});

    static std::vector<FBXStaticMeshInfo>
    loadMeshes(const std::string& fbxPath,
               std::optional<float> scale = std::nullopt,
               std::optional<UpAxis> upAxis = UpAxis::Y);

    static std::unique_ptr<BackgroundTask<std::vector<FBXStaticMeshInfo>>>
    loadMeshesAsync(BackgroundTasks& tasks, std::string fbxPath,
                    std::optional<float> scale = std::nullopt,
                    std::optional<UpAxis> upAxis = UpAxis::Y,
                    TaskOptions options = {});

    static std::vector<FBXSkinnedMeshInfo>
    loadSkinnedMeshes(const std::string& fbxPath,
                      std::optional<float> scale = std::nullopt,
                      const Animation::SkeletonTree* skeletonTree = nullptr,
                      std::optional<UpAxis> upAxis = UpAxis::Y);

    static FBXImportResult parse(const std::string& fbxPath, int clipIndex = -1,
                                 float fps = -1.0f,
                                 std::optional<float> scale = std::nullopt,
                                 std::optional<UpAxis> upAxis = UpAxis::Y);

    static FBXImportResult
    parseWithBind(const std::string& motionFbxPath,
                  const std::string& bindFbxPath, int clipIndex = -1,
                  float fps = -1.0f, std::optional<float> scale = std::nullopt,
                  std::optional<UpAxis> upAxis = UpAxis::Y);

    static std::unique_ptr<BackgroundTask<FBXImportResult>>
    parseAsync(BackgroundTasks& tasks, std::string fbxPath, int clipIndex = -1,
               float fps = -1.0f, std::optional<float> scale = std::nullopt,
               std::optional<UpAxis> upAxis = UpAxis::Y,
               TaskOptions options = {});

    static std::unique_ptr<BackgroundTask<FBXImportResult>> parseWithBindAsync(
        BackgroundTasks& tasks, std::string motionFbxPath,
        std::string bindFbxPath, int clipIndex = -1, float fps = -1.0f,
        std::optional<float> scale = std::nullopt,
        std::optional<UpAxis> upAxis = UpAxis::Y, TaskOptions options = {});

    static FBXCharacterData
    loadCharacter(const std::string& fbxPath, int clipIndex = -1,
                  float fps = -1.0f, std::optional<float> scale = std::nullopt,
                  std::optional<UpAxis> upAxis = UpAxis::Y);

    static FBXCharacterData
    loadCharacterWithBind(const std::string& motionFbxPath,
                          const std::string& bindFbxPath, int clipIndex = -1,
                          float fps = -1.0f,
                          std::optional<float> scale = std::nullopt,
                          std::optional<UpAxis> upAxis = UpAxis::Y);
};

namespace FBXDebug {

struct SkinClusterInfo {
    std::string meshName;
    std::string clusterName;
    std::string linkName;
    int weightCount = 0;
    int indexCount = 0;
    int minIndex = -1;
    int maxIndex = -1;
    double minWeight = 0.0;
    double maxWeight = 0.0;
    double weightSum = 0.0;
    std::array<double, 3> transformTranslation = {0.0, 0.0, 0.0};
    std::array<double, 3> transformLinkTranslation = {0.0, 0.0, 0.0};
};

std::vector<SkinClusterInfo>
loadSkinClusterInfos(const std::string& fbxPath,
                     std::optional<float> scale = std::nullopt,
                     std::optional<UpAxis> upAxis = UpAxis::Y);

} // namespace FBXDebug

} // namespace Asset
} // namespace KE

#endif
