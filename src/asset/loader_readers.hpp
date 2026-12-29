#pragma once

#include "load_control.hpp"
#include "utils/types.hpp"

#include <optional>
#include <string>
#include <vector>

namespace tinyobj {
struct ObjReaderConfig;
}
namespace KE::Scene {
struct MeshData;
}
namespace KE::Animation {
class SkeletonTree;
class SkeletonMotion;
} // namespace KE::Animation

namespace KE::Asset {
struct ObjMeshInfo;
struct HeightmapTerrainOptions;
struct HeightFieldData;
struct FBXImportResult;
struct FBXStaticMeshInfo;
struct USDImportResult;
struct USDArticulationImportResult;
struct FBXSkinnedMeshInfo;
struct FBXAnimationClipInfo;

namespace detail {
Animation::SkeletonTree readFbxSkeleton(const std::string& path,
                                        std::optional<float> scale,
                                        std::optional<UpAxis> upAxis,
                                        bool bindPose,
                                        const LoadControl& control);
std::vector<FBXAnimationClipInfo> readFbxClips(const std::string& path,
                                               const LoadControl& control);
std::vector<FBXSkinnedMeshInfo>
readFbxSkins(const std::string& path, std::optional<float> scale,
             const Animation::SkeletonTree* skeletonTree,
             std::optional<UpAxis> upAxis, const LoadControl& control);
USDArticulationImportResult readUsdArticulation(const std::string& path,
                                                const std::string& primPath,
                                                const std::string& order,
                                                const LoadControl& control);
// The same readers serve inline calls and native jobs.
HeightFieldData readHeightField(const std::string& path,
                                HeightmapTerrainOptions options,
                                const LoadControl& control);
Scene::MeshData readHeightMapTerrain(const std::string& path,
                                     HeightmapTerrainOptions options,
                                     const LoadControl& control);
Scene::MeshData deduplicate(const Scene::MeshData& src,
                            const LoadControl& control);
USDImportResult readUsd(const std::string& path, float scale,
                        const LoadControl& control);
struct FbxClip;
FbxClip readFbxClip(const std::string& path, float scale, std::optional<int> clipIndex,
                    bool skin, const LoadControl& control);
FBXImportResult readFbx(const std::string& motionPath,
                        const std::string& bindPath, int clipIndex, float fps,
                        std::optional<float> scale,
                        std::optional<UpAxis> upAxis,
                        const LoadControl& control,
                        bool splitMaterials = false);
std::vector<FBXStaticMeshInfo> readFbxMeshes(const std::string& path,
                                             std::optional<float> scale,
                                             std::optional<UpAxis> upAxis,
                                             const LoadControl& control);
ObjMeshInfo readObj(const std::string& path, const LoadControl& control,
                    const tinyobj::ObjReaderConfig* config = nullptr);
Scene::MeshData readStl(const std::string& path, const LoadControl& control);
Scene::MeshData readPly(const std::string& path, bool colorsSrgb,
                        const LoadControl& control);
Animation::SkeletonMotion readFbxMotion(const std::string& path, int clipIndex,
                                        float fps, std::optional<float> scale,
                                        std::optional<UpAxis> upAxis,
                                        const LoadControl& control);
} // namespace detail
} // namespace KE::Asset
