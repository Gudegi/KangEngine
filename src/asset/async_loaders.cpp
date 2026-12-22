// Native submissions stay out of the browser's synchronous loader sources.
#include "asset/fbx_loader.hpp"
#include "asset/mesh_loader.hpp"
#include "asset/heightmap_loader.hpp"
#include "asset/loader_readers.hpp"
#include "asset/submit_load.hpp"
#include "asset/usd_loader.hpp"

namespace KE::Asset {

using detail::LoadControl;
using MeshTask = BackgroundTask<Scene::MeshData>;

std::unique_ptr<MeshTask>
loadObjAsync(BackgroundTasks& tasks, std::string path,
             std::optional<tinyobj::ObjReaderConfig> config,
             TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [path = std::move(path),
         config = std::move(config)](const LoadControl& control) {
            return detail::readObj(path, control, config ? &*config : nullptr)
                .meshData;
        });
}

std::unique_ptr<BackgroundTask<ObjMeshInfo>>
loadObjWithMaterialsAsync(BackgroundTasks& tasks, std::string path,
                          std::optional<tinyobj::ObjReaderConfig> config,
                          TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [path = std::move(path),
         config = std::move(config)](const LoadControl& control) {
            return detail::readObj(path, control, config ? &*config : nullptr);
        });
}

std::unique_ptr<MeshTask> loadStlAsync(BackgroundTasks& tasks, std::string path,
                                       TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [path = std::move(path)](const LoadControl& control) {
            return detail::readStl(path, control);
        });
}

std::unique_ptr<MeshTask> loadPlyAsync(BackgroundTasks& tasks, std::string path,
                                       bool colorsSrgb, TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [path = std::move(path), colorsSrgb](const LoadControl& control) {
            return detail::readPly(path, colorsSrgb, control);
        });
}

std::unique_ptr<BackgroundTask<Animation::SkeletonMotion>>
FBXLoader::loadMotionAsync(BackgroundTasks& tasks, std::string fbxPath,
                           int clipIndex, float fps, std::optional<float> scale,
                           std::optional<UpAxis> upAxis, TaskOptions options) {
    return detail::submitLoad(tasks, std::move(options),
                              [path = std::move(fbxPath), clipIndex, fps, scale,
                               upAxis](const LoadControl& control) {
                                  return detail::readFbxMotion(path, clipIndex,
                                                               fps, scale,
                                                               upAxis, control);
                              });
}

std::unique_ptr<BackgroundTask<std::vector<FBXStaticMeshInfo>>>
FBXLoader::loadMeshesAsync(BackgroundTasks& tasks, std::string fbxPath,
                           std::optional<float> scale,
                           std::optional<UpAxis> upAxis, TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [path = std::move(fbxPath), scale, upAxis](const LoadControl& control) {
            return detail::readFbxMeshes(path, scale, upAxis, control);
        });
}

std::unique_ptr<BackgroundTask<FBXImportResult>>
FBXLoader::parseAsync(BackgroundTasks& tasks, std::string fbxPath,
                      int clipIndex, float fps, std::optional<float> scale,
                      std::optional<UpAxis> upAxis, TaskOptions options) {
    return parseWithBindAsync(tasks, fbxPath, fbxPath, clipIndex, fps, scale,
                              upAxis, std::move(options));
}

std::unique_ptr<BackgroundTask<FBXImportResult>> FBXLoader::parseWithBindAsync(
    BackgroundTasks& tasks, std::string motionFbxPath, std::string bindFbxPath,
    int clipIndex, float fps, std::optional<float> scale,
    std::optional<UpAxis> upAxis, TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [motion = std::move(motionFbxPath), bind = std::move(bindFbxPath),
         clipIndex, fps, scale, upAxis](const LoadControl& control) {
            return detail::readFbx(motion, bind, clipIndex, fps, scale, upAxis,
                                   control);
        });
}

std::unique_ptr<BackgroundTask<USDImportResult>>
USDLoader::parseAsync(BackgroundTasks& tasks, std::string usdPath, float scale,
                      TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [path = std::move(usdPath), scale](const LoadControl& control) {
            return detail::readUsd(path, scale, control);
        });
}

std::unique_ptr<BackgroundTask<Animation::SkeletonTree>>
FBXLoader::loadSkeletonAsync(BackgroundTasks& tasks, std::string fbxPath,
                             std::optional<float> scale,
                             std::optional<UpAxis> upAxis,
                             TaskOptions options) {
    return detail::submitLoad(tasks, std::move(options),
                              [fbxPath = std::move(fbxPath), scale,
                               upAxis](const detail::LoadControl& control) {
                                  return detail::readFbxSkeleton(
                                      fbxPath, scale, upAxis, control);
                              });
}

std::unique_ptr<BackgroundTask<std::vector<FBXAnimationClipInfo>>>
FBXLoader::loadAnimationClipInfosAsync(BackgroundTasks& tasks,
                                       std::string fbxPath,
                                       TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [fbxPath = std::move(fbxPath)](const detail::LoadControl& control) {
            return detail::readFbxClips(fbxPath, control);
        });
}

std::unique_ptr<BackgroundTask<std::vector<FBXSkinnedMeshInfo>>>
FBXLoader::loadSkinnedMeshesAsync(BackgroundTasks& tasks, std::string fbxPath,
                                  std::optional<float> scale,
                                  const Animation::SkeletonTree* skeletonTree,
                                  std::optional<UpAxis> upAxis,
                                  TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [fbxPath = std::move(fbxPath), scale,
         skeletonTree =
             skeletonTree
                 ? std::make_shared<Animation::SkeletonTree>(*skeletonTree)
                 : nullptr,
         upAxis](const detail::LoadControl& control) {
            return detail::readFbxSkins(fbxPath, scale, skeletonTree.get(),
                                        upAxis, control);
        });
}

std::unique_ptr<BackgroundTask<FBXCharacterData>> FBXLoader::loadCharacterAsync(
    BackgroundTasks& tasks, std::string fbxPath, int clipIndex, float fps,
    std::optional<float> scale, std::optional<UpAxis> upAxis,
    TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [fbxPath = std::move(fbxPath), clipIndex, fps, scale,
         upAxis](const detail::LoadControl& control) {
            return detail::readFbx(fbxPath, fbxPath, clipIndex, fps, scale,
                                   upAxis, control)
                .character;
        });
}

std::unique_ptr<BackgroundTask<FBXCharacterData>>
FBXLoader::loadCharacterWithBindAsync(BackgroundTasks& tasks,
                                      std::string motionFbxPath,
                                      std::string bindFbxPath, int clipIndex,
                                      float fps, std::optional<float> scale,
                                      std::optional<UpAxis> upAxis,
                                      TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [motionFbxPath = std::move(motionFbxPath),
         bindFbxPath = std::move(bindFbxPath), clipIndex, fps, scale,
         upAxis](const detail::LoadControl& control) {
            return detail::readFbx(motionFbxPath, bindFbxPath, clipIndex, fps,
                                   scale, upAxis, control)
                .character;
        });
}

std::unique_ptr<BackgroundTask<std::vector<USDMeshInfo>>>
USDLoader::loadMeshesAsync(BackgroundTasks& tasks, std::string usdPath,
                           float scale, TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [usdPath = std::move(usdPath),
         scale](const detail::LoadControl& control) {
            return detail::readUsd(usdPath, scale, control).meshes;
        });
}

std::unique_ptr<BackgroundTask<USDArticulationImportResult>>
USDLoader::parseArticulationAsync(BackgroundTasks& tasks, std::string usdPath,
                                  std::string primPath, std::string order,
                                  TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [usdPath = std::move(usdPath), primPath = std::move(primPath),
         order = std::move(order)](const detail::LoadControl& control) {
            return detail::readUsdArticulation(usdPath, primPath, order,
                                               control);
        });
}

std::unique_ptr<BackgroundTask<ArticulationDesc>>
USDLoader::loadArticulationAsync(BackgroundTasks& tasks, std::string usdPath,
                                 std::string primPath, std::string order,
                                 TaskOptions options) {
    return detail::submitLoad(
        tasks, std::move(options),
        [usdPath = std::move(usdPath), primPath = std::move(primPath),
         order = std::move(order)](const detail::LoadControl& control) {
            auto result =
                detail::readUsdArticulation(usdPath, primPath, order, control);
            result.diagnostics.printWarnings("USDLoader " + usdPath);
            return std::move(result.articulation);
        });
}

std::unique_ptr<BackgroundTask<HeightFieldData>>
HeightmapLoader::loadHeightFieldAsync(BackgroundTasks& tasks, std::string path,
                                      HeightmapTerrainOptions options,
                                      TaskOptions taskOptions) {
    return detail::submitLoad(
        tasks, std::move(taskOptions),
        [path = std::move(path), options](const LoadControl& control) {
            return detail::readHeightField(path, options, control);
        });
}

std::unique_ptr<BackgroundTask<Scene::MeshData>>
HeightmapLoader::loadHeightMapTerrainAsync(BackgroundTasks& tasks,
                                           std::string path,
                                           HeightmapTerrainOptions options,
                                           TaskOptions taskOptions) {
    return detail::submitLoad(
        tasks, std::move(taskOptions),
        [path = std::move(path), options](const LoadControl& control) {
            return detail::readHeightMapTerrain(path, options, control);
        });
}

} // namespace KE::Asset
