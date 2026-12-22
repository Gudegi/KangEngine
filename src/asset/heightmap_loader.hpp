#pragma once

#include <string>
#include <vector>

#include "geometry/mesh_data.hpp"
#include "engine/core/tasks/task_types.hpp"
#include "utils/types.hpp"

namespace KE {
namespace Asset {

struct HeightFieldMeshOptions {
    UpAxis upAxis = UpAxis::Y;
    float horizontalScale = 1.0f;
    bool center = true;
};

struct HeightmapTerrainOptions {
    UpAxis upAxis = UpAxis::Y;
    // Distance between adjacent source pixels in world units.
    float horizontalScale = 1.0f;
    // Height range applied to normalized pixel values in [0, 1].
    float heightScale = 64.0f;
    // Height offset added after scaling. Default preserves the previous
    // roughly [-16, 48] terrain range.
    float heightOffset = -16.0f;
    // Sample every Nth source pixel. The final source row/column is always
    // included, so terrain bounds stay stable when downsampling.
    int sampleStride = 1;
};

struct HeightFieldData {
    int rows = 0;
    int cols = 0;
    float horizontalScale = 1.0f;
    std::vector<float> heights;
};

class HeightmapLoader {
  public:
    HeightmapLoader() = delete;

    static std::unique_ptr<BackgroundTask<HeightFieldData>>
    loadHeightFieldAsync(BackgroundTasks& tasks, std::string path,
                         HeightmapTerrainOptions options = {},
                         TaskOptions taskOptions = {});
    static std::unique_ptr<BackgroundTask<Scene::MeshData>>
    loadHeightMapTerrainAsync(BackgroundTasks& tasks, std::string path,
                              HeightmapTerrainOptions options = {},
                              TaskOptions taskOptions = {});

    static HeightFieldData
    loadHeightField(const std::string& path,
                    HeightmapTerrainOptions options = {});

    static Scene::MeshData
    loadHeightMapTerrain(const std::string& path,
                         HeightmapTerrainOptions options = {});
};

Scene::MeshData heightFieldToMesh(const float* heights, int rows, int cols,
                                  const HeightFieldMeshOptions& options = {});
} // namespace Asset

} // namespace KE
