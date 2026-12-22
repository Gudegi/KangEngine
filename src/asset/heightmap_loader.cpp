#include "asset/heightmap_loader.hpp"
#include "asset/loader_readers.hpp"
#include "geometry/mesh_data.hpp"
#include "geometry/mesh_utils.hpp"
#include "utils/types.hpp"
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>
#include <stb_image.h>

namespace KE {
namespace Asset {

namespace {
float readHeightValue(const unsigned char* texel, int channels,
                      const HeightmapTerrainOptions& options) {
    if (!texel || channels <= 0)
        return options.heightOffset;
    return (static_cast<float>(texel[0]) / 255.0f) * options.heightScale +
           options.heightOffset;
}

Scene::MeshData buildMesh(const float* heights, int rows, int cols,
                          const HeightFieldMeshOptions& options,
                          const detail::LoadControl& control) {
    Scene::MeshData meshData;
    if (!heights || rows < 2 || cols < 2)
        return meshData;

    control.check();
    meshData.vertices.reserve(static_cast<size_t>(rows) *
                              static_cast<size_t>(cols));
    meshData.uvs.reserve(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    meshData.indices.reserve(static_cast<size_t>(rows - 1) *
                             static_cast<size_t>(cols - 1) * 6);

    const float originX =
        options.center ? (static_cast<float>(cols - 1) * 0.5f) : 0.0f;
    const float originZ =
        options.center ? (static_cast<float>(rows - 1) * 0.5f) : 0.0f;

    for (int row = 0; row < rows; ++row) {
        control.step("vertices", row, rows);
        for (int col = 0; col < cols; ++col) {
            const float height = heights[row * cols + col];
            const float x =
                (static_cast<float>(col) - originX) * options.horizontalScale;
            const float z =
                (static_cast<float>(row) - originZ) * options.horizontalScale;

            if (options.upAxis == UpAxis::Z)
                meshData.vertices.emplace_back(x, z, height);
            else
                meshData.vertices.emplace_back(x, height, z);

            meshData.uvs.emplace_back(
                static_cast<float>(col) / static_cast<float>(cols - 1),
                static_cast<float>(row) / static_cast<float>(rows - 1));
        }
    }

    for (int row = 0; row < rows - 1; ++row) {
        control.step("triangles", row, rows - 1);
        for (int col = 0; col < cols - 1; ++col) {
            const unsigned int i0 = static_cast<unsigned int>(row * cols + col);
            const unsigned int i1 = i0 + 1;
            const unsigned int i2 =
                static_cast<unsigned int>((row + 1) * cols + col);
            const unsigned int i3 = i2 + 1;

            meshData.indices.emplace_back(i0);
            meshData.indices.emplace_back(options.upAxis == UpAxis::Z ? i1
                                                                      : i2);
            meshData.indices.emplace_back(options.upAxis == UpAxis::Z ? i2
                                                                      : i1);

            meshData.indices.emplace_back(i1);
            meshData.indices.emplace_back(options.upAxis == UpAxis::Z ? i3
                                                                      : i2);
            meshData.indices.emplace_back(options.upAxis == UpAxis::Z ? i2
                                                                      : i3);
        }
    }

    control.progress("attributes");
    meshData.fillMissingAttributes();
    control.check();
    Geometry::computeTangents(meshData);
    return meshData;
}

} // namespace

Scene::MeshData heightFieldToMesh(const float* heights, int rows, int cols,
                                  const HeightFieldMeshOptions& options) {
    return buildMesh(heights, rows, cols, options, {});
}

HeightFieldData detail::readHeightField(const std::string& path,
                                        HeightmapTerrainOptions options,
                                        const LoadControl& control) {
    HeightFieldData field;
    options.sampleStride = std::max(1, options.sampleStride);

    int imageWidth = 0;
    int imageHeight = 0;
    int channels = 0;
    control.progress("decoding");
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> data(
        stbi_load(path.c_str(), &imageWidth, &imageHeight, &channels, 0),
        stbi_image_free);
    control.check();
    if (!data)
        throw std::runtime_error("Failed to decode heightmap '" + path +
                                 "': " + stbi_failure_reason());
    if (imageWidth < 2 || imageHeight < 2)
        throw std::runtime_error("Heightmap must be at least 2x2: " + path);

    const int sampledWidth = (imageWidth - 2) / options.sampleStride + 2;
    const int sampledHeight = (imageHeight - 2) / options.sampleStride + 2;
    field.rows = sampledHeight;
    field.cols = sampledWidth;
    field.horizontalScale =
        options.horizontalScale * static_cast<float>(options.sampleStride);
    field.heights.reserve(static_cast<size_t>(sampledWidth) *
                          static_cast<size_t>(sampledHeight));

    // Row-major source height grid. The render mesh and PhysX heightfield
    // collision both consume this exact sampled data, so their surfaces stay in
    // sync even when sampleStride includes the final source row/column.
    for (int sampleRow = 0; sampleRow < sampledHeight; sampleRow++) {
        control.step("sampling", sampleRow, sampledHeight);
        const int row = sampleRow == sampledHeight - 1
                            ? imageHeight - 1
                            : sampleRow * options.sampleStride;
        for (int sampleCol = 0; sampleCol < sampledWidth; sampleCol++) {
            // imageWidth = 10, stride = 3 -> samples = 0, 3, 6, 9
            const int col = sampleCol == sampledWidth - 1
                                ? imageWidth - 1
                                : sampleCol * options.sampleStride;
            const auto* texel =
                data.get() +
                (static_cast<size_t>(row) * imageWidth + col) * channels;
            float heightValue = readHeightValue(texel, channels, options);
            field.heights.push_back(heightValue);
        }
    }
    control.step("sampling", sampledHeight, sampledHeight);
    return field;
}

Scene::MeshData detail::readHeightMapTerrain(const std::string& path,
                                             HeightmapTerrainOptions options,
                                             const LoadControl& control) {
    const auto field = readHeightField(path, options, control);

    HeightFieldMeshOptions meshOptions;
    meshOptions.upAxis = options.upAxis;
    meshOptions.horizontalScale = field.horizontalScale;
    meshOptions.center = true;
    return buildMesh(field.heights.data(), field.rows, field.cols, meshOptions,
                     control);
}

HeightFieldData
HeightmapLoader::loadHeightField(const std::string& path,
                                 HeightmapTerrainOptions options) {
    return detail::readHeightField(path, options, {});
}

Scene::MeshData
HeightmapLoader::loadHeightMapTerrain(const std::string& path,
                                      HeightmapTerrainOptions options) {
    return detail::readHeightMapTerrain(path, options, {});
}

} // namespace Asset
} // namespace KE
