#ifndef _MESH_LOADER_HPP_
#define _MESH_LOADER_HPP_

#include "geometry/mesh_data.hpp"
#include "engine/core/tasks/task_types.hpp"

#include <optional>
#include <array>
#include <string>
#include <tiny_obj_loader.h>
#include <vector>

namespace KE {
namespace Asset {

struct ObjMaterialInfo {
    std::string name;
    std::array<float, 4> ambientColor = {0.0f, 0.0f, 0.0f, 1.0f};
    std::array<float, 4> diffuseColor = {1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 4> specularColor = {0.0f, 0.0f, 0.0f, 1.0f};
    float shininess = 1.0f;
    std::string diffuseTexturePath;
    std::string specularTexturePath;
    std::string alphaTexturePath;
    std::string normalTexturePath;
    std::string metallicTexturePath;
    std::string roughnessTexturePath;
    std::string emissiveTexturePath;
    std::string aoTexturePath;
    float metallic = 0.0f;
    float roughness = 0.5f;
    std::array<float, 3> emissiveColor{};
    bool hasDiffuseTexture = false;
    bool hasSpecularTexture = false;
    bool hasAlphaTexture = false;
    bool hasNormalTexture = false;
};

struct ObjMeshSubsetInfo {
    std::string name;
    int materialIndex = -1;
    Scene::MeshData meshData;
};

struct ObjMeshInfo {
    Scene::MeshData meshData;
    std::vector<ObjMaterialInfo> materials;
    std::vector<ObjMeshSubsetInfo> subsets;
    int primaryMaterialIndex = -1;
};

// TODO: Standardize loader file arguments as path.
Scene::MeshData
loadObj(std::string inputFile,
        std::optional<tinyobj::ObjReaderConfig> render_config = std::nullopt);

ObjMeshInfo loadObjWithMaterials(
    std::string inputFile,
    std::optional<tinyobj::ObjReaderConfig> render_config = std::nullopt);

/// @brief Load a mesh from an STL file (supports both ASCII and Binary)
/// @param path Path to the .stl file
/// @return MeshData with vertices, normals, and indices (UVs are empty)
Scene::MeshData loadStl(const std::string& path);

// Load ASCII/binary PLY meshes or points with single-texture UVs.
// colorsSrgb decodes vertex RGB to linear. Load images separately.
Scene::MeshData loadPly(const std::string& path, bool colorsSrgb = false);

// Native CPU loads. No scene registration or texture upload occurs here.
std::unique_ptr<BackgroundTask<Scene::MeshData>> loadObjAsync(
    BackgroundTasks& tasks, std::string path,
    std::optional<tinyobj::ObjReaderConfig> render_config = std::nullopt,
    TaskOptions options = {});

std::unique_ptr<BackgroundTask<ObjMeshInfo>> loadObjWithMaterialsAsync(
    BackgroundTasks& tasks, std::string path,
    std::optional<tinyobj::ObjReaderConfig> render_config = std::nullopt,
    TaskOptions options = {});

std::unique_ptr<BackgroundTask<Scene::MeshData>>
loadStlAsync(BackgroundTasks& tasks, std::string path,
             TaskOptions options = {});

std::unique_ptr<BackgroundTask<Scene::MeshData>>
loadPlyAsync(BackgroundTasks& tasks, std::string path, bool colorsSrgb = false,
             TaskOptions options = {});

/// Rebuild indices by sharing vertices with identical position/normal/uv.
/// Useful after loaders expand face corners for face-varying attributes.
Scene::MeshData deduplicateMeshData(const Scene::MeshData& meshData);

} // namespace Asset
} // namespace KE

#endif
