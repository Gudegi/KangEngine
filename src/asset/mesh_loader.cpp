#define TINYOBJLOADER_IMPLEMENTATION
#include "mesh_loader.hpp"
#include "loader_readers.hpp"
#include "geometry/mesh_file_source.hpp"
#include "geometry/mesh_utils.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sstream>
#include <unordered_map>

namespace KE {
namespace Asset {

namespace {

using detail::LoadControl;

std::string parentDirectory(const std::string& path) {
    std::filesystem::path p(path);
    const auto parent = p.parent_path();
    if (parent.empty())
        return "./";
    return parent.string();
}

std::string resolveObjTexturePath(const std::string& objPath,
                                  const std::string& texturePath) {
    if (texturePath.empty())
        return {};
    std::filesystem::path tex(texturePath);
    if (tex.is_absolute())
        return tex.lexically_normal().string();
    return (std::filesystem::path(parentDirectory(objPath)) / tex)
        .lexically_normal()
        .string();
}

std::vector<ObjMaterialInfo>
makeObjMaterials(const std::string& objPath,
                 const std::vector<tinyobj::material_t>& tinyMaterials) {
    std::vector<ObjMaterialInfo> materials;
    materials.reserve(tinyMaterials.size());
    for (const auto& src : tinyMaterials) {
        ObjMaterialInfo dst;
        dst.name = src.name;
        dst.ambientColor = {src.ambient[0], src.ambient[1], src.ambient[2],
                            1.0f};
        dst.diffuseColor = {src.diffuse[0], src.diffuse[1], src.diffuse[2],
                            src.dissolve};
        dst.specularColor = {src.specular[0], src.specular[1], src.specular[2],
                             1.0f};
        dst.shininess = src.shininess;
        dst.metallicTexturePath = resolveObjTexturePath(objPath, src.metallic_texname);
        dst.roughnessTexturePath = resolveObjTexturePath(objPath, src.roughness_texname);
        dst.emissiveTexturePath = resolveObjTexturePath(objPath, src.emissive_texname);
        if (auto it = src.unknown_parameter.find("map_AO"); it != src.unknown_parameter.end())
            dst.aoTexturePath = resolveObjTexturePath(objPath, it->second);
        dst.metallic = src.metallic;
        dst.roughness = src.roughness;
        dst.emissiveColor = {src.emission[0], src.emission[1], src.emission[2]};
        dst.diffuseTexturePath =
            resolveObjTexturePath(objPath, src.diffuse_texname);
        dst.specularTexturePath =
            resolveObjTexturePath(objPath, src.specular_texname);
        dst.alphaTexturePath =
            resolveObjTexturePath(objPath, src.alpha_texname);
        dst.normalTexturePath = resolveObjTexturePath(
            objPath,
            src.normal_texname.empty() ? src.bump_texname : src.normal_texname);
        dst.hasDiffuseTexture = !dst.diffuseTexturePath.empty();
        dst.hasSpecularTexture = !dst.specularTexturePath.empty();
        dst.hasAlphaTexture = !dst.alphaTexturePath.empty();
        dst.hasNormalTexture = !dst.normalTexturePath.empty();
        materials.push_back(std::move(dst));
    }
    return materials;
}

void appendObjCorner(Scene::MeshData& mesh, const tinyobj::attrib_t& attrib,
                     const tinyobj::index_t& idx) {
    // TinyObj can return success with an out-of-range face index warning.
    if (size_t(idx.vertex_index) >= attrib.vertices.size() / 3 ||
        (idx.normal_index >= 0 && size_t(idx.normal_index) >= attrib.normals.size() / 3) ||
        (idx.texcoord_index >= 0 && size_t(idx.texcoord_index) >= attrib.texcoords.size() / 2))
        throw std::runtime_error("OBJ face references a missing vertex, normal or UV");
    tinyobj::real_t vx = attrib.vertices[3 * size_t(idx.vertex_index) + 0];
    tinyobj::real_t vy = attrib.vertices[3 * size_t(idx.vertex_index) + 1];
    tinyobj::real_t vz = attrib.vertices[3 * size_t(idx.vertex_index) + 2];
    mesh.vertices.emplace_back(vx, vy, vz);

    if (idx.normal_index >= 0) {
        tinyobj::real_t nx = attrib.normals[3 * size_t(idx.normal_index) + 0];
        tinyobj::real_t ny = attrib.normals[3 * size_t(idx.normal_index) + 1];
        tinyobj::real_t nz = attrib.normals[3 * size_t(idx.normal_index) + 2];
        mesh.normals.emplace_back(nx, ny, nz);
    } else {
        mesh.normals.emplace_back(0.0f, 1.0f, 0.0f);
    }

    if (idx.texcoord_index >= 0) {
        tinyobj::real_t tx =
            attrib.texcoords[2 * size_t(idx.texcoord_index) + 0];
        tinyobj::real_t ty =
            attrib.texcoords[2 * size_t(idx.texcoord_index) + 1];
        mesh.uvs.emplace_back(tx, ty);
    } else {
        mesh.uvs.emplace_back(0.0f, 0.0f);
    }

    mesh.indices.push_back(static_cast<unsigned int>(mesh.vertices.size() - 1));
}

Scene::MeshData finalizeMesh(Scene::MeshData mesh, const LoadControl& control) {
    control.check();
    mesh.fillMissingAttributes();
    control.check();
    Scene::MeshData deduped = detail::deduplicate(mesh, control);
    control.check();
    Geometry::computeTangents(deduped);
    return deduped;
}

uint32_t floatBits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(float));
    return bits;
}

struct MeshVertexKey {
    std::array<uint32_t, 3> position{};
    std::array<uint32_t, 3> normal{};
    std::array<uint32_t, 2> uv{};
    std::array<uint32_t, 4> tangent{};
    bool hasTangent = false;

    bool operator==(const MeshVertexKey& other) const {
        return position == other.position && normal == other.normal &&
               uv == other.uv && hasTangent == other.hasTangent &&
               (!hasTangent || tangent == other.tangent);
    }
};

struct MeshVertexKeyHash {
    size_t operator()(const MeshVertexKey& key) const {
        // FNV-1a style hash combine over the raw float bits. This is used only
        // to find identical expanded mesh corners quickly during deduplication.
        size_t h = 1469598103934665603ull;
        auto mix = [&](uint64_t v) {
            h ^= static_cast<size_t>(v);
            h *= 1099511628211ull;
        };
        for (uint32_t v : key.position)
            mix(v);
        for (uint32_t v : key.normal)
            mix(v);
        for (uint32_t v : key.uv)
            mix(v);
        mix(key.hasTangent ? 1u : 0u);
        if (key.hasTangent) {
            for (uint32_t v : key.tangent)
                mix(v);
        }
        return h;
    }
};

MeshVertexKey makeMeshVertexKey(const glm::vec3& position,
                                const glm::vec3& normal, const glm::vec2& uv,
                                const glm::vec4* tangent) {
    MeshVertexKey key;
    key.position = {floatBits(position.x), floatBits(position.y),
                    floatBits(position.z)};
    key.normal = {floatBits(normal.x), floatBits(normal.y),
                  floatBits(normal.z)};
    key.uv = {floatBits(uv.x), floatBits(uv.y)};
    if (tangent) {
        key.hasTangent = true;
        key.tangent = {floatBits(tangent->x), floatBits(tangent->y),
                       floatBits(tangent->z), floatBits(tangent->w)};
    }
    return key;
}

bool isBinaryStl(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open())
        return false;

    // Read first 80 bytes (header), then check if "solid" prefix
    // is followed by valid ASCII STL content
    char header[80];
    file.read(header, 80);
    if (!file.good())
        return false;

    // Read triangle count
    uint32_t triCount = 0;
    file.read(reinterpret_cast<char*>(&triCount), sizeof(triCount));
    if (!file.good())
        return false;

    // Check if file size matches binary STL format
    // Binary: 80 header + 4 count + (50 bytes per triangle)
    file.seekg(0, std::ios::end);
    auto fileSize = file.tellg();
    auto expectedSize = static_cast<std::streampos>(84 + uint64_t(triCount) * 50);

    return fileSize == expectedSize;
}

Scene::MeshData loadBinaryStl(const std::string& path, const LoadControl& control) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open STL file: " << path << std::endl;
        return {};
    }

    // Skip 80-byte header
    file.seekg(80);

    uint32_t triCount = 0;
    file.read(reinterpret_cast<char*>(&triCount), sizeof(triCount));

    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec2> uvs;
    std::vector<unsigned int> indices;

    positions.reserve(triCount * 3);
    normals.reserve(triCount * 3);
    indices.reserve(triCount * 3);

    for (uint32_t i = 0; i < triCount; i++) {
        control.step("triangles", i, triCount);
        float normal[3];
        float v1[3], v2[3], v3[3];
        uint16_t attrByteCount;

        file.read(reinterpret_cast<char*>(normal), 12);
        file.read(reinterpret_cast<char*>(v1), 12);
        file.read(reinterpret_cast<char*>(v2), 12);
        file.read(reinterpret_cast<char*>(v3), 12);
        file.read(reinterpret_cast<char*>(&attrByteCount),
                  sizeof(attrByteCount));

        if (!file.good()) {
            std::cerr << "STL read error at triangle " << i << std::endl;
            return {};
        }

        glm::vec3 n(normal[0], normal[1], normal[2]);

        unsigned int baseIdx = static_cast<unsigned int>(positions.size());

        positions.emplace_back(v1[0], v1[1], v1[2]);
        positions.emplace_back(v2[0], v2[1], v2[2]);
        positions.emplace_back(v3[0], v3[1], v3[2]);

        normals.push_back(n);
        normals.push_back(n);
        normals.push_back(n);

        indices.push_back(baseIdx);
        indices.push_back(baseIdx + 1);
        indices.push_back(baseIdx + 2);
    }

    Scene::MeshData meshData;
    meshData.vertices = std::move(positions);
    meshData.normals = std::move(normals);
    meshData.uvs = std::move(uvs);
    meshData.indices = std::move(indices);
    control.progress("finalizing");
    return finalizeMesh(std::move(meshData), control);
}

Scene::MeshData loadAsciiStl(const std::string& path, const LoadControl& control) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Failed to open STL file: " << path << std::endl;
        return {};
    }

    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec2> uvs;
    std::vector<unsigned int> indices;

    std::string line;
    glm::vec3 currentNormal(0.0f, 1.0f, 0.0f);

    size_t lines = 0;
    while (std::getline(file, line)) {
        control.step("lines", lines++, 0);
        std::istringstream iss(line);
        std::string keyword;
        iss >> keyword;

        if (keyword == "facet") {
            std::string normalStr;
            iss >> normalStr; // "normal"
            float nx, ny, nz;
            if (!(iss >> nx >> ny >> nz))
                return {};
            currentNormal = glm::vec3(nx, ny, nz);
        } else if (keyword == "vertex") {
            float vx, vy, vz;
            if (!(iss >> vx >> vy >> vz))
                return {};

            unsigned int idx = static_cast<unsigned int>(positions.size());
            positions.emplace_back(vx, vy, vz);
            normals.push_back(currentNormal);
            indices.push_back(idx);
        }
    }

    Scene::MeshData meshData;
    meshData.vertices = std::move(positions);
    meshData.normals = std::move(normals);
    meshData.uvs = std::move(uvs);
    meshData.indices = std::move(indices);
    control.progress("finalizing");
    return finalizeMesh(std::move(meshData), control);
}

} // anonymous namespace

Scene::MeshData detail::deduplicate(const Scene::MeshData& src,
                                    const LoadControl& control) {
    if (src.vertices.empty() || src.indices.empty())
        return src;
    if (src.normals.size() != src.vertices.size() ||
        src.uvs.size() != src.vertices.size())
        return src;
    const bool hasTangents = src.tangents.size() == src.vertices.size();

    Scene::MeshData dst;
    dst.vertices.reserve(src.vertices.size());
    dst.normals.reserve(src.normals.size());
    dst.uvs.reserve(src.uvs.size());
    if (hasTangents)
        dst.tangents.reserve(src.tangents.size());
    dst.indices.reserve(src.indices.size());

    std::unordered_map<MeshVertexKey, unsigned int, MeshVertexKeyHash> seen;
    seen.reserve(src.vertices.size());

    for (unsigned int srcIndex : src.indices) {
        if (dst.indices.size() % 1024 == 0)
            control.check();
        if (srcIndex >= src.vertices.size())
            return src;

        const glm::vec4* tangent =
            hasTangents ? &src.tangents[srcIndex] : nullptr;
        const MeshVertexKey key =
            makeMeshVertexKey(src.vertices[srcIndex], src.normals[srcIndex],
                              src.uvs[srcIndex], tangent);

        auto [it, inserted] =
            seen.emplace(key, static_cast<unsigned int>(dst.vertices.size()));
        if (inserted) {
            dst.vertices.push_back(src.vertices[srcIndex]);
            dst.normals.push_back(src.normals[srcIndex]);
            dst.uvs.push_back(src.uvs[srcIndex]);
            if (hasTangents)
                dst.tangents.push_back(src.tangents[srcIndex]);
        }
        dst.indices.push_back(it->second);
    }

    return dst;
}

Scene::MeshData deduplicateMeshData(const Scene::MeshData& src) {
    return detail::deduplicate(src, {});
}

Scene::MeshData loadStl(const std::string& path) {
    return detail::readStl(path, {});
}

Scene::MeshData detail::readStl(const std::string& path,
                                const LoadControl& control) {
    control.progress("reading");
    auto mesh = isBinaryStl(path) ? loadBinaryStl(path, control)
                                  : loadAsciiStl(path, control);
    if (mesh.indices.empty() || mesh.indices.size() % 3 != 0)
        throw std::runtime_error("No complete STL mesh in '" + path + "'");
    control.progress("finalizing", 1, 1);
    return mesh;
}

Scene::MeshData loadObj(std::string path,
                        std::optional<tinyobj::ObjReaderConfig> render_config) {
    return loadObjWithMaterials(std::move(path), std::move(render_config))
        .meshData;
}

ObjMeshInfo
loadObjWithMaterials(std::string path,
                     std::optional<tinyobj::ObjReaderConfig> render_config) {
    return detail::readObj(path, {}, render_config ? &*render_config : nullptr);
}

ObjMeshInfo detail::readObj(const std::string& path, const LoadControl& control,
                            const tinyobj::ObjReaderConfig* render_config) {
    control.progress("parsing");
    tinyobj::ObjReader reader;
    tinyobj::ObjReaderConfig config;

    if (render_config) {
        config = *render_config;
    } else {
        config.mtl_search_path = parentDirectory(path);
    }

    if (!reader.ParseFromFile(path, config)) {
        const std::string error =
            reader.Error().empty() ? "unknown OBJ parse error" : reader.Error();
        throw std::runtime_error("TinyObjReader failed to load '" + path +
                                 "': " + error);
    }

    control.check();
    if (!reader.Warning().empty()) {
        std::cout << "TinyObjReader: " << reader.Warning();
    }

    auto& attrib = reader.GetAttrib();
    auto& shapes = reader.GetShapes();
    const auto& materials = reader.GetMaterials();

    Scene::MeshData combined;
    std::unordered_map<int, Scene::MeshData> subsetsByMaterial;
    std::vector<size_t> materialUseCounts(materials.size(), 0);

    // Loop over shapes
    for (size_t s = 0; s < shapes.size(); s++) {
        control.step("shapes", s, shapes.size());
        // Loop over faces(polygon)
        size_t index_offset = 0;
        for (size_t f = 0; f < shapes[s].mesh.num_face_vertices.size(); f++) {
            if (f % 256 == 0)
                control.check();
            size_t fv = size_t(shapes[s].mesh.num_face_vertices[f]);
            int materialId = -1;
            if (f < shapes[s].mesh.material_ids.size()) {
                materialId = shapes[s].mesh.material_ids[f];
                if (materialId >= 0 &&
                    static_cast<size_t>(materialId) < materialUseCounts.size())
                    ++materialUseCounts[static_cast<size_t>(materialId)];
            }

            // Loop over vertices in the face.
            for (size_t v = 0; v < fv; v++) {
                tinyobj::index_t idx = shapes[s].mesh.indices[index_offset + v];
                appendObjCorner(combined, attrib, idx);
                appendObjCorner(subsetsByMaterial[materialId], attrib, idx);
            }
            index_offset += fv;
        }
    }

    ObjMeshInfo result;
    control.progress("finalizing");
    result.meshData = finalizeMesh(std::move(combined), control);
    result.materials = makeObjMaterials(path, materials);
    if (!materialUseCounts.empty()) {
        auto best = std::max_element(materialUseCounts.begin(),
                                     materialUseCounts.end());
        if (best != materialUseCounts.end() && *best > 0) {
            result.primaryMaterialIndex = static_cast<int>(
                std::distance(materialUseCounts.begin(), best));
        }
    }

    std::vector<int> subsetMaterialIds;
    subsetMaterialIds.reserve(subsetsByMaterial.size());
    for (const auto& [materialId, mesh] : subsetsByMaterial)
        subsetMaterialIds.push_back(materialId);
    std::sort(subsetMaterialIds.begin(), subsetMaterialIds.end());

    result.subsets.reserve(subsetMaterialIds.size());
    for (int materialId : subsetMaterialIds) {
        ObjMeshSubsetInfo subset;
        subset.materialIndex = materialId;
        if (materialId >= 0 &&
            static_cast<size_t>(materialId) < materials.size())
            subset.name = materials[static_cast<size_t>(materialId)].name;
        else
            subset.name = "default";
        subset.meshData =
            finalizeMesh(std::move(subsetsByMaterial[materialId]), control);
        result.subsets.push_back(std::move(subset));
    }

    // Custom settings and ambiguous subset names need the actual arrays.
    if (!render_config) {
        const auto source = std::filesystem::absolute(path).generic_string();
        result.meshData.source =
            std::make_shared<Scene::MeshFileSource>(result.meshData, source);
        std::unordered_map<std::string, size_t> counts;
        for (const auto& subset : result.subsets)
            ++counts[subset.name];
        for (auto& subset : result.subsets) {
            if (counts.at(subset.name) == 1)
                subset.meshData.source =
                    std::make_shared<Scene::MeshFileSource>(
                        subset.meshData, source, subset.name);
        }
    }
    control.progress("finalizing", 1, 1);
    return result;
}

} // namespace Asset
} // namespace KE
