#include "scene_import_plan.hpp"

#include "asset/loader_readers.hpp"
#include "asset/mesh_loader.hpp"
#include "asset/usd_loader.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <unordered_set>

namespace KE::Asset::detail {
namespace {
namespace fs = std::filesystem;
using Model = ImportMaterial::Model;

struct Builder {
    const LoadControl& control;
    ImportPlan plan;
    std::map<ImportMaterial, size_t> indices;
    std::map<std::string, std::string> resolved;

    void map(ImportMaterial& material, const char* slot,
             const std::string& path, bool srgb = false) {
        if (path.empty())
            return;
        auto [it, fresh] = resolved.try_emplace(path);
        if (fresh) {
            auto file = path;
            if (file.find('\\') != std::string::npos &&
                !fs::is_regular_file(file))
                std::replace(file.begin(), file.end(), '\\', '/');
            if (fs::is_regular_file(file))
                it->second = fs::canonical(file).string();
        }
        if (!it->second.empty())
            material.maps.emplace(slot,
                                  TextureBatch::Key{it->second, true, srgb});
    }

    size_t material(ImportMaterial desc) {
        auto [it, inserted] = indices.try_emplace(desc, plan.materials.size());
        if (inserted)
            plan.materials.push_back(std::move(desc));
        return it->second;
    }

    void add(Scene::MeshData mesh, size_t index, glm::vec4 color = glm::vec4(1),
             bool doubleSided = true) {
        control.check();
        if (mesh.vertices.empty() || mesh.indices.empty() ||
            mesh.indices.size() % 3 != 0)
            throw std::runtime_error("Scene import requires triangle meshes");
        plan.parts.push_back({std::move(mesh), color, index, doubleSided});
    }

    template <class T>
    ImportMaterial pbrMaps(const T& info, const std::string& opacity,
                           bool colorSrgb, bool emissionSrgb) {
        ImportMaterial desc;
        desc.model = Model::PBR;
        map(desc, "base_color_texture", info.diffuseTexturePath, colorSrgb);
        map(desc, "normal_texture", info.normalTexturePath);
        map(desc, "metallic_texture", info.metallicTexturePath);
        map(desc, "roughness_texture", info.roughnessTexturePath);
        map(desc, "ao_texture", info.aoTexturePath);
        map(desc, "emissive_texture", info.emissiveTexturePath, emissionSrgb);
        map(desc, "opacity_texture", opacity);
        return desc;
    }

    size_t usd(const USDMeshInfo& info) {
        auto desc = pbrMaps(info, info.opacityTexturePath,
                            info.diffuseTextureSrgb, info.emissiveTextureSrgb);
        desc.metallic = info.metallic;
        desc.roughness = info.roughness;
        desc.emission = {info.emissiveColor.x, info.emissiveColor.y,
                         info.emissiveColor.z};
        desc.cutoff = info.opacityThreshold;
        map(desc, "metallic_roughness_texture",
            info.metallicRoughnessTexturePath);
        map(desc, "orm_texture", info.ormTexturePath);
        desc.blend = info.baseColor.a < 1 || info.useBaseColorAlpha ||
                     desc.maps.count("opacity_texture");
        return material(std::move(desc));
    }

    // MTL and FBX often omit the multipliers when a map drives a scalar.
    template <class T> size_t pbr(const T& info, const std::string& opacity) {
        auto desc = pbrMaps(info, opacity, true, true);
        desc.metallic =
            desc.maps.count("metallic_texture") ? 1.f : info.metallic;
        desc.roughness =
            desc.maps.count("roughness_texture") ? 1.f : info.roughness;
        desc.emission = info.emissiveColor;
        if (desc.maps.count("emissive_texture") &&
            desc.emission == std::array<float, 3>{})
            desc.emission.fill(1.f);
        desc.blend =
            info.diffuseColor[3] < 1 || desc.maps.count("opacity_texture");
        return material(std::move(desc));
    }

    ImportMaterial phong(const ObjMaterialInfo& info) {
        ImportMaterial desc;
        map(desc, "diffuse_map", info.diffuseTexturePath);
        map(desc, "normal_map", info.normalTexturePath);
        map(desc, "alpha_map", info.alphaTexturePath);
        map(desc, "specular_map", info.specularTexturePath);
        desc.blend = info.diffuseColor[3] < 1 || desc.maps.count("alpha_map");
        return desc;
    }

    size_t obj(const ObjMaterialInfo& info) {
        if (!info.metallicTexturePath.empty() ||
            !info.roughnessTexturePath.empty() ||
            !info.emissiveTexturePath.empty() || !info.aoTexturePath.empty() ||
            info.metallic > 0 || info.roughness > 0 ||
            info.emissiveColor != std::array<float, 3>{})
            return pbr(info, info.alphaTexturePath);
        return material(phong(info));
    }

    // add_obj retains the complete loader result and a distinct editable
    // Phong material per subset. Generic scene previews can discard both.
    void addObj(const ObjSource& source) {
        plan.obj =
            std::make_shared<ObjMeshInfo>(readObj(source.objPath, control));
        std::unordered_set<std::string> names;
        for (const auto& subset : plan.obj->subsets) {
            control.check();
            const size_t index = plan.parts.size();
            std::string base = subset.name;
            if (base.empty() || base == "default")
                base = "subset_" + std::to_string(index);
            for (char& ch : base) {
                const auto c = static_cast<unsigned char>(ch);
                if (c < 128 && !std::isalnum(c) && c != '.' && c != '-' &&
                    c != '_')
                    ch = '_';
            }
            std::string name = base;
            for (size_t suffix = 1; !names.insert(name).second; ++suffix)
                name = base + "_" + std::to_string(suffix);
            ImportMaterial desc;
            glm::vec4 tint(1.f);
            if (subset.materialIndex >= 0) {
                const auto& mat = plan.obj->materials.at(subset.materialIndex);
                desc = phong(mat);
                if (mat.hasAlphaTexture)
                    desc.cutoff = 0.5f;
                tint.a = mat.diffuseColor[3];
            }
            plan.materials.push_back(std::move(desc));
            // Keep mutable scene geometry independent of the returned metadata.
            add(subset.meshData, index, tint, source.doubleSided);
            plan.parts.back().name = std::move(name);
        }
        if (plan.parts.empty())
            throw std::runtime_error("No meshes in " + source.objPath);
    }

    void fbx(Scene::MeshData& mesh, const FBXMeshMetadata& meta,
             FBXSkinnedMeshInfo* skin = nullptr) {
        control.check();
        glm::vec4 color(1);
        size_t index;
        const auto i = meta.primaryMaterialIndex;
        if (i >= 0 && size_t(i) < meta.materials.size()) {
            const auto& info = meta.materials[i];
            const auto& c = info.diffuseColor;
            color = {c[0], c[1], c[2], c[3]};
            index = pbr(info, info.opacityTexturePath);
        } else {
            ImportMaterial desc;
            desc.model = Model::PBR;
            index = material(std::move(desc));
        }
        if (skin && meta.hasSkin)
            plan.parts.push_back({std::move(*skin), color, index});
        else
            add(std::move(mesh), index, color);
    }
};

std::string extension(const std::string& source) {
    auto ext = fs::path(source).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return ext;
}
} // namespace

ImportPlan readScene(const SceneImport::Source& input,
                     std::optional<float> scale, UpAxis upAxis,
                     const LoadControl& control) {
    Builder builder{control};
    if (auto* obj = std::get_if<ObjSource>(&input)) {
        builder.addObj(*obj);
        return std::move(builder.plan);
    }
    if (auto* actor = std::get_if<FBXCharacterSource>(&input)) {
        const auto& bind =
            actor->bindFbxPath.empty() ? actor->fbxPath : actor->bindFbxPath;
        auto result = readFbx(actor->fbxPath, bind, actor->clipIndex,
                              actor->fps, scale, upAxis, control, true);
        builder.plan.motion = std::move(result.character.motion);
        bool hasSkin = false;
        for (auto& part : result.character.skinnedMeshes) {
            hasSkin |= part.metadata.hasSkin;
            builder.fbx(part.skinnedMeshData.mesh, part.metadata, &part);
        }
        if (!hasSkin)
            throw std::runtime_error("No skinned meshes in " + bind);
        return std::move(builder.plan);
    }

    const auto& source = std::get<std::string>(input);
    auto ext = extension(source);
    if (ext == ".fbx") {
        auto meshes = readFbxMeshes(source, scale, upAxis, control);
        for (auto& part : meshes)
            builder.fbx(part.meshData, part.metadata);
    } else if (ext == ".usd" || ext == ".usda" || ext == ".usdc" ||
               ext == ".usdz") {
        auto snapshot = readUsd(source, scale.value_or(1.0f), control);
        if (snapshot.upAxis != upAxis)
            throw std::runtime_error("USD up axis must match the App up axis");
        for (auto& part : snapshot.meshes)
            builder.add(std::move(part.meshData), builder.usd(part),
                        part.baseColor, part.doubleSided);
    } else {
        builder.plan.scale = scale.value_or(1.0f);
        if (ext == ".obj") {
            auto obj = readObj(source, control);
            for (auto& part : obj.subsets) {
                const auto i = part.materialIndex;
                if (i < 0 || size_t(i) >= obj.materials.size()) {
                    builder.add(std::move(part.meshData), builder.material({}));
                    continue;
                }
                const auto& info = obj.materials[i];
                const auto& c = info.diffuseColor;
                builder.add(std::move(part.meshData), builder.obj(info),
                            {c[0], c[1], c[2], c[3]});
            }
        } else if (ext == ".stl") {
            builder.add(readStl(source, control), builder.material({}));
        } else if (ext == ".ply") {
            auto mesh = readPly(source, false, control);
            ImportMaterial desc;
            if (!mesh.colors.empty())
                desc.model = Model::VertexColors;
            builder.add(std::move(mesh), builder.material(desc));
        } else {
            throw std::invalid_argument("Unsupported scene format: " + ext);
        }
    }
    if (builder.plan.parts.empty())
        throw std::runtime_error("No meshes in " + source);
    return std::move(builder.plan);
}
} // namespace KE::Asset::detail
