#pragma once

#include "asset/fbx_loader.hpp"
#include "asset/load_control.hpp"
#include "asset/scene_import.hpp"

#include <array>
#include <map>
#include <vector>

namespace KE::Asset::detail {

// Renderer slot names join the worker's file keys to the live material.
struct ImportMaterial {
    enum class Model { Phong, PBR, VertexColors };
    Model model = Model::Phong;
    std::map<std::string, TextureBatch::Key> maps;
    float metallic = 0.f;
    float roughness = 0.5f;
    std::array<float, 3> emission{};
    float cutoff = 0.f;
    bool blend = false;

    auto key() const {
        return std::tie(model, maps, metallic, roughness, emission, cutoff,
                        blend);
    }
    bool operator<(const ImportMaterial& other) const {
        return key() < other.key();
    }
};

struct ImportPart {
    std::variant<Scene::MeshData, FBXSkinnedMeshInfo> geometry;
    glm::vec4 color;
    size_t material;
    bool doubleSided = true;
    std::string name;
};

struct ImportPlan {
    std::vector<ImportPart> parts;
    std::vector<ImportMaterial> materials;
    std::optional<Animation::SkeletonMotion> motion;
    std::shared_ptr<ObjMeshInfo> obj;
    float scale = 1.0f;
};

ImportPlan readScene(const SceneImport::Source& source,
                     std::optional<float> scale, UpAxis upAxis,
                     const LoadControl& control);
} // namespace KE::Asset::detail
