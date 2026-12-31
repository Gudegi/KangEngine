#pragma once

#include "asset/articulation_desc.hpp"
#include "animation/skeleton_motion.hpp"
#include "bridge/articulation_visual_bridge.hpp"
#include "engine/graphics/material/material.hpp"
#include "engine/scene/io/scene_document.hpp"
#include "engine/scene/render/render_scene_data_collector.hpp"
#include "engine/scene/scene_resource_manager.hpp"
#include "geometry/bounds.hpp"
#include <map>

namespace KE::Web {

// Compute the camera fit before replacing the current simulation or clip.
struct ImportedAsset {
    explicit ImportedAsset(Scene::RenderSceneFrame scene);
    Scene::RenderSceneFrame frame;
    Geometry::AABB bounds = Geometry::AABB::empty();
    Animation::SkeletonMotion motion;
    std::map<std::string, Scene::SkinnedMeshData> skins;
};

// Keep the graph and material owners together while editing or simulating.
class AssetScene {
    std::map<std::string, Scene::ResourceHandle> textures;
    Scene::RenderSceneDataCollector collector;
    Scene::ResourceHandle texture(const std::string& path);
    PBRMaterial& createMaterial(const std::string& path);

    template <class MaterialInfo>
    std::string add(Scene::MeshData mesh,
                    const std::vector<MaterialInfo>& sources, int index);

  public:
    std::unique_ptr<Scene::SceneDocument> document;
    Scene::NativeScene& scene;
    Scene::SceneResourceManager& resources;
    AssetScene();
    explicit AssetScene(std::unique_ptr<Scene::SceneDocument> loaded);
    void bind(Scene::Prim& prim, glm::vec4 color,
              const std::string& image = {});
    void bindColor(Scene::Prim& prim, ColorMaterial& material);
    Bridge::ArticulationVisualBridge
    addRobot(const Bridge::ArticulationVisualBridgeAsset& asset,
             ColorMaterial* common = nullptr);
    Scene::RenderSceneFrame collect();
    ImportedAsset read(const std::string& path);
};

Asset::ArticulationDesc readRobot(const std::string& path);

} // namespace KE::Web
