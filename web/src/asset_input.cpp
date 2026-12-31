#include "asset_input.hpp"
#include "asset/mjcf_loader.hpp"
#include "asset/urdf_loader.hpp"
#include "asset/fbx_loader.hpp"
#include "asset/mesh_loader.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "geometry/mesh_utils.hpp"
#include <stb_image.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <type_traits>

namespace KE::Web {

AssetScene::AssetScene()
    : AssetScene(std::make_unique<Scene::SceneDocument>()) {
    scene.definePrim("/sun", Scene::PrimType::Light)
        ->setDirectionalLight(Scene::DirectionalLight{});
    scene.definePrim("/camera", Scene::PrimType::Camera)
        ->addCameraComponent()
        ->setPerspective(45, 0.1f, 100);
}

Scene::RenderSceneFrame AssetScene::collect() {
    return collector.collect(scene, resources);
}

static std::string extension(const std::string& path) {
    auto ext = std::filesystem::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return ext;
}

Asset::ArticulationDesc readRobot(const std::string& path) {
    constexpr auto axes = Utils::CoordinateSystem::YUpZForward;
    const auto ext = extension(path);
    if (ext == ".urdf")
        return Asset::URDFLoader::load(path, 1, "DFS", axes);
    if (ext == ".xml" || ext == ".mjcf")
        return Asset::MJCFLoader::load(path, 1, "DFS", axes);
    throw std::runtime_error("PhysX mode accepts MJCF or URDF models");
}

Bridge::ArticulationVisualBridge
AssetScene::addRobot(const Bridge::ArticulationVisualBridgeAsset& asset,
                     ColorMaterial* common) {
    if (!asset.numBodies())
        throw std::runtime_error("No articulation bodies");
    auto bridge = asset.instantiate(&scene, "/robot", "", true, true);
    // The bridge also tints body frames without drawable geometry.
    for (auto* body : bridge.bodyPrims())
        if (!body->getMeshData())
            body->removeRenderComponent();
    for (auto* prim : bridge.renderPrims()) {
        if (common)
            bindColor(*prim, *common);
        else
            bind(*prim, prim->getDisplayColorAlpha().value_or(glm::vec4(1)),
                 {});
    }
    if (bridge.renderPrims().empty())
        throw std::runtime_error("No drawable robot visuals");
    return bridge;
}

static Scene::TextureSourceResource readImage(const std::string& path) {
    Scene::TextureSourceResource source;
    int channels;
    if (!stbi_info(path.c_str(), &source.width, &source.height, &channels) ||
        source.width > 8192 || source.height > 8192 ||
        uint64_t(source.width) * source.height > 16 * 1024 * 1024)
        throw std::runtime_error(
            "Missing, unsupported or oversized diffuse image: " + path);
    stbi_set_flip_vertically_on_load(false);
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load(path.c_str(), &source.width, &source.height, &channels, 4),
        stbi_image_free);
    if (!pixels)
        throw std::runtime_error("Could not decode diffuse image: " + path);
    source.srgb = true;
    source.channels = 4;
    source.pixels.assign(pixels.get(),
                         pixels.get() + source.width * source.height * 4);
    return source;
}

AssetScene::AssetScene(std::unique_ptr<Scene::SceneDocument> loaded)
    : document(std::move(loaded)), scene(document->scene),
      resources(document->resources) {
    if (!document->editor.skeletonRoots.empty())
        throw std::invalid_argument("Open skinned scenes in the Native App");
    // The browser deletes the import directory after this call.
    for (const auto& material : document->materials) {
        if (material->shadingModel() != MaterialShadingModel::PBR)
            throw std::invalid_argument(
                "Open non-PBR materials in the Native App");
        for (const auto& [slot, handle] : material->textureResources) {
            auto& source = resources.entry(handle)->textureSource;
            if (source->path.empty())
                continue;
            auto image = readImage(source->path);
            image.srgb = source->srgb;
            image.flip = source->flip;
            source = std::make_shared<const Scene::TextureSourceResource>(
                std::move(image));
        }
    }
}

Scene::ResourceHandle AssetScene::texture(const std::string& path) {
    if (auto found = textures.find(path); found != textures.end())
        return found->second;
    auto source = readImage(path);
    return textures[path] =
               resources.registerTextureSource(path, std::move(source));
}

void AssetScene::bindColor(Scene::Prim& prim, ColorMaterial& material) {
    const auto handle =
        resources.registerMesh(prim.getPath(), prim.getMeshData());
    prim.getMeshComponent()->setResourceHandle(handle);
    prim.setMaterial(&material);
    if (!prim.getRenderComponent())
        prim.addRenderComponent();
}

void AssetScene::bind(Scene::Prim& prim, glm::vec4 color,
                      const std::string& image) {
    auto mesh = prim.getMeshData();
    if (!mesh || mesh->indices.empty() || mesh->indices.size() % 3)
        throw std::runtime_error("Expected indexed triangles at " +
                                 prim.getPath());
    for (auto index : mesh->indices)
        if (index >= mesh->vertices.size())
            throw std::runtime_error("Invalid mesh index");
    mesh->fillMissingAttributes();
    if (mesh->normals.size() != mesh->vertices.size() ||
        mesh->uvs.size() != mesh->vertices.size())
        throw std::runtime_error("Incomplete vertex attributes");
    if (mesh->tangents.empty())
        Geometry::computeTangents(*mesh);
    const auto handle = resources.registerMesh(prim.getPath(), mesh);
    prim.getMeshComponent()->setResourceHandle(handle);
    auto& material = createMaterial(prim.getPath());
    material.baseColor = glm::vec4(glm::vec3(color), 1);
    if (!image.empty())
        material.textureResources["base_color_texture"] = texture(image);
    prim.setMaterial(&material);
    prim.setDisplayColorAlpha(glm::vec4(1));
    prim.getRenderComponent()->setDoubleSided(true);
}

PBRMaterial& AssetScene::createMaterial(const std::string& path) {
    auto owner = std::make_unique<PBRMaterial>();
    auto& material = *owner;
    document->materials.push_back(std::move(owner));
    resources.registerMaterial(path, &material);
    return material;
}

template <class MaterialInfo>
std::string AssetScene::add(Scene::MeshData mesh,
                            const std::vector<MaterialInfo>& sources,
                            int index) {
    auto* prim = scene.definePrim(
        "/asset/mesh_" + std::to_string(document->materials.size()),
        Scene::PrimType::Mesh);
    prim->setMeshData(std::make_shared<Scene::MeshData>(std::move(mesh)));
    if (index < 0 || size_t(index) >= sources.size()) {
        bind(*prim, glm::vec4(1), {});
        return prim->getPath();
    }
    const auto& src = sources[index];
    const auto& color = src.diffuseColor;
    std::string image = src.hasDiffuseTexture ? src.diffuseTexturePath : "";
    // FBX files commonly retain absolute paths from the exporting workstation.
    // Keep the authored diffuse color when the companion image is absent.
    if constexpr (std::is_same_v<MaterialInfo, Asset::FBXMaterialInfo>) {
        if (!image.empty() && !std::filesystem::is_regular_file(image))
            image.clear();
    }
    bind(*prim, {color[0], color[1], color[2], 1}, image);
    return prim->getPath();
}

ImportedAsset AssetScene::read(const std::string& path) {
    const auto ext = extension(path);
    if (ext == ".obj") {
        auto obj = Asset::loadObjWithMaterials(path);
        for (auto& subset : obj.subsets)
            add(std::move(subset.meshData), obj.materials,
                subset.materialIndex);
    } else if (ext == ".fbx") {
        auto meshes = Asset::FBXLoader::loadMeshes(path);
        const bool skinned =
            std::any_of(meshes.begin(), meshes.end(),
                        [](const auto& item) { return item.metadata.hasSkin; });
        if (skinned &&
            !Asset::FBXLoader::loadAnimationClipInfos(path).empty()) {
            meshes.clear();
            auto character = Asset::FBXLoader::loadCharacter(path);
            std::map<std::string, Scene::SkinnedMeshData> skins;
            for (auto& item : character.skinnedMeshes) {
                auto& skin = item.skinnedMeshData;
                if (skin.mesh.vertices.empty())
                    continue;
                if (item.metadata.hasSkin) {
                    if (!skin.hasValidVertexSkinning() ||
                        skin.boneNodeIndices.empty() ||
                        skin.boneNodeIndices.size() > Scene::MaxSkinningBones ||
                        skin.boneNodeIndices.size() !=
                            skin.inverseBindMatrices.size())
                        throw std::runtime_error(
                            "Invalid or oversized FBX skin palette");
                    for (int node : skin.boneNodeIndices)
                        if (node < 0 || node >= character.motion.numJoints())
                            throw std::runtime_error(
                                "FBX skin joint is outside the skeleton");
                }
                const auto name =
                    add(std::move(skin.mesh), item.metadata.materials,
                        item.metadata.primaryMaterialIndex);
                if (item.metadata.hasSkin)
                    skins.emplace(name, std::move(skin));
            }
            ImportedAsset asset(collect());
            asset.motion = std::move(character.motion);
            asset.skins = std::move(skins);
            return asset;
        }
        for (auto& item : meshes)
            add(std::move(item.meshData), item.metadata.materials,
                item.metadata.primaryMaterialIndex);
    } else if (ext == ".ply" || ext == ".stl") {
        auto mesh =
            ext == ".ply" ? Asset::loadPly(path, true) : Asset::loadStl(path);
        add(std::move(mesh), std::vector<Asset::ObjMaterialInfo>{}, -1);
    } else if (ext == ".xml" || ext == ".mjcf" || ext == ".urdf") {
        addRobot(
            Bridge::ArticulationVisualBridgeAsset::fromData(readRobot(path)));
    } else {
        throw std::runtime_error("Unsupported asset format: " + ext);
    }
    if (document->materials.empty())
        throw std::runtime_error("No drawable meshes in this asset");
    return ImportedAsset(collect());
}

ImportedAsset::ImportedAsset(Scene::RenderSceneFrame scene)
    : frame(std::move(scene)) {
    for (const auto& object : frame.objects) {
        if (object.path == "/floor")
            continue;
        bounds.expand(Geometry::transformAABB(
            object.mesh.mesh->computeLocalAABB(), object.world));
    }
    const float radius = glm::length(bounds.extents());
    if (!bounds.isValid() || !std::isfinite(radius) || radius <= 0)
        throw std::runtime_error("Asset has no usable bounds");
}

} // namespace KE::Web
