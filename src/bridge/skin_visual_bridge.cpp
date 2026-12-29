#include "skin_visual_bridge.hpp"

#include "asset/fbx_loader.hpp"
#include "animation/skeleton_math.hpp"
#include "animation/skinning.hpp"
#include "engine/core/app/app.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/scene_render_system.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/component/transform_component.hpp"
#include "engine/scene/native/prim.hpp"
#include "engine/scene/prim_path.hpp"
#include "engine/scene/scene_backend.hpp"

#include <algorithm>
#include <filesystem>
#include <map>
#include <stdexcept>

namespace KE {
namespace Bridge {
namespace {

glm::vec4 diffuseColorFromMaterial(const Asset::FBXMeshMetadata& mesh,
                                   glm::vec4 fallback) {
    const int idx = mesh.primaryMaterialIndex;
    if (idx < 0 || idx >= static_cast<int>(mesh.materials.size()))
        return fallback;
    const auto& color = mesh.materials[static_cast<size_t>(idx)].diffuseColor;
    return glm::vec4(color[0], color[1], color[2], color[3]);
}

std::string diffuseTexturePathFromMaterial(const Asset::FBXMeshMetadata& mesh) {
    const int idx = mesh.primaryMaterialIndex;
    if (idx < 0 || idx >= static_cast<int>(mesh.materials.size()))
        return {};
    const auto& material = mesh.materials[static_cast<size_t>(idx)];
    return material.hasDiffuseTexture ? material.diffuseTexturePath : "";
}

std::string normalTexturePathFromMaterial(const Asset::FBXMeshMetadata& mesh) {
    const int idx = mesh.primaryMaterialIndex;
    if (idx < 0 || idx >= static_cast<int>(mesh.materials.size()))
        return {};
    const auto& material = mesh.materials[static_cast<size_t>(idx)];
    return material.hasNormalTexture ? material.normalTexturePath : "";
}

void validateBoneSlots(const SkinVisualBridge::MeshBinding& mesh,
                       size_t motionNodeCount) {
    if (mesh.boneNames.size() != mesh.boneNodeIndices.size() ||
        mesh.boneNames.size() != mesh.inverseBindMatrices.size()) {
        throw std::runtime_error(
            "SkinVisualBridge bone slot data size mismatch for mesh " +
            mesh.name);
    }

    for (size_t slot = 0; slot < mesh.boneNodeIndices.size(); ++slot) {
        const int node = mesh.boneNodeIndices[slot];
        if (node < 0 || node >= static_cast<int>(motionNodeCount)) {
            const std::string boneName = slot < mesh.boneNames.size()
                                             ? mesh.boneNames[slot]
                                             : std::to_string(slot);
            throw std::runtime_error(
                "SkinVisualBridge bone '" + boneName +
                "' maps outside the current motion skeleton");
        }
    }
}

} // namespace

SkinVisualBridge SkinVisualBridge::fromFBX(
    App* app, Material* material, const std::string& fbxPath,
    const std::string& primBasePath, int clipIndex, float fps,
    std::optional<float> scale, bool useMaterials,
    std::shared_ptr<const Animation::SkeletonTree> skeletonTree,
    std::optional<UpAxis> upAxis) {
    return fromFBXWithBind(app, material, fbxPath, fbxPath, primBasePath,
                           clipIndex, fps, scale, useMaterials,
                           std::move(skeletonTree), upAxis);
}

SkinVisualBridge SkinVisualBridge::fromFBXWithBind(
    App* app, Material* material, const std::string& motionFbxPath,
    const std::string& bindFbxPath, const std::string& primBasePath,
    int clipIndex, float fps, std::optional<float> scale, bool useMaterials,
    std::shared_ptr<const Animation::SkeletonTree> skeletonTree,
    std::optional<UpAxis> upAxis) {
    if (!app)
        throw std::runtime_error(
            "SkinVisualBridge::fromFBX requires App");
    if (!material)
        throw std::runtime_error(
            "SkinVisualBridge::fromFBX requires Material");
    if (!app->getRenderer().capabilities().skinning)
        throw std::runtime_error("Render backend does not support skinning");

    SkinVisualBridge bridge;
    bridge._app = app;
    bridge._basePath = primBasePath;
    Asset::FBXCharacterData character;
    if (skeletonTree) {
        if (skeletonTree->numJoints() == 0)
            throw std::invalid_argument("SkinVisual requires a nonempty skeleton");
        character.skinnedMeshes = Asset::FBXLoader::loadSkinnedMeshes(
            bindFbxPath, scale, skeletonTree.get(), upAxis);
        bridge._tree = std::move(skeletonTree);
    } else {
        character = (motionFbxPath == bindFbxPath)
                        ? Asset::FBXLoader::loadCharacter(
                              motionFbxPath, clipIndex, fps, scale, upAxis)
                        : Asset::FBXLoader::loadCharacterWithBind(
                              motionFbxPath, bindFbxPath, clipIndex, fps, scale,
                              upAxis);
        bridge._motion = std::move(character.motion);
        bridge._tree = bridge._motion.skeletonTreePtr();
    }
    Scene::defineSkeletonTree(app->getScene(), primBasePath + "/skeleton_tree",
                              *bridge._tree);
    std::vector<Asset::FBXSkinnedMeshInfo>& meshes = character.skinnedMeshes;
    bridge._meshes.reserve(meshes.size());

    static const glm::vec4 palette[] = {
        glm::vec4(0.82f, 0.78f, 0.68f, 1.0f),
        glm::vec4(0.42f, 0.58f, 0.92f, 1.0f),
        glm::vec4(0.88f, 0.45f, 0.34f, 1.0f),
        glm::vec4(0.55f, 0.78f, 0.48f, 1.0f),
    };

    std::map<std::pair<std::string, std::string>, Material*> texturedMaterials;

    for (int i = 0; i < static_cast<int>(meshes.size()); ++i) {
        auto& imported = meshes[static_cast<size_t>(i)];
        const std::string safeName = Scene::PrimPath::safeToken(
            imported.metadata.name, "mesh_" + std::to_string(i));
        const std::string path =
            primBasePath + "/" + std::to_string(i) + "_" + safeName;
        const glm::vec4 fallbackColor =
            palette[static_cast<size_t>(i) %
                    (sizeof(palette) / sizeof(palette[0]))];
        const glm::vec4 color =
            useMaterials
                ? diffuseColorFromMaterial(imported.metadata, fallbackColor)
                : fallbackColor;

        std::string texturePath =
            useMaterials ? diffuseTexturePathFromMaterial(imported.metadata)
                         : "";
        std::string normalTexturePath =
            useMaterials ? normalTexturePathFromMaterial(imported.metadata)
                         : "";
        if (!std::filesystem::is_regular_file(texturePath))
            texturePath.clear();
        if (!std::filesystem::is_regular_file(normalTexturePath))
            normalTexturePath.clear();

        Material* partMaterial = material;
        if (!texturePath.empty() || !normalTexturePath.empty()) {
            const auto key = std::make_pair(texturePath, normalTexturePath);
            const auto found = texturedMaterials.find(key);
            if (found == texturedMaterials.end()) {
                auto copy = material->clone();
                const bool native = app->getRenderer().device() != nullptr;
                auto* diffuse = texturePath.empty() || !native
                                    ? nullptr
                                    : app->loadTexture(texturePath);
                auto* normal = normalTexturePath.empty() || !native
                                   ? nullptr
                                   : app->loadTexture(normalTexturePath);

                std::string diffuseSlot = "base_color_texture";
                std::string normalSlot = "normal_texture";
                if (auto* colorMaterial =
                        dynamic_cast<ColorMaterial*>(copy.get())) {
                    if (diffuse)
                        colorMaterial->baseColorTexture = diffuse;
                    if (normal)
                        colorMaterial->normalTexture = normal;
                } else if (auto* phong =
                               dynamic_cast<PhongMaterial*>(copy.get())) {
                    if (diffuse)
                        phong->diffuseMap = diffuse;
                    if (normal)
                        phong->normalMap = normal;
                    diffuseSlot = "diffuse_map";
                    normalSlot = "normal_map";
                } else if (auto* pbr = dynamic_cast<PBRMaterial*>(copy.get())) {
                    if (diffuse)
                        pbr->baseColorTexture = diffuse;
                    if (normal)
                        pbr->normalTexture = normal;
                } else {
                    throw std::invalid_argument(
                        "FBX textures require a built-in material");
                }

                // Replace copied source handles along with their GPU
                // references.
                for (const auto& slot : {std::make_pair(diffuseSlot, diffuse),
                                         std::make_pair(normalSlot, normal)}) {
                    if (!slot.second)
                        continue;
                    copy->textureResources[slot.first] =
                        app->getSceneResourceManager().textureHandle(
                            slot.second);
                    copy->texturePaths.erase(slot.first);
                }
                if (!native) {
                    for (const auto& slot :
                         {std::make_pair(diffuseSlot, texturePath),
                          std::make_pair(normalSlot, normalTexturePath)}) {
                        if (slot.second.empty())
                            continue;
                        Scene::TextureSourceResource source;
                        source.path = slot.second;
                        copy->textureResources[slot.first] =
                            app->getSceneResourceManager()
                                .registerTextureSource(
                                    std::filesystem::path(slot.second)
                                        .filename()
                                        .string(),
                                    source);
                        copy->texturePaths.erase(slot.first);
                    }
                }

                partMaterial = app->rememberMaterial(std::move(copy));
                texturedMaterials.emplace(key, partMaterial);
            } else {
                partMaterial = found->second;
            }
        }

        bridge.attach(imported, *partMaterial, path, color);
    }

    if (bridge._motion.numFrames() > 0)
        bridge.applyTime(0.0f);
    else
        bridge.applyState(Animation::SkeletonState::fromRotationAndRootTranslation(
            bridge._tree, bridge._tree->localRotations(),
            bridge._tree->localTranslation(0)));
    return bridge;
}

void SkinVisualBridge::beginImport(App& app, const std::string& path,
                                   Animation::SkeletonMotion motion) {
    _app = &app;
    _basePath = path;
    _root = app.getScene()->getPrimAtPath(path)->getTransformComponent();
    _motion = std::move(motion);
    _tree = _motion.skeletonTreePtr();
}

void SkinVisualBridge::attach(Asset::FBXSkinnedMeshInfo& imported,
                              Material& material, const std::string& path,
                              glm::vec4 color) {
    MeshBinding binding;
    binding.name = imported.metadata.name;
    binding.boneNames = std::move(imported.boneNames);
    binding.boneNodeIndices = imported.skinnedMeshData.boneNodeIndices;
    binding.inverseBindMatrices = imported.skinnedMeshData.inverseBindMatrices;
    validateBoneSlots(binding, _tree->numJoints());
    binding.boneMatrices.assign(binding.inverseBindMatrices.size(), glm::mat4(1.0f));
    binding.baseColor = color;

    const auto result = _app->addSkinnedMeshPrim(
        &material, path, std::move(imported.skinnedMeshData), glm::vec3(0.0f),
        color, true);
    binding.prim = result.prim;
    binding.component = result.prim ? result.prim->getRenderComponent() : nullptr;
    if (!binding.component || (_root && result.handle == InvalidHandle))
        throw std::runtime_error("Cannot register skin at " + path);
    _meshes.push_back(std::move(binding));
}

const Animation::SkeletonMotion& SkinVisualBridge::motion() const {
    if (_motion.numFrames() == 0)
        throw std::runtime_error(
            "SkinVisual with an external skeleton has no motion; use apply_state or apply_pose");
    return _motion;
}

Animation::SkeletonState SkinVisualBridge::applyTime(float time,
                                                           bool loop) {
    const Animation::SkeletonState state = motion().sample(time, loop);
    return applyState(state);
}

Animation::SkeletonState SkinVisualBridge::applyPose(
    const Eigen::Vector3f& rootTranslation,
    const std::vector<Eigen::Quaternionf>& localRotations) {
    if (!_tree || static_cast<int>(localRotations.size()) != _tree->numJoints()) {
        throw std::runtime_error(
            "SkinVisualBridge::applyPose local rotation count does not "
            "match motion skeleton joint count");
    }

    Animation::SkeletonState state = Animation::SkeletonState::zeroPose(_tree);
    state.setRootTranslation(rootTranslation);
    for (int i = 0; i < static_cast<int>(localRotations.size()); ++i) {
        Eigen::Quaternionf q = localRotations[static_cast<size_t>(i)];
        if (q.norm() <= 1e-6f)
            q = Eigen::Quaternionf::Identity();
        else
            q.normalize();
        state.setRotation(i, q);
    }
    return applyState(state);
}

Animation::SkeletonState
SkinVisualBridge::applyState(const Animation::SkeletonState& state) {
    if (!_app)
        return state;
    if (_root && !_root->isAttached())
        throw std::runtime_error("The imported character is detached");

    if (!state.skeletonTreePtr() || state.rotations().size() !=
            static_cast<size_t>(_tree->numJoints()))
        throw std::invalid_argument("SkinVisual state has an incompatible skeleton");
    if (state.skeletonTreePtr() != _tree) {
        const auto& other = state.skeletonTree();
        if (other.nodeNames() != _tree->nodeNames() ||
            other.parentIndices() != _tree->parentIndices())
            throw std::invalid_argument("SkinVisual state has an incompatible skeleton");
        for (int joint = 0; joint < _tree->numJoints(); ++joint) {
            const auto delta = other.localTranslation(joint) - _tree->localTranslation(joint);
            if (!delta.allFinite() || delta.norm() > 1e-5f)
                throw std::invalid_argument("SkinVisual state has incompatible bone offsets");
        }
    }
    state.computeGlobalTransformsInto(_globalTransforms);

    _globalMatrices.resize(_globalTransforms.size());
    for (size_t i = 0; i < _globalTransforms.size(); ++i)
        _globalMatrices[i] = Animation::transformToMat4(_globalTransforms[i]);

    for (MeshBinding& mesh : _meshes) {
        Animation::Skinning::computeSkinningMatricesInto(
            mesh.boneNodeIndices, mesh.inverseBindMatrices, _globalMatrices,
            mesh.boneMatrices);

        if (mesh.component && mesh.component->isAttached())
            _app->getSceneRenderSystem().updateSkinning(*mesh.component,
                                                        mesh.boneMatrices);
    }

    return state;
}

void SkinVisualBridge::setVisible(bool visible) {
    for (MeshBinding& mesh : _meshes) {
        if (!mesh.component || !mesh.component->isAttached())
            continue;
        mesh.prim->setVisible(visible);
    }
}

void SkinVisualBridge::setPickable(bool pickable) {
    for (MeshBinding& mesh : _meshes) {
        if (!mesh.component || !mesh.component->isAttached())
            continue;
        auto selection = mesh.prim->getSelectionComponent();
        if (!selection)
            selection = mesh.prim->addSelectionComponent();
        selection->setPickable(pickable);
    }
}

void SkinVisualBridge::setPreviewOpacity(float opacity) {
    // Preserve each FBX material's original tint and alpha, including on reset.
    for (const MeshBinding& mesh : _meshes) {
        if (mesh.component && mesh.component->isAttached()) {
            auto color = mesh.baseColor;
            color.a *= opacity;
            mesh.prim->setDisplayColorAlpha(color);
        }
    }
}

void SkinVisualBridge::setColor(const glm::vec4& color) {
    for (MeshBinding& mesh : _meshes) {
        mesh.baseColor = color;
        if (mesh.component && mesh.component->isAttached())
            mesh.prim->setDisplayColorAlpha(color);
    }
}

void SkinVisualBridge::setCastsShadow(bool castsShadow) {
    for (const MeshBinding& mesh : _meshes) {
        if (mesh.component && mesh.component->isAttached())
            mesh.component->setCastsShadow(castsShadow);
    }
}

bool SkinVisualBridge::remove() {
    if (!_app || _basePath.empty())
        return false;
    const bool removed = _root ? _app->removePrim(_root->owner())
                               : _app->removePrim(_basePath);
    _meshes.clear();
    _globalTransforms.clear();
    _globalMatrices.clear();
    _app = nullptr;
    return removed;
}

} // namespace Bridge
} // namespace KE
