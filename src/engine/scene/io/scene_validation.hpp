#pragma once

// Shared constraints for editable scenes in YAML and USD.
#include "engine/scene/component/articulation_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/native/xform_token.hpp"
#include "scene_document.hpp"
#include "physics/physics_material.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace KE::Scene::SceneValidation {

inline const char* combineName(Physics::MaterialCombineMode mode) {
    using Mode = Physics::MaterialCombineMode;
    switch (mode) {
    case Mode::Min:
        return "min";
    case Mode::Max:
        return "max";
    case Mode::Average:
        return "average";
    case Mode::Multiply:
        return "multiply";
    }
    throw std::invalid_argument("Invalid physics material combine mode");
}

inline Physics::MaterialCombineMode combineMode(const std::string& name,
                                                const std::string& path) {
    using Mode = Physics::MaterialCombineMode;
    for (auto mode : {Mode::Min, Mode::Max, Mode::Average, Mode::Multiply})
        if (name == combineName(mode))
            return mode;
    throw std::invalid_argument(path + ": unknown combine mode " + name);
}

inline void checkTimeline(const SceneTimeline& timeline) {
    if (timeline.frame < 0 || timeline.endFrame < 1 ||
        timeline.frame > timeline.endFrame ||
        timeline.endFrame > SceneTimeline::lastFrame ||
        !std::isfinite(timeline.speed) || timeline.speed < 0.1f ||
        timeline.speed > 4)
        throw std::invalid_argument("Invalid scene timeline");
}

inline void prepareSkeletons(NativeScene& scene, SceneEditorState& editor) {
    const auto rootOf = [&](std::string path) {
        while (path.find_last_of('/') != std::string::npos) {
            path.resize(path.find_last_of('/'));
            if (editor.skeletonRoots.count(path))
                return path;
        }
        return std::string{};
    };
    for (const auto& root : editor.skeletonRoots) {
        auto* prim = scene.getPrimAtPath(root);
        if (!prim || prim->getPath() != root ||
            prim->getType() != PrimType::Xform)
            throw std::invalid_argument(root + ": missing skeleton root");
    }
    for (auto& [path, skeleton] : editor.skeletons) {
        auto* prim = scene.getPrimAtPath(path);
        const auto count = skeleton.joints.size();
        if (!prim || prim->getPath() != path || rootOf(path).empty() ||
            prim->getType() != PrimType::Xform || !count ||
            count > MaxSkinningBones || editor.skeletonRoots.count(path))
            throw std::invalid_argument(path +
                                        ": invalid skeleton or joint count");
        skeleton.pose.resize(count);
        skeleton.inverseBind.reserve(count);
        std::map<std::string, int> order;
        for (const auto& joint : skeleton.joints)
            if (joint.name.empty() ||
                !order.emplace(joint.name, int(order.size())).second)
                throw std::invalid_argument(path + ": invalid joint " +
                                            joint.name);
        for (const auto& joint : skeleton.joints) {
            auto parent = joint.name;
            int parentIdx = -1;
            while (parent.find_last_of('/') != std::string::npos) {
                parent.resize(parent.find_last_of('/'));
                const auto it = order.find(parent);
                if (it != order.end()) {
                    parentIdx = it->second;
                    break;
                }
            }
            const auto determinant = glm::determinant(joint.bind);
            if (parentIdx != joint.parent ||
                parentIdx >= order.at(joint.name) ||
                !std::isfinite(determinant) || determinant == 0 ||
                !std::isfinite(glm::determinant(joint.rest)))
                throw std::invalid_argument(path + ": invalid joint " +
                                            joint.name);
            skeleton.inverseBind.push_back(glm::inverse(joint.bind));
        }
    }
    for (auto& [path, skin] : editor.skins) {
        const auto it = editor.skeletons.find(skin.skeleton);
        const auto* mesh = scene.getPrimAtPath(path);
        const auto& data = *skin.source;
        if (!mesh || mesh->getPath() != path || !mesh->getMeshData() ||
            it == editor.skeletons.end() ||
            rootOf(path) != rootOf(skin.skeleton) ||
            !data.hasValidVertexSkinning() ||
            !std::isfinite(glm::determinant(skin.geometryBind)))
            throw std::invalid_argument(path + ": invalid skin binding");
        const auto count = it->second.joints.size();
        const auto& joints = skin.jointIndices();
        for (size_t i = 0; i < joints.size(); ++i) {
            float sum = 0;
            for (int j = 0; j < 4; ++j) {
                const float weight = data.boneWeights[i][j];
                if (size_t(joints[i][j]) >= count || !std::isfinite(weight) ||
                    weight < 0)
                    throw std::invalid_argument(path +
                                                ": invalid skin influence");
                sum += weight;
            }
            if (std::abs(sum - 1) > 0.001f)
                throw std::invalid_argument(
                    path + ": expected normalized skin weights");
        }
    }
}

inline const char* colorStyleName(ColorStyle style) {
    switch (style) {
    case ColorStyle::Untextured:
        return "untextured";
    case ColorStyle::Textured:
        return "textured";
    case ColorStyle::Checkerboard:
        return "checkerboard";
    case ColorStyle::DebugChecker:
        return "debugChecker";
    case ColorStyle::Unlit:
        return "unlit";
    }
    throw std::invalid_argument("Invalid color style");
}

inline ColorStyle parseColorStyle(const std::string& name) {
    for (auto style : {ColorStyle::Untextured, ColorStyle::Textured,
                       ColorStyle::Checkerboard, ColorStyle::DebugChecker,
                       ColorStyle::Unlit})
        if (name == colorStyleName(style))
            return style;
    throw std::invalid_argument("Invalid color style: " + name);
}

inline const char* alphaModeName(AlphaMode mode) {
    switch (mode) {
    case AlphaMode::Opaque:
        return "opaque";
    case AlphaMode::Mask:
        return "mask";
    case AlphaMode::Blend:
        return "blend";
    }
    throw std::invalid_argument("Invalid alpha mode");
}

inline AlphaMode parseAlphaMode(const std::string& name) {
    for (auto mode : {AlphaMode::Opaque, AlphaMode::Mask, AlphaMode::Blend})
        if (name == alphaModeName(mode))
            return mode;
    throw std::invalid_argument("Invalid alpha mode: " + name);
}

inline void checkAlphaCutoff(float cutoff, const std::string& path) {
    if (!std::isfinite(cutoff) || cutoff < 0 || cutoff > 1)
        throw std::invalid_argument(path + ": invalid alpha cutoff");
}

inline void checkUnits(double metersPerUnit) {
    if (!std::isfinite(metersPerUnit) || metersPerUnit <= 0)
        throw std::invalid_argument("Expected positive metersPerUnit");
}

inline void checkViewport(const SceneViewport& view) {
    const auto offset = view.position - view.target;
    if (view.scale <= 0 || !std::isfinite(view.scale * 100) ||
        !std::isfinite(view.verticalFovDegrees) ||
        !std::isfinite(view.nearPlane) || !std::isfinite(view.farPlane) ||
        view.verticalFovDegrees < 10 || view.verticalFovDegrees > 90 ||
        view.nearPlane <= 0 || view.farPlane <= view.nearPlane ||
        !std::isfinite(glm::length(offset) / view.scale) ||
        offset == glm::vec3(0))
        throw std::invalid_argument("Invalid scene viewport");
}

inline void checkName(const Prim& parent, const std::string& name) {
    if (name.empty() || name.find('/') != std::string::npos ||
        name.find('\0') != std::string::npos ||
        (parent.getType() == PrimType::Root && name == ".Resources"))
        throw std::invalid_argument("Invalid prim name: " + name);
}

inline void checkMesh(const MeshData& mesh, const std::string& name) {
    const auto count = mesh.vertices.size();
    auto mismatch = [count](size_t size) { return size && size != count; };
    if (!count || mesh.indices.empty() || mesh.indices.size() % 3 ||
        mismatch(mesh.normals.size()) || mismatch(mesh.uvs.size()) ||
        mismatch(mesh.colors.size()) || mismatch(mesh.tangents.size()) ||
        std::any_of(mesh.indices.begin(), mesh.indices.end(),
                    [count](unsigned i) { return i >= count; }))
        throw std::invalid_argument(name + ": invalid triangle mesh");
}

inline void checkSampler(const TextureSourceResource& source) {
    const Backend::SamplerDesc defaults;
    const auto& sampler = source.sampler;
    if (sampler.wrapU != defaults.wrapU || sampler.wrapV != defaults.wrapV ||
        sampler.minFilter != defaults.minFilter ||
        sampler.magFilter != defaults.magFilter)
        throw std::invalid_argument("Unsupported texture sampler");
}

inline void setStringAttribute(Prim& prim, const std::string& name,
                               const std::string& value) {
    const Token token(name);
    if (name.empty() || XformTokens::isXformAttribute(token))
        throw std::invalid_argument(prim.getPath() +
                                    ": invalid string attribute " + name);
    prim.setAttribute(token, value);
}

// Preserve labels and import provenance without duplicating transform ops.
template <class Write>
void writeStringAttributes(const Prim& prim, Write write) {
    if (!prim.hasCustomAttributes())
        return;
    for (const auto& [name, value] : prim.getAttributes()) {
        if (XformTokens::isXformAttribute(name))
            continue;
        const auto* text = std::get_if<std::string>(&value);
        if (!text || name.str().empty())
            throw std::invalid_argument(
                prim.getPath() + ": unsupported attribute " + name.str());
        write(name.str(), *text);
    }
}

inline void checkComponents(const Prim& prim) {
    const auto body = prim.getRigidBodyComponent();
    const auto articulation = prim.getArticulationComponent();
    if ((body && body->isRegistered()) ||
        (articulation && articulation->isRegistered()))
        throw std::invalid_argument(prim.getPath() +
                                    ": release scene physics before saving");
    if (body)
        prim.computeRigidBodyPose();
    const auto type = prim.getType();
    if ((articulation && !articulation->hasJointTree()) ||
        prim.hasArticulationBindingComponent() ||
        prim.hasCollisionShapeComponent() || prim.hasResourceComponent() ||
        (prim.hasLightComponent() && type != PrimType::Light) ||
        (prim.hasCameraComponent() && type != PrimType::Camera) ||
        (type != PrimType::Mesh &&
         (prim.hasMeshComponent() || prim.hasRenderComponent() ||
          prim.hasMaterialBindingComponent())))
        throw std::invalid_argument(prim.getPath() +
                                    ": unsupported scene data");
    if (articulation)
        articulation->validate();

    const auto selection = prim.getSelectionComponent();
    const bool interactive = type != PrimType::Root;
    const auto kind =
        interactive ? InteractionKind::ScenePrim : InteractionKind::Helper;
    const auto policy = prim.getManipulationPolicy();
    if (!selection || (!interactive && selection->isPickable()) ||
        selection->isSelectable() != interactive ||
        selection->isManipulatable() != interactive ||
        selection->isForceDraggable() != interactive ||
        selection->interactionKind() != kind || selection->envId() != -1 ||
        selection->objId() != -1 || selection->bodyId() != -1 ||
        !selection->userTag().empty() ||
        (policy != ManipulationPolicy::Inherit &&
         !(interactive && policy == ManipulationPolicy::Root)))
        throw std::invalid_argument(prim.getPath() +
                                    ": unsupported interaction settings");
}

inline std::pair<const SceneResourceManager::Entry*,
                 const SceneResourceManager::Entry*>
checkedBinding(const Prim& prim, const SceneResourceManager& resources) {
    const auto component = prim.getMeshComponent();
    const auto render = prim.getRenderComponent();
    if (!component || !render ||
        render->transformSource() != TransformSource::SceneGraph ||
        !component->meshSourcePath().empty())
        throw std::invalid_argument(prim.getPath() +
                                    ": expected a SceneGraph mesh");

    checkAlphaCutoff(render->alphaCutoff(), prim.getPath());
    const auto* mesh = resources.entry(component->resourceHandle());
    const auto* material =
        resources.entry(resources.materialHandle(prim.getMaterial()));
    if (!mesh || !mesh->mesh || mesh->mesh != component->meshData() ||
        !material)
        throw std::invalid_argument(prim.getPath() +
                                    ": unregistered mesh or material");
    return {mesh, material};
}

} // namespace KE::Scene::SceneValidation
