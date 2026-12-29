// Collects instance state and converts material values for renderers.
#include "scene_render_bridge.hpp"
#include "material_texture_slots.hpp"

#include "engine/graphics/material/material.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/native/prim.hpp"
#include "engine/scene/scene_resource_manager.hpp"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <tuple>

namespace KE {
namespace Scene {
namespace {
bool visible(const Prim& prim) {
    return prim.isActiveInHierarchy() && prim.isVisibleInHierarchy();
}

bool pickable(const Prim& prim) {
    const auto selection = prim.getSelectionComponent();
    return !selection || selection->isPickable();
}
} // namespace

RenderInstanceId allocateRenderInstanceIds(size_t count) {
    static std::atomic<RenderInstanceId> nextInstanceId{1};
    return nextInstanceId.fetch_add(count, std::memory_order_relaxed);
}

RenderMeshData SceneRenderBridge::meshData(const Prim& prim) {
    RenderMeshData input;
    input.mesh = prim.resolveMeshData();
    if (const auto component = prim.getMeshComponent())
        input.resource = component->resourceHandle();
    return input;
}

void SceneRenderBridge::add(Prim& prim) {
    if (!_prims.insert(&prim).second)
        return;
    _entries.push_back({&prim, allocateRenderInstanceIds(1)});
}

bool SceneRenderBridge::contains(const Prim& prim) const {
    return _prims.count(&prim) != 0;
}

RenderMaterialData SceneRenderBridge::materialData(const Material& material) {
    RenderMaterialData input;
    input.shadingModel = material.shadingModel();
    input.colorStyle = material.colorStyle();
    input.unlit = material.isUnlit();
    input.hasNativeTextures = !material.texturePaths.empty();
    if (input.shadingModel == MaterialShadingModel::Color) {
        const auto& color = static_cast<const ColorMaterial&>(material);
        input.hasNativeTextures |= color.baseColorTexture || color.normalTexture;
    } else if (input.shadingModel == MaterialShadingModel::Phong) {
        const auto& phong = static_cast<const PhongMaterial&>(material);
        input.baseColor = glm::vec4(phong.diffuse, 1.0f);
        input.ambient = phong.ambient;
        input.specular = phong.specular;
        input.shininess = phong.shininess;
        input.hasNativeTextures |= phong.diffuseMap || phong.specularMap ||
                                   phong.alphaMap || phong.normalMap;
    } else if (input.shadingModel == MaterialShadingModel::PBR) {
        const auto& pbr = static_cast<const PBRMaterial&>(material);
        input.baseColor = pbr.baseColor;
        input.metallic = pbr.metallic;
        input.roughness = pbr.roughness;
        input.emissiveColor = pbr.emissiveColor;
        input.emissiveStrength = pbr.emissiveStrength;
        input.hasNativeTextures |=
            pbr.baseColorTexture || pbr.normalTexture ||
            pbr.metallicRoughnessTexture || pbr.metallicTexture ||
            pbr.roughnessTexture || pbr.aoTexture || pbr.ormTexture ||
            pbr.emissiveTexture || pbr.opacityTexture;
    }
    return input;
}

std::vector<std::pair<const char*, Backend::Texture*>>
SceneRenderBridge::materialTextures(const Material& material) {
    std::vector<std::pair<const char*, Backend::Texture*>> textures;
    visitMaterialTextures(material, [&](auto slot, auto, auto texture) {
        if (texture)
            textures.emplace_back(slot, texture);
    });
    return textures;
}

RenderMaterialSource
SceneRenderBridge::materialSource(const Material& material,
                                  const SceneResourceManager* resources) {
    RenderMaterialSource result;
    result.values = materialData(material);
    if (!resources) {
        result.values.hasNativeTextures |= !material.textureResources.empty();
        return result;
    }
    result.resource = resources->materialHandle(&material);
    for (const auto& [slot, handle] : material.textureResources) {
        auto source = resources->textureSource(handle);
        if (!source)
            throw std::invalid_argument(
                "Material texture handle has no source: " + slot);
        result.textures.emplace(slot,
                                std::make_pair(handle, std::move(source)));
    }

    // Resolve GPU bindings to catalog sources without readback.
    result.values.hasNativeTextures = !material.texturePaths.empty();
    for (const auto& [slot, texture] : materialTextures(material)) {
        const auto handle = resources->textureHandle(texture);
        auto source = resources->textureSource(handle);
        if (!source) {
            result.values.hasNativeTextures = true;
            continue;
        }
        auto [it, inserted] = result.textures.emplace(
            slot, std::make_pair(handle, std::move(source)));
        if (!inserted && it->second.first != handle)
            throw std::invalid_argument(
                std::string("Native and source texture bindings disagree: ") +
                slot);
    }
    return result;
}

void SceneRenderBridge::remove(const Prim& prim) {
    if (!_prims.erase(&prim))
        return;
    _entries.erase(
        std::remove_if(_entries.begin(), _entries.end(),
                       [&](const Entry& entry) { return entry.prim == &prim; }),
        _entries.end());
    // Preserve frame indices until collect(), but never resolve a deleted Prim.
    for (size_t i = 0; i < _instancePrims.size(); ++i) {
        if (_instancePrims[i] == &prim) {
            _instancePrims[i] = nullptr;
            _instances.ids[i] = InvalidRenderInstance;
            _instances.pickable[i] = false;
        }
    }
}

void SceneRenderBridge::collect() {
    const size_t previousCount = _instances.transforms.size();
    bool changed = _instances.version == 0;
    _instances.transforms.resize(_entries.size());
    _instances.colors.resize(_entries.size());
    _instances.ids.resize(_entries.size());
    _instances.pickable.resize(_entries.size());
    _instancePrims.resize(_entries.size());
    size_t instanceCount = 0;
    for (const auto& entry : _entries) {
        if (!visible(*entry.prim))
            continue;
        const auto displayColor = entry.prim->getDisplayColorAlpha();
        const glm::vec4 color = displayColor ? *displayColor : glm::vec4(1.0f);
        const glm::mat4 transform = entry.prim->computeModelMatrix();
        // After the first change, copy the remaining batch without comparisons.
        changed = changed || instanceCount >= previousCount ||
                  _instances.ids[instanceCount] != entry.id ||
                  _instances.transforms[instanceCount] != transform ||
                  _instances.colors[instanceCount] != color;
        if (changed) {
            _instances.transforms[instanceCount] = transform;
            _instances.colors[instanceCount] = color;
            _instances.ids[instanceCount] = entry.id;
        }
        _instances.pickable[instanceCount] = true;
        _instancePrims[instanceCount] = entry.prim;
        ++instanceCount;
    }

    if (changed || instanceCount != previousCount)
        ++_instances.version;
    _instances.transforms.resize(instanceCount);
    _instances.colors.resize(instanceCount);
    _instances.ids.resize(instanceCount);
    _instances.pickable.resize(instanceCount);
    _instancePrims.resize(instanceCount);
}

void RenderEnvironmentRows::append(int envId, int count) {
    if (runs.empty() || runs.back().envId != envId)
        runs.push_back({envId, size, 0});
    runs.back().count += count;
    size += count;
}

void RenderEnvironmentRows::index() {
    auto less = [](const Run& a, const Run& b) {
        return std::tie(a.envId, a.first) < std::tie(b.envId, b.first);
    };
    if (!std::is_sorted(runs.begin(), runs.end(), less))
        std::sort(runs.begin(), runs.end(), less);
}

void SceneRenderBridge::collectEnvironments(TransformSource source) {
    // The bridge has already compacted visible owners into the current row order.
    auto membership = [](const Prim* prim) {
        auto component = prim->getRenderComponent();
        return component ? component->viewEnvironments() : nullptr;
    };
    auto& rows = _instances.environments;
    if (_instancePrims.empty()) {
        rows.reset();
        return;
    }
    if (_instancePrims.size() == 1 || source == TransformSource::ExternalBuffer) {
        rows = membership(_instancePrims.front());
        for (size_t i = 1; i < _instancePrims.size(); ++i) {
            const auto other = membership(_instancePrims[i]);
            if (other != rows && (!other || !rows || other->runs != rows->runs))
                throw std::invalid_argument(
                    "Owners of one external buffer must share its environment layout");
        }
        return;
    }

    // SceneGraph rows may move or disappear. Shared-only batches need no index.
    rows.reset();
    auto it = std::find_if(_instancePrims.begin(), _instancePrims.end(), membership);
    if (it == _instancePrims.end())
        return;
    if (!_environmentRows)
        _environmentRows = std::make_shared<RenderEnvironmentRows>();
    _environmentRows->runs.clear();
    _environmentRows->size = 0;
    if (it != _instancePrims.begin())
        _environmentRows->append(-1, static_cast<int>(it - _instancePrims.begin()));
    for (; it != _instancePrims.end(); ++it) {
        const auto member = membership(*it);
        _environmentRows->append(member ? member->runs.front().envId : -1);
    }
    _environmentRows->index();
    rows = _environmentRows;
}

void SceneRenderBridge::refreshSelection() {
    for (size_t i = 0; i < _instancePrims.size(); ++i) {
        const Prim* prim = _instancePrims[i];
        _instances.pickable[i] = prim && visible(*prim) && pickable(*prim);
    }
}

Prim* SceneRenderBridge::resolve(RenderInstanceId id) const {
    if (id == InvalidRenderInstance)
        return nullptr;
    for (const auto& entry : _entries) {
        if (entry.id == id)
            return entry.prim;
    }
    return nullptr;
}

int SceneRenderBridge::instanceIndex(const Prim& prim) const {
    const auto found =
        std::find(_instancePrims.begin(), _instancePrims.end(), &prim);
    return found == _instancePrims.end()
               ? -1
               : static_cast<int>(found - _instancePrims.begin());
}

int SceneRenderBridge::instanceIndex(RenderInstanceId id, int hint) const {
    if (id == InvalidRenderInstance)
        return -1;
    // Synchronous queries already know the index; delayed picks may need a search.
    if (hint >= 0 && static_cast<size_t>(hint) < _instances.ids.size() &&
        _instances.ids[hint] == id)
        return hint;
    const auto found =
        std::find(_instances.ids.begin(), _instances.ids.end(), id);
    return found == _instances.ids.end()
               ? -1
               : static_cast<int>(found - _instances.ids.begin());
}

} // namespace Scene
} // namespace KE
