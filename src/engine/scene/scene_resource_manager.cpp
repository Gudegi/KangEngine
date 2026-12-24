#include "scene_resource_manager.hpp"

#include "engine/graphics/material/material.hpp"
#include "engine/scene/component/material_binding_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/resource_component.hpp"
#include "engine/scene/native/prim.hpp"
#include "engine/scene/render/scene_render_bridge.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace KE {
namespace Scene {
namespace {
constexpr const char* kResourceRootPath = "/.Resources";
} // namespace

SceneResourceManager::SceneResourceManager(SceneBackend* scene)
    : _scene(scene) {}

void SceneResourceManager::bindScene(SceneBackend* scene) {
    _scene = scene;
    invalidateUsageCache();
}

ResourceHandle
SceneResourceManager::registerMesh(const std::string& name,
                                   std::shared_ptr<MeshData> mesh,
                                   const std::string& uri) {
    const auto found = _meshHandles.find(mesh.get());
    if (found != _meshHandles.end())
        return found->second;
    const auto* pointer = mesh.get();
    Entry entry;
    entry.type = ResourceType::Mesh;
    entry.name = name;
    entry.uri = uri;
    entry.mesh = std::move(mesh);
    const auto handle = registerEntry(std::move(entry));
    if (pointer)
        _meshHandles[pointer] = handle;
    return handle;
}

ResourceHandle SceneResourceManager::registerMaterial(const std::string& name,
                                                      Material* material,
                                                      const std::string& uri) {
    Entry entry;
    entry.type = ResourceType::Material;
    entry.name = name;
    entry.uri = uri;
    entry.material = material;
    const auto handle = registerEntry(std::move(entry));
    if (material)
        _materialHandles[material] = handle;
    return handle;
}

ResourceHandle SceneResourceManager::materialHandle(const Material* material) const {
    const auto found = _materialHandles.find(material);
    return found == _materialHandles.end() ? InvalidResourceHandle : found->second;
}

ResourceHandle SceneResourceManager::registerTexture(
    const std::string& name, Backend::Texture* texture, const std::string& uri,
    std::optional<TextureSourceResource> source) {
    if (source)
        source->validate();
    Entry entry;
    entry.type = ResourceType::Texture;
    entry.name = name;
    entry.uri = uri;
    entry.texture = texture;
    if (source)
        entry.textureSource =
            std::make_shared<const TextureSourceResource>(std::move(*source));
    const auto handle = registerEntry(std::move(entry));
    if (texture)
        _textureHandles[texture] = handle;
    return handle;
}

ResourceHandle
SceneResourceManager::textureHandle(const Backend::Texture* texture) const {
    const auto found = _textureHandles.find(texture);
    return found == _textureHandles.end() ? InvalidResourceHandle
                                          : found->second;
}

ResourceHandle SceneResourceManager::registerTextureSource(
    const std::string& name, TextureSourceResource source) {
    const auto uri = source.path;
    return registerTexture(name, nullptr, uri, std::move(source));
}

void SceneResourceManager::bindTexture(ResourceHandle handle,
                                       Backend::Texture* texture) {
    auto* resource = entry(handle);
    if (!texture || !resource || !resource->textureSource || resource->texture)
        throw std::invalid_argument("Expected an unbound texture source");
    resource->texture = texture;
    _textureHandles.emplace(texture, handle);
}

std::shared_ptr<const TextureSourceResource>
SceneResourceManager::textureSource(ResourceHandle handle) const {
    const auto* resource = entry(handle);
    return resource ? resource->textureSource : nullptr;
}

void TextureSourceResource::validate() const {
    if (!path.empty()) {
        if (!pixels.empty() || width || height || channels)
            throw std::invalid_argument(
                "Texture source must use either a file or pixels");
        return;
    }
    if (width <= 0 || height <= 0 || (channels != 3 && channels != 4) ||
        uint64_t(width) * uint64_t(height) * uint64_t(channels) !=
            pixels.size())
        throw std::invalid_argument(
            "Texture source requires a file or packed RGB8/RGBA8 pixels");
}

std::vector<uint8_t>
TextureSourceResource::copyPixelsForUpload(bool expandRGB) const {
    const size_t stride = size_t(width) * (expandRGB ? 4 : channels);
    std::vector<uint8_t> output(stride * height);
    for (int y = 0; y < height; ++y) {
        const auto* row = pixels.data() + size_t(y) * width * channels;
        auto* out = output.data() + (flip ? height - 1 - y : y) * stride;
        if (!expandRGB || channels == 4) {
            std::copy_n(row, stride, out);
            continue;
        }
        for (int x = 0; x < width; ++x, row += 3, out += 4) {
            std::copy_n(row, 3, out);
            out[3] = 255;
        }
    }
    return output;
}

ResourceHandle SceneResourceManager::registerShaderSource(
    const std::string& name, ShaderSourceResource shaderSource,
    const std::string& uri) {
    Entry entry;
    entry.type = ResourceType::ShaderSource;
    entry.name = name;
    entry.uri = uri;
    entry.shaderSource =
        std::make_shared<ShaderSourceResource>(std::move(shaderSource));
    return registerEntry(std::move(entry));
}

ResourceHandle SceneResourceManager::registerPipeline(
    const std::string& name, PipelineResource pipeline, const std::string& uri) {
    Entry entry;
    entry.type = ResourceType::Pipeline;
    entry.name = name;
    entry.uri = uri;
    entry.pipeline = std::make_shared<PipelineResource>(std::move(pipeline));
    return registerEntry(std::move(entry));
}

ResourceHandle SceneResourceManager::registerEntry(Entry entry) {
    const ResourceHandle handle = _nextHandle++;
    entry.handle = handle;
    entry.prim = ensureResourcePrim(entry);
    _entries.emplace(handle, std::move(entry));
    invalidateUsageCache();
    return handle;
}

const SceneResourceManager::Entry*
SceneResourceManager::entry(ResourceHandle handle) const {
    auto it = _entries.find(handle);
    return it == _entries.end() ? nullptr : &it->second;
}

SceneResourceManager::Entry*
SceneResourceManager::entry(ResourceHandle handle) {
    auto it = _entries.find(handle);
    return it == _entries.end() ? nullptr : &it->second;
}

std::shared_ptr<MeshData>
SceneResourceManager::mesh(ResourceHandle handle) const {
    const Entry* e = entry(handle);
    return e ? e->mesh : nullptr;
}

Material* SceneResourceManager::material(ResourceHandle handle) const {
    const Entry* e = entry(handle);
    return e ? e->material : nullptr;
}

Backend::Texture* SceneResourceManager::texture(ResourceHandle handle) const {
    const Entry* e = entry(handle);
    return e ? e->texture : nullptr;
}

const ShaderSourceResource*
SceneResourceManager::shaderSource(ResourceHandle handle) const {
    const Entry* e = entry(handle);
    return e && e->shaderSource ? e->shaderSource.get() : nullptr;
}

const PipelineResource*
SceneResourceManager::pipeline(ResourceHandle handle) const {
    const Entry* e = entry(handle);
    return e && e->pipeline ? e->pipeline.get() : nullptr;
}

Prim* SceneResourceManager::resourcePrim(ResourceHandle handle) const {
    const Entry* e = entry(handle);
    return e && e->prim && !e->prim->isStaged() ? e->prim : nullptr;
}

std::size_t SceneResourceManager::usageCount(ResourceHandle handle) const {
    if (_usageCacheDirty)
        rebuildUsageCache();
    const auto it = _usageCache.find(handle);
    if (it == _usageCache.end())
        return 0;
    return it->second;
}

const std::vector<std::string>&
SceneResourceManager::usagePaths(ResourceHandle handle) const {
    if (_usageCacheDirty)
        rebuildUsageCache();
    const auto it = _usagePathCache.find(handle);
    if (it == _usagePathCache.end())
        return _emptyUsagePaths;
    return it->second;
}

void SceneResourceManager::addExternalUsage(ResourceHandle handle,
                                            const std::string& path) {
    if (entry(handle) == nullptr)
        throw std::invalid_argument("external usage references unknown resource");
    if (path.empty())
        throw std::invalid_argument("external usage path must not be empty");
    _externalUsagePaths[handle].insert(path);
    invalidateUsageCache();
}

void SceneResourceManager::removeExternalUsage(ResourceHandle handle,
                                               const std::string& path) {
    auto it = _externalUsagePaths.find(handle);
    if (it == _externalUsagePaths.end())
        return;
    it->second.erase(path);
    if (it->second.empty())
        _externalUsagePaths.erase(it);
    invalidateUsageCache();
}

void SceneResourceManager::invalidateUsageCache() const {
    _usageCacheDirty = true;
}

void SceneResourceManager::rebuildUsageCache() const {
    _usageCache.clear();
    _usageCache.reserve(_entries.size());
    _usagePathCache.clear();
    _usagePathCache.reserve(_entries.size());
    _emptyUsagePaths.clear();

    std::unordered_map<MeshData*, std::vector<ResourceHandle>> meshHandles;
    std::unordered_map<Material*, std::vector<ResourceHandle>> materialHandles;
    std::unordered_map<Backend::Texture*, std::vector<ResourceHandle>>
        textureHandles;

    for (const auto& [handle, e] : _entries) {
        _usageCache[handle] = 0;
        _usagePathCache[handle] = {};
        switch (e.type) {
        case ResourceType::Mesh:
            if (e.mesh)
                meshHandles[e.mesh.get()].push_back(handle);
            break;
        case ResourceType::Material:
            if (e.material)
                materialHandles[e.material].push_back(handle);
            break;
        case ResourceType::Texture:
            if (e.texture)
                textureHandles[e.texture].push_back(handle);
            break;
        case ResourceType::ShaderSource:
        case ResourceType::Pipeline:
        case ResourceType::Unknown:
            break;
        }
    }

    // Authored pipeline definitions reference shader-source resources even
    // though neither is attached to a renderable scene prim.
    for (const auto& [pipelineHandle, e] : _entries) {
        (void)pipelineHandle;
        if (e.type != ResourceType::Pipeline || !e.pipeline)
            continue;
        const std::string pipelinePath =
            e.prim ? e.prim->getPath() : std::string("<pipeline>");
        for (ResourceHandle shaderHandle : e.pipeline->shaderSources) {
            if (_usageCache.find(shaderHandle) == _usageCache.end())
                continue;
            ++_usageCache[shaderHandle];
            _usagePathCache[shaderHandle].push_back(pipelinePath);
        }
    }

    for (const auto& [handle, paths] : _externalUsagePaths) {
        if (_usageCache.find(handle) == _usageCache.end())
            continue;
        for (const std::string& path : paths) {
            ++_usageCache[handle];
            _usagePathCache[handle].push_back(path);
        }
    }

    if (!_scene || !_scene->getRootPrim()) {
        _usageCacheDirty = false;
        return;
    }

    const auto addHandles = [](std::unordered_set<ResourceHandle>& used,
                               const auto& map, auto* key) {
        if (!key)
            return;
        const auto it = map.find(key);
        if (it == map.end())
            return;
        for (ResourceHandle handle : it->second)
            used.insert(handle);
    };

    _scene->getRootPrim()->traverse([&](Prim* prim) {
        if (!prim || prim->getType() == PrimType::Resource)
            return;

        std::unordered_set<ResourceHandle> usedByPrim;
        if (auto mesh = prim->getMeshComponent()) {
            const ResourceHandle directHandle = mesh->resourceHandle();
            if (directHandle != InvalidResourceHandle &&
                _usageCache.find(directHandle) != _usageCache.end())
                usedByPrim.insert(directHandle);
            if (auto meshData = mesh->meshData())
                addHandles(usedByPrim, meshHandles, meshData.get());
        }

        Material* material = prim->getMaterial();
        addHandles(usedByPrim, materialHandles, material);
        if (material) {
            for (const auto& [slot, handle] : material->textureResources) {
                if (textureSource(handle))
                    usedByPrim.insert(handle);
            }
            for (const auto& [slot, texture] :
                 SceneRenderBridge::materialTextures(*material))
                addHandles(usedByPrim, textureHandles, texture);
        }

        for (ResourceHandle used : usedByPrim) {
            ++_usageCache[used];
            _usagePathCache[used].push_back(prim->getPath());
        }
    });

    _usageCacheDirty = false;
}

void SceneResourceManager::discardImport(
    const std::vector<ResourceHandle>& handles) {
    // An observer may have reused a staged binding. Include inactive prims,
    // which are absent from the renderer's usage diagnostics.
    std::unordered_set<ResourceHandle> retired(handles.begin(), handles.end());
    const auto retain = [&](auto& visit, const Prim& prim) -> void {
        retired.erase(materialHandle(prim.getMaterial()));
        if (auto mesh = prim.getMeshComponent()) {
            retired.erase(mesh->resourceHandle());
            const auto it = _meshHandles.find(mesh->meshData().get());
            if (it != _meshHandles.end())
                retired.erase(it->second);
        }
        prim.forEachChild([&](const Prim& child) { visit(visit, child); });
    };
    if (_scene && _scene->getRootPrim())
        retain(retain, *_scene->getRootPrim());

    for (auto handle : retired) {
        auto* item = entry(handle);
        if (!item || _externalUsagePaths.count(handle))
            continue;
        if (item->mesh)
            _meshHandles.erase(item->mesh.get());
        else if (item->material)
            _materialHandles.erase(item->material);
        else
            continue;
        if (_scene && item->prim) {
            const auto path = item->prim->getPath();
            _scene->removePrim(path);
        }
        _entries.erase(handle);
    }
    invalidateUsageCache();
}

void SceneResourceManager::clear() {
    if (_scene) {
        std::vector<std::string> resourcePrimPaths;
        resourcePrimPaths.reserve(_entries.size());
        for (const auto& [handle, entry] : _entries) {
            (void)handle;
            if (entry.prim)
                resourcePrimPaths.push_back(entry.prim->getPath());
        }
        for (const std::string& path : resourcePrimPaths)
            _scene->removePrim(path);
    }
    _entries.clear();
    _meshHandles.clear();
    _materialHandles.clear();
    _textureHandles.clear();
    _usageCache.clear();
    _usagePathCache.clear();
    _externalUsagePaths.clear();
    invalidateUsageCache();
    // Retired handles must not resolve to new resources in live render adapters.
}

Prim* SceneResourceManager::ensureResourcePrim(const Entry& entry) {
    if (!_scene)
        return nullptr;

    const std::string name =
        entry.name.empty() ? resourceTypeLabel(entry.type) : entry.name;
    const std::string path =
        std::string(kResourceRootPath) + "/" + folderForType(entry.type) + "/" +
        safeSegment(name) + "_" + std::to_string(entry.handle);
    Prim* prim = _scene->definePrim(path, PrimType::Resource);
    if (!prim)
        return nullptr;
    if (Prim* root = _scene->getPrimAtPath(kResourceRootPath))
        root->setManipulationPolicy(ManipulationPolicy::Disabled);
    if (Prim* folder = _scene->getPrimAtPath(std::string(kResourceRootPath) +
                                             "/" + folderForType(entry.type)))
        folder->setManipulationPolicy(ManipulationPolicy::Disabled);
    prim->setManipulationPolicy(ManipulationPolicy::Disabled);

    auto component = prim->getResourceComponent();
    if (!component)
        component = prim->addResourceComponent();
    component->setHandle(entry.handle);
    component->setType(entry.type);
    component->setDisplayName(name);
    component->setUri(entry.uri);

    // Resource prims are editor-visible metadata mirrors only. The manager
    // entry owns the resource payload; renderable prims bind mesh geometry
    // directly through MeshComponent and keep this handle as resource identity.
    return prim;
}

const char* SceneResourceManager::folderForType(ResourceType type) {
    switch (type) {
    case ResourceType::Mesh:
        return "Meshes";
    case ResourceType::Material:
        return "Materials";
    case ResourceType::Texture:
        return "Textures";
    case ResourceType::ShaderSource:
        return "ShaderSources";
    case ResourceType::Pipeline:
        return "Pipelines";
    case ResourceType::Unknown:
        return "Unknown";
    }
    return "Unknown";
}

std::string SceneResourceManager::safeSegment(const std::string& value) {
    std::string result;
    result.reserve(value.size());
    for (unsigned char ch : value) {
        if (std::isalnum(ch) || ch == '_' || ch == '-' || ch == '.')
            result.push_back(static_cast<char>(ch));
        else
            result.push_back('_');
    }
    if (result.empty())
        result = "Resource";
    return result;
}

} // namespace Scene
} // namespace KE
