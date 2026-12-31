#include "scene_input.hpp"
#include "scene_reader.hpp"
#include "animation/skinning.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_system.hpp"
#include "engine/graphics/renderer/light.hpp"
#include <cmath>
#include <cstring>
#include <set>
#include <stdexcept>

namespace KE::Web {
namespace {

Scene::RenderLightSource readLight(Reader& reader) {
    Scene::RenderLightSource source;
    const auto type = reader.u32();
    source.world = reader.matrix();
    const auto color = reader.vec3();
    const float intensity = reader.number();
    if (type == 0) {
        Scene::DirectionalLight light;
        light.color = color;
        light.intensity = intensity;
        light.direction = reader.vec3();
        light.ambient = reader.vec3();
        source.light = light;
    } else if (type == 1) {
        Scene::PointLight light;
        light.color = color;
        light.intensity = intensity;
        light.position = reader.vec3();
        light.range = reader.number();
        source.light = light;
    } else if (type == 2) {
        Scene::SpotLight light;
        light.color = color;
        light.intensity = intensity;
        light.position = reader.vec3();
        light.direction = reader.vec3();
        light.range = reader.number();
        light.innerConeAngle = reader.number();
        light.outerConeAngle = reader.number();
        source.light = light;
    } else if (type == 3 || type == 4) {
        Scene::LightEmission emission;
        emission.color = color;
        emission.intensity = intensity;
        emission.exposure = reader.number();
        emission.normalize = reader.u32() != 0;
        emission.enableColorTemperature = reader.u32() != 0;
        emission.colorTemperature = reader.number();
        emission.diffuse = reader.number();
        emission.specular = reader.number();
        if (type == 3) {
            Scene::RectLight light;
            static_cast<Scene::LightEmission&>(light) = emission;
            light.width = reader.number();
            light.height = reader.number();
            source.light = light;
        } else {
            Scene::DomeLight light;
            static_cast<Scene::LightEmission&>(light) = emission;
            source.light = light;
        }
    } else {
        throw std::invalid_argument("Unsupported scene light kind");
    }
    return source;
}
} // namespace

void SceneInput::clear(RenderBackend* backend) {
    if (backend)
        for (const auto& [id, live] : _liveBatches)
            backend->removeSceneBatch(live->handle);
    _liveBatches.clear();
    _batches.clear();
    _skins.clear();
    _objects.clear();
    _textures.clear();
    _meshes.clear();
    _editor.reset();
    _handles.clear();
    _nextHandle = 1;
    _lighting = {};
    _sequence = 0;
    _sceneEpoch = ++_revision;
    _selection = {};
}

void SceneInput::apply(Renderer& renderer, RenderBackend& backend,
                       const uint8_t* data, size_t size) {
    Reader reader(data, size);
    const auto [version, full, hasLights, sequence, baseline] =
        readPacketHeader(reader);
    if ((full && baseline != 0) ||
        (!full && (baseline != _sequence || !baseline || sequence <= baseline)))
        throw std::invalid_argument(
            "Scene packet baseline does not match the applied state");
    const auto meshCount = reader.u32(), textureCount = reader.u32();
    const auto objectCount = reader.u32(), removedCount = reader.u32();
    const auto lightCount = reader.u32();
    const auto background = reader.vec4();
    const float exposure = reader.number();
    const auto skinCount = version == 2 ? reader.u32() : 0;
    const auto batchCount = version == 2 ? reader.u32() : 0;
    const auto removedBatchCount = version == 2 ? reader.u32() : 0;
    const auto geometryCount = version == 2 ? reader.u32() : 0;
    if (exposure < 0 || (!hasLights && (full || lightCount)))
        throw std::invalid_argument("Invalid scene settings or lighting flags");

    // Parse into owned candidate state before changing the live renderer.
    auto meshes = full ? decltype(_meshes){} : _meshes;
    auto textures = full ? decltype(_textures){} : _textures;
    auto objects = full ? decltype(_objects){} : _objects;
    auto lighting = full ? Scene::RenderLightData{} : _lighting;
    auto skins = full ? decltype(_skins){} : _skins;
    auto batches = full ? decltype(_batches){} : _batches;
    auto handles = full ? decltype(_handles){} : _handles;
    auto nextHandle = full ? Scene::ResourceHandle(1) : _nextHandle;
    auto localHandle = [&](uint64_t id) {
        auto found = handles.find(id);
        if (found != handles.end())
            return found->second;
        if (!nextHandle)
            throw std::overflow_error("Scene resource handles exhausted");
        return handles.emplace(id, nextHandle++).first->second;
    };

    // Definitions precede references, including resources shared by batches.
    for (uint32_t i = 0; i < meshCount; ++i) {
        const auto id = reader.id();
        if (meshes.count(id))
            throw std::invalid_argument("Duplicate scene mesh");
        meshes.emplace(id, reader.mesh());
        localHandle(id);
    }
    for (uint32_t i = 0; i < textureCount; ++i) {
        const auto id = reader.id();
        auto texture = std::make_shared<Scene::TextureSourceResource>();
        const auto width = reader.u32(), height = reader.u32(),
                   channels = reader.u32();
        const auto options = reader.u32();
        const auto wrapU = reader.u32(), wrapV = reader.u32();
        const auto minFilter = reader.u32(), magFilter = reader.u32();
        if (!width || !height || width > 8192 || height > 8192 ||
            (channels != 3 && channels != 4) || options & ~3u || wrapU > 2 ||
            wrapV > 2 || minFilter > 2 || magFilter > 1 || textures.count(id))
            throw std::invalid_argument("Invalid or duplicate scene texture");
        texture->width = width;
        texture->height = height;
        texture->channels = channels;
        texture->srgb = options & 1;
        texture->flip = options & 2;
        texture->sampler.wrapU = static_cast<Backend::TextureWrap>(wrapU);
        texture->sampler.wrapV = static_cast<Backend::TextureWrap>(wrapV);
        texture->sampler.minFilter =
            static_cast<Backend::TextureFilter>(minFilter);
        texture->sampler.magFilter =
            static_cast<Backend::TextureFilter>(magFilter);
        texture->pixels = reader.bytes(size_t(width) * height * channels);
        textures.emplace(id, std::move(texture));
        localHandle(id);
    }

    // Static objects and dynamic batches share the same KSCN object prefix.
    auto readObject = [&]() {
        constexpr uint32_t visible = 1u << 0, pickable = 1u << 1;
        constexpr uint32_t doubleSided = 1u << 2, castsShadow = 1u << 3;
        Scene::RenderObjectSource object;
        object.id = reader.id();
        const auto meshId = reader.id();
        object.materialResource = localHandle(reader.id());
        const auto textureId = reader.u64();
        const auto state = reader.u32();
        if (state & ~(visible | pickable | doubleSided | castsShadow) ||
            !meshes.count(meshId) || (textureId && !textures.count(textureId)))
            throw std::invalid_argument(
                "Scene object references invalid resources or identity");
        object.mesh = {meshes.at(meshId), handles.at(meshId)};
        object.visible = state & visible;
        object.pickable = state & pickable;
        object.doubleSided = state & doubleSided;
        object.castsShadow = state & castsShadow;
        object.world = reader.matrix();
        object.color = reader.vec4();
        object.material.shadingModel = MaterialShadingModel::PBR;
        object.material.baseColor = reader.vec4();
        object.material.metallic = reader.number();
        object.material.roughness = reader.number();
        object.material.emissiveColor = reader.vec3();
        object.material.emissiveStrength = 1;
        object.path = reader.string();
        if (textureId)
            object.textures["base_color_texture"] = {handles.at(textureId),
                                                     textures.at(textureId)};
        if (object.color.a != 1 || object.material.baseColor.a != 1)
            throw std::invalid_argument(
                "Scene input currently requires opaque PBR");
        return object;
    };

    // An object delta may leave its previous deformation unchanged.
    std::set<uint64_t> changed;
    for (uint32_t i = 0; i < objectCount; ++i) {
        auto object = readObject();
        if (!changed.insert(object.id).second)
            throw std::invalid_argument("Duplicate scene object");
        auto previous = objects.find(object.id);
        if (previous != objects.end())
            object.geometry = previous->second.geometry;
        objects[object.id] = std::move(object);
    }
    for (uint32_t i = 0; i < removedCount; ++i) {
        const auto id = reader.id();
        if (!changed.insert(id).second)
            throw std::invalid_argument(
                "Scene packet both changes and removes an object");
        objects.erase(id);
    }
    if (hasLights) {
        lighting = {};
        lighting.authored = true;
        for (uint32_t i = 0; i < lightCount; ++i)
            lighting.lights.push_back(readLight(reader));
    }

    // Validate skin sources before batches reference their bone palettes.
    for (uint32_t i = 0; i < skinCount; ++i) {
        const auto id = reader.id();
        auto skin = std::make_shared<Skin>();
        skin->meshId = reader.id();
        skin->boneCount = reader.u32();
        const auto vertices = reader.u32();
        if (skins.count(id) || !meshes.count(skin->meshId) ||
            !skin->boneCount || skin->boneCount > Scene::MaxSkinningBones ||
            vertices != meshes.at(skin->meshId)->vertices.size() ||
            vertices > reader.remaining() / 32)
            throw std::invalid_argument(
                "Invalid skin source dimensions or identity");
        skin->source.mesh = *meshes.at(skin->meshId);
        skin->source.inverseBindMatrices.resize(skin->boneCount, glm::mat4(1));
        skin->source.boneIndices.resize(vertices);
        skin->source.boneWeights.resize(vertices);
        for (auto& indices : skin->source.boneIndices)
            for (int slot = 0; slot < 4; ++slot) {
                const auto index = reader.u32();
                if (index != UINT32_MAX && index >= skin->boneCount)
                    throw std::invalid_argument(
                        "Skin index exceeds bone palette");
                indices[slot] = index == UINT32_MAX ? -1 : int(index);
            }
        for (auto& weights : skin->source.boneWeights) {
            weights = reader.vec4();
            for (int slot = 0; slot < 4; ++slot)
                if (weights[slot] < 0)
                    throw std::invalid_argument("Negative skin weight");
        }
        skins.emplace(id, std::move(skin));
    }

    std::set<uint64_t> changedBatches;
    for (uint32_t i = 0; i < batchCount; ++i) {
        auto batch = std::make_shared<Batch>();
        batch->object = readObject();
        const auto id = batch->object.id;
        if (!changedBatches.insert(id).second)
            throw std::invalid_argument("Duplicate scene batch");
        batch->skinId = reader.u64();
        const auto count = reader.u32(), colorCount = reader.u32();
        const auto jointCount = reader.u32(), ownerCount = reader.u32();
        if (count > reader.remaining() / 64 ||
            colorCount > reader.remaining() / 16 ||
            jointCount > Scene::MaxSkinningBones ||
            ownerCount > reader.remaining() / 8 ||
            (colorCount != 0 && colorCount != 1 && colorCount != count))
            throw std::invalid_argument("Invalid batch array dimensions");
        reader.require(size_t(count) * 64 + size_t(colorCount) * 16 +
                       size_t(jointCount) * 64 + size_t(ownerCount) * 8);
        if (batch->skinId) {
            if (!skins.count(batch->skinId))
                throw std::invalid_argument("Missing skin source");
            batch->skin = skins.at(batch->skinId);
            if (handles.at(batch->skin->meshId) !=
                    batch->object.mesh.resource ||
                jointCount != batch->skin->boneCount || ownerCount != count)
                throw std::invalid_argument(
                    "Skin batch does not match its source or owners");
        } else if (jointCount) {
            throw std::invalid_argument(
                "External batch cannot contain skin matrices");
        }
        batch->transforms.resize(count);
        for (auto& value : batch->transforms)
            value = reader.matrix();
        batch->colors.resize(colorCount);
        for (auto& value : batch->colors) {
            value = reader.vec4();
            if (value.a != 1)
                throw std::invalid_argument(
                    "Batch requires opaque instance colors");
        }
        batch->joints.resize(jointCount);
        for (auto& value : batch->joints)
            value = reader.matrix();
        batch->owners.resize(ownerCount);
        for (auto& id : batch->owners)
            id = reader.id();
        auto previous = batches.find(id);
        if (previous != batches.end())
            batch->object.geometry = previous->second->object.geometry;
        batches[id] = std::move(batch);
    }
    for (uint32_t i = 0; i < removedBatchCount; ++i) {
        const auto id = reader.id();
        if (!changedBatches.insert(id).second)
            throw std::invalid_argument(
                "Scene packet both changes and removes a batch");
        batches.erase(id);
    }

    // Geometry has its own delta stream. Copy a shared batch before changing
    // it.
    std::set<std::pair<uint32_t, uint64_t>> changedGeometry;
    for (uint32_t i = 0; i < geometryCount; ++i) {
        const auto kind = reader.u32();
        const auto id = reader.id();
        const auto vertices = reader.u32(), normals = reader.u32();
        if (kind > 1 || !changedGeometry.emplace(kind, id).second ||
            (kind ? !batches.count(id) : !objects.count(id)))
            throw std::invalid_argument("Invalid geometry owner");
        Scene::RenderObjectSource* object;
        if (kind) {
            auto copy = std::make_shared<Batch>(*batches.at(id));
            batches[id] = copy;
            object = &copy->object;
        } else {
            object = &objects.at(id);
        }
        if ((!vertices && normals) || (normals && normals != vertices) ||
            (vertices && vertices != object->mesh.mesh->vertices.size()) ||
            vertices > reader.remaining() / 12 ||
            normals > reader.remaining() / 12)
            throw std::invalid_argument(
                "Geometry must match the source vertex count");
        reader.require(size_t(vertices) * 12 + size_t(normals) * 12);
        object->geometry.reset();
        if (vertices) {
            auto geometry = std::make_shared<Scene::RenderGeometryData>();
            geometry->positions.resize(vertices);
            for (auto& value : geometry->positions)
                value = reader.vec3();
            geometry->normals.resize(normals);
            for (auto& value : geometry->normals)
                value = reader.vec3();
            object->geometry = std::move(geometry);
        }
    }
    if (reader.remaining())
        throw std::invalid_argument("Trailing scene packet data");

    // Validate the renderer's light limit before a full snapshot clears old
    // resources.
    size_t rectangleCount = 0;
    for (const auto& source : lighting.lights)
        rectangleCount +=
            std::holds_alternative<Scene::RectLight>(source.light);
    if (rectangleCount > MaxRectLights)
        throw std::invalid_argument(
            "Scene input supports at most 16 visible RectLights");

    Scene::RenderSceneFrame scene;
    scene.lighting = lighting;
    scene.objects.reserve(objects.size());
    std::set<Scene::ResourceHandle> liveHandles;
    auto retain = [&](const Scene::RenderObjectSource& object) {
        if (object.geometry && object.geometry->positions.size() !=
                                   object.mesh.mesh->vertices.size())
            throw std::invalid_argument("Geometry no longer matches its mesh");
        liveHandles.insert(object.mesh.resource);
        liveHandles.insert(object.materialResource);
        for (const auto& [slot, texture] : object.textures)
            liveHandles.insert(texture.first);
    };
    for (const auto& [id, object] : objects) {
        scene.objects.push_back(object);
        retain(object);
    }
    std::set<uint64_t> liveSkins;
    for (const auto& [id, batch] : batches) {
        retain(batch->object);
        if (batch->skinId)
            liveSkins.insert(batch->skinId);
    }

    // Only a full snapshot invalidates outstanding picks. Deltas still refresh
    // the UI.
    ++_revision;
    if (full) {
        _sceneEpoch = _revision;
        _editor.reset();
        _selection = {};
        for (const auto& [id, live] : _liveBatches)
            backend.removeSceneBatch(live->handle);
        _liveBatches.clear();
        renderer.syncScene({});
    }
    renderer.syncScene(scene);
    for (auto it = _liveBatches.begin(); it != _liveBatches.end();) {
        const auto found = batches.find(it->first);
        const auto& old = it->second->applied;
        if (found == batches.end() || !old ||
            old->object.mesh.mesh != found->second->object.mesh.mesh ||
            old->skin != found->second->skin) {
            backend.removeSceneBatch(it->second->handle);
            it = _liveBatches.erase(it);
        } else
            ++it;
    }
    for (const auto& [id, batch] : batches)
        syncBatch(backend, id, batch);
    renderer.setBackgroundColor(background);
    renderer.setExposure(exposure);

    // Release definitions only after both the scene and the batches have
    // switched.
    for (auto it = meshes.begin(); it != meshes.end();)
        if (!liveHandles.count(handles.at(it->first)))
            it = meshes.erase(it);
        else
            ++it;
    for (auto it = textures.begin(); it != textures.end();)
        if (!liveHandles.count(handles.at(it->first)))
            it = textures.erase(it);
        else
            ++it;
    for (auto it = handles.begin(); it != handles.end();)
        if (!liveHandles.count(it->second))
            it = handles.erase(it);
        else
            ++it;
    for (auto it = skins.begin(); it != skins.end();)
        if (!liveSkins.count(it->first))
            it = skins.erase(it);
        else
            ++it;

    _meshes = std::move(meshes);
    _textures = std::move(textures);
    _objects = std::move(objects);
    _lighting = std::move(lighting);
    _handles = std::move(handles);
    _nextHandle = nextHandle;
    _skins = std::move(skins);
    _batches = std::move(batches);
    _sequence = sequence;
    _localDirty = !_visibilityEdits.empty() || !_transformEdits.empty() ||
                  !_materialEdits.empty() || !_lightEdits.empty() ||
                  !_renderEdits.empty();
}

void SceneInput::loadDemo(Renderer& renderer, RenderBackend& backend) {
    auto editor = std::make_unique<SceneEditor>();
    editor->demo();
    auto frame = editor->assets.collect();
    loadEditor(renderer, backend, std::move(editor), frame);
}

void SceneInput::loadEditor(Renderer& renderer, RenderBackend& backend,
                            std::unique_ptr<SceneEditor> editor,
                            const Scene::RenderSceneFrame& frame) {
    loadLocal(renderer, backend, frame);
    _editor = std::move(editor);
    _editor->dirty = false;
}

void SceneInput::loadLocal(Renderer& renderer, RenderBackend& backend,
                           const Scene::RenderSceneFrame& scene) {
    clear(&backend);
    // Each import owns a new resource identity domain starting at handle one.
    renderer.syncScene({});
    resetEdits();
    _lighting = scene.lighting;
    for (const auto& object : scene.objects)
        _objects.emplace(object.id, object);
    renderer.syncScene(scene);
    _localDirty = false;
}

void SceneInput::LiveBatch::updateInstances(const Batch& batch, bool visible) {
    if (!visible) {
        instances.ids.clear();
        instances.pickable.clear();
        instances.transforms.clear();
        instances.colors.clear();
        return;
    }

    instances.ids = batch.owners;
    instances.pickable.assign(instances.ids.size(), batch.object.pickable);

    // ExternalBuffer transforms and colors are uploaded directly by syncBatch.
    if (!batch.skin)
        return;
    instances.transforms = batch.transforms;
    if (batch.colors.size() == instances.transforms.size()) {
        instances.colors = batch.colors;
    } else {
        // Missing colors use white. A single color applies to all owners.
        instances.colors.assign(instances.transforms.size(),
                                batch.colors.empty() ? glm::vec4(1)
                                                     : batch.colors.front());
    }
}

void SceneInput::syncBatch(RenderBackend& backend, uint64_t id,
                           const std::shared_ptr<const Batch>& batch) {
    auto& entry = _liveBatches[id];
    if (!entry)
        entry = std::make_unique<LiveBatch>();
    auto& live = *entry;
    if (live.applied == batch)
        return;
    const auto& object = batch->object;
    live.material = {object.material, object.materialResource, object.textures};
    live.updateInstances(*batch, object.visible);
    if (live.handle == InvalidHandle) {
        live.handle = backend.registerSceneBatch(
            object.mesh, live.material, live.instances,
            batch->skin ? TransformSource::SceneGraph
                        : TransformSource::ExternalBuffer,
            batch->skin ? &batch->skin->source : nullptr);
        if (live.handle == InvalidHandle)
            throw std::runtime_error("Could not register browser batch");
    }
    backend.setSceneBatchState(
        live.handle,
        {object.doubleSided, object.castsShadow, AlphaMode::Opaque, 0.5f});
    if (batch->skin)
        backend.updateRenderableSkinningMatrices(live.handle, batch->joints);
    else
        backend.updateRenderableTransforms(live.handle, batch->transforms,
                                           &batch->colors);
    if ((!live.applied && object.geometry) ||
        (live.applied && object.geometry != live.applied->object.geometry))
        backend.updateRenderableGeometry(
            live.handle,
            object.geometry ? object.geometry->positions
                            : object.mesh.mesh->vertices,
            object.geometry ? object.geometry->normals
                            : object.mesh.mesh->normals);
    live.applied = batch;
}

// The static snapshot interface accepts PBR only. Use native scene batches
// for the same common and checkerboard materials as the desktop App.
void SceneInput::loadNativeBatches(Renderer& renderer, RenderBackend& backend,
                                   Scene::RenderSceneFrame scene) {
    auto objects = std::move(scene.objects);
    scene.objects.clear();
    loadLocal(renderer, backend, scene);
    for (auto& object : objects) {
        auto batch = std::make_shared<Batch>();
        batch->owners = {object.id};
        batch->transforms = {object.world};
        batch->colors = {object.color};
        batch->object = std::move(object);
        const auto id = batch->object.id;
        _batches.emplace(id, batch);
        syncBatch(backend, id, batch);
    }
}

void SceneInput::updateNativeBatches(RenderBackend& backend,
                                     const Scene::RenderSceneFrame& scene) {
    for (const auto& object : scene.objects) {
        auto& batch = *_liveBatches.at(object.id);
        batch.material.values = object.material;
        backend.updateRenderableTransforms(batch.handle, {object.world},
                                           &batch.applied->colors);
    }
}

void SceneInput::loadCharacter(
    Renderer& renderer, RenderBackend& backend, Scene::RenderSceneFrame frame,
    std::map<std::string, Scene::SkinnedMeshData> skins) {
    // Each animated mesh uses the same GPU batch path as streamed skins.
    // Keep any rigid accessories in the ordinary scene registration.
    std::map<uint64_t, std::shared_ptr<const Batch>> batches;
    for (auto& object : frame.objects) {
        auto it = skins.find(object.path);
        if (it == skins.end())
            continue;
        auto skin = std::make_shared<Skin>();
        skin->source = std::move(it->second);
        skin->source.mesh = *object.mesh.mesh;
        skin->boneCount = skin->source.inverseBindMatrices.size();
        auto batch = std::make_shared<Batch>();
        batch->object = object;
        batch->owners = {object.id};
        batch->transforms = {object.world};
        batch->joints.assign(skin->boneCount, glm::mat4(1));
        batch->skin = std::move(skin);
        batches.emplace(object.id, std::move(batch));
    }
    frame.objects.erase(std::remove_if(frame.objects.begin(),
                                       frame.objects.end(),
                                       [&](const auto& object) {
                                           return skins.count(object.path);
                                       }),
                        frame.objects.end());
    loadLocal(renderer, backend, frame);
    _batches = std::move(batches);
    for (const auto& [id, batch] : _batches)
        syncBatch(backend, id, batch);
}

void SceneInput::updatePose(RenderBackend& backend,
                            const std::vector<glm::mat4>& globals) {
    for (const auto& [id, live] : _liveBatches) {
        const auto& source = live->applied->skin->source;
        Animation::Skinning::computeSkinningMatricesInto(
            source.boneNodeIndices, source.inverseBindMatrices, globals,
            _palette);
        backend.updateRenderableSkinningMatrices(live->handle, _palette);
    }
}

void SceneInput::updateSimulation(Scene::RenderSceneFrame frame) {
    // A simulation can add bodies between resets. Replacing a world goes
    // through loadLocal so old picks and resource identities cannot survive.
    for (auto& object : frame.objects)
        _objects[object.id] = std::move(object);
    _lighting = std::move(frame.lighting);
    _localDirty = true;
}

SceneInput::PickContext SceneInput::capturePick() const {
    PickContext result;
    result.epoch = _sceneEpoch;
    if (_editor)
        result.structureVersion =
            _editor->assets.scene.getRootPrim()->structureVersion();
    for (const auto& [id, live] : _liveBatches)
        result.batches.emplace(live->handle, id);
    return result;
}

bool SceneInput::isCurrentPick(const PickContext& context) const {
    return context.epoch == _sceneEpoch &&
           (!_editor ||
            context.structureVersion ==
                _editor->assets.scene.getRootPrim()->structureVersion());
}

void SceneInput::select(Selection value) {
    if (value.path.empty()) {
        _selection = std::move(value);
        return;
    }
    for (const auto& [id, object] : _objects) {
        if (object.path != value.path)
            continue;
        value.batch = 0;
        value.owner = id;
        break;
    }
    _selection = std::move(value);
}

SceneInput::Selection
SceneInput::resolvePick(const RenderPickHit& hit,
                        const PickContext& context) const {
    if (!hit.hit)
        return {};
    const auto batch = context.batches.find(hit.handle);
    if (batch == context.batches.end()) {
        const auto object = _objects.find(hit.sceneInstanceId);
        return object == _objects.end() ? Selection{}
                                        : Selection{object->second.path};
    }
    if (!_batches.count(batch->second))
        return {};
    return {{}, batch->second, hit.sceneInstanceId, hit.instanceIndex};
}

RayPickResult SceneInput::selection(RenderBackend& backend) const {
    RayPickResult result;
    if (!_selection.batch) {
        const auto found = _objects.find(_selection.owner);
        if (found == _objects.end() || found->second.path != _selection.path)
            return {};
        const auto& object = found->second;
        if (!(_editor ? object.visible : localVisibility(object)))
            return {};
        static_cast<RenderPickHit&>(result) =
            static_cast<NativeRenderSystem&>(backend).sceneObjectSelection(
                found->first);
        return result;
    }
    const auto found = _liveBatches.find(_selection.batch);
    if (found == _liveBatches.end())
        return {};
    const auto& live = *found->second;
    const auto& batch = *live.applied;
    if (!localVisibility(batch.object))
        return {};
    int index = _selection.instance;
    if (batch.skin) {
        const auto owner = std::find(batch.owners.begin(), batch.owners.end(),
                                     _selection.owner);
        if (owner == batch.owners.end())
            return {};
        index = int(owner - batch.owners.begin());
    }
    if (index < 0 || size_t(index) >= batch.transforms.size())
        return {};
    result.hit = true;
    result.handle = live.handle;
    result.instanceIndex = index;
    result.sceneInstanceId = batch.skin ? _selection.owner : 0;
    result.transformSource = batch.skin ? TransformSource::SceneGraph
                                        : TransformSource::ExternalBuffer;
    return result;
}

uint64_t SceneInput::materialIdentity(Scene::ResourceHandle handle) const {
    for (const auto& [id, local] : _handles)
        if (local == handle)
            return id;
    return handle;
}

bool SceneInput::localVisibility(
    const Scene::RenderObjectSource& source) const {
    const auto found = _visibilityEdits.find(source.path);
    return found == _visibilityEdits.end() ? source.visible : found->second;
}

const glm::mat4&
SceneInput::localWorld(const Scene::RenderObjectSource& source) const {
    const auto found = _transformEdits.find(source.path);
    return found == _transformEdits.end() ? source.world : found->second;
}

SceneInput::RenderEdit
SceneInput::localRenderState(const Scene::RenderObjectSource& source) const {
    const auto found = _renderEdits.find(source.path);
    return found == _renderEdits.end()
               ? RenderEdit{source.doubleSided, source.castsShadow}
               : found->second;
}

const Scene::RenderMaterialData&
SceneInput::localMaterial(const Scene::RenderObjectSource& source) const {
    if (!_materialEdits.empty()) {
        const auto found =
            _materialEdits.find(materialIdentity(source.materialResource));
        if (found != _materialEdits.end())
            return found->second;
    }
    return source.material;
}

std::optional<SceneInput::MeshInfo> SceneInput::selectedMesh() const {
    if (_selection.path.empty())
        return std::nullopt;
    const Scene::RenderObjectSource* source;
    size_t bones = 0;
    if (_selection.batch) {
        auto found = _batches.find(_selection.batch);
        if (found == _batches.end())
            return std::nullopt;
        const auto& batch = *found->second;
        source = &batch.object;
        if (batch.skin)
            bones = batch.skin->boneCount;
    } else {
        auto found = _objects.find(_selection.owner);
        if (found == _objects.end())
            return std::nullopt;
        source = &found->second;
    }
    if (source->path != _selection.path)
        return std::nullopt;
    const auto state = localRenderState(*source);
    const auto& mesh = *source->mesh.mesh;
    return MeshInfo{localMaterial(*source),  mesh.vertices.size(),
                    mesh.indices.size() / 3, bones,
                    state.doubleSided,       state.castsShadow};
}

void SceneInput::editVisibility(const std::string& path, bool visible) {
    if (_editor) {
        if (auto* prim = _editor->find(path))
            _editor->edit(*prim).setVisible(visible);
        return;
    }
    _visibilityEdits[path] = visible;
    _localDirty = true;
}
void SceneInput::editRenderState(const std::string& path, bool doubleSided,
                                 bool castsShadow) {
    if (_editor) {
        if (auto* prim = _editor->find(path)) {
            auto render = _editor->edit(*prim).getRenderComponent();
            render->setDoubleSided(doubleSided);
            render->setCastsShadow(castsShadow);
        }
        return;
    }
    _renderEdits[path] = {doubleSided, castsShadow};
    _localDirty = true;
}
void SceneInput::editTransform(const std::string& path,
                               const glm::mat4& world) {
    if (_editor) {
        if (auto* prim = _editor->find(path)) {
            auto* parent = prim->getParent();
            if (parent && std::abs(glm::determinant(
                              parent->computeWorldMatrix())) > 1e-8f)
                _editor->edit(*prim).setWorldMatrix(world);
        }
        return;
    }
    _transformEdits[path] = world;
    _localDirty = true;
}
void SceneInput::editMaterial(const std::string& path,
                              const Scene::RenderMaterialData& material) {
    if (_editor) {
        if (auto* prim = _editor->find(path))
            _editor->material(*prim, material);
        return;
    }
    for (const auto& [id, object] : _objects)
        if (object.path == path)
            _materialEdits[materialIdentity(object.materialResource)] =
                material;
    for (const auto& [id, batch] : _batches)
        if (batch->object.path == path)
            _materialEdits[materialIdentity(batch->object.materialResource)] =
                material;
    _localDirty = true;
}
Scene::RenderLightData SceneInput::localLights() const {
    auto lights = _lighting;
    for (const auto& [index, values] : _lightEdits) {
        if (index >= lights.lights.size())
            continue;
        std::visit(
            [color = values.first, intensity = values.second](auto& light) {
                light.color = color;
                light.intensity = intensity;
            },
            lights.lights[index].light);
    }
    return lights;
}
void SceneInput::editLight(size_t index, glm::vec3 color, float intensity) {
    if (index >= _lighting.lights.size())
        throw std::out_of_range("Light is unavailable");
    if (_editor) {
        if (auto* prim = _editor->find(_lighting.lights[index].path))
            SceneEditor::setEmission(_editor->edit(*prim), {color, intensity});
        return;
    }
    _lightEdits[index] = {color, intensity};
    _localDirty = true;
}
void SceneInput::resetEdits() {
    if (_editor)
        _editor->reset();
    _renderEdits.clear();
    _visibilityEdits.clear();
    _transformEdits.clear();
    _materialEdits.clear();
    _lightEdits.clear();
    _localDirty = true;
}
void SceneInput::refreshLocal(Renderer& renderer) {
    if (_editor) {
        if (!_editor->dirty)
            return;
        auto frame = _editor->assets.collect();
        renderer.syncScene(frame);
        _objects.clear();
        // A reparent can change object IDs. Rebind during collection instead
        // of copying the selected path and scanning the finished map again.
        _selection.owner = 0;
        for (auto& object : frame.objects) {
            if (object.path == _selection.path)
                _selection.owner = object.id;
            _objects.emplace(object.id, std::move(object));
        }
        _lighting = std::move(frame.lighting);
        _editor->dirty = false;
        ++_revision;
        return;
    }
    if (!_localDirty)
        return;
    Scene::RenderSceneFrame frame;
    frame.lighting = localLights();
    frame.objects.reserve(_objects.size());
    for (const auto& [id, source] : _objects) {
        auto& object = frame.objects.emplace_back(source);
        object.visible = localVisibility(source);
        object.world = localWorld(source);
        object.material = localMaterial(source);
        const auto state = localRenderState(source);
        object.doubleSided = state.doubleSided;
        object.castsShadow = state.castsShadow;
    }
    renderer.syncScene(frame);
    for (auto& [id, live] : _liveBatches) {
        const auto& batch = *live->applied;
        live->material.values = localMaterial(batch.object);
        live->updateInstances(batch, localVisibility(batch.object));
    }
    _localDirty = false;
    ++_revision;
}

} // namespace KE::Web
