#include "rasterizer.hpp"
#include "camera_tiles.hpp"
#include <stdexcept>
#include "engine/graphics/backend/base/graphics_device.hpp"
#include "engine/graphics/material/material.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/native/prim.hpp"
#include "engine/scene/types/light_color.hpp"
#include "engine/scene/render/render_light_data.hpp"
#include "engine/scene/scene_backend.hpp"
#include "utils/asset_path.hpp"
#include "utils/types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <limits>
#include <memory>
#include <vector>

// Match the std140/WGSL frame layouts; upload each block in one write.
struct KE::Rasterizer::LightUniforms {
    glm::vec4 direction, color, ambient;
    std::array<glm::vec4, KE::MaxPointLights> pointPositionRange, pointColor;
    std::array<glm::vec4, KE::MaxSpotLights> spotPositionRange;
    std::array<glm::vec4, KE::MaxSpotLights> spotDirectionInner, spotColorOuter;
    glm::ivec4 counts;
    std::array<glm::vec4, KE::MaxRectLights> rectCenter, rectEdgeX, rectEdgeY;
    std::array<glm::vec4, KE::MaxRectLights> rectRadiance;
};

struct KE::Rasterizer::ShadowUniforms {
    std::array<glm::mat4, KE::Rasterizer::MaxShadowCascades> matrices;
    glm::vec4 splits, orthoHalfSizes, mapSizes, params, info;
};

namespace {

void appendAABBLines(const KE::Geometry::AABB& box,
                     std::vector<glm::vec3>& starts,
                     std::vector<glm::vec3>& ends,
                     std::vector<glm::vec4>& colors, const glm::vec4& color) {
    if (!box.isValid())
        return;

    const glm::vec3 mn = box.min;
    const glm::vec3 mx = box.max;
    const glm::vec3 corners[] = {
        {mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z}, {mx.x, mx.y, mn.z},
        {mn.x, mx.y, mn.z}, {mn.x, mn.y, mx.z}, {mx.x, mn.y, mx.z},
        {mx.x, mx.y, mx.z}, {mn.x, mx.y, mx.z},
    };
    constexpr int edges[][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
        {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7},
    };
    for (const auto& edge : edges) {
        starts.push_back(corners[edge[0]]);
        ends.push_back(corners[edge[1]]);
        colors.push_back(color);
    }
}

} // namespace

namespace KE {

void Rasterizer::setSceneLights(const Scene::RenderLightData& lighting) {
    DirectionalLight directional;
    directional.intensity = 0;
    directional.ambient = glm::vec3(0);
    bool hasDirectional = false;
    std::vector<PointLight> points;
    std::vector<SpotLight> spots;
    std::vector<RectLightInstance> rectangles;
    glm::vec3 domeRadiance(0.0f);
    for (const auto& source : lighting.lights) {
        if (const auto* light =
                std::get_if<Scene::DirectionalLight>(&source.light)) {
            if (!hasDirectional) {
                directional = evaluateWorldLight(*light, source.world);
                hasDirectional = true;
            }
        } else if (const auto* light =
                       std::get_if<Scene::PointLight>(&source.light)) {
            if (points.size() < MaxPointLights)
                points.push_back(evaluateWorldLight(*light, source.world));
        } else if (const auto* light =
                       std::get_if<Scene::SpotLight>(&source.light)) {
            if (spots.size() < MaxSpotLights)
                spots.push_back(evaluateWorldLight(*light, source.world));
        } else if (const auto* light =
                       std::get_if<Scene::RectLight>(&source.light)) {
            rectangles.push_back({*light, source.world});
        } else if (const auto* light =
                       std::get_if<Scene::DomeLight>(&source.light)) {
            domeRadiance += Scene::emittedRadiance(*light) * light->diffuse;
        }
    }
    // Validate the limited area-light array before replacing the other lights.
    setRectLights(std::move(rectangles));
    setLight(directional);
    setPointLights(std::move(points));
    setSpotLights(std::move(spots));
    setDomeRadiance(domeRadiance);
}

void Rasterizer::setRectLights(std::vector<RectLightInstance> lights) {
    if (lights.size() > MaxRectLights)
        throw std::runtime_error("Rasterizer supports at most 16 visible RectLights");
    _rectLights = std::move(lights);
}

Rasterizer::Rasterizer(Backend::GraphicsDevice* graphicsDevice) {
    _graphicsDevice = graphicsDevice;
    _forwardPass.initialize(_graphicsDevice);
    _shadowPass.initialize(_graphicsDevice);
    _skyboxPass.initialize(_graphicsDevice);
    _selectionMaskPass.initialize(_graphicsDevice);
    _pickingPass.initialize(_graphicsDevice);
    Backend::BufferDesc uniformDesc;
    uniformDesc.size = 2 * sizeof(glm::mat4);
    uniformDesc.usage =
        Backend::BufferUsage::Uniform | Backend::BufferUsage::CopyDst;
    uniformDesc.label = "camera_uniforms";
    _cameraUBO = _graphicsDevice->createBuffer(uniformDesc);
    uniformDesc.size = sizeof(LightUniforms);
    uniformDesc.label = "light_uniforms";
    _lightUBO = _graphicsDevice->createBuffer(uniformDesc);
    uniformDesc.size = sizeof(ShadowUniforms);
    uniformDesc.label = "shadow_uniforms";
    _shadowUBO = _graphicsDevice->createBuffer(uniformDesc);

    _shadowFbo = _graphicsDevice->createFramebuffer(
        {_shadowMapWH, _shadowMapWH, true, false, 0}); // depth-only, no MSAA
    for (size_t i = 0; i < _cascadeFbos.size(); ++i) {
        const int mapSize = _cascadeMapSizes[i];
        auto& fbo = _cascadeFbos[i];
        fbo = _graphicsDevice->createFramebuffer(
            {mapSize, mapSize, true, false, 0});
    }
    _selectionMaskPass.initializeResources(_cameraUBO.get(), _shaderLibrary);
    initShadowRhi();
    initForwardRhi();
    _debugRenderer.init(_graphicsDevice, _forwardPass.frameLayout(),
                        _forwardPass.frameBindGroup(), &_shaderLibrary);
    _skyboxPass.initializeResources(_forwardPass.frameLayout(), _shaderLibrary);
    _textRenderer.init(
        _graphicsDevice,
        FontAtlasData::loadAscii(KE::getAssetPath("fonts/godoFont/GodoM.ttf")),
        _forwardPass.frameLayout(), _forwardPass.frameBindGroup(),
        &_shaderLibrary);
    updateShadowUBO(0.0f);
}

// Prim-based (instanced)

void Rasterizer::registerPrimSource(Scene::Prim* prim, TransformSource source) {
    if (!prim)
        return;
    PrimSourceRegistrations& registrations = _primSourceRegistrations[prim];
    const bool sourceConflict = source == TransformSource::ExternalBuffer
                                    ? registrations.sceneGraph > 0
                                    : registrations.external > 0;
    if (sourceConflict) {
        const char* existingSource =
            registrations.external > 0 ? "ExternalBuffer" : "SceneGraph";
        const char* requestedSource = source == TransformSource::ExternalBuffer
                                          ? "ExternalBuffer"
                                          : "SceneGraph";
        throw std::runtime_error(
            "Prim '" + prim->getPath() + "' is already registered with " +
            existingSource + "; cannot also register it with " +
            requestedSource);
    }
    if (source == TransformSource::ExternalBuffer)
        ++registrations.external;
    else
        ++registrations.sceneGraph;
}

void Rasterizer::unregisterPrimSource(Scene::Prim* prim,
                                      TransformSource source) {
    auto it = _primSourceRegistrations.find(prim);
    if (it == _primSourceRegistrations.end())
        return;
    uint32_t& count = source == TransformSource::ExternalBuffer
                          ? it->second.external
                          : it->second.sceneGraph;
    if (count > 0)
        --count;
    if (it->second.external == 0 && it->second.sceneGraph == 0)
        _primSourceRegistrations.erase(it);
}

RenderableHandle
Rasterizer::addSkinnedRenderable(Material* material, Scene::Prim* prim,
                                 const Scene::SkinnedMeshData& skinnedMesh,
                                 TransformSource transformSource) {
    if (!prim)
        return InvalidHandle;
    const auto handle =
        registerMeshBatch(Scene::SceneRenderBridge::meshData(*prim), material,
                          transformSource, &skinnedMesh);
    if (handle == InvalidHandle)
        return handle;
    registerPrimSource(prim, transformSource);
    _handleTable[handle]->addPrim(prim);
    return handle;
}

RenderableHandle
Rasterizer::registerMeshBatch(const Scene::RenderMeshData& input,
                              Material* material,
                              TransformSource transformSource,
                              const Scene::SkinnedMeshData* skinnedMesh,
                              const Scene::RenderInstanceData* instances,
                              const SceneBatchState& state) {
    const auto& meshData = input.mesh;
    if (!material || !meshData || meshData->vertices.empty() ||
        meshData->indices.empty() ||
        (skinnedMesh && !skinnedMesh->hasValidVertexSkinning()))
        return InvalidHandle;

    // Common batches keep their instance source; direct static draws also
    // share matching policies. Skinned registrations retain independent poses.
    InstancerKey key{meshData.get(), material, transformSource, instances};
    auto it = _instancers.end();
    if (!skinnedMesh) {
        for (auto candidate = _instancers.lower_bound(key);
             candidate != _instancers.end(); ++candidate) {
            const auto& existing = candidate->first;
            if (existing.mesh != key.mesh || existing.material != key.material ||
                existing.transformSource != key.transformSource ||
                existing.instances != instances)
                break;
            const auto& batch = candidate->second;
            const SceneBatchState current{batch.isDoubleSided(),
                                           batch.castsShadow(), batch.alphaMode(),
                                           batch.alphaCutoff()};
            if (!batch.hasSkinning() &&
                (instances || transformSource == TransformSource::ExternalBuffer ||
                 current == state)) {
                it = candidate;
                key = existing;
                break;
            }
        }
    }
    if (it == _instancers.end()) {
        key.batchId = _nextBatchId++;
        auto [newIt, inserted] = _instancers.emplace(key, MeshInstancer{});
        try {
            Uploads::node_type upload;
            if (_sceneUploads && transformSource == TransformSource::SceneGraph)
                upload = _sceneUploads->extract(
                    UploadKey{meshData.get(), material, skinnedMesh});
            if (upload)
                newIt->second = std::move(upload.mapped());
            else if (skinnedMesh)
                newIt->second.init(_graphicsDevice, *skinnedMesh,
                                   transformSource, material);
            else
                newIt->second.init(_graphicsDevice, *meshData, transformSource,
                                   material);
            if (!skinnedMesh)
                _raycastMeshes.try_emplace(meshData.get(), meshData);
            newIt->second.setDoubleSided(state.doubleSided);
            newIt->second.setCastsShadow(state.castsShadow);
            newIt->second.setAlphaMode(state.alphaMode, state.alphaCutoff);
        } catch (...) {
            _instancers.erase(newIt);
            throw;
        }
        it = newIt;
    }
    auto hIt = _handleMap.find(key);
    if (hIt == _handleMap.end()) {
        RenderableHandle h;
        if (_freeHandles.empty()) {
            h = static_cast<RenderableHandle>(_handleTable.size());
            _handleTable.push_back(&it->second);
        } else {
            h = _freeHandles.back();
            _freeHandles.pop_back();
            _handleTable[h] = &it->second;
        }
        _handleMap[key] = h;
        return h;
    }
    return hIt->second;
}

RenderableHandle Rasterizer::addRenderable(Material* material,
                                           Scene::Prim* prim,
                                           TransformSource transformSource) {
    if (!prim)
        return InvalidHandle;
    const auto input = Scene::SceneRenderBridge::meshData(*prim);
    SceneBatchState state;
    if (auto component = prim->getRenderComponent())
        state = {component->isDoubleSided(), component->castsShadow(),
                 component->alphaMode(), component->alphaCutoff()};
    if (transformSource == TransformSource::SceneGraph) {
        for (const auto& [key, handle] : _handleMap) {
            auto* batch = _handleTable[handle];
            if (key.mesh != input.mesh.get() || key.material != material ||
                key.transformSource != transformSource ||
                !batch->hasGeometryUpdates())
                continue;
            const auto bridge = _sceneBridges.find(batch);
            if (bridge == _sceneBridges.end() || !bridge->second->contains(*prim))
                continue;
            const SceneBatchState current{batch->isDoubleSided(),
                                           batch->castsShadow(), batch->alphaMode(),
                                           batch->alphaCutoff()};
            if (state != current && bridge->second->size() > 1)
                throw std::runtime_error(
                    "cannot split render policies of a shared dynamic geometry batch");
            batch->setDoubleSided(state.doubleSided);
            batch->setCastsShadow(state.castsShadow);
            batch->setAlphaMode(state.alphaMode, state.alphaCutoff);
            return handle;
        }
    }
    const auto handle = registerMeshBatch(input, material, transformSource,
                                           nullptr, nullptr, state);
    if (handle == InvalidHandle)
        return handle;

    auto* instancer = _handleTable[handle];
    const auto existing = _sceneBridges.find(instancer);
    if (existing != _sceneBridges.end() && existing->second->contains(*prim))
        return handle;
    registerPrimSource(prim, transformSource);
    if (transformSource == TransformSource::SceneGraph) {
        auto& sceneBridge = _sceneBridges[instancer];
        if (!sceneBridge) {
            auto& owned = _legacySceneBridges[instancer];
            owned = std::make_unique<Scene::SceneRenderBridge>();
            sceneBridge = owned.get();
        }
        sceneBridge->add(*prim);
        instancer->setSceneData(sceneBridge->instances());
    } else {
        instancer->addPrim(prim);
    }
    return handle;
}

void Rasterizer::attachScenePrim(RenderableHandle handle, Scene::Prim& prim,
                                 Scene::SceneRenderBridge& bridge) {
    auto* instancer = _handleTable.at(handle);
    auto& attached = _sceneBridges[instancer];
    if (attached && attached != &bridge)
        throw std::logic_error("Cannot mix direct Rasterizer and Renderer "
                               "registration in one batch");
    attached = &bridge;
    registerPrimSource(&prim, instancer->transformSource());
}

RenderableHandle Rasterizer::registerSceneBatch(
    const Scene::RenderMeshData& mesh, Material* material,
    const Scene::RenderInstanceData& instances,
    const Scene::SkinnedMeshData* skinnedMesh, TransformSource source) {
    const auto handle =
        registerMeshBatch(mesh, material, source, skinnedMesh, &instances);
    if (handle != InvalidHandle) {
        auto bridge = _sceneBridges.find(_handleTable[handle]);
        if (bridge != _sceneBridges.end() &&
            &bridge->second->instances() != &instances)
            throw std::logic_error(
                "Scene batch already has another instance source");
        _handleTable[handle]->setSceneData(instances);
    }
    return handle;
}

void Rasterizer::removeSceneBatch(RenderableHandle handle) {
    auto it = std::find_if(_handleMap.begin(), _handleMap.end(),
                           [handle](const auto& entry) {
                               return entry.second == handle;
                           });
    if (it == _handleMap.end())
        return;
    const auto key = it->first;
    auto* instancer = _handleTable[handle];
    _forwardPass.releaseBatch(*instancer);
    _shadowPass.releaseBatch(*instancer);
    if (_surfacePass)
        _surfacePass->releaseBatch(handle);
    _sceneBridges.erase(instancer);
    _legacySceneBridges.erase(instancer);
    _handleTable[handle] = nullptr;
    _freeHandles.push_back(handle);
    _handleMap.erase(it);
    _instancers.erase(key);
    const bool used = std::any_of(
        _instancers.begin(), _instancers.end(),
        [&](const auto& entry) { return entry.first.mesh == key.mesh; });
    if (!used)
        _raycastMeshes.erase(key.mesh);
}

void Rasterizer::invalidateSceneBatch(RenderableHandle handle) {
    if (handle < _handleTable.size() && _handleTable[handle]) {
        _forwardPass.releaseBatch(*_handleTable[handle]);
        _shadowPass.releaseBatch(*_handleTable[handle]);
        if (_surfacePass)
            _surfacePass->releaseBatch(handle);
    }
}

void Rasterizer::removePrim(RenderableHandle handle, Scene::Prim* prim) {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return;
    unregisterPrimSource(prim, _handleTable[handle]->transformSource());
    const auto input = _sceneBridges.find(_handleTable[handle]);
    if (input != _sceneBridges.end() && prim) {
        input->second->remove(*prim);
        if (!input->second->empty())
            return;
    }
    _handleTable[handle]->removePrim(prim);
    if (input == _sceneBridges.end() && _handleTable[handle]->hasSkinning() &&
        !_handleTable[handle]->hasPrims())
        removeSceneBatch(handle);
}

void Rasterizer::removePrim(Scene::Prim* prim) {
    if (!prim)
        return;
    for (auto it = _instancers.begin(); it != _instancers.end();) {
        auto& [key, instancer] = *it++;
        const auto input = _sceneBridges.find(&instancer);
        if (input != _sceneBridges.end()) {
            input->second->remove(*prim);
            if (!input->second->empty())
                continue;
        }
        instancer.removePrim(prim);
        if (input == _sceneBridges.end() && instancer.hasSkinning() &&
            !instancer.hasPrims())
            removeSceneBatch(_handleMap.at(key));
    }
    _primSourceRegistrations.erase(prim);
}

void Rasterizer::updateRenderableTransforms(
    RenderableHandle handle, const std::vector<glm::mat4>& transforms,
    const std::vector<glm::vec4>* colors) {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return;
    _handleTable[handle]->updateFromTransforms(transforms, colors);
}

void Rasterizer::setRenderableExternalBuffer(RenderableHandle handle,
                                             const ExternalBufferDesc& desc) {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return;
    _handleTable[handle]->setExternalBuffer(desc);
}

void Rasterizer::collectCudaBuffers(const std::vector<RenderableHandle>& handles) {
    _cudaBuffers.resize(handles.size());
    _cudaSlots.resize(_handleTable.size());
    for (size_t i = 0; i < handles.size(); ++i) {
        const auto handle = handles[i];
        if (handle >= _handleTable.size() || !_handleTable[handle])
            throw std::out_of_range("invalid renderable handle for CUDA mapping");
        // Only slots already visited in this batch can identify a duplicate.
        auto& slot = _cudaSlots[handle];
        if (slot < i && handles[slot] == handle)
            throw std::invalid_argument("CUDA mapping requires unique renderable handles");
        slot = i;
        _cudaBuffers[i] = _handleTable[handle]->transformBuffer();
    }
}

std::vector<Sim::GpuArrayView> Rasterizer::mapRenderableCudaTransformBuffers(
    const std::vector<RenderableHandle>& handles, const TransformCounts& count,
    int deviceId, uint64_t streamHandle) {
    const auto* counts = std::get_if<std::vector<int>>(&count);
    if (counts && counts->size() != handles.size())
        throw std::invalid_argument("CUDA mapping requires one count per handle");
    std::vector<Sim::GpuArrayView> views(handles.size());
    for (size_t i = 0; i < handles.size(); ++i) {
        const int rows = counts ? (*counts)[i] : std::get<int>(count);
        if (rows < 0 || rows > std::numeric_limits<int>::max() / 2)
            throw std::invalid_argument("invalid CUDA transform count");
        views[i].dtype = Sim::SimDType::Float32;
        views[i].shape = {rows, 4, 4};
        views[i].strides = {16, 4, 1};
    }
    collectCudaBuffers(handles);
    // Only growing batches need temporary ownership. A failed map drops the
    // replacements without publishing new instance counts or detaching CPU poses.
    std::vector<MeshInstancer::InstanceBuffers> pending;
    for (size_t i = 0; i < handles.size(); ++i) {
        auto buffers = _handleTable[handles[i]]->prepareGpuTransforms(int(views[i].shape[0]));
        if (buffers.transforms) {
            if (pending.empty())
                pending.resize(handles.size());
            _cudaBuffers[i] = buffers.transforms.get();
            pending[i] = std::move(buffers);
        }
    }
    if (!_graphicsDevice->mapCudaBuffers(_cudaBuffers, views, deviceId, streamHandle))
        throw std::runtime_error("graphics backend cannot map CUDA transform buffers");
    for (size_t i = 0; i < handles.size(); ++i) {
        auto buffers = pending.empty() ? MeshInstancer::InstanceBuffers{} : std::move(pending[i]);
        _handleTable[handles[i]]->commitDirectCudaTransforms(int(views[i].shape[0]), std::move(buffers));
    }
    return views;
}

void Rasterizer::unmapRenderableCudaTransformBuffers(
    const std::vector<RenderableHandle>& handles, int deviceId,
    uint64_t streamHandle) {
    collectCudaBuffers(handles);
    _graphicsDevice->unmapCudaBuffers(_cudaBuffers, deviceId, streamHandle);
}

void Rasterizer::setRenderableColors(RenderableHandle handle,
                                     const std::vector<glm::vec4>& colors) {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return;
    _handleTable[handle]->setColors(colors);
}

void Rasterizer::setRenderableDoubleSided(RenderableHandle handle,
                                          bool doubleSided) {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return;
    _handleTable[handle]->setDoubleSided(doubleSided);
}

void Rasterizer::setRenderableCastsShadow(RenderableHandle handle,
                                          bool castsShadow) {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return;
    _handleTable[handle]->setCastsShadow(castsShadow);
}

void Rasterizer::setRenderableAlphaMode(RenderableHandle handle, AlphaMode mode,
                                        float cutoff) {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return;
    _handleTable[handle]->setAlphaMode(mode, cutoff);
}

void Rasterizer::setRenderableTexture(RenderableHandle handle,
                                      Backend::Texture* tex, TextureRole role) {
    setRenderableTexture(handle, tex, textureRoleSlot(role));
}

void Rasterizer::setRenderableTexture(RenderableHandle handle,
                                      Backend::Texture* tex, int slot) {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return;
    _handleTable[handle]->setTexture(tex, slot);
}

RayPickResult Rasterizer::pickScreen(glm::vec2 ndc, const glm::mat4& view,
                                     const glm::mat4& projection,
                                     int width, int height) {
    for (auto& [instancer, input] : _sceneBridges)
        input->refreshSelection();
    auto result = _pickingPass.pick(_handleTable, _shaderLibrary, view,
                                    projection, ndc, width, height);
    if (result.hit) {
        const auto* instancer = _handleTable[result.handle];
        const auto input = _sceneBridges.find(instancer);
        if (input != _sceneBridges.end())
            result.prim = input->second->resolve(
                instancer->sceneInstanceId(result.instanceIndex));
    }
    return result;
}

void Rasterizer::requestScreenPick(glm::vec2 ndc, const glm::mat4& view,
                                   const glm::mat4& projection, int width,
                                   int height) {
    for (auto& [instancer, input] : _sceneBridges)
        input->refreshSelection();
    _pickingPass.requestPick(_handleTable, _shaderLibrary, view, projection,
                             ndc, width, height);
}

Backend::Texture* Rasterizer::renderInspection(const glm::mat4& view,
                                              const glm::mat4& projection,
                                              int width, int height,
                                              const RenderViewSettings& settings) {
    if (!_inspectionPass) {
        _inspectionPass = std::make_unique<PickingPass>();
        _inspectionPass->initialize(_graphicsDevice);
    }
    return _inspectionPass->inspect(_handleTable, _shaderLibrary, view, projection,
                                    width, height, settings);
}

void Rasterizer::cullSurfaceView(Camera& camera, const RenderViewBatch& batch) {
    if (!_frustumCullingEnabled || _gpuCulling.enabled == false)
        return;
    const auto frustum = Geometry::Frustum::fromViewProjection(
        camera.getProjMatrix() * camera.getViewMatrix());
    FrustumCullingPass::Batch gpu(_gpuCulling, *_graphicsDevice, _shaderLibrary, &frustum);
    for (size_t i = 0; i < _handleTable.size(); ++i) {
        auto* inst = _handleTable[i];
        if (!inst || !inst->visibleCount())
            continue;
        if (!batch.envIds)
            inst->clearTiles();
        gpu.select(*inst, batch.surfaces.segmentation ? _surfacePass->tileLabels(i) : nullptr);
    }
    gpu.submit();
}

PickingPass& Rasterizer::prepareSurfaces(const RenderViewBatch& batch, const CameraTiles& tiles) {
    if (!_surfacePass) {
        _surfacePass = std::make_unique<PickingPass>();
        _surfacePass->initialize(_graphicsDevice);
    }
    _surfacePass->prepareSurfaces(_handleTable, _shaderLibrary, batch, tiles,
                                  _tileRows ? _tileCameraUBO.get() : nullptr);
    return *_surfacePass;
}

int32_t Rasterizer::segmentationId(RenderableHandle handle, Scene::Prim& prim, int row) const {
    const auto* inst = _handleTable.at(handle);
    if (!inst || !_surfacePass)
        throw std::logic_error("Capture segmentation before requesting an instance ID");
    if (inst->transformSource() == TransformSource::SceneGraph) {
        if (row != 0)
            throw std::out_of_range("SceneGraph components have one instance");
        const auto it = _sceneBridges.find(inst);
        if (it != _sceneBridges.end())
            row = it->second->instanceIndex(prim);
    }
    return _surfacePass->segmentationId(handle, row);
}

RayPickResult Rasterizer::raycast(const Geometry::Ray& ray) const {
    const auto hit = raycastHit(ray);
    RayPickResult result;
    static_cast<RenderPickHit&>(result) = hit;
    if (hit.hit && hit.transformSource == TransformSource::SceneGraph)
        result = resolvePick(hit);
    return result;
}

RenderPickHit Rasterizer::raycastHit(const Geometry::Ray& ray) const {
    if (!std::isfinite(glm::dot(ray.origin, ray.origin)) ||
        !std::isfinite(glm::dot(ray.direction, ray.direction)) ||
        glm::dot(ray.direction, ray.direction) == 0.0f)
        throw std::invalid_argument("raycast requires a finite, nonzero ray");
    RenderPickHit best;
    best.distance = std::numeric_limits<float>::infinity();
    for (const auto& [instancer, input] : _sceneBridges)
        input->refreshSelection();
    for (const auto& [key, handle] : _handleMap) {
        const MeshInstancer* inst = _handleTable[handle];
        const auto mesh = _raycastMeshes.find(key.mesh);
        if (!inst || mesh == _raycastMeshes.end())
            continue;

        int instanceIndex = -1;
        float distance = 0.0f;
        Geometry::AABB bounds;
        if (!inst->findRayIntersection(ray, mesh->second, instanceIndex,
                                       distance, &bounds))
            continue;
        if (distance >= best.distance)
            continue;

        best.hit = true;
        best.sceneInstanceId = inst->sceneInstanceId(instanceIndex);
        best.handle = static_cast<RenderableHandle>(handle);
        best.instanceIndex = instanceIndex;
        best.transformSource = inst->transformSource();
        best.distance = distance;
        best.position = ray.getPoint(distance);
        best.bounds = bounds;
    }
    return best;
}

bool Rasterizer::buildPrimSelection(Scene::Prim* prim,
                                    RayPickResult& outSelection) const {
    outSelection = RayPickResult{};
    for (size_t handle = 0; handle < _handleTable.size(); ++handle) {
        const MeshInstancer* inst = _handleTable[handle];
        if (!inst || inst->transformSource() != TransformSource::SceneGraph)
            continue;

        int instanceIndex = -1;
        Geometry::AABB bounds;
        const auto input = _sceneBridges.find(inst);
        if (input != _sceneBridges.end()) {
            if (!prim)
                continue;
            instanceIndex = input->second->instanceIndex(*prim);
            if (instanceIndex < 0)
                continue;
            bounds = inst->pickInstance(instanceIndex).bounds;
        } else if (!inst->findPrimInstance(prim, instanceIndex, &bounds)) {
            continue;
        }

        outSelection.hit = true;
        outSelection.sceneInstanceId = inst->sceneInstanceId(instanceIndex);
        outSelection.handle = static_cast<RenderableHandle>(handle);
        outSelection.instanceIndex = instanceIndex;
        outSelection.transformSource = TransformSource::SceneGraph;
        outSelection.prim = prim;
        outSelection.bounds = bounds;
        return true;
    }
    return false;
}

bool Rasterizer::getPrimTransformSource(const Scene::Prim* prim,
                                        TransformSource& outSource) const {
    const auto it = _primSourceRegistrations.find(prim);
    if (it == _primSourceRegistrations.end())
        return false;
    outSource = it->second.external > 0 ? TransformSource::ExternalBuffer
                                        : TransformSource::SceneGraph;
    return true;
}

bool Rasterizer::getRenderableInstanceTransform(RenderableHandle handle,
                                                int instanceIndex,
                                                glm::mat4& outTransform) const {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return false;
    return _handleTable[handle]->getInstanceTransform(instanceIndex,
                                                      outTransform);
}

bool Rasterizer::setRenderableInstanceTransform(RenderableHandle handle,
                                                int instanceIndex,
                                                const glm::mat4& transform) {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return false;

    MeshInstancer* instancer = _handleTable[handle];
    if (instancer->transformSource() != TransformSource::ExternalBuffer)
        return false;

    return instancer->setInstanceTransform(instanceIndex, transform);
}

void Rasterizer::updateRenderableGeometry(
    RenderableHandle handle, const std::vector<glm::vec3>& positions,
    const std::vector<glm::vec3>& normals) {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return;
    _handleTable[handle]->updateGeometry(positions, normals);
}

void Rasterizer::updateRenderableSkinningMatrices(
    RenderableHandle handle, const std::vector<glm::mat4>& boneMatrices) {
    if (handle >= _handleTable.size() || !_handleTable[handle])
        return;
    _handleTable[handle]->updateRenderableSkinningMatrices(boneMatrices);
}

void Rasterizer::logDebugLines(const std::string& path,
                               const std::vector<glm::vec3>& starts,
                               const std::vector<glm::vec3>& ends,
                               const std::vector<glm::vec4>& colors,
                               float width, bool hidden, bool overlay) {
    _debugRenderer.logLines(path, starts, ends, colors, width, hidden, overlay);
}

void Rasterizer::logDebugAxes(const std::string& path,
                              const glm::mat4& transform, float length,
                              float width, bool hidden, bool overlay) {
    _debugRenderer.logAxes(path, transform, length, width, hidden, overlay);
}

void Rasterizer::logDebugAxes(const std::string& path, const glm::vec3& origin,
                              const glm::vec3& xAxis, const glm::vec3& yAxis,
                              const glm::vec3& zAxis, float length, float width,
                              bool hidden, bool overlay) {
    _debugRenderer.logAxes(path, origin, xAxis, yAxis, zAxis, length, width,
                           hidden, overlay);
}

void Rasterizer::clearDebugLines(const std::string& path) {
    _debugRenderer.clearLines(path);
}

void Rasterizer::logDebugPoints(const std::string& path,
                                const std::vector<glm::vec3>& points,
                                const std::vector<glm::vec4>& colors,
                                float size, bool hidden, bool overlay) {
    _debugRenderer.logPoints(path, points, colors, size, hidden, overlay);
}

void Rasterizer::clearDebugPoints(const std::string& path) {
    _debugRenderer.clearPoints(path);
}

void Rasterizer::setDebugVisible(const std::string& path, bool visible) {
    _debugRenderer.setVisible(path, visible);
}

void Rasterizer::removeDebug(const std::string& path) {
    _debugRenderer.remove(path);
}

void Rasterizer::removeAllDebug() {
    _debugRenderer.removeAll();
}

void Rasterizer::setWorldText(const std::string& path,
                              const WorldTextDesc& desc) {
    _textRenderer.setWorldText(path, desc);
}

void Rasterizer::setWorldTextString(const std::string& path, std::string text) {
    _textRenderer.setWorldString(path, std::move(text));
}

void Rasterizer::setWorldTextPosition(const std::string& path,
                                      const glm::vec3& position) {
    _textRenderer.setWorldPosition(path, position);
}

void Rasterizer::setWorldTextHidden(const std::string& path, bool hidden) {
    _textRenderer.setWorldHidden(path, hidden);
}

void Rasterizer::removeWorldText(const std::string& path) {
    _textRenderer.removeWorldText(path);
}

void Rasterizer::clearWorldText() { _textRenderer.clearWorldText(); }

void Rasterizer::setScreenText(const std::string& path,
                               const ScreenTextDesc& desc) {
    _textRenderer.setScreenText(path, desc);
}

void Rasterizer::setScreenTextString(const std::string& path,
                                     std::string text) {
    _textRenderer.setScreenString(path, std::move(text));
}

void Rasterizer::setScreenTextPosition(const std::string& path,
                                       const glm::vec2& position) {
    _textRenderer.setScreenPosition(path, position);
}

void Rasterizer::setScreenTextHidden(const std::string& path, bool hidden) {
    _textRenderer.setScreenHidden(path, hidden);
}

void Rasterizer::removeScreenText(const std::string& path) {
    _textRenderer.removeScreenText(path);
}

void Rasterizer::clearScreenText() { _textRenderer.clearScreenText(); }

void Rasterizer::updateDebugRenderAABB() {
    constexpr const char* path = "/renderer/aabb";
    if (!_debugRenderAABB) {
        _debugRenderer.clearLines(path);
        return;
    }

    std::vector<glm::vec3> starts;
    std::vector<glm::vec3> ends;
    std::vector<glm::vec4> colors;
    const glm::vec4 color(0.45f, 1.0f, 0.55f, 1.0f);

    for (const auto& [key, inst] : _instancers) {
        if (inst.visibleCount() == 0)
            continue;

        const auto& boundsList = inst.worldBounds();
        starts.reserve(starts.size() + boundsList.size() * 12);
        ends.reserve(ends.size() + boundsList.size() * 12);
        colors.reserve(colors.size() + boundsList.size() * 12);
        for (const auto& bounds : boundsList) {
            if (_frustumCullingEnabled &&
                !Geometry::intersects(_viewFrustum, bounds))
                continue;
            appendAABBLines(bounds, starts, ends, colors, color);
        }
    }

    _debugRenderer.logLines(path, starts, ends, colors, 1.0f, starts.empty());
}

// Render

void Rasterizer::updateFrameData(const glm::mat4& view, const glm::mat4& proj) {
    updateInstanceData();
    updateViewData(view, proj);
}

void Rasterizer::updateViewData(const glm::mat4& view, const glm::mat4& proj) {
    _viewProjection = proj * view;
    _viewFrustum = Geometry::Frustum::fromViewProjection(_viewProjection);

    const std::array<glm::mat4, 2> camera{view, proj};
    _cameraUBO->setData(camera.data(), sizeof(camera));

    const auto lights = viewLights(view);
    _lightUBO->setData(&lights, sizeof(lights));
    _lightDirty = false;
}

Rasterizer::LightUniforms Rasterizer::viewLights(const glm::mat4& view) const {
    static_assert(sizeof(LightUniforms) ==
                  sizeof(glm::vec4) *
                      (3 + KE::MaxPointLights * 2 + KE::MaxSpotLights * 3 + 1 +
                       KE::MaxRectLights * 4));
    LightUniforms lights{};
    // Shaders consume surface-to-light vectors; public direction follows
    // emitted rays.
    lights.direction =
        glm::vec4(glm::normalize(glm::mat3(view) * -_light.direction), 0.f);
    lights.color = glm::vec4(_light.color * _light.intensity, 1.f);
    lights.ambient = glm::vec4(_light.ambient + _domeRadiance, 0.f);

    const size_t pointCount =
        std::min(_pointLights.size(), static_cast<size_t>(MaxPointLights));
    for (size_t i = 0; i < pointCount; ++i) {
        const PointLight& light = _pointLights[i];
        const glm::vec3 viewPos =
            glm::vec3(view * glm::vec4(light.position, 1.0f));
        lights.pointPositionRange[i] =
            glm::vec4(viewPos, std::max(light.range, 0.0001f));
        lights.pointColor[i] = glm::vec4(light.color * light.intensity, 1.0f);
    }

    const size_t spotCount =
        std::min(_spotLights.size(), static_cast<size_t>(MaxSpotLights));
    for (size_t i = 0; i < spotCount; ++i) {
        const SpotLight& light = _spotLights[i];
        const glm::vec3 viewPos =
            glm::vec3(view * glm::vec4(light.position, 1.0f));
        glm::vec3 direction = light.direction;
        if (glm::length(direction) <= 0.0001f)
            direction = glm::vec3(0.0f, 0.0f, -1.0f);
        const glm::vec3 viewDir = glm::normalize(glm::mat3(view) * direction);
        const float innerAngle =
            std::min(light.innerConeAngle, light.outerConeAngle);
        const float outerAngle =
            std::max(light.innerConeAngle, light.outerConeAngle);
        lights.spotPositionRange[i] =
            glm::vec4(viewPos, std::max(light.range, 0.0001f));
        lights.spotDirectionInner[i] = glm::vec4(viewDir, std::cos(innerAngle));
        lights.spotColorOuter[i] =
            glm::vec4(light.color * light.intensity, std::cos(outerAngle));
    }

    for (size_t i = 0; i < _rectLights.size(); ++i) {
        const auto& instance = _rectLights[i];
        const auto& light = instance.light;
        const glm::mat4 transform = view * instance.worldTransform;
        const glm::vec3 edgeX = glm::vec3(transform[0]) * light.width;
        const glm::vec3 edgeY = glm::vec3(transform[1]) * light.height;
        const float area = glm::length(glm::cross(edgeX, edgeY));
        // A zero-area transformed light emits no power; never divide by it.
        const glm::vec3 radiance = area > 1e-10f
                                       ? Scene::emittedRadiance(light) /
                                             (light.normalize ? area : 1.0f)
                                       : glm::vec3(0);
        lights.rectCenter[i] = glm::vec4(
            glm::vec3(transform[3]),
            glm::determinant(glm::mat3(transform)) < 0 ? -1.0f : 1.0f);
        lights.rectEdgeX[i] = glm::vec4(edgeX, light.diffuse);
        lights.rectEdgeY[i] = glm::vec4(edgeY, light.specular);
        lights.rectRadiance[i] = glm::vec4(radiance, 0);
    }
    lights.counts =
        glm::ivec4(static_cast<int>(pointCount), static_cast<int>(spotCount),
                   static_cast<int>(_rectLights.size()), 0);
    return lights;
}

size_t Rasterizer::tileLimit(const RenderViewBatch& batch) const {
    if (!batch.pixels)
        return TileCamera::Capacity;
    const bool shadows = batch.shadows && _shadowDistance > 0;
    // Custom draws receive single-view bindings from their owner.
    if (!_renderHooks[0].empty() || !_renderHooks[1].empty())
        return 1;
    // Four full-resolution maps fit a 2 x 2 depth atlas.
    return shadows ? MaxShadowCascades : TileCamera::Capacity;
}

void Rasterizer::beginTiles(int rows, bool color) {
    _tileRows = rows;
    Backend::BufferDesc desc;
    desc.usage = Backend::BufferUsage::Uniform | Backend::BufferUsage::CopyDst;
    if (!_tileCameraUBO) {
        desc.size = TileCamera::Capacity * sizeof(TileCamera);
        desc.label = "camera_tile_uniforms";
        _tileCameraUBO = _graphicsDevice->createBuffer(desc);
    }
    if (color && !_tileLightUBO) {
        desc.size = sizeof(LightUniforms);
        desc.label = "light_tile_uniforms";
        _tileLightUBO = _graphicsDevice->createBuffer(desc);
        desc.size = MaxShadowCascades * sizeof(ShadowUniforms);
        desc.label = "shadow_tile_uniforms";
        _tileShadowUBO = _graphicsDevice->createBuffer(desc);
        _forwardPass.initializeTileFrame(_tileCameraUBO.get(), _tileLightUBO.get(),
                                         _tileShadowUBO.get());
    }
    if (color) {
        // Transform one shared set of world lights in the tiled shaders.
        const auto lights = viewLights(glm::mat4(1.f));
        _tileLightUBO->setData(&lights, sizeof(lights));
    }
}

void Rasterizer::endTiles() {
    _gpuCulling.endTiles();
    for (auto& [key, inst] : _instancers)
        inst.clearTiles();
    _tileRows = 0;
}

void Rasterizer::updateTiles(Camera* cameras, const CameraTiles& tiles, size_t strip,
                             const RenderViewBatch& batch) {
    const int active = tiles.activeViews(strip);
    _activeTiles = active;
    const bool shadows = batch.pixels && batch.shadows && _shadowDistance > 0.f;
    TileCamera frame[TileCamera::Capacity];
    Geometry::Frustum frusta[TileCamera::Capacity];
    const glm::vec2 scale(1.f / tiles.columns, 1.f / tiles.rows);
    for (int i = 0; i < active; ++i) {
        auto& view = frame[i];
        view.view = cameras[i].getViewMatrix();
        view.projection = cameras[i].getProjMatrix();
        view.viewProjection = view.projection * view.view;
        if (_frustumCullingEnabled)
            frusta[i] = Geometry::Frustum::fromViewProjection(view.viewProjection);
        const int x = i % tiles.columns, y = i / tiles.columns;
        view.tile = {scale.x, scale.y, (2 * x + 1 - tiles.columns) * scale.x,
                     (tiles.rows - 1 - 2 * y) * scale.y};
        view.bounds = {x * batch.width, tiles.viewportY(_graphicsDevice->getBackendType(), i),
                       batch.width, batch.height};
    }
    _tileCameraUBO->setData(frame, active * sizeof(TileCamera));

    const int* envIds = batch.envIds ? batch.envIds + strip * tiles.capacity : nullptr;
    FrustumCullingPass::Batch gpu(_gpuCulling, *_graphicsDevice, _shaderLibrary, frusta, active);
    _tileInstances.clear();
    for (size_t i = 0; i < _handleTable.size(); ++i) {
        auto* inst = _handleTable[i];
        if (!inst)
            continue;
        inst->clearTiles();
        if (!inst->visibleCount())
            continue;
        // Offscreen casters may still shadow visible receivers.
        const bool keepCasters = shadows && inst->castsShadow();
        const auto* labels = batch.surfaces.segmentation ? _surfacePass->tileLabels(i) : nullptr;
        if (_frustumCullingEnabled && gpu.select(*inst, labels, &_tileInstances, envIds, keepCasters))
            continue;
        inst->selectTiles(_tileInstances, active, envIds, labels,
                          _frustumCullingEnabled && !keepCasters ? frusta : nullptr);
    }
    gpu.submit();
    _tileInstances.upload(*_graphicsDevice);
    if (!batch.pixels)
        return;

    if (shadows) {
        _tileShadowsCleared = false;
        renderTileShadows(cameras, active, batch.upAxis);
    } else {
        // Disabled rows have zero shadow extent and never sample a depth map.
        if (!_tileShadowsCleared) {
            static const ShadowUniforms empty[MaxShadowCascades]{};
            _tileShadowUBO->setData(empty, sizeof(empty));
            _tileShadowsCleared = true;
        }
        if (!_shadowPass.samplingBindGroup())
            rebuildShadowSamplingBindings(_shadowFbo->getDepthTexture());
    }
}

void Rasterizer::renderTileShadows(Camera* cameras, int active, UpAxis upAxis) {
    auto scope = _graphicsDevice->profileContext()->cpuScope("render/shadow");
    const int columns = _tileRows > 2 ? 2 : 1;
    const int cascades = _useCsm ? _cascadeCount : 1;
    ShadowUniforms views[MaxShadowCascades];
    for (int i = 0; i < active; ++i) {
        computeShadowMatrices(cameras[i], upAxis);
        views[i] = shadowUniforms(_activeShadowOrthoHalfSize, _useCsm);
        views[i].info.w = float(columns);
    }
    _tileShadowUBO->setData(views, active * sizeof(ShadowUniforms));

    // The shadow vertex stage consumes one matrix per view. The forward
    // stage consumes all cascades of one view. Both use the same tile IDs.
    std::array<Backend::Texture*, MaxShadowCascades> textures{};
    for (int c = 0; c < cascades; ++c) {
        const int size = _useCsm ? _cascadeMapSizes[c] : _shadowMapWH;
        const int width = columns * size;
        const int height = 2 * size;
        auto* target = _shadowPass.tileDepthTarget(c, width, height);
        textures[c] = _shadowPass.tileDepthTexture(c);
        ShadowUniforms pass{};
        for (int i = 0; i < active; ++i)
            pass.matrices[i] = views[i].matrices[c];
        pass.mapSizes.x = float(size);
        pass.info.w = float(columns);
        _shadowUBO->setData(&pass, sizeof(pass));
        drawShadowCasters(target, width, height);
    }
    std::fill(textures.begin() + cascades, textures.end(), textures.front());
    _shadowPass.rebuildSampling(textures, false);
}

void Rasterizer::updateInstanceData() {
    for (auto& [instancer, input] : _legacySceneBridges)
        input->collect();
    for (auto& [key, inst] : _instancers)
        inst.update();
}

void Rasterizer::restoreCulledInstances() {
    // A fully GPU-culled view has no CPU count to test here.
    if (_cullingCulledInstances == 0 && !_gpuCulling.initialized())
        return;
    for (auto& [key, inst] : _instancers)
        inst.restoreCulledInstances();
}

void Rasterizer::selectEnvironment(int envId) {
    _viewEnvId = envId;
    for (auto& [key, inst] : _instancers)
        inst.selectEnvironment(envId);
}

std::vector<MeshInstancer*>& Rasterizer::beginDrawList() {
    _drawList.clear();
    _drawList.reserve(_instancers.size());
    return _drawList;
}

void Rasterizer::render(const glm::mat4& view, const glm::mat4& proj,
                        Backend::RenderTarget* sceneDrawTarget) {
    _cullingTotalBatches = 0;
    _cullingCulledBatches = 0;
    _cullingTotalInstances = 0;
    _cullingCulledInstances = 0;

    Backend::Texture* shadowTexture = activeShadowTexture();
    if (!_tileRows)
        rebuildShadowSamplingBindings(shadowTexture);
    renderOpaquePass(shadowTexture, sceneDrawTarget);
    recordRenderHooks(RenderHookPhase::AfterOpaque, sceneDrawTarget);
    if (!_transparentBackground)
        renderSkyboxPass(view, proj, sceneDrawTarget);
    renderTransparentPass(shadowTexture, sceneDrawTarget);
    recordRenderHooks(RenderHookPhase::AfterTransparent, sceneDrawTarget);
    if (_debugOverlayEnabled)
        renderDebugOverlayPass(sceneDrawTarget);
}

RenderHookHandle Rasterizer::addRenderHook(RenderHookPhase phase,
                                           RenderHookCallback callback) {
    if (!callback)
        throw std::invalid_argument("render hook callback is empty");
    const size_t phaseIndex = static_cast<size_t>(phase);
    if (phaseIndex >= _renderHooks.size())
        throw std::invalid_argument("render hook phase is invalid");
    const RenderHookHandle handle = _nextRenderHook++;
    _renderHooks[phaseIndex].push_back({handle, std::move(callback)});
    return handle;
}

bool Rasterizer::removeRenderHook(RenderHookHandle handle) {
    if (handle == InvalidRenderHook)
        return false;
    for (auto& hooks : _renderHooks) {
        const auto found = std::find_if(hooks.begin(), hooks.end(),
                                        [handle](const RenderHookEntry& entry) {
                                            return entry.handle == handle;
                                        });
        if (found != hooks.end()) {
            hooks.erase(found);
            return true;
        }
    }
    return false;
}

void Rasterizer::recordRenderHooks(RenderHookPhase phase,
                                   Backend::RenderTarget* sceneDrawTarget) {
    if (!sceneDrawTarget)
        return;
    const size_t phaseIndex = static_cast<size_t>(phase);
    if (phaseIndex >= _renderHooks.size() || _renderHooks[phaseIndex].empty())
        return;

    auto encoder = _graphicsDevice->createCommandEncoder();
    auto pass = encoder->beginRenderPass(
        sceneDrawTarget, _graphicsDevice->profilePass("render/hooks"));
    RenderHookContext context{*pass, *sceneDrawTarget,
                              _forwardPass.frameBindGroup(), _viewportWidth,
                              _viewportHeight};
    for (const auto& hook : _renderHooks[phaseIndex])
        hook.callback(context);
    pass->end();
    auto commands = encoder->finish();
    _graphicsDevice->submit(*commands);
}

Backend::Texture* Rasterizer::activeShadowTexture() const {
    const bool hasShadow = (_shadowMap != nullptr && _shadowDistance > 0.0f);
    Backend::Texture* fallbackShadowTexture =
        _shadowFbo ? _shadowFbo->getDepthTexture() : nullptr;
    return hasShadow ? _shadowMap : fallbackShadowTexture;
}

// -------------------------------------------------------------------------
// Opaque Scene Pipeline
// -------------------------------------------------------------------------
// Camera batches record the three scene stages into the same pass. The
// viewer retains separate passes and hook boundaries.
template <typename Record>
static void scenePass(Backend::GraphicsDevice& device, Backend::RenderTarget* target,
                      Backend::RenderPassEncoder* shared, const char* label, Record record) {
    if (shared) {
        record(*shared);
        return;
    }
    auto encoder = device.createCommandEncoder();
    auto pass = encoder->beginRenderPass(target, device.profilePass(label));
    record(*pass);
    pass->end();
    auto commands = encoder->finish();
    device.submit(*commands);
}

void Rasterizer::recordCamera(const glm::mat4& view, const glm::mat4& proj,
                              Backend::RenderTarget* target, Backend::RenderPassEncoder& pass) {
    auto* shadow = activeShadowTexture();
    if (!_tileRows)
        rebuildShadowSamplingBindings(shadow);
    renderOpaquePass(shadow, target, &pass);
    if (!_transparentBackground)
        renderSkyboxPass(view, proj, target, &pass);
    renderTransparentPass(shadow, target, &pass);
}

void Rasterizer::renderOpaquePass(Backend::Texture* shadowTexture,
                                  Backend::RenderTarget* sceneDrawTarget,
                                   Backend::RenderPassEncoder* shared) {
    auto scope =
        _graphicsDevice->profileContext()->cpuScope("render/scene/opaque");
    if (!sceneDrawTarget || !_forwardPass.frameBindGroup() ||
        !_shadowPass.samplingBindGroup())
        return;

    FrustumCullingPass::Batch gpu(_gpuCulling, *_graphicsDevice, _shaderLibrary, &_viewFrustum);
    auto& drawables = beginDrawList();
    for (auto& entry : _instancers) {
        MeshInstancer& inst = entry.second;
        if (inst.hasTransparent() || inst.visibleCount() == 0 ||
            (!_debugOverlayEnabled && inst.material()->isDebugOnly()))
            continue;
        if (!_tileRows && _frustumCullingEnabled) {
            ++_cullingTotalBatches;
            const int total = inst.visibleCount();
            _cullingTotalInstances += total;
            if (_wireframeEnabled || !gpu.select(inst)) {
                if (_viewEnvId >= 0)
                    inst.selectEnvironment(_viewEnvId, &_viewFrustum);
                else
                    inst.applyFrustumCulling(&_viewFrustum);
            }
            const int culled = total - inst.visibleCount();
            _cullingCulledInstances += culled;
            if (inst.visibleCount() == 0) {
                ++_cullingCulledBatches;
                continue;
            }
        }
        drawables.push_back(&inst);
    }
    gpu.submit();
    if (drawables.empty())
        return;

    const bool nativeWireframe = _graphicsDevice->supportsWireframe();
    const auto& prepared = _forwardPass.prepare(drawables, false,
                                         _wireframeEnabled && !nativeWireframe,
                                         _transparentBackground, _tileRows != 0, *sceneDrawTarget);

    scenePass(*_graphicsDevice, sceneDrawTarget, shared, "render/scene/opaque",
              [&](Backend::RenderPassEncoder& pass) {
        pass.setViewport(0.0f, 0.0f, static_cast<float>(_viewportWidth),
                          static_cast<float>(_viewportHeight));
        pass.setPolygonMode(_wireframeEnabled && nativeWireframe
                                 ? Backend::PolygonMode::Line
                                 : Backend::PolygonMode::Fill);
        _forwardPass.record(pass, prepared, _shadowPass.samplingBindGroup());
    });
}

// -------------------------------------------------------------------------
// Skybox Pipeline
// -------------------------------------------------------------------------
void Rasterizer::renderSkyboxPass(const glm::mat4& view, const glm::mat4& proj,
                                  Backend::RenderTarget* sceneDrawTarget,
                                   Backend::RenderPassEncoder* shared) {
    // Drawn after opaque geometry so the skybox only fills empty pixels.
    if (!sceneDrawTarget || !_skyboxPass.ready()) {
        return;
    }
    scenePass(*_graphicsDevice, sceneDrawTarget, shared, "render/skybox",
              [&](Backend::RenderPassEncoder& pass) {
        pass.setViewport(0.0f, 0.0f, static_cast<float>(_viewportWidth),
                          static_cast<float>(_viewportHeight));
        _skyboxPass.record(pass, _forwardPass.frameBindGroup(_tileRows != 0),
                           _tileRows ? _activeTiles : 0, *sceneDrawTarget);
    });
}

// -------------------------------------------------------------------------
// Transparent Scene Pipeline
// -------------------------------------------------------------------------
void Rasterizer::renderTransparentPass(Backend::Texture* shadowTexture,
                                       Backend::RenderTarget* sceneDrawTarget,
                                   Backend::RenderPassEncoder* shared) {
    auto scope =
        _graphicsDevice->profileContext()->cpuScope("render/scene/transparent");
    if (!sceneDrawTarget || !_forwardPass.frameBindGroup() ||
        !_shadowPass.samplingBindGroup())
        return;

    auto& drawables = beginDrawList();
    for (auto& entry : _instancers) {
        MeshInstancer& inst = entry.second;
        if (inst.hasTransparent() && inst.visibleCount() > 0 &&
            (_debugOverlayEnabled || !inst.material()->isDebugOnly()))
            drawables.push_back(&inst);
    }
    if (drawables.empty())
        return;

    const bool nativeWireframe = _graphicsDevice->supportsWireframe();
    const auto& prepared = _forwardPass.prepare(drawables, true,
                                         _wireframeEnabled && !nativeWireframe,
                                         _transparentBackground, _tileRows != 0, *sceneDrawTarget);

    scenePass(*_graphicsDevice, sceneDrawTarget, shared, "render/scene/transparent",
              [&](Backend::RenderPassEncoder& pass) {
        pass.setViewport(0.0f, 0.0f, static_cast<float>(_viewportWidth),
                          static_cast<float>(_viewportHeight));
        pass.setPolygonMode(_wireframeEnabled && nativeWireframe
                                 ? Backend::PolygonMode::Line
                                 : Backend::PolygonMode::Fill);
        _forwardPass.record(pass, prepared, _shadowPass.samplingBindGroup());
    });
}

// -------------------------------------------------------------------------
// Debug Overlay Pipeline
// -------------------------------------------------------------------------
void Rasterizer::renderDebugOverlayPass(
    Backend::RenderTarget* sceneDrawTarget) {
    auto scope = _graphicsDevice->profileContext()->cpuScope("render/debug");
    updateDebugRenderAABB();
    _debugRenderer.prepare(_viewportWidth, _viewportHeight);
    _textRenderer.prepare(_viewportWidth, _viewportHeight);
    if (!sceneDrawTarget ||
        (!_debugRenderer.hasDraws() && !_textRenderer.hasDraws()))
        return;
    auto encoder = _graphicsDevice->createCommandEncoder();
    auto pass = encoder->beginRenderPass(
        sceneDrawTarget, _graphicsDevice->profilePass("render/debug"));
    pass->setViewport(0.0f, 0.0f, static_cast<float>(_viewportWidth),
                      static_cast<float>(_viewportHeight));
    _debugRenderer.record(*pass);
    _textRenderer.record(*pass);
    pass->end();
    auto commands = encoder->finish();
    _graphicsDevice->submit(*commands);
}

void Rasterizer::initShadowRhi() {
    // =====================================================================
    // Shadow Depth Pipeline
    // Records single-map and CSM depth passes. The 8 immutable variants cover
    // static/skinned, opaque/alpha-mask, and culled/double-sided casters.
    // =====================================================================
    _shadowPass.initializeResources(_shadowUBO.get(), _shaderLibrary);

    // ShadowPass owns the views and render targets; these RHI framebuffers
    // retain ownership of the shadow textures.
    std::array<Backend::Framebuffer*, MaxShadowCascades> cascadeFbos{};
    for (size_t i = 0; i < cascadeFbos.size(); ++i)
        cascadeFbos[i] = _cascadeFbos[i].get();
    _shadowPass.initializeDepthTargets(_shadowFbo.get(), cascadeFbos);

    // Forward and deferred lighting consume shadow maps through this group.
    _shadowPass.initializeSampling();
    rebuildShadowSamplingBindings(activeShadowTexture());
}

void Rasterizer::rebuildShadowSamplingBindings(
    Backend::Texture* fallbackTexture) {
    // Zero shadow extent skips sampling. Keep any valid bindings, including CSM.
    if (!fallbackTexture || (!_shadowMap && _shadowPass.samplingBindGroup()))
        return;
    const bool hasShadow = _shadowMap && _shadowDistance > 0.0f;
    std::array<Backend::Texture*, MaxShadowCascades> textures{};
    for (size_t i = 0; i < textures.size(); ++i)
        textures[i] = (_useCsm && hasShadow && _cascadeMaps[i])
                          ? _cascadeMaps[i]
                          : fallbackTexture;
    _shadowPass.rebuildSampling(textures, _debugCsmCascadeTint && _useCsm);
}

void Rasterizer::initForwardRhi() {
    _forwardPass.initializeResources(
        _cameraUBO.get(), _lightUBO.get(), _shadowUBO.get(),
        _shadowPass.samplingLayout(), _shaderLibrary);
}
void Rasterizer::setBackgroundSettings(const BackgroundSettings& settings) {
    _forwardPass.setBackgroundSettings(settings);
}

void Rasterizer::setSkybox(const std::string& path, UpAxis upAxis) {
    _skyboxPass.setTexture(path, upAxis);
}

void Rasterizer::setSkybox(const std::vector<std::string>& paths,
                           UpAxis upAxis) {
    _skyboxPass.setTexture(paths, upAxis);
}

// -------------------------------------------------------------------------
// Selection Mask Pipeline - target lifetime and command submission
// -------------------------------------------------------------------------
RayPickResult Rasterizer::resolvePick(const RenderPickHit& hit) const {
    if (!hit.hit || hit.handle >= _handleTable.size())
        return {};
    const auto* instancer = _handleTable[hit.handle];
    if (!instancer || instancer->transformSource() != hit.transformSource)
        return {};

    RayPickResult result;
    static_cast<RenderPickHit&>(result) = hit;
    const auto bridge = _sceneBridges.find(instancer);
    if (hit.sceneInstanceId != 0) {
        if (bridge == _sceneBridges.end())
            return {};
        result.prim = bridge->second->resolve(hit.sceneInstanceId);
        result.instanceIndex =
            bridge->second->instanceIndex(hit.sceneInstanceId, hit.instanceIndex);
        if (!result.prim || result.instanceIndex < 0)
            return {};
    } else {
        const int count = std::max(instancer->instanceCount(),
                                    instancer->visibleCount());
        if (hit.instanceIndex < 0 || hit.instanceIndex >= count)
            return {};
        result.prim = instancer->pickInstance(hit.instanceIndex).prim;
    }
    return result;
}

namespace {

glm::vec4 selectionMaskUvBounds(const MeshInstancer& inst, int instanceIndex,
                                const glm::mat4& viewProjection) {
    // Keep the full mask for GPU-only transforms without forcing a readback.
    constexpr glm::vec4 full{0, 0, 1, 1};
    if (instanceIndex < 0)
        return {};
    glm::mat4 model;
    if (!inst.getInstanceTransform(instanceIndex, model))
        return full;
    const auto box = inst.selectionLocalBounds();
    if (!box.isValid())
        return full;

    const glm::mat4 clipFromLocal = viewProjection * model;
    glm::vec2 lower(1.0f), upper(0.0f);
    int inFront = 0;
    for (int i = 0; i < 8; ++i) {
        const glm::vec4 corner(i & 1 ? box.max.x : box.min.x,
                               i & 2 ? box.max.y : box.min.y,
                               i & 4 ? box.max.z : box.min.z, 1.0f);
        const glm::vec4 clip = clipFromLocal * corner;
        if (clip.w <= 0.0f)
            continue;
        ++inFront;
        const glm::vec2 uv = glm::vec2(clip) * (0.5f / clip.w) + 0.5f;
        lower = glm::min(lower, uv);
        upper = glm::max(upper, uv);
    }

    // Corner projections bound the visible box only if it lies in front
    // of the eye plane. A crossing can cover the entire viewport.
    if (inFront == 0)
        return {};
    if (inFront < 8)
        return full;
    return glm::clamp(glm::vec4(lower, upper), 0.0f, 1.0f);
}

} // namespace

glm::vec4 Rasterizer::renderSelectionMaskPass(const RenderPickHit& selection,
                                              Backend::Framebuffer* target,
                                              int width, int height) {
    if (!target || !selection.hit || selection.handle >= _handleTable.size())
        return {};

    MeshInstancer* inst = _handleTable[selection.handle];
    if (!inst || selection.instanceIndex < 0)
        return {};

    if (width <= 0 || height <= 0)
        return {};
    int instanceIndex = selection.instanceIndex;
    const auto input = _sceneBridges.find(inst);
    if (input != _sceneBridges.end() && selection.sceneInstanceId != 0) {
        instanceIndex = input->second->instanceIndex(selection.sceneInstanceId);
    }
    auto prepared =
        _selectionMaskPass.prepare(inst, instanceIndex, target);
    auto scope =
        _graphicsDevice->profileContext()->cpuScope("render/selection_mask");
    auto encoder = _graphicsDevice->createCommandEncoder();
    auto pass = encoder->beginRenderPass(
        _selectionMaskPass.target(),
        _graphicsDevice->profilePass("render/selection_mask"));
    pass->setViewport(0.0f, 0.0f, static_cast<float>(width),
                      static_cast<float>(height));
    _selectionMaskPass.record(*pass, prepared);
    pass->end();
    auto commands = encoder->finish();
    _graphicsDevice->submit(*commands);

    // Follow the instance actually drawn, including any batch compaction.
    return selectionMaskUvBounds(*inst, instanceIndex, _viewProjection);
}

// -------------------------------------------------------------------------
// Shadow Depth Pipeline - frame data, CSM setup, and command submission
// -------------------------------------------------------------------------

Rasterizer::ShadowUniforms Rasterizer::shadowUniforms(float activeOrthoHalfSize,
                                                      bool csmActive) const {
    static_assert(sizeof(ShadowUniforms) == MaxShadowCascades * sizeof(glm::mat4) +
                                           5 * sizeof(glm::vec4));
    std::array<glm::mat4, MaxShadowCascades> matrices{};
    std::array<float, MaxShadowCascades> orthoHalfSizes{};
    matrices.fill(glm::mat4(1.0f));

    if (csmActive) {
        matrices = _cascadeLightMatrices;
        orthoHalfSizes = _cascadeOrthoHalfSizes;
    } else {
        matrices[0] = _lightSpaceMatrix;
        orthoHalfSizes[0] = activeOrthoHalfSize;
    }

    const glm::vec4 cascadeSplits{_cascadeSplits[0], _cascadeSplits[1],
                                  _cascadeSplits[2], _cascadeSplits[3]};
    const glm::vec4 cascadeOrthoHalfSizes{orthoHalfSizes[0], orthoHalfSizes[1],
                                          orthoHalfSizes[2], orthoHalfSizes[3]};
    const glm::vec4 cascadeMapSizes{
        static_cast<float>(csmActive ? _cascadeMapSizes[0] : _shadowMapWH),
        static_cast<float>(csmActive ? _cascadeMapSizes[1] : _shadowMapWH),
        static_cast<float>(csmActive ? _cascadeMapSizes[2] : _shadowMapWH),
        static_cast<float>(csmActive ? _cascadeMapSizes[3] : _shadowMapWH)};
    glm::vec4 shadowParams{-_light.direction, _shadowRadius};
    glm::vec4 shadowInfo{static_cast<float>(_shadowPcfSamples),
                         csmActive ? static_cast<float>(_cascadeCount) : 0.0f,
                         csmActive ? 1.0f : 0.0f, 0.0f};

    return {matrices, cascadeSplits, cascadeOrthoHalfSizes, cascadeMapSizes,
            shadowParams, shadowInfo};
}

void Rasterizer::updateShadowUBO(float activeOrthoHalfSize) {
    const auto uniforms = shadowUniforms(activeOrthoHalfSize,
                                         _useCsm && _shadowMap && _shadowDistance > 0.f);
    _shadowUBO->setData(&uniforms, sizeof(uniforms));
}

void Rasterizer::updateShadowPassUBO(const glm::mat4& lightSpaceMatrix,
                                     float activeOrthoHalfSize) {
    std::array<glm::mat4, MaxShadowCascades> matrices{};
    matrices.fill(glm::mat4(1.0f));
    matrices[0] = lightSpaceMatrix;

    const glm::vec4 cascadeSplits{0.0f};
    const glm::vec4 cascadeOrthoHalfSizes{activeOrthoHalfSize, 0.0f, 0.0f,
                                          0.0f};
    const glm::vec4 cascadeMapSizes{static_cast<float>(_shadowMapWH), 0.0f,
                                    0.0f, 0.0f};
    glm::vec4 shadowParams{-_light.direction, _shadowRadius};
    glm::vec4 shadowInfo{static_cast<float>(_shadowPcfSamples), 0.0f, 0.0f,
                         0.0f};

    const ShadowUniforms uniforms{
        matrices,        cascadeSplits, cascadeOrthoHalfSizes,
        cascadeMapSizes, shadowParams,  shadowInfo};
    _shadowUBO->setData(&uniforms, sizeof(uniforms));
}

void Rasterizer::setShadowMap(Backend::Texture* tex,
                              const glm::mat4& lightSpaceMat, float radius,
                              float distance) {
    _shadowMap = tex;
    _lightSpaceMatrix = lightSpaceMat;
    _shadowRadius = radius;
    _shadowDistance = distance;
    _activeShadowOrthoHalfSize = distance;
    updateShadowUBO(_shadowMap ? _activeShadowOrthoHalfSize : 0.0f);
}

glm::mat4 Rasterizer::computeLightSpaceMatrix(Camera& camera,
                                              const UpAxis upAxis) {
    const float shadowNear = camera.getNearPlane();
    const float shadowFar = std::min(camera.getFarPlane(), _shadowDistance);
    return computeLightSpaceMatrix(camera, upAxis, shadowNear, shadowFar);
}

std::array<float, Rasterizer::MaxShadowCascades>
Rasterizer::computeCascadeSplits(Camera& camera) {
    std::array<float, MaxShadowCascades> splits{};
    const float shadowNear = std::max(0.001f, camera.getNearPlane());
    const float shadowFar = std::max(
        shadowNear + 0.001f, std::min(camera.getFarPlane(), _shadowDistance));
    const float range = shadowFar - shadowNear;
    const float ratio = shadowFar / shadowNear;

    for (int i = 1; i <= _cascadeCount; ++i) {
        const float p =
            static_cast<float>(i) / static_cast<float>(_cascadeCount);
        const float logSplit = shadowNear * std::pow(ratio, p);
        const float uniformSplit = shadowNear + range * p;
        splits[i - 1] = glm::mix(uniformSplit, logSplit, _cascadeLambda);
    }
    return splits;
}

glm::mat4 Rasterizer::computeLightSpaceMatrix(Camera& camera,
                                              const UpAxis upAxis,
                                              float shadowNear,
                                              float shadowFar) {
    const glm::vec3 sunDir = -glm::normalize(_light.direction);
    glm::vec3 up =
        (std::abs(sunDir.y) < 0.99f) ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
    if (upAxis == UpAxis::Z)
        up = (std::abs(sunDir.z) < 0.99f) ? glm::vec3(0, 0, 1)
                                          : glm::vec3(1, 0, 0);

    shadowNear = std::max(0.001f, shadowNear);
    shadowFar = std::max(shadowNear + 0.001f, shadowFar);
    WorldFrustumPos frustumPos = camera.getFrustumPos(shadowNear, shadowFar);
    glm::vec3 corners[] = {
        frustumPos.nearLB, frustumPos.nearLT, frustumPos.nearRB,
        frustumPos.nearRT, frustumPos.farLB,  frustumPos.farLT,
        frustumPos.farRB,  frustumPos.farRT,
    };

    glm::vec3 frustumCenter(0.0f);
    for (const auto& corner : corners)
        frustumCenter += corner;
    frustumCenter /= 8.0f;

    const float cascadeRange = shadowFar - shadowNear;
    glm::vec3 lightPos = frustumCenter + sunDir * std::max(10.0f, cascadeRange);
    glm::mat4 lightView = glm::lookAt(lightPos, frustumCenter, up);
    float minZ = std::numeric_limits<float>::max();
    float maxZ = std::numeric_limits<float>::lowest();
    std::array<glm::vec3, 8> lightSpaceCorners;
    for (size_t i = 0; i < lightSpaceCorners.size(); ++i) {
        glm::vec3 lightSpaceCorner =
            glm::vec3(lightView * glm::vec4(corners[i], 1.0f));
        lightSpaceCorners[i] = lightSpaceCorner;
        minZ = std::min(minZ, lightSpaceCorner.z);
        maxZ = std::max(maxZ, lightSpaceCorner.z);
    }

    const float zPadding = std::max(5.0f, cascadeRange * 0.25f);
    glm::mat4 lightProj(1.0f);
    if (_useTightShadowFit) {
        const float casterMargin = std::max(1.0f, cascadeRange * 0.05f);
        float minX = std::numeric_limits<float>::max();
        float maxX = std::numeric_limits<float>::lowest();
        float minY = std::numeric_limits<float>::max();
        float maxY = std::numeric_limits<float>::lowest();
        for (const auto& corner : lightSpaceCorners) {
            minX = std::min(minX, corner.x);
            maxX = std::max(maxX, corner.x);
            minY = std::min(minY, corner.y);
            maxY = std::max(maxY, corner.y);
        }

        minX -= casterMargin;
        maxX += casterMargin;
        minY -= casterMargin;
        maxY += casterMargin;
        _activeShadowOrthoHalfSize =
            std::max((maxX - minX) * 0.5f, (maxY - minY) * 0.5f);
        lightProj = glm::ortho(minX, maxX, minY, maxY, -maxZ - zPadding,
                               -minZ + zPadding);
    } else {
        float frustumRadius = 0.0f;
        for (const auto& corner : corners)
            frustumRadius =
                std::max(frustumRadius, glm::length(corner - frustumCenter));
        frustumRadius += std::max(2.0f, cascadeRange * 0.25f);
        _activeShadowOrthoHalfSize = frustumRadius;
        lightProj =
            glm::ortho(-frustumRadius, frustumRadius, -frustumRadius,
                       frustumRadius, -maxZ - zPadding, -minZ + zPadding);
    }

    // Snap the projection to the shadow texel grid.
    glm::mat4 lightSpaceMatrix = lightProj * lightView;
    glm::vec4 shadowOrigin =
        lightSpaceMatrix * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);

    float halfSize = static_cast<float>(_shadowMapWH) / 2.0f;
    glm::vec4 shadowOriginPixels = shadowOrigin * halfSize;
    glm::vec4 roundedPixels = glm::round(shadowOriginPixels);
    glm::vec4 offsetPixels = roundedPixels - shadowOriginPixels;

    // Convert texel error back to NDC; depth does not need snapping.
    glm::vec4 offsetNDC = offsetPixels / halfSize;
    offsetNDC.z = 0.0f;
    offsetNDC.w = 0.0f;

    // Shift the projection onto the texel grid.
    lightProj[3] += offsetNDC;

    return lightProj * lightView;
}

void Rasterizer::computeShadowMatrices(Camera& camera, UpAxis upAxis) {
    _cascadeSplits = computeCascadeSplits(camera);
    if (!_useCsm) {
        _lightSpaceMatrix = computeLightSpaceMatrix(camera, upAxis);
        _cascadeOrthoHalfSizes[0] = _activeShadowOrthoHalfSize;
        return;
    }
    float cascadeNear = camera.getNearPlane();
    for (int i = 0; i < _cascadeCount; ++i) {
        const float cascadeFar = _cascadeSplits[i];
        _cascadeLightMatrices[i] =
            computeLightSpaceMatrix(camera, upAxis, cascadeNear, cascadeFar);
        _cascadeOrthoHalfSizes[i] = _activeShadowOrthoHalfSize;
        cascadeNear = cascadeFar;
    }

    _lightSpaceMatrix = _cascadeLightMatrices[0];
}

void Rasterizer::renderShadowMap(Camera& camera, UpAxis upAxis, bool enabled) {
    if (!enabled || !_shadowPass.singleDepthTarget() || _shadowDistance <= 0.0f) {
        // Initialization already uploads zero extent. Only invalidate a live map once.
        if (_shadowMap) {
            _shadowMap = nullptr;
            updateShadowUBO(0.0f);
        }
        return;
    }

    auto scope = _graphicsDevice->profileContext()->cpuScope("render/shadow");
    computeShadowMatrices(camera, upAxis);
    _shadowMap = _useCsm && _cascadeFbos[0] ? _cascadeFbos[0]->getDepthTexture()
                                            : _shadowFbo->getDepthTexture();
    updateShadowUBO(_shadowMap ? _activeShadowOrthoHalfSize : 0.0f);

    if (_useCsm) {
        for (int i = 0; i < _cascadeCount; ++i) {
            if (!_cascadeFbos[static_cast<size_t>(i)])
                continue;
            _lightSpaceMatrix = _cascadeLightMatrices[static_cast<size_t>(i)];
            _cascadeMaps[static_cast<size_t>(i)] =
                _cascadeFbos[static_cast<size_t>(i)]->getDepthTexture();
            updateShadowPassUBO(_cascadeLightMatrices[static_cast<size_t>(i)],
                                _cascadeOrthoHalfSizes[static_cast<size_t>(i)]);

            const int mapSize = _cascadeMapSizes[static_cast<size_t>(i)];
            drawShadowCasters(
                _shadowPass.cascadeDepthTarget(static_cast<size_t>(i)),
                mapSize, mapSize);
        }
        _lightSpaceMatrix = _cascadeLightMatrices[0];
        _shadowMap = _cascadeMaps[0];
        updateShadowUBO(_shadowMap ? _activeShadowOrthoHalfSize : 0.0f);
    } else {
        updateShadowPassUBO(_lightSpaceMatrix, _activeShadowOrthoHalfSize);
        drawShadowCasters(_shadowPass.singleDepthTarget(), _shadowMapWH, _shadowMapWH);
    }
}

void Rasterizer::drawShadowCasters(Backend::RenderTarget* target, int width, int height) {
    if (!target || width <= 0 || height <= 0)
        return;

    auto& casters = beginDrawList();
    for (auto& [key, inst] : _instancers) {
        if (inst.visibleCount() > 0 && inst.castsShadow() &&
            (_debugOverlayEnabled || !inst.material()->isDebugOnly()))
            casters.push_back(&inst);
    }
    const auto& prepared = _shadowPass.prepare(casters, _forwardPass.whiteTexture(), _tileRows != 0);

    auto encoder = _graphicsDevice->createCommandEncoder();
    auto pass = encoder->beginRenderPass(
        target, _graphicsDevice->profilePass("render/shadow"));
    pass->setViewport(0.0f, 0.0f, static_cast<float>(width),
                      static_cast<float>(height));
    _shadowPass.record(*pass, prepared);
    pass->end();
    auto commands = encoder->finish();
    _graphicsDevice->submit(*commands);
}

} // namespace KE
