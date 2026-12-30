#include "native_render_system.hpp"
#include "engine/graphics/renderer/camera_tiles.hpp"
#include "engine/graphics/renderer/rasterizer.hpp"
#include "engine/graphics/renderer/selection_outline_processor.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_extension.hpp"
#include "engine/scene/scene_resource_manager.hpp"
#include "engine/scene/types/camera.hpp"
#ifdef KANGENGINE_USE_CUDA
#include "engine/graphics/backend/base/cuda_image_utils.hpp"
#endif

#include <stdexcept>
#include <set>
#include <filesystem>

namespace KE {

namespace {

RenderImage readFramebuffer(Backend::Framebuffer* framebuffer, bool flipY,
                            bool withAlpha = false) {
    if (!framebuffer)
        throw std::runtime_error("No completed scene frame is available");
    const auto* color = framebuffer->getColorTexture();
    return {color->getWidth(), color->getHeight(),
            framebuffer->readColorPixels(flipY, withAlpha), Backend::colorChannels(withAlpha)};
}

} // namespace

NativeRenderSystem::NativeRenderSystem(Backend::GraphicsDevice& device,
                                       Renderer& renderer)
    : _device(device), _renderer(renderer) {}

NativeRenderSystem::~NativeRenderSystem() {
#ifdef KANGENGINE_USE_CUDA
    // Torch may have restored a different current device since the last capture.
    if (_cudaOutput) {
        Backend::CudaInteropDevice device(_cudaOutput->deviceId);
        _cudaOutput.reset();
    }
#endif
}

void NativeRenderSystem::setBackgroundColor(const glm::vec4& color) {
    _renderer.settings().background.backgroundColor = color;
}

void NativeRenderSystem::setGroundStyle(const BackgroundSettings& settings) {
    const auto color = _renderer.settings().background.backgroundColor;
    _renderer.settings().background = settings;
    _renderer.settings().background.backgroundColor = color;
}

void NativeRenderSystem::setExposure(float exposure) {
    _renderer.settings().exposure = exposure;
}

RenderDebugDraw& NativeRenderSystem::debugDraw() {
    return _renderer.native().rasterizer().debugDraw();
}

RenderTextDraw& NativeRenderSystem::textDraw() {
    return _renderer.native().rasterizer().textDraw();
}

RenderPickHit NativeRenderSystem::raycast(
    const Geometry::Ray& ray, const std::function<bool(uint64_t)>&) const {
    return _renderer.native().rasterizer().raycastHit(ray);
}

void NativeRenderSystem::initialize(int width, int height) {
    if (_device.supportsImageReadback())
        _imageReadback = _device.createImageReadback();
    _width = width;
    _height = height;
    Backend::FramebufferDesc sceneFramebufferDesc;
    sceneFramebufferDesc.width = _width;
    sceneFramebufferDesc.height = _height;
    sceneFramebufferDesc.stencil = true;
    // Resolve once after all scene draws, before post-processing and readback.
    sceneFramebufferDesc.msaaSamples = 0;
    sceneFramebufferDesc.colorFormat = Backend::FramebufferColorFormat::RGBA16F;
    _framebuffer = _device.createFramebuffer(sceneFramebufferDesc);
    rebuildSceneRenderTarget();
    _selectionMaskFramebuffer =
        _device.createFramebuffer({_width, _height, false, false, 0});

    _rasterizer = std::make_unique<Rasterizer>(&_device);
    _postProcessor = std::make_unique<PostProcessor>();
    _postProcessor->init(&_device, _width, _height);
    _selectionOutlineProcessor = std::make_unique<SelectionOutlineProcessor>();
    if (capabilities().selectionOutline)
        _selectionOutlineProcessor->init(&_device, _width, _height);
    _renderer.bind(&_device, _rasterizer.get(), _postProcessor.get(),
                   _selectionOutlineProcessor.get());
    _renderer.setViewportSize(_width, _height);
}

void NativeRenderSystem::resize(int width, int height) {
    _output = nullptr;
    _width = width;
    _height = height;
    _framebuffer->resize(width, height);
    rebuildSceneRenderTarget();
    _selectionMaskFramebuffer->resize(width, height);
    _postProcessor->resize(width, height);
    if (capabilities().selectionOutline)
        _selectionOutlineProcessor->resize(width, height);
    _renderer.setViewportSize(width, height);
}

void NativeRenderSystem::prepareFrame(Camera& camera, UpAxis upAxis) {
    if (_viewSettings.mode == RenderViewMode::RGB)
        _rasterizer->renderShadowMap(camera, upAxis);
}

bool NativeRenderSystem::supportsViewMode(RenderViewMode mode) const {
    return mode == RenderViewMode::RGB || mode == RenderViewMode::Depth ||
           mode == RenderViewMode::Normals || mode == RenderViewMode::ObjectIds;
}

void NativeRenderSystem::setViewSettings(const RenderViewSettings& settings) {
    _viewSettings = settings;
}

void NativeRenderSystem::syncFrame(const glm::mat4& view,
                                   const glm::mat4& projection) {
    syncMaterials();
    _rasterizer->updateViewData(view, projection);
}

void NativeRenderSystem::syncMaterials() {
    // Streaming updates may replace textures shared by several materials.
    // Retire them only after every material has rebound its texture pointers.
    for (auto& [definition, texture] : _materialTextures)
        texture.used = false;
    for (auto& [source, material] : _sourceMaterials)
        updateMaterialSource(*source, *material);
    for (auto it = _materialTextures.begin(); it != _materialTextures.end();) {
        if (!it->second.used)
            it = _materialTextures.erase(it);
        else
            ++it;
    }
}

void NativeRenderSystem::bindLegacyMaterial(
    const Scene::RenderMaterialSource& source, Material* material) {
    if (material)
        _legacyMaterials[&source] = material;
    else
        _legacyMaterials.erase(&source);
}

RenderableHandle NativeRenderSystem::registerSceneBatch(
    const Scene::RenderMeshData& mesh,
    const Scene::RenderMaterialSource& material,
    const Scene::RenderInstanceData& instances, TransformSource source,
    const Scene::SkinnedMeshData* skinnedMesh) {
    auto legacy = _legacyMaterials.find(&material);
    Material* native =
        legacy == _legacyMaterials.end() ? nullptr : legacy->second;
    bool createdSource = false;
    if (!native) {
        auto it = _sourceMaterials.find(&material);
        if (it == _sourceMaterials.end()) {
            std::unique_ptr<Material> created;
            switch (material.values.shadingModel) {
            case MaterialShadingModel::Color:
                created = std::make_unique<ColorMaterial>();
                break;
            case MaterialShadingModel::Phong:
                created = std::make_unique<PhongMaterial>();
                break;
            case MaterialShadingModel::PBR:
                created = std::make_unique<PBRMaterial>();
                break;
            default:
                throw std::invalid_argument(
                    "Native backend does not support this material model");
            }
            updateMaterialSource(material, *created);
            it = _sourceMaterials.emplace(&material, std::move(created)).first;
            createdSource = true;
        }
        native = it->second.get();
    }
    try {
        const auto handle = _rasterizer->registerSceneBatch(
            mesh, native, instances, skinnedMesh, source);
        if (handle == InvalidHandle && createdSource)
            _sourceMaterials.erase(&material);
        if (handle != InvalidHandle)
            _batchMaterials[handle] = &material;
        return handle;
    } catch (...) {
        if (createdSource)
            _sourceMaterials.erase(&material);
        throw;
    }
}

void NativeRenderSystem::removeSceneBatch(RenderableHandle handle) {
    _rasterizer->removeSceneBatch(handle);
    const auto found = _batchMaterials.find(handle);
    if (found == _batchMaterials.end())
        return;
    const auto* source = found->second;
    _batchMaterials.erase(found);
    const bool used = std::any_of(
        _batchMaterials.begin(), _batchMaterials.end(),
        [source](const auto& entry) { return entry.second == source; });
    if (!used) {
        _legacyMaterials.erase(source);
        if (_sourceMaterials.erase(source) && _sourceMaterials.empty())
            _materialTextures.clear();
    }
}

void NativeRenderSystem::updateMaterialSource(
    const Scene::RenderMaterialSource& source, Material& material) {
    const auto& value = source.values;
    if (value.hasNativeTextures)
        throw std::invalid_argument(
            "Material has unresolved Native texture bindings");
    if (value.shadingModel != material.shadingModel())
        throw std::invalid_argument(
            "Register a new material source to change its shading model");

    auto texture = [&](const char* slot) -> Backend::Texture* {
        const auto entry = source.textures.find(slot);
        if (entry == source.textures.end())
            return nullptr;
        const auto& definition = entry->second.second;
        if (!definition)
            throw std::invalid_argument("Texture source is missing");
        auto found = _materialTextures.find(definition);
        if (found == _materialTextures.end()) {
            auto image = _renderer.native().createTexture(*definition);
            if (!image)
                throw std::runtime_error("Failed to create material texture: " +
                                         definition->path);
            found = _materialTextures
                        .emplace(definition, MaterialTexture{std::move(image)})
                        .first;
        }
        found->second.used = true;
        return found->second.image.get();
    };
    if (auto* color = dynamic_cast<ColorMaterial*>(&material)) {
        for (const auto& [slot, resource] : source.textures)
            if (slot != "base_color_texture" && slot != "normal_texture")
                throw std::invalid_argument("Unsupported Color texture slot: " + slot);
        color->setStyle(value.colorStyle);
        color->baseColorTexture = texture("base_color_texture");
        color->normalTexture = texture("normal_texture");
    } else if (auto* phong = dynamic_cast<PhongMaterial*>(&material)) {
        for (const auto& [slot, resource] : source.textures)
            if (slot != "diffuse_map" && slot != "specular_map" &&
                slot != "alpha_map" && slot != "normal_map")
                throw std::invalid_argument("Unsupported Phong texture slot: " +
                                            slot);
        phong->ambient = value.ambient;
        phong->diffuse = glm::vec3(value.baseColor);
        phong->specular = value.specular;
        phong->shininess = value.shininess;
        phong->diffuseMap = texture("diffuse_map");
        phong->specularMap = texture("specular_map");
        phong->alphaMap = texture("alpha_map");
        phong->normalMap = texture("normal_map");
    } else if (auto* pbr = dynamic_cast<PBRMaterial*>(&material)) {
        for (const auto& [slot, resource] : source.textures)
            if (slot != "base_color_texture" && slot != "normal_texture" &&
                slot != "metallic_roughness_texture" &&
                slot != "metallic_texture" && slot != "roughness_texture" &&
                slot != "ao_texture" && slot != "orm_texture" &&
                slot != "emissive_texture" && slot != "opacity_texture")
                throw std::invalid_argument("Unsupported PBR texture slot: " +
                                            slot);
        pbr->baseColor = value.baseColor;
        pbr->metallic = value.metallic;
        pbr->roughness = value.roughness;
        pbr->emissiveColor = value.emissiveColor;
        pbr->emissiveStrength = value.emissiveStrength;
        pbr->baseColorTexture = texture("base_color_texture");
        pbr->normalTexture = texture("normal_texture");
        pbr->metallicRoughnessTexture = texture("metallic_roughness_texture");
        pbr->metallicTexture = texture("metallic_texture");
        pbr->roughnessTexture = texture("roughness_texture");
        pbr->aoTexture = texture("ao_texture");
        pbr->ormTexture = texture("orm_texture");
        pbr->emissiveTexture = texture("emissive_texture");
        pbr->opacityTexture = texture("opacity_texture");
    }
    material.setUnlit(value.unlit);
}

void NativeRenderSystem::setSceneBatchState(RenderableHandle handle,
                                            const SceneBatchState& state) {
    _rasterizer->setRenderableDoubleSided(handle, state.doubleSided);
    _rasterizer->setRenderableCastsShadow(handle, state.castsShadow);
    _rasterizer->setRenderableAlphaMode(handle, state.alphaMode,
                                        state.alphaCutoff);
}

void NativeRenderSystem::updateRenderableTransforms(
    RenderableHandle handle, const std::vector<glm::mat4>& transforms,
    const std::vector<glm::vec4>* colors) {
    _rasterizer->updateRenderableTransforms(handle, transforms, colors);
}

void NativeRenderSystem::setRenderableExternalBuffer(
    RenderableHandle handle, const ExternalBufferDesc& desc) {
    _rasterizer->setRenderableExternalBuffer(handle, desc);
}

bool NativeRenderSystem::getRenderableInstanceTransform(
    RenderableHandle handle, int instanceIndex, glm::mat4& outTransform) const {
    return _rasterizer->getRenderableInstanceTransform(handle, instanceIndex,
                                                       outTransform);
}

bool NativeRenderSystem::setRenderableInstanceTransform(
    RenderableHandle handle, int instanceIndex, const glm::mat4& transform) {
    return _rasterizer->setRenderableInstanceTransform(handle, instanceIndex,
                                                       transform);
}

void NativeRenderSystem::setRenderableColors(
    RenderableHandle handle, const std::vector<glm::vec4>& colors) {
    _rasterizer->setRenderableColors(handle, colors);
}

void NativeRenderSystem::updateRenderableGeometry(
    RenderableHandle handle, const std::vector<glm::vec3>& positions,
    const std::vector<glm::vec3>& normals) {
    _rasterizer->updateRenderableGeometry(handle, positions, normals);
}

void NativeRenderSystem::updateRenderableSkinningMatrices(
    RenderableHandle handle, const std::vector<glm::mat4>& boneMatrices) {
    _rasterizer->updateRenderableSkinningMatrices(handle, boneMatrices);
}

void NativeRenderSystem::syncScene(const Scene::RenderSceneFrame& scene) {
    if (scene.incremental && scene.objects.empty() &&
        scene.removedObjects.empty()) {
        if (scene.lightingChanged) {
            syncLights(scene.lighting);
            _sceneLighting = scene.lighting;
        }
        return;
    }
    std::set<Scene::RenderInstanceId> ids;
    for (const auto& object : scene.objects) {
        if (!object.id || !ids.insert(object.id).second)
            throw std::invalid_argument(
                "Scene update requires unique nonzero instance IDs");
    }
    auto objects =
        scene.incremental ? _sceneObjects : decltype(_sceneObjects){};
    for (auto id : scene.removedObjects)
        objects.erase(id);
    for (const auto& object : scene.objects)
        objects[object.id] = object;
    Scene::RenderSceneFrame snapshot;
    snapshot.lighting = scene.lightingChanged ? scene.lighting : _sceneLighting;
    snapshot.objects.reserve(objects.size());
    for (const auto& [id, object] : objects)
        snapshot.objects.push_back(object);
    syncSceneSnapshot(snapshot);
    _sceneObjects = std::move(objects);
    _sceneLighting = std::move(snapshot.lighting);
}

void NativeRenderSystem::validateLights(
    const Scene::RenderLightData& lighting) {
    size_t rectangleCount = 0;
    for (const auto& source : lighting.lights)
        rectangleCount +=
            std::holds_alternative<Scene::RectLight>(source.light);
    if (rectangleCount > MaxRectLights)
        throw std::invalid_argument(
            "Native supports at most 16 visible RectLights");
}

void NativeRenderSystem::validateStaticObject(
    const Scene::RenderObjectSource& object) {
    if (object.mesh.resource == Scene::InvalidResourceHandle ||
        object.materialResource == Scene::InvalidResourceHandle ||
        !object.mesh.mesh || object.mesh.mesh->vertices.empty() ||
        object.mesh.mesh->indices.empty())
        throw std::invalid_argument(
            "Static scene requires registered triangle meshes");
    const auto& material = object.material;
    if (object.alphaMode != AlphaMode::Opaque ||
        material.shadingModel != MaterialShadingModel::PBR || material.unlit ||
        material.hasNativeTextures || material.baseColor.a != 1.0f ||
        object.color.a != 1.0f || !object.mesh.mesh->colors.empty())
        throw std::invalid_argument(
            "Static scene requires opaque lit PBR and source textures");
}

void NativeRenderSystem::syncSceneSnapshot(
    const Scene::RenderSceneFrame& scene) {
    // Reject unsupported inputs before changing the last accepted scene.
    validateLights(scene.lighting);
    std::set<Scene::ResourceHandle> textureIds;
    for (const auto& object : scene.objects) {
        validateStaticObject(object);
        const SceneBatchKey key{object.mesh.resource, object.materialResource,
                                object.doubleSided, object.castsShadow,
                                object.geometry ? object.id : 0};
        if (object.geometry) {
            const auto& geometry = *object.geometry;
            if (geometry.positions.size() !=
                    object.mesh.mesh->vertices.size() ||
                (!geometry.normals.empty() &&
                 geometry.normals.size() != geometry.positions.size()))
                throw std::invalid_argument(
                    "Dynamic geometry must match the source vertex count");
        }
        auto existing = _sceneBatches.find(key);
        if (existing != _sceneBatches.end() &&
            existing->second->mesh.mesh != object.mesh.mesh)
            throw std::invalid_argument(
                "Register a new resource to replace static geometry");
        for (const auto& [slot, resource] : object.textures) {
            if (slot != "base_color_texture" ||
                resource.first == Scene::InvalidResourceHandle ||
                !resource.second)
                throw std::invalid_argument(
                    "Static scene supports base-color texture sources only");
            textureIds.insert(resource.first);
            if (!_sceneTextures.count(resource.first) &&
                !resource.second->path.empty() &&
                !std::filesystem::is_regular_file(resource.second->path))
                throw std::invalid_argument(
                    "Texture source file does not exist: " +
                    resource.second->path);
        }
    }

    // Decode/upload new images once; retained source identities reuse GPU
    // state.
    for (const auto& object : scene.objects) {
        for (const auto& [slot, resource] : object.textures) {
            if (_sceneTextures.count(resource.first))
                continue;
            const auto& source = *resource.second;
            auto texture = _renderer.native().createTexture(source);
            if (!texture)
                throw std::runtime_error("Failed to create scene texture: " +
                                         source.path);
            _sceneTextures.emplace(resource.first, std::move(texture));
        }
    }
    for (auto& [key, batch] : _sceneBatches) {
        batch->instances.transforms.clear();
        batch->instances.colors.clear();
        batch->instances.ids.clear();
        batch->instances.pickable.clear();
    }

    std::set<SceneBatchKey> liveBatches;
    for (const auto& object : scene.objects) {
        const SceneBatchKey key{object.mesh.resource, object.materialResource,
                                object.doubleSided, object.castsShadow,
                                object.geometry ? object.id : 0};
        liveBatches.insert(key);
        auto& entry = _sceneBatches[key];
        if (!entry) {
            entry = std::make_unique<SceneBatch>();
            entry->mesh = object.mesh;
        }
        auto& batch = *entry;
        const auto& value = object.material;
        batch.material.baseColor = value.baseColor;
        batch.material.metallic = value.metallic;
        batch.material.roughness = value.roughness;
        batch.material.emissiveColor = value.emissiveColor;
        batch.material.emissiveStrength = value.emissiveStrength;
        auto texture = object.textures.find("base_color_texture");
        auto* baseColorTexture =
            texture == object.textures.end()
                ? nullptr
                : _sceneTextures.at(texture->second.first).get();
        if (batch.material.baseColorTexture != baseColorTexture) {
            // Hidden batches also retain bindings to textures being released.
            _rasterizer->invalidateSceneBatch(batch.handle);
            batch.material.baseColorTexture = baseColorTexture;
        }
        if (batch.handle == InvalidHandle) {
            batch.materialSource.values = value;
            bindLegacyMaterial(batch.materialSource, &batch.material);
            batch.handle = registerSceneBatch(batch.mesh, batch.materialSource,
                                              batch.instances);
            if (batch.handle == InvalidHandle)
                throw std::runtime_error(
                    "Failed to register static scene batch");
            setSceneBatchState(batch.handle,
                               {object.doubleSided, object.castsShadow,
                                AlphaMode::Opaque, 0.5f});
        }
        if (object.geometry != batch.geometry) {
            updateRenderableGeometry(
                batch.handle,
                object.geometry ? object.geometry->positions
                                : object.mesh.mesh->vertices,
                object.geometry ? object.geometry->normals
                                : object.mesh.mesh->normals);
            batch.geometry = object.geometry;
        }
        if (object.visible) {
            batch.instances.transforms.push_back(object.world);
            batch.instances.colors.push_back(object.color);
            batch.instances.ids.push_back(object.id);
            batch.instances.pickable.push_back(object.pickable);
        }
    }

    // Remove GPU borrowers before releasing their source
    // arrays/materials/images.
    for (auto it = _sceneBatches.begin(); it != _sceneBatches.end();) {
        if (liveBatches.count(it->first)) {
            ++it;
            continue;
        }
        auto& batch = *it->second;
        removeSceneBatch(batch.handle);
        bindLegacyMaterial(batch.materialSource, nullptr);
        it = _sceneBatches.erase(it);
    }
    for (auto it = _sceneTextures.begin(); it != _sceneTextures.end();) {
        if (textureIds.count(it->first))
            ++it;
        else
            it = _sceneTextures.erase(it);
    }
    syncLights(scene.lighting);
}

void NativeRenderSystem::syncLights(const Scene::RenderLightData& lighting) {
    _rasterizer->setSceneLights(lighting);
}

void NativeRenderSystem::beginFrame() {
    // Exports are transient. A sensor may skip several viewport frames.
    if (_captureUse == CaptureUse::Idle)
        for (auto& capture : _captures)
            capture.reset();
    else if (_captureUse == CaptureUse::Export)
        _captureUse = CaptureUse::Idle;

    _sceneClearColor = _renderer.settings().background.backgroundColor;
    if (_device.getBackendType() == Backend::BackendType::WebGPU &&
        _viewSettings.mode == RenderViewMode::RGB) {
        _scenePass = ScenePass::ClearPending;
        return;
    }

    _scenePass = ScenePass::Split;
    clearScene();
}

void NativeRenderSystem::clearScene() {
    rebuildSceneClearTarget(_sceneClearColor);
    auto encoder = _device.createCommandEncoder();
    auto pass = encoder->beginRenderPass(_sceneClearTarget.get(),
                                         _device.profilePass("render/clear"));
    recordSceneBackground(*pass);
    pass->end();
    auto commands = encoder->finish();
    _device.submit(*commands);
}

void NativeRenderSystem::recordSceneBackground(Backend::RenderPassEncoder& pass) {
    if (_renderer.native().viewportGradient && _viewSettings.mode == RenderViewMode::RGB &&
        !_rasterizer->transparentBackground())
        _renderer.native().recordViewportGradient(pass);
}

void NativeRenderSystem::renderScene(const glm::mat4& view,
                                     const glm::mat4& projection,
                                     bool wireframe) {
    if (_viewSettings.mode != RenderViewMode::RGB) {
        _inspectionImage = _rasterizer->renderInspection(
            view, projection, _width, _height, _viewSettings);
        return;
    }
    _rasterizer->setWireframeEnabled(wireframe);
    _renderer.applyBackgroundSettings();

    // Hooks can be registered after beginFrame() and removed before endFrame().
    if (_scenePass != ScenePass::Split && _rasterizer->hasRenderHooks()) {
        _scenePass = ScenePass::Split;
        clearScene();
    }
    if (_scenePass == ScenePass::Split) {
        _rasterizer->render(view, projection, _sceneDrawTarget.get());
        return;
    }

    rebuildSceneClearTarget(_sceneClearColor);
    auto encoder = _device.createCommandEncoder();
    auto* target = _sceneClearTarget.get();
    auto pass = encoder->beginRenderPass(target, _device.profilePass("render/scene"));
    recordSceneBackground(*pass);
    _rasterizer->resetCullingStats();
    _rasterizer->recordCamera(view, projection, target, *pass);
    if (_rasterizer->_debugOverlayEnabled)
        _rasterizer->renderDebugOverlayPass(target, pass.get());
    pass->end();
    auto commands = encoder->finish();
    _device.submit(*commands);
    _scenePass = ScenePass::Resolved;
}

void NativeRenderSystem::requestPick(const RenderPickRequest& request) {
    _pickResult.reset();
#ifdef __EMSCRIPTEN__
    _rasterizer->requestScreenPick(request.ndc, request.view,
                                   request.projection, request.width,
                                   request.height);
    _pickResult = RenderPickResult{request.id, request.frame, {}};
#else
    const auto hit =
        _rasterizer->pickScreen(request.ndc, request.view, request.projection,
                                request.width, request.height);
    _pickResult = RenderPickResult{request.id, request.frame, hit};
#endif
}

std::optional<RenderPickResult> NativeRenderSystem::pollPick() {
#ifdef __EMSCRIPTEN__
    if (!_pickResult)
        return std::nullopt;
    const auto hit = _rasterizer->pollScreenPick();
    if (!hit)
        return std::nullopt;
    _pickResult->hit = *hit;
#endif
    auto result = _pickResult;
    _pickResult.reset();
    return result;
}

RenderPickHit
NativeRenderSystem::sceneObjectSelection(Scene::RenderInstanceId id) const {
    for (const auto& [key, batch] : _sceneBatches) {
        const auto& ids = batch->instances.ids;
        auto found = std::find(ids.begin(), ids.end(), id);
        if (found == ids.end())
            continue;
        RenderPickHit hit;
        hit.hit = true;
        hit.handle = batch->handle;
        hit.sceneInstanceId = id;
        hit.instanceIndex = int(found - ids.begin());
        return hit;
    }
    return {};
}

void NativeRenderSystem::endFrame(const RenderPickHit& selection,
                                  bool presentToScreen) {
    if (_viewSettings.mode != RenderViewMode::RGB && _inspectionImage) {
        _postProcessor->process(_inspectionImage, 1.0f, ToneMapMode::None, 1.0f,
                                {});
        _output = _postProcessor->getOutputFramebuffer();
        if (presentToScreen)
            present();
        return;
    }
    if (_scenePass == ScenePass::ClearPending) {
        // A frame without renderScene() still needs its own resolved background.
        clearScene();
    } else if (_scenePass == ScenePass::Split) {
        auto encoder = _device.createCommandEncoder();
        auto pass = encoder->beginRenderPass(
            _sceneRenderTarget.get(),
            _device.profilePass("render/final_resolve"));
        pass->end();
        auto commands = encoder->finish();
        _device.submit(*commands);
    }

    Backend::Texture* finalSource = _framebuffer->getColorTexture();

    if (capabilities().selectionOutline &&
        _selectionOutlineProcessor->config().enabled && selection.hit &&
        selection.handle != InvalidHandle && selection.instanceIndex >= 0) {
        const auto bounds = _rasterizer->renderSelectionMaskPass(
            selection, _selectionMaskFramebuffer.get(), _width, _height);
        if (bounds.z > bounds.x && bounds.w > bounds.y) {
            _selectionOutlineProcessor->renderOutlineCompositePass(
                finalSource, _selectionMaskFramebuffer->getColorTexture(), bounds);
            finalSource = _selectionOutlineProcessor->getResult();
        }
    }

    auto postScope = _device.profileContext()->cpuScope("render/post");
    postProcess(*_postProcessor, finalSource);
    if (_inspectionImage) {
        // Release only after post-processing no longer borrows this texture.
        _rasterizer->releaseInspection();
        _inspectionImage = nullptr;
    }
    _output = _postProcessor->getOutputFramebuffer();
    if (presentToScreen)
        present();
}

void NativeRenderSystem::present() {
    auto cpuBlit = _device.profileContext()->cpuScope("render/native_blit");
    auto gpuBlit = _device.profileExternalScope("render/native_blit");
    _postProcessor->blitToScreen(_width, _height);
}

void NativeRenderSystem::postProcess(PostProcessor& post,
                                     Backend::Texture* source,
                                     bool straightAlpha, int tileRows,
                                     Backend::CommandEncoder* shared) {
    const auto& settings = _renderer.settings();
    post.process(source, settings.gamma, settings.toneMapMode,
                 settings.toneMapExposure, settings.bloom, settings.exposure,
                 straightAlpha, tileRows, shared);
}

NativeRenderSystem::CameraTarget&
NativeRenderSystem::cameraTarget(int width, int height, bool capture,
                                 bool msaa, bool postprocess) {
    _renderer.applyBackgroundSettings();
    syncMaterials();
    auto& slot = _captures[int(msaa) + 2 * int(postprocess)];
    if (capture && !slot) {
        slot = std::make_unique<CameraTarget>();
        slot->resources = std::make_unique<OffscreenTarget>(_device, msaa, !postprocess);
    }
    auto& target = capture ? *slot : _preview;
    if (!target.scene) {
        Backend::FramebufferDesc desc;
        desc.width = width;
        desc.height = height;
        desc.stencil = true;
        desc.colorFormat = postprocess ? Backend::FramebufferColorFormat::RGBA16F
                                       : Backend::FramebufferColorFormat::RGBA8;
        auto scene = _device.createFramebuffer(desc);
        if (postprocess) {
            target.post = std::make_unique<PostProcessor>();
            target.post->init(&_device, width, height);
        }
        target.scene = std::move(scene);
    } else {
        const auto* color = target.scene->getColorTexture();
        if (color->getWidth() != width || color->getHeight() != height) {
            target.scene->resize(width, height);
            if (target.post)
                target.post->resize(width, height);
        }
    }

    return target;
}

void NativeRenderSystem::drawCamera(CameraTarget& target, const glm::mat4& view,
                                    const glm::mat4& projection, int width,
                                    int height, Backend::CommandEncoder* shared) {
    if (!_rasterizer->_tileRows)
        _rasterizer->updateViewData(view, projection);
    _renderer.native().renderSceneToFramebuffer(
        view, projection, target.scene.get(), width, height, true,
        target.resources.get(), shared);
    if (target.post)
        postProcess(*target.post, target.scene->getColorTexture(),
                    _rasterizer->transparentBackground(), std::max(1, _rasterizer->_tileRows), shared);
}

Backend::Texture*
NativeRenderSystem::renderCameraPreview(const glm::mat4& view,
                                        const glm::mat4& projection, int width,
                                        int height, RenderImage* capture) {
    auto& target = cameraTarget(width, height, capture != nullptr);
    drawCamera(target, view, projection, width, height);
    if (capture) {
        *capture = readFramebuffer(target.post->getOutputFramebuffer(), true,
                                   _rasterizer->transparentBackground());
        _captureUse = CaptureUse::Export;
    }
    return target.post->getResult();
}

void NativeRenderSystem::renderViews(const RenderViewBatch& batch) {
    const bool bloom = batch.pixels && batch.postprocess && _renderer.settings().bloom.enabled;
    const bool hooks = _rasterizer->hasRenderHooks();
    if (hooks && batch.pixels && (!batch.msaa || !batch.postprocess))
        throw std::invalid_argument("Custom draws require the default camera color format and MSAA");
    const CameraTiles tiles(batch, batch.tiled ? _rasterizer->tileLimit(batch) : 1,
                            !batch.pixels || (!batch.shadows && !bloom),
                            _tileReadback);
    const int capacity = tiles.capacity;
    const int width = batch.width * tiles.columns;
    const int height = batch.height * tiles.rows;
#ifdef KANGENGINE_USE_CUDA
    const Backend::CudaImageBatch destination{
        width, height, tiles.count, batch.count * batch.width * batch.height,
        batch.pixels, batch.withAlpha,
        batch.surfaces.depth, batch.surfaces.normals, batch.surfaces.segmentation,
        batch.cuda.handle, batch.width, batch.height};
    std::optional<Backend::CudaInteropDevice> device;
    if (batch.cuda) {
        Backend::checkCudaInterop(device.emplace(batch.cuda.deviceId).status, "camera CUDA device");
        Backend::validateCudaImages(destination, batch.cuda.deviceId);
        if (_cudaOutput && _cudaOutput->deviceId != batch.cuda.deviceId)
            throw std::invalid_argument("Camera outputs must remain on the rendering GPU");
        if (!_cudaOutput)
            _cudaOutput = _device.createCudaImageOutput(batch.cuda.deviceId);
    }
#endif
    Rasterizer::CameraPass pass(*_rasterizer, false, batch.withAlpha);
    auto* target = batch.pixels ? &cameraTarget(width, height, true, batch.msaa, batch.postprocess)
                                : nullptr;
    if (capacity > 1)
        _rasterizer->beginTiles(capacity, target != nullptr);
    if (!target)
        syncMaterials();
    auto* output = target ? (target->post ? target->post->getOutputFramebuffer() : target->scene.get())
                          : nullptr;
    auto* surfaces = batch.surfaces ? &_rasterizer->prepareSurfaces(batch, tiles) : nullptr;
    const float aspect = float(batch.width) / batch.height;
    if (_tileCameras.size() < size_t(capacity))
        _tileCameras.resize(capacity);
    Scene::CameraProjection lens;
    for (size_t strip = 0; strip < tiles.count; ++strip) {
        const size_t first = strip * capacity;
        const int active = tiles.activeViews(strip);
        for (int row = 0; row < active; ++row) {
            const auto& source = batch.cameras[first + row];
            lens.verticalFovDegrees = source.verticalFov;
            lens.nearPlane = source.nearPlane;
            lens.farPlane = source.farPlane;
            _tileCameras[row].setSceneView(source.world, lens, aspect);
        }

        if (capacity > 1) {
            _rasterizer->updateTiles(_tileCameras.data(), tiles, strip, batch);
        } else if (batch.envIds) {
            _rasterizer->selectEnvironment(batch.envIds[first]);
        } else if (strip && target) {
            _rasterizer->restoreCulledInstances();
        }

        if (surfaces && capacity == 1)
            _rasterizer->cullSurfaceView(_tileCameras.front(), batch);
        auto* attachments = surfaces
            ? surfaces->captureSurfaces(_tileCameras.data(), batch, tiles, strip)
            : nullptr;
        // Submit before the next group overwrites tile uniforms. Bloom
        // reuses its blur parameters and needs its own submit boundaries.
        auto encoder = target && !hooks && !bloom ? _device.createCommandEncoder() : nullptr;
        if (target) {
            auto& camera = _tileCameras.front();
            if (capacity == 1)
                _rasterizer->renderShadowMap(camera, batch.upAxis, batch.shadows);
            drawCamera(*target, camera.getViewMatrix(), camera.getProjMatrix(),
                       width, height, encoder.get());
            if (encoder && (!batch.cuda || _device.getBackendType() != Backend::BackendType::WebGPU)) {
                auto commands = encoder->finish();
                _device.submit(*commands);
                encoder.reset();
            }
        }

#ifdef KANGENGINE_USE_CUDA
        if (batch.cuda) {
            _cudaOutput->capture(destination, strip, output, attachments, encoder.get());
            continue;
        }
#endif
        if (output)
            tiles.read(batch.pixels, batch.imageBytes, strip,
                       [&](uint8_t* dst, size_t bytes, size_t index, size_t count, int tail) {
                           output->readColorPixelsInto(dst, bytes, true, batch.withAlpha,
                                                       index, count, tail);
                       });
    }
    if (target)
        _captureUse = CaptureUse::Views;
}

Backend::Framebuffer* NativeRenderSystem::previewFramebuffer() const {
    return _preview.post ? _preview.post->getOutputFramebuffer() : nullptr;
}

RenderImage NativeRenderSystem::readImage(bool flipY) {
    return readFramebuffer(_output, flipY);
}

std::optional<uint64_t> NativeRenderSystem::requestImage(bool flipY) {
    if (!_imageReadback)
        return RenderBackend::requestImage(flipY);
    if (!_output)
        throw std::runtime_error("No completed scene frame is available");
    if (!_imageReadback->request(_output->getColorTexture(),
                                _nextImageRequestId, flipY))
        return std::nullopt;
    return _nextImageRequestId++;
}

std::optional<RenderImageCapture> NativeRenderSystem::pollImage() {
    if (!_imageReadback)
        return RenderBackend::pollImage();
    auto result = _imageReadback->poll();
    if (!result)
        return std::nullopt;
    return RenderImageCapture{
        result->requestId,
        {result->width, result->height, std::move(result->pixels)}};
}

RenderImage NativeRenderSystem::readImageResized(int width, int height,
                                                 bool flipY) {
    if (!_output)
        throw std::runtime_error("No completed scene frame is available");
    return {width, height,
            _output->readColorPixelsResized(width, height, flipY)};
}

RenderImage NativeRenderSystem::readCameraPreview(bool flipY, bool withAlpha) {
    return readFramebuffer(previewFramebuffer(), flipY, withAlpha);
}

int NativeRenderSystem::sampleCount() const {
    return _sceneRenderTarget->getSampleCount();
}

void NativeRenderSystem::rebuildSceneRenderTarget() {
    if (!_framebuffer || _width <= 0 || _height <= 0)
        return;

    _sceneRenderTarget.reset();
    _sceneDrawTarget.reset();
    _sceneClearTarget.reset();
    _sceneMsaaDepthStencilView.reset();
    _sceneResolveColorView.reset();
    _sceneMsaaColorView.reset();
    _sceneMsaaDepthStencil.reset();
    _sceneMsaaColor.reset();

    Backend::TextureResourceDesc colorDesc;
    colorDesc.extent = {static_cast<uint32_t>(_width),
                        static_cast<uint32_t>(_height), 1};
    colorDesc.format = Backend::TextureFormat::RGBA16Float;
    colorDesc.usage = Backend::TextureUsage::RenderAttachment;
    colorDesc.sampleCount = 4;
    colorDesc.label = "main_scene_msaa_color";
    _sceneMsaaColor = _device.createTexture(colorDesc);

    Backend::TextureResourceDesc depthDesc;
    depthDesc.extent = colorDesc.extent;
    depthDesc.format = Backend::TextureFormat::Depth24Stencil8;
    depthDesc.usage = Backend::TextureUsage::RenderAttachment;
    depthDesc.sampleCount = 4;
    depthDesc.label = "main_scene_msaa_depth_stencil";
    _sceneMsaaDepthStencil = _device.createTexture(depthDesc);

    Backend::TextureViewDesc colorViewDesc;
    colorViewDesc.format = Backend::TextureFormat::RGBA16Float;
    colorViewDesc.label = "main_scene_msaa_color_view";
    _sceneMsaaColorView =
        _device.createTextureView(_sceneMsaaColor.get(), colorViewDesc);

    Backend::TextureViewDesc resolveViewDesc;
    resolveViewDesc.format = Backend::TextureFormat::RGBA16Float;
    resolveViewDesc.label = "main_scene_resolve_color_view";
    _sceneResolveColorView = _device.createTextureView(
        _framebuffer->getColorTexture(), resolveViewDesc);

    Backend::TextureViewDesc depthViewDesc;
    depthViewDesc.format = Backend::TextureFormat::Depth24Stencil8;
    depthViewDesc.aspect = Backend::TextureAspect::All;
    depthViewDesc.label = "main_scene_msaa_depth_stencil_view";
    _sceneMsaaDepthStencilView =
        _device.createTextureView(_sceneMsaaDepthStencil.get(), depthViewDesc);

    Backend::RenderPassDesc passDesc;
    passDesc.label = "main_scene_msaa_pass";
    passDesc.colorAttachments = {{_sceneMsaaColorView.get(),
                                  _sceneResolveColorView.get(),
                                  Backend::LoadOp::Load,
                                  Backend::StoreOp::Store,
                                  {}}};
    passDesc.depthStencilAttachment =
        Backend::DepthStencilAttachmentDesc{_sceneMsaaDepthStencilView.get(),
                                            Backend::LoadOp::Load,
                                            Backend::StoreOp::Store,
                                            1.0f,
                                            Backend::LoadOp::Load,
                                            Backend::StoreOp::Store,
                                            0};
    _sceneRenderTarget = _device.createRenderTarget(passDesc);

    passDesc.label = "main_scene_msaa_draw_pass";
    passDesc.colorAttachments[0].resolveTarget = nullptr;
    _sceneDrawTarget = _device.createRenderTarget(passDesc);
}

void NativeRenderSystem::rebuildSceneClearTarget(const glm::vec4& clearColor) {
    if (!_sceneMsaaColorView || !_sceneMsaaDepthStencilView)
        return;
    auto* resolve = _scenePass == ScenePass::Split ? nullptr : _sceneResolveColorView.get();
    if (_sceneClearTarget) {
        const auto& color = _sceneClearTarget->getDesc().colorAttachments.front();
        const auto& current = color.clearValue;
        if (color.resolveTarget == resolve && current.r == clearColor.r &&
            current.g == clearColor.g && current.b == clearColor.b && current.a == clearColor.a)
            return;
    }

    const auto store = resolve ? Backend::StoreOp::Discard : Backend::StoreOp::Store;
    Backend::RenderPassDesc passDesc;
    passDesc.label = resolve ? "main_scene_pass" : "main_scene_clear_pass";
    passDesc.colorAttachments = {
        {_sceneMsaaColorView.get(),
         resolve,
         Backend::LoadOp::Clear,
         store,
         {clearColor.r, clearColor.g, clearColor.b, clearColor.a}}};
    passDesc.depthStencilAttachment =
        Backend::DepthStencilAttachmentDesc{_sceneMsaaDepthStencilView.get(),
                                            Backend::LoadOp::Clear,
                                            store,
                                            1.0f,
                                            Backend::LoadOp::Clear,
                                            store,
                                            0};
    _sceneClearTarget = _device.createRenderTarget(passDesc);
}

} // namespace KE
