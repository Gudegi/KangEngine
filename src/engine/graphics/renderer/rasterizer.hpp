#ifndef _RASTERIZER_HPP_
#define _RASTERIZER_HPP_

#include "engine/graphics/renderer/render_pipeline.hpp"
#include "engine/graphics/renderer/render_backend/render_backend.hpp"
#include "engine/graphics/renderer/selection_mask_pass.hpp"
#include "engine/graphics/renderer/picking_pass.hpp"
#include "engine/graphics/renderer/shader_library.hpp"
#include "engine/graphics/renderer/forward_pass.hpp"
#include "engine/graphics/renderer/shadow_pass.hpp"
#include "engine/graphics/renderer/skybox_pass.hpp"
#include "engine/graphics/renderer/debug_renderer.hpp"
#include "engine/graphics/renderer/text_renderer.hpp"
#include "engine/graphics/renderer/mesh_instancer.hpp"
#include "engine/graphics/renderer/renderer_types.hpp"
#include "engine/graphics/renderer/light.hpp"
#include "engine/graphics/backend/base/graphics_device.hpp"
#include "engine/scene/scene_backend.hpp"
#include "engine/scene/render/scene_render_bridge.hpp"
#include "engine/graphics/material/material.hpp"
#include "engine/scene/types/camera.hpp"
#include "geometry/bounds.hpp"
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include "utils/types.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace KE {

namespace Scene { struct RenderLightData; }

// ---------------------------------------------------------------------------
// Two-source transform ownership
//
// Source A — SceneGraph-driven
//   addRenderable(material, prim) -> scene input collects Prim state for batches
//   Use for: static geometry, any object the scene graph owns
//
// Source B — ExternalBuffer-driven
//   handle = addRenderable(material, prim)     // register once at setup
//   setRenderableColors(handle, colors)        // upload colors once
//   updateRenderableTransforms(handle, mats)   // upload transforms per frame
//   Use for: PhysX rigid bodies, large instanced crowds, anything with
//            per-frame external transform arrays
//
// Sources are split at the Rasterizer key level, so scene-graph objects and
// external simulation buffers can share shader/mesh/material without
// interfering. Legacy shader-only APIs are wrapped into ColorMaterial
// before they reach this layer.
// ---------------------------------------------------------------------------

class Rasterizer : public RenderPipeline {
  public:
    static constexpr int MaxShadowCascades = 4;

  private:
    friend class App;
    // Only borrowed during the final registration of a replacement scene.
    using UploadKey = std::tuple<const Scene::MeshData*, Material*,
                                 const Scene::SkinnedMeshData*>;
    using Uploads = std::multimap<UploadKey, MeshInstancer>;
    Uploads* _sceneUploads = nullptr;
    struct ScopedUploads {
        Rasterizer& rasterizer;
        Uploads* previous;

        ScopedUploads(Rasterizer& target, Uploads* uploads)
            : rasterizer(target),
              previous(std::exchange(target._sceneUploads, uploads)) {}
        ~ScopedUploads() { rasterizer._sceneUploads = previous; }
        ScopedUploads(const ScopedUploads&) = delete;
        ScopedUploads& operator=(const ScopedUploads&) = delete;
    };

    friend class NativeRenderSystem;
    friend class Renderer;
    void attachScenePrim(RenderableHandle handle, Scene::Prim& prim,
                         Scene::SceneRenderBridge& bridge);
    RenderableHandle
    registerSceneBatch(const Scene::RenderMeshData& mesh, Material* material,
                       const Scene::RenderInstanceData& instances,
                       const Scene::SkinnedMeshData* skinnedMesh = nullptr,
                       TransformSource source = TransformSource::SceneGraph);
    void removeSceneBatch(RenderableHandle handle);
    void invalidateSceneBatch(RenderableHandle handle);
    // =====================================================================
    // Scene Mesh Pipelines - batching and renderable registration
    // =====================================================================
    ShaderLibrary _shaderLibrary;
    struct InstancerKey {
        const Scene::MeshData* mesh;
        Material* material;
        TransformSource transformSource;
        const Scene::RenderInstanceData* instances = nullptr;
        size_t batchId = 0;
        bool operator<(const InstancerKey& o) const {
            if (mesh != o.mesh)
                return mesh < o.mesh;
            if (material != o.material)
                return material < o.material;
            if (transformSource != o.transformSource)
                return transformSource < o.transformSource;
            if (instances != o.instances)
                return std::less<const Scene::RenderInstanceData*>{}(
                    instances, o.instances);
            return batchId < o.batchId;
        }
    };
    std::map<InstancerKey, MeshInstancer> _instancers;
    // Shadow, opaque and transparent passes consume this list sequentially.
    std::vector<MeshInstancer*> _drawList;
    std::vector<MeshInstancer*>& beginDrawList();
    // Native compatibility adapter; Prim access stays outside static GPU batches.
    std::unordered_map<const MeshInstancer*, Scene::SceneRenderBridge*>
        _sceneBridges;
    // Only direct Rasterizer registrations own/collect bridges here.
    std::unordered_map<const MeshInstancer*,
                       std::unique_ptr<Scene::SceneRenderBridge>>
        _legacySceneBridges;
    // Retain immutable sources with the render batches; build BVHs on query.
    std::map<const Scene::MeshData*, Geometry::MeshBVH> _raycastMeshes;

    std::map<InstancerKey, RenderableHandle> _handleMap;
    std::vector<MeshInstancer*> _handleTable;
    std::vector<Backend::Buffer*> _cudaBuffers;
    std::vector<size_t> _cudaSlots;
    void collectCudaBuffers(const std::vector<RenderableHandle>& handles);
    std::vector<RenderableHandle> _freeHandles;
    size_t _nextBatchId = 1;
    struct PrimSourceRegistrations {
        // To specify which track is in the Scene panel
        uint32_t sceneGraph = 0;
        uint32_t external = 0;
    };
    std::unordered_map<const Scene::Prim*, PrimSourceRegistrations>
        _primSourceRegistrations;
    void registerPrimSource(Scene::Prim* prim, TransformSource source);
    void unregisterPrimSource(Scene::Prim* prim, TransformSource source);
    // Native resource creation consumes source data, never a Prim.
    RenderableHandle
    registerMeshBatch(const Scene::RenderMeshData& input, Material* material,
                      TransformSource source,
                      const Scene::SkinnedMeshData* skinnedMesh = nullptr,
                      const Scene::RenderInstanceData* instances = nullptr,
                      const SceneBatchState& state = {});

    struct RenderHookEntry {
        RenderHookHandle handle = InvalidRenderHook;
        RenderHookCallback callback;
    };
    std::array<std::vector<RenderHookEntry>, 2> _renderHooks;
    RenderHookHandle _nextRenderHook = 1;

    // =====================================================================
    // Debug Overlay / Text Pipelines
    // =====================================================================
    DebugRenderer _debugRenderer;
    TextRenderer _textRenderer;
    int _viewportWidth = 1;
    int _viewportHeight = 1;

    // =====================================================================
    // Shared Frame Data - camera and lighting
    // =====================================================================
    struct LightUniforms;
    struct ShadowUniforms;
    ShadowUniforms shadowUniforms(float activeOrthoHalfSize, bool csm) const;
    void computeShadowMatrices(Camera& camera, UpAxis upAxis);
    void renderTileShadows(Camera* cameras, int active, UpAxis upAxis);
    LightUniforms viewLights(const glm::mat4& view) const;
    int _tileRows = 0, _activeTiles = 0;
    bool _tileShadowsCleared = false;
    TileInstances _tileInstances;
    FrustumCullingPass _gpuCulling;
    std::unique_ptr<Backend::Buffer> _tileCameraUBO, _tileLightUBO, _tileShadowUBO;
    size_t tileLimit(const RenderViewBatch& batch) const;
    void beginTiles(int rows, bool color);
    void updateTiles(Camera* cameras, const CameraTiles& tiles, size_t strip,
                     const RenderViewBatch& batch);
    void endTiles();

    glm::mat4 _viewProjection{1.0f};
    std::unique_ptr<Backend::Buffer> _cameraUBO;
    std::unique_ptr<Backend::Buffer> _lightUBO;
    std::unique_ptr<Backend::Buffer> _shadowUBO;
    DirectionalLight _light;
    std::vector<PointLight> _pointLights;
    std::vector<SpotLight> _spotLights;
    std::vector<RectLightInstance> _rectLights;
    glm::vec3 _domeRadiance{0.0f};
    bool _lightDirty = true;

    // =====================================================================
    // Shadow Depth Pipeline - depth targets, CSM, and immutable variants
    // =====================================================================
    std::unique_ptr<Backend::Framebuffer> _shadowFbo; // depth-only
    int _shadowMapWH = 4096;
    std::array<int, MaxShadowCascades> _cascadeMapSizes{4096, 2048, 1024, 1024};
    std::array<std::unique_ptr<Backend::Framebuffer>, MaxShadowCascades>
        _cascadeFbos;
    std::array<Backend::Texture*, MaxShadowCascades> _cascadeMaps{};
    ShadowPass _shadowPass;

    // =====================================================================
    // Opaque Vertex-Color Forward Pipeline - first main-scene RHI path
    // =====================================================================
    ForwardPass _forwardPass;

    // =====================================================================
    // Skybox Pipeline - cubemap resource and immutable background draw
    // =====================================================================
    SkyboxPass _skyboxPass;

    // =====================================================================
    // Selection Mask Pipeline - opaque, alpha-mask, and skinned variants
    // =====================================================================
    SelectionMaskPass _selectionMaskPass;
    PickingPass _pickingPass;
    std::unique_ptr<PickingPass> _inspectionPass;
    std::unique_ptr<PickingPass> _surfacePass;

    // Shadow configuration and per-frame cascade state.
    float _shadowRadius = 3.0f;
    int _shadowPcfSamples = 16;
    float _shadowDistance = 20.0f; // 0 = shadow disabled
    float _activeShadowOrthoHalfSize = 0.0f;
    glm::mat4 _lightSpaceMatrix{1.f};
    Backend::Texture* _shadowMap = nullptr;
    // CSM
    bool _useCsm = false;
    bool _debugCsmCascadeTint = false;
    bool _useTightShadowFit = true;
    int _cascadeCount = 3;
    // Blends uniform and logarithmic cascade splits: 0=uniform, 1=log.
    float _cascadeLambda = 0.55f;
    std::array<float, MaxShadowCascades> _cascadeSplits{};
    std::array<float, MaxShadowCascades> _cascadeOrthoHalfSizes{};
    std::array<glm::mat4, MaxShadowCascades> _cascadeLightMatrices{};

    // =====================================================================
    // Frustum Culling / Renderer Diagnostics
    // =====================================================================
    Geometry::Frustum _viewFrustum;
    int _viewEnvId = -1;
    bool _frustumCullingEnabled = true;
    bool _debugOverlayEnabled = true;
    bool _transparentBackground = false;
    bool _wireframeEnabled = false;
    bool _debugRenderAABB = false;
    int _cullingTotalBatches = 0;
    int _cullingCulledBatches = 0;
    int _cullingTotalInstances = 0;
    int _cullingCulledInstances = 0;

    // =====================================================================
    // Shadow Depth Pipeline - private operations
    // =====================================================================
    void updateShadowUBO(float activeOrthoHalfSize);
    void initShadowRhi();
    void rebuildShadowSamplingBindings(Backend::Texture* fallbackTexture);
    void initForwardRhi();

    // =====================================================================
    // Selection Mask Pipeline - private operations
    // =====================================================================

    // Shadow matrix/caster operations.
    void updateShadowPassUBO(const glm::mat4& lightSpaceMatrix,
                             float activeOrthoHalfSize);
    void setShadowMap(Backend::Texture* tex, const glm::mat4& lightSpaceMat,
                      float radius, float distance);
    void drawShadowCasters(Backend::RenderTarget* target, int width, int height);

    // =====================================================================
    // Scene / Skybox / Transparent / Debug Pipelines - private operations
    // =====================================================================
    bool hasRenderHooks() const {
        return !_renderHooks[0].empty() || !_renderHooks[1].empty();
    }
    void resetCullingStats();
    void updateDebugRenderAABB();
    Backend::Texture* activeShadowTexture() const;
    void renderOpaquePass(Backend::Texture* shadowTexture,
                          Backend::RenderTarget* sceneDrawTarget,
                          Backend::RenderPassEncoder* shared = nullptr);
    void renderSkyboxPass(const glm::mat4& view, const glm::mat4& proj,
                          Backend::RenderTarget* sceneDrawTarget,
                          Backend::RenderPassEncoder* shared = nullptr);
    void renderTransparentPass(Backend::Texture* shadowTexture,
                               Backend::RenderTarget* sceneDrawTarget,
                          Backend::RenderPassEncoder* shared = nullptr);
    void renderDebugOverlayPass(Backend::RenderTarget* sceneDrawTarget,
                                Backend::RenderPassEncoder* shared = nullptr);
    void recordRenderHooks(RenderHookPhase phase,
                           Backend::RenderTarget* sceneDrawTarget);

  public:
    Rasterizer(Backend::GraphicsDevice* graphicsDevice);
    Backend::BindGroupLayout* sceneFrameBindGroupLayout() const {
        return _forwardPass.frameLayout();
    }
    ShaderLibrary& shaderLibrary() { return _shaderLibrary; }
    const ShaderLibrary& shaderLibrary() const { return _shaderLibrary; }
    RenderHookHandle addRenderHook(RenderHookPhase phase,
                                   RenderHookCallback callback);
    bool removeRenderHook(RenderHookHandle handle);

    // =====================================================================
    // Lighting API
    // =====================================================================
    void setLight(const DirectionalLight& light) {
        _light = light;
        _lightDirty = true;
    }
    const DirectionalLight& getLight() const { return _light; }
    void setPointLights(std::vector<PointLight> lights) {
        if (lights.size() > MaxPointLights)
            lights.resize(MaxPointLights);
        _pointLights = std::move(lights);
        _lightDirty = true;
    }
    const std::vector<PointLight>& getPointLights() const {
        return _pointLights;
    }
    void setSpotLights(std::vector<SpotLight> lights) {
        if (lights.size() > MaxSpotLights)
            lights.resize(MaxSpotLights);
        _spotLights = std::move(lights);
        _lightDirty = true;
    }
    const std::vector<SpotLight>& getSpotLights() const { return _spotLights; }
    void setRectLights(std::vector<RectLightInstance> lights);
    void setSceneLights(const Scene::RenderLightData& lights);
    void setDomeRadiance(glm::vec3 radiance) { _domeRadiance = radiance; }

    // =====================================================================
    // Shadow Depth / CSM API
    // =====================================================================
    void setShadowDistance(float distance) {
        _shadowDistance = std::max(0.0f, distance);
    }
    float getShadowDistance() const { return _shadowDistance; }
    void setShadowPcfSamples(int samples) {
        _shadowPcfSamples = std::clamp(samples, 1, 16);
        updateShadowUBO(_shadowMap ? _activeShadowOrthoHalfSize : 0.0f);
    }
    int getShadowPcfSamples() const { return _shadowPcfSamples; }
    void setUseCsm(bool enabled) { _useCsm = enabled; }
    bool getUseCsm() const { return _useCsm; }
    void setDebugCsmCascadeTint(bool enabled) {
        _debugCsmCascadeTint = enabled;
    }
    bool getDebugCsmCascadeTint() const { return _debugCsmCascadeTint; }
    void setUseTightShadowFit(bool enabled) { _useTightShadowFit = enabled; }
    bool getUseTightShadowFit() const { return _useTightShadowFit; }
    void setCascadeCount(int count) {
        _cascadeCount = std::clamp(count, 1, MaxShadowCascades);
    }
    int getCascadeCount() const { return _cascadeCount; }
    void setCascadeLambda(float lambda) {
        _cascadeLambda = std::clamp(lambda, 0.0f, 1.0f);
    }
    float getCascadeLambda() const { return _cascadeLambda; }
    const std::array<float, MaxShadowCascades>& getCascadeSplits() const {
        return _cascadeSplits;
    }
    Backend::Framebuffer* getCascadeShadowFbo(int index) {
        if (index < 0 || index >= _cascadeCount)
            return nullptr;
        return _cascadeFbos[static_cast<size_t>(index)].get();
    }
    void renderShadowMap(Camera& camera, UpAxis upAxis, bool enabled = true);
    glm::mat4 computeLightSpaceMatrix(Camera& camera, const UpAxis upAxis);
    std::array<float, MaxShadowCascades> computeCascadeSplits(Camera& camera);
    glm::mat4 computeLightSpaceMatrix(Camera& camera, const UpAxis upAxis,
                                      float shadowNear, float shadowFar);
    Backend::Framebuffer* getShadowFbo() { return _shadowFbo.get(); }

    // =====================================================================
    // Culling / Renderer Diagnostics API
    // =====================================================================
    void setFrustumCullingEnabled(bool enabled) {
        _frustumCullingEnabled = enabled;
    }
    bool transparentBackground() const { return _transparentBackground; }

    // Camera-only options must be restored even if drawing fails.
    class CameraPass {
      public:
        CameraPass(Rasterizer& renderer, bool includeDebug, bool transparent)
            : _renderer(renderer), _overlay(renderer._debugOverlayEnabled),
              _wireframe(renderer._wireframeEnabled), _tint(renderer._debugCsmCascadeTint),
              _transparent(renderer._transparentBackground) {
            renderer._transparentBackground = transparent;
            if (!includeDebug) {
                renderer._debugOverlayEnabled = false;
                renderer._wireframeEnabled = false;
                renderer._debugCsmCascadeTint = false;
            }
        }
        ~CameraPass() {
            if (_renderer._tileRows)
                _renderer.endTiles();
            if (_renderer._viewEnvId >= 0)
                _renderer.selectEnvironment(-1);
            _renderer._debugOverlayEnabled = _overlay;
            _renderer._wireframeEnabled = _wireframe;
            _renderer._debugCsmCascadeTint = _tint;
            _renderer._transparentBackground = _transparent;
        }
      private:
        Rasterizer& _renderer;
        bool _overlay, _wireframe, _tint, _transparent;
    };
    void setWireframeEnabled(bool enabled) { _wireframeEnabled = enabled; }
    std::optional<bool> gpuFrustumCulling() const { return _gpuCulling.enabled; }
    void setGpuFrustumCulling(std::optional<bool> enabled) { _gpuCulling.enabled = enabled; }
    bool isFrustumCullingEnabled() const { return _frustumCullingEnabled; }
    void setBackgroundSettings(const BackgroundSettings& settings);
    void setDebugRenderAABB(bool enabled) { _debugRenderAABB = enabled; }
    bool getDebugRenderAABB() const { return _debugRenderAABB; }
    int getCullingTotalBatches() const { return _cullingTotalBatches; }
    int getCullingCulledBatches() const { return _cullingCulledBatches; }
    int getCullingTotalInstances() const { return _cullingTotalInstances; }
    int getCullingCulledInstances() const { return _cullingCulledInstances; }

    // =====================================================================
    // Renderable Registration / Simulation Buffer API
    // =====================================================================
    RenderableHandle addRenderable(
        Material* material, Scene::Prim* prim,
        TransformSource transformSource = TransformSource::SceneGraph);
    RenderableHandle addSkinnedRenderable(
        Material* material, Scene::Prim* prim,
        const Scene::SkinnedMeshData& skinnedMesh,
        TransformSource transformSource = TransformSource::SceneGraph);
    void removePrim(RenderableHandle handle, Scene::Prim* prim);
    void removePrim(Scene::Prim* prim);

    void
    updateRenderableTransforms(RenderableHandle handle,
                               const std::vector<glm::mat4>& transforms,
                               const std::vector<glm::vec4>* colors = nullptr);
    void setRenderableExternalBuffer(RenderableHandle handle,
                                     const ExternalBufferDesc& desc);
    std::vector<Sim::GpuArrayView> mapRenderableCudaTransformBuffers(
        const std::vector<RenderableHandle>& handles, const TransformCounts& count,
        int deviceId, uint64_t streamHandle);
    void unmapRenderableCudaTransformBuffers(
        const std::vector<RenderableHandle>& handles, int deviceId,
        uint64_t streamHandle);

    void setRenderableColors(RenderableHandle handle,
                             const std::vector<glm::vec4>& colors);

    // Disable back-face culling for this instancer (e.g. cloth, thin surfaces).
    void setRenderableDoubleSided(RenderableHandle handle,
                                  bool doubleSided = true);
    void setRenderableCastsShadow(RenderableHandle handle,
                                  bool castsShadow = true);
    // Mask performs alpha cutoff in opaque/depth passes; Blend selects the
    // transparent pass. Cutoff is ignored by Opaque and Blend.
    void setRenderableAlphaMode(RenderableHandle handle, AlphaMode mode,
                                float cutoff = 0.5f);
    void setRenderableTexture(RenderableHandle handle, Backend::Texture* tex,
                              TextureRole role);
    void setRenderableTexture(RenderableHandle handle, Backend::Texture* tex,
                              int slot = 0);
    // CPU triangle query: excludes skinning, dynamic geometry and GPU transforms.
    RayPickResult raycast(const Geometry::Ray& ray) const;
    RenderPickHit raycastHit(const Geometry::Ray& ray) const;
    RayPickResult rayPick(const Geometry::Ray& ray) const {
        return raycast(ray);
    }
    RayPickResult pickScreen(glm::vec2 ndc, const glm::mat4& view,
                              const glm::mat4& projection, int width, int height);
    void requestScreenPick(glm::vec2 ndc, const glm::mat4& view,
                           const glm::mat4& projection, int width, int height);
    std::optional<RayPickResult> pollScreenPick() {
        return _pickingPass.pollPick();
    }
    Backend::Texture* renderInspection(const glm::mat4& view,
                                        const glm::mat4& projection, int width,
                                        int height, const RenderViewSettings& settings);
    void releaseInspection() { _inspectionPass.reset(); }
    void cullSurfaceView(Camera& camera, const RenderViewBatch& batch);
    PickingPass& prepareSurfaces(const RenderViewBatch& batch, const CameraTiles& tiles);
    int32_t segmentationId(RenderableHandle handle, Scene::Prim& prim, int row) const;
    bool getRenderableInstanceTransform(RenderableHandle handle,
                                        int instanceIndex,
                                        glm::mat4& outTransform) const;
    bool setRenderableInstanceTransform(RenderableHandle handle,
                                        int instanceIndex,
                                        const glm::mat4& transform);

    // Deformable mesh: update vertex positions + normals each frame.
    void updateRenderableGeometry(RenderableHandle handle,
                                  const std::vector<glm::vec3>& positions,
                                  const std::vector<glm::vec3>& normals);
    void updateRenderableSkinningMatrices(
        RenderableHandle handle, const std::vector<glm::mat4>& boneMatrices);

    // =====================================================================
    // Debug Overlay API
    // =====================================================================
    void logDebugLines(const std::string& path,
                       const std::vector<glm::vec3>& starts,
                       const std::vector<glm::vec3>& ends,
                       const std::vector<glm::vec4>& colors = {},
                       float width = 1.0f, bool hidden = false,
                       bool overlay = false);
    void logDebugAxes(const std::string& path, const glm::mat4& transform,
                      float length = 1.0f, float width = 1.0f,
                      bool hidden = false, bool overlay = false);
    void logDebugAxes(const std::string& path, const glm::vec3& origin,
                      const glm::vec3& xAxis, const glm::vec3& yAxis,
                      const glm::vec3& zAxis, float length = 1.0f,
                      float width = 1.0f, bool hidden = false,
                      bool overlay = false);
    void clearDebugLines(const std::string& path);
    void logDebugPoints(const std::string& path,
                        const std::vector<glm::vec3>& points,
                        const std::vector<glm::vec4>& colors = {},
                        float size = 6.0f, bool hidden = false,
                        bool overlay = false);
    void clearDebugPoints(const std::string& path);
    RenderDebugDraw& debugDraw() { return _debugRenderer; }
    RenderTextDraw& textDraw() { return _textRenderer; }
    void setDebugVisible(const std::string& path, bool visible);
    void removeDebug(const std::string& path);
    void removeAllDebug();
    void setWorldText(const std::string& path, const WorldTextDesc& desc);
    void setWorldTextString(const std::string& path, std::string text);
    void setWorldTextPosition(const std::string& path,
                              const glm::vec3& position);
    void setWorldTextHidden(const std::string& path, bool hidden);
    void removeWorldText(const std::string& path);
    void clearWorldText();
    void setScreenText(const std::string& path, const ScreenTextDesc& desc);
    void setScreenTextString(const std::string& path, std::string text);
    void setScreenTextPosition(const std::string& path,
                               const glm::vec2& position);
    void setScreenTextHidden(const std::string& path, bool hidden);
    void removeScreenText(const std::string& path);
    void clearScreenText();

    // =====================================================================
    // Viewport / Skybox API
    // =====================================================================
    void setViewportSize(int width, int height) {
        _viewportWidth = std::max(width, 1);
        _viewportHeight = std::max(height, 1);
    }

    void setSkybox(const std::string& path, UpAxis upAxis = UpAxis::Y);
    void setSkybox(const std::vector<std::string>& paths,
                   UpAxis upAxis = UpAxis::Y);

    // =====================================================================
    // Frame Rendering / Selection Pipeline API
    // =====================================================================
    void updateFrameData(const glm::mat4& view, const glm::mat4& proj);
    // All views share one set of instance buffers, including shadow casters.
    void updateInstanceData();
    void restoreCulledInstances();
    void selectEnvironment(int envId);
    void updateViewData(const glm::mat4& view, const glm::mat4& proj);
    void render(const glm::mat4& view, const glm::mat4& proj,
                Backend::RenderTarget* sceneDrawTarget) override;
    void recordCamera(const glm::mat4& view, const glm::mat4& proj,
                      Backend::RenderTarget* target, Backend::RenderPassEncoder& pass);
    bool buildPrimSelection(Scene::Prim* prim,
                            RayPickResult& outSelection) const;
    bool getPrimTransformSource(const Scene::Prim* prim,
                                TransformSource& outSource) const;
    RayPickResult resolvePick(const RenderPickHit& hit) const;
    // Returns the mask's conservative UV bounds (min.xy, max.xy), origin bottom left.
    glm::vec4 renderSelectionMaskPass(const RenderPickHit& selection,
                                      Backend::Framebuffer* target, int width,
                                      int height);
};

} // namespace KE

#endif
