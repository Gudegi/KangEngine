#pragma once

// Owns Native frame resources and execution for App rendering and camera
// previews.

#include "engine/graphics/renderer/renderer.hpp"
#include "engine/graphics/material/material.hpp"
#include "utils/types.hpp"
#include "engine/scene/render/render_scene_data.hpp"

#include <map>
#include <tuple>

namespace KE {

class NativeRenderSystem final : public RenderBackend {
  public:
    // Renderer releases offscreen targets before this system.
    NativeRenderSystem(Backend::GraphicsDevice& device, Renderer& renderer);
    ~NativeRenderSystem() override;
    NativeRenderSystem(const NativeRenderSystem&) = delete;
    NativeRenderSystem& operator=(const NativeRenderSystem&) = delete;

    RenderBackendCapabilities capabilities() const override {
        RenderBackendCapabilities caps{true, true, true, true, true, true,
                                       true, false, true, true,
                                       _device.supportsImageReadback()};
#ifndef __EMSCRIPTEN__
        caps.multiViewRgb = true;
        caps.multiViewRgba = true;
        caps.viewSurfaces = true;
        caps.viewTiles = true;
        caps.viewCuda = _device.supportsCudaImageBatch();
        caps.viewEnvironments = true;
        caps.viewShadows = true;
#endif
        return caps;
    }
    void initialize(int width, int height) override;
    bool supportsViewMode(RenderViewMode mode) const override;
    void setViewSettings(const RenderViewSettings& settings) override;
    void setBackgroundColor(const glm::vec4& color) override;
    void setGroundStyle(const BackgroundSettings& settings) override;
    void setExposure(float exposure) override;
    RenderDebugDraw& debugDraw() override;
    RenderTextDraw& textDraw() override;
    RenderPickHit
    raycast(const Geometry::Ray& ray,
            const std::function<bool(uint64_t)>& filter) const override;
    void resize(int width, int height) override;
    static void validateLights(const Scene::RenderLightData& lighting);
    static void validateStaticObject(const Scene::RenderObjectSource& object);
    void syncScene(const Scene::RenderSceneFrame& scene) override;
    void syncLights(const Scene::RenderLightData& lights) override;
    RenderableHandle registerSceneBatch(
        const Scene::RenderMeshData& mesh,
        const Scene::RenderMaterialSource& material,
        const Scene::RenderInstanceData& instances,
        TransformSource source = TransformSource::SceneGraph,
        const Scene::SkinnedMeshData* skinnedMesh = nullptr) override;
    void removeSceneBatch(RenderableHandle handle) override;
    // Legacy GPU texture fields remain Native-only; nullptr removes the
    // binding.
    void bindLegacyMaterial(const Scene::RenderMaterialSource& source,
                            Material* material);
    void setSceneBatchState(RenderableHandle handle,
                            const SceneBatchState& state) override;
    void
    updateRenderableTransforms(RenderableHandle handle,
                               const std::vector<glm::mat4>& transforms,
                               const std::vector<glm::vec4>* colors) override;
    void setRenderableExternalBuffer(RenderableHandle handle,
                                     const ExternalBufferDesc& desc) override;
    bool getRenderableInstanceTransform(RenderableHandle handle,
                                        int instanceIndex,
                                        glm::mat4& outTransform) const override;
    bool setRenderableInstanceTransform(RenderableHandle handle,
                                        int instanceIndex,
                                        const glm::mat4& transform) override;
    void setRenderableColors(RenderableHandle handle,
                             const std::vector<glm::vec4>& colors) override;
    void
    updateRenderableGeometry(RenderableHandle handle,
                             const std::vector<glm::vec3>& positions,
                             const std::vector<glm::vec3>& normals) override;
    void updateRenderableSkinningMatrices(
        RenderableHandle handle,
        const std::vector<glm::mat4>& boneMatrices) override;
    void syncFrame(const glm::mat4& view, const glm::mat4& projection) override;
    void renderViews(const RenderViewBatch& batch) override;
    // Prepare shadows after scene synchronization and interaction callbacks.
    void prepareFrame(Camera& camera, UpAxis upAxis) override;
    void beginFrame() override;
    void renderScene(const glm::mat4& view, const glm::mat4& projection,
                     bool wireframe) override;
    // Call after custom scene draws; the result excludes UI overlays.
    void requestPick(const RenderPickRequest& request) override;
    std::optional<RenderPickResult> pollPick() override;
    // Resolve snapshot object identity after batch regrouping; no Prim is
    // required.
    RenderPickHit sceneObjectSelection(Scene::RenderInstanceId id) const;
    void endFrame(const RenderPickHit& selection,
                  bool presentToScreen) override;
    Backend::Texture* renderCameraPreview(const glm::mat4& view,
                                          const glm::mat4& projection,
                                          int width, int height,
                                          RenderImage* capture = nullptr);

    Backend::Framebuffer* outputFramebuffer() const { return _output; }
    Backend::Framebuffer* previewFramebuffer() const;
    RenderImage readImage(bool flipY) override;
    RenderImage readImageResized(int width, int height, bool flipY) override;
    std::optional<uint64_t> requestImage(bool flipY) override;
    std::optional<RenderImageCapture> pollImage() override;
    RenderImage readCameraPreview(bool flipY, bool withAlpha = false);
    int sampleCount() const;
    void rebuildSceneRenderTarget();
    void rebuildSceneClearTarget(const glm::vec4& clearColor);

  private:
    std::optional<RenderPickResult> _pickResult;
    void clearScene();
    void recordSceneBackground(Backend::RenderPassEncoder& pass);
    void present();
    Backend::GraphicsDevice& _device;
    Renderer& _renderer;
    std::unique_ptr<Backend::ImageReadback> _imageReadback;
    std::unique_ptr<Backend::CudaImageOutput> _cudaOutput;
    uint64_t _nextImageRequestId = 1;
    struct SceneBatch {
        Scene::RenderMeshData mesh;
        std::shared_ptr<const Scene::RenderGeometryData> geometry;
        PBRMaterial material;
        Scene::RenderMaterialSource materialSource;
        Scene::RenderInstanceData instances;
        RenderableHandle handle = InvalidHandle;
    };
    using SceneBatchKey =
        std::tuple<Scene::ResourceHandle, Scene::ResourceHandle, bool, bool,
                   Scene::RenderInstanceId>;
    // Rasterizer borrows these arrays/materials and is destroyed first.
    std::map<SceneBatchKey, std::unique_ptr<SceneBatch>> _sceneBatches;
    std::map<Scene::RenderInstanceId, Scene::RenderObjectSource> _sceneObjects;
    Scene::RenderLightData _sceneLighting;
    void syncSceneSnapshot(const Scene::RenderSceneFrame& scene);
    std::map<const Scene::RenderMaterialSource*, Material*> _legacyMaterials;
    std::map<RenderableHandle, const Scene::RenderMaterialSource*> _batchMaterials;
    std::map<const Scene::RenderMaterialSource*, std::unique_ptr<Material>>
        _sourceMaterials;
    void updateMaterialSource(const Scene::RenderMaterialSource& source,
                              Material& material);
    void syncMaterials();
    struct MaterialTexture {
        std::unique_ptr<Backend::Texture> image;
        bool used = false;
    };
    std::map<std::shared_ptr<const Scene::TextureSourceResource>,
             MaterialTexture>
        _materialTextures;
    std::map<Scene::ResourceHandle, std::unique_ptr<Backend::Texture>>
        _sceneTextures;
    int _width = 0;
    int _height = 0;
    RenderViewSettings _viewSettings;
    Backend::Texture* _inspectionImage = nullptr;
    // Main Scene Pipeline: RHI-owned 4x MSAA attachments resolve into the
    // legacy framebuffer's single-sample color texture during migration.
    std::unique_ptr<Backend::Framebuffer> _framebuffer;
    std::unique_ptr<Backend::Texture> _sceneMsaaColor;
    std::unique_ptr<Backend::Texture> _sceneMsaaDepthStencil;
    std::unique_ptr<Backend::TextureView> _sceneMsaaColorView;
    std::unique_ptr<Backend::TextureView> _sceneResolveColorView;
    std::unique_ptr<Backend::TextureView> _sceneMsaaDepthStencilView;
    // WebGPU can defer the clear until the first draw. Split passes keep
    // MSAA data alive through the last custom draw.
    enum class ScenePass { ClearPending, Split, Resolved };
    ScenePass _scenePass = ScenePass::Split;
    glm::vec4 _sceneClearColor{};
    std::unique_ptr<Backend::RenderTarget> _sceneClearTarget;
    std::unique_ptr<Backend::RenderTarget> _sceneDrawTarget;
    std::unique_ptr<Backend::RenderTarget> _sceneRenderTarget;
    std::unique_ptr<Backend::Framebuffer> _selectionMaskFramebuffer;
    struct CameraTarget {
        std::unique_ptr<Backend::Framebuffer> scene;
        std::unique_ptr<PostProcessor> post;
        std::unique_ptr<OffscreenTarget> resources;
    };
    CameraTarget _preview;
    std::vector<Camera> _tileCameras;
    std::vector<uint8_t> _tileReadback;
    CameraTarget& cameraTarget(int width, int height, bool capture,
                               bool msaa = true, bool postprocess = true);
    void drawCamera(CameraTarget& target, const glm::mat4& view,
                    const glm::mat4& projection, int width, int height,
                    Backend::CommandEncoder* shared = nullptr);
    std::array<std::unique_ptr<CameraTarget>, 4> _captures;
    enum class CaptureUse { Idle, Export, Views };
    CaptureUse _captureUse = CaptureUse::Idle;
    void postProcess(PostProcessor& post, Backend::Texture* source,
                     bool straightAlpha = false, int tileRows = 1,
                     Backend::CommandEncoder* shared = nullptr);
    std::unique_ptr<PostProcessor> _postProcessor;
    std::unique_ptr<SelectionOutlineProcessor> _selectionOutlineProcessor;
    std::unique_ptr<Rasterizer> _rasterizer;
    Backend::Framebuffer* _output = nullptr;
};

} // namespace KE
