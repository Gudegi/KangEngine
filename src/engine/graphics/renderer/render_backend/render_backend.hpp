#pragma once

// Scene batches, dynamic updates, frame execution, and capture for renderers.

#include "engine/graphics/renderer/render_backend/render_image.hpp"
#include "engine/graphics/renderer/render_backend/render_picking.hpp"
#include "engine/graphics/renderer/renderer_types.hpp"
#include "engine/graphics/renderer/render_backend/render_debug_draw.hpp"
#include "engine/graphics/renderer/render_backend/render_text_draw.hpp"
#include "engine/graphics/renderer/render_backend/render_view.hpp"
#include "utils/types.hpp"

#include <glm/mat4x4.hpp>
#include <functional>
#include <stdexcept>
#include <optional>
#include <vector>

namespace KE {

class Camera;
namespace Scene {
struct RenderCameraSource;
struct RenderSceneFrame;
struct RenderLightData;
struct RenderMeshData;
struct RenderMaterialSource;
struct RenderInstanceData;
struct SkinnedMeshData;
} // namespace Scene

struct RenderBackendCapabilities {
    bool screenPresentation = false;
    bool selectionOutline = false;
    bool wireframe = false;
    bool staticScene = false;
    bool sceneBatches = false;
    // Texture creation from CPU pixel arrays.
    bool texturePixelsInput = false;
    bool screenPicking = false;
    // External GPU image output, currently used by ovrtx presentation.
    bool cudaImageOutput = false;
    // CPU transform arrays through the ExternalBuffer batch API.
    bool cpuInstanceTransformsInput = false;
    bool skinning = false;
    bool asyncImageReadback = false;
    // Synchronous, same-scene perspective views with packed host RGB8 output.
    bool multiViewRgb = false;
    // Both color and shadow passes can restrict instance rows per view.
    bool viewEnvironments = false;
    // A capture can skip shadows without changing viewport settings.
    bool viewShadows = false;
    // Straight-alpha RGBA8 with a transparent background.
    bool multiViewRgba = false;
    // Raw first-surface depth, world normals and instance IDs.
    bool viewSurfaces = false;
    // Native camera batches can write caller-owned CUDA arrays.
    bool viewCuda = false;
    // Independent camera viewports can share a render target.
    bool viewTiles = false;

    void requireCameraOutputs(bool color, bool surfaces, bool cuda) const {
        if (cuda && !viewCuda)
            throw std::runtime_error("Render backend does not support CUDA camera output");
        if (surfaces && !viewSurfaces)
            throw std::runtime_error("Render backend does not support camera surface outputs");
        if (color && !multiViewRgb)
            throw std::runtime_error("Render backend does not support multi-view RGB");
    }
};

struct CameraSurfaces {
    float* depth = nullptr;
    float* normals = nullptr;
    int32_t* segmentation = nullptr;
    // Total pixels across all cameras, with three floats per normal.
    size_t pixelCount = 0;

    explicit operator bool() const { return depth || normals || segmentation; }
};

struct CameraCudaStream {
    int deviceId = -1;
    uint64_t handle = 0;
    explicit operator bool() const { return deviceId >= 0; }
};

// Host writes complete on return. CUDA destinations must live until their
// stream finishes. Camera order determines the top-down output order.
struct RenderViewBatch {
    RenderViewBatch(const std::vector<Scene::RenderCameraSource>& cameras,
                    int width, int height, UpAxis upAxis, uint8_t* pixels,
                    size_t bytes, const std::vector<int>& envIds = {},
                    bool shadows = true, bool withAlpha = false,
                    CameraSurfaces surfaces = {}, CameraCudaStream cuda = {}, bool tiled = false,
                    bool msaa = true, bool postprocess = true);
    const Scene::RenderCameraSource* const cameras;
    const size_t count;
    const int width, height;
    const UpAxis upAxis;
    uint8_t* const pixels;
    const size_t imageBytes;
    // One nonnegative environment ID per camera, or null for the full scene.
    const int* const envIds;
    // True respects the renderer's configured shadow distance.
    const bool shadows;
    const bool withAlpha;
    const CameraSurfaces surfaces;
    const CameraCudaStream cuda;
    const bool tiled;
    const bool msaa, postprocess;
};

struct SceneBatchState {
    bool doubleSided = false;
    bool castsShadow = true;
    AlphaMode alphaMode = AlphaMode::Opaque;
    float alphaCutoff = 0.5f;

    bool operator==(const SceneBatchState& other) const {
        return doubleSided == other.doubleSided &&
               castsShadow == other.castsShadow &&
               alphaMode == other.alphaMode && alphaCutoff == other.alphaCutoff;
    }
    bool operator!=(const SceneBatchState& other) const {
        return !(*this == other);
    }
};

class RenderBackend {
  public:
    virtual ~RenderBackend() = default;
    // Fixed for the initialized session.
    virtual RenderBackendCapabilities capabilities() const = 0;
    virtual void initialize(int width, int height) = 0;
    virtual void resize(int width, int height) = 0;
    virtual bool supportsViewMode(RenderViewMode mode) const {
        return mode == RenderViewMode::RGB;
    }
    virtual void setViewSettings(const RenderViewSettings& settings) {
        if (settings.mode != RenderViewMode::RGB)
            throw std::runtime_error(
                "Render backend does not support this viewport output");
    }
    virtual void setBackgroundColor(const glm::vec4&) {
        throw std::runtime_error(
            "Render backend does not support background color");
    }
    virtual void setGroundStyle(const BackgroundSettings&) {
        throw std::runtime_error(
            "Render backend does not support ground styling");
    }
    virtual void setExposure(float) {
        throw std::runtime_error("Render backend does not support exposure");
    }
    virtual RenderDebugDraw& debugDraw() {
        throw std::runtime_error("Render backend does not support debug drawing");
    }
    virtual RenderTextDraw& textDraw() {
        throw std::runtime_error(
            "Render backend does not support text drawing");
    }
    // Query CPU-visible geometry; the scene filters snapshot identities at query time.
    virtual RenderPickHit raycast(
        const Geometry::Ray&,
        const std::function<bool(uint64_t)>& = {}) const {
        throw std::runtime_error("Render backend does not support mesh raycast");
    }
    // Full state or explicit upserts/removals from one resource manager; no
    // Prim access. Unchanged lighting is retained. Camera matrices still come
    // from frame calls.
    virtual void syncScene(const Scene::RenderSceneFrame& scene) = 0;
    virtual void syncLights(const Scene::RenderLightData&) {
        throw std::runtime_error(
            "Render backend does not support scene lights");
    }
    // Borrowed arrays/material source stay alive until batch removal. No
    // Prim access. ExternalBuffer updates override owner poses; visibility is
    // batch-wide. Optional skin weights are consumed during registration.
    virtual RenderableHandle
    registerSceneBatch(const Scene::RenderMeshData& mesh,
                       const Scene::RenderMaterialSource& material,
                       const Scene::RenderInstanceData& instances,
                       TransformSource source = TransformSource::SceneGraph,
                       const Scene::SkinnedMeshData* skinnedMesh = nullptr) = 0;
    virtual void removeSceneBatch(RenderableHandle) {
        throw std::runtime_error("Render backend does not support batch removal");
    }
    virtual void setSceneBatchState(RenderableHandle handle,
                                    const SceneBatchState& state) = 0;
    // CPU arrays are consumed during the call; source MeshData stays immutable.
    virtual void updateRenderableTransforms(RenderableHandle,
                                            const std::vector<glm::mat4>&,
                                            const std::vector<glm::vec4>*) {
        throw std::runtime_error(
            "Render backend does not support instance updates");
    }
    // Borrowed memory retains its device, lifetime, and synchronization
    // contract.
    virtual void setRenderableExternalBuffer(RenderableHandle,
                                             const ExternalBufferDesc&) {
        throw std::runtime_error(
            "Render backend does not support external buffers");
    }
    virtual bool getRenderableInstanceTransform(RenderableHandle, int,
                                                glm::mat4&) const {
        throw std::runtime_error(
            "Render backend does not support instance queries");
    }
    virtual bool setRenderableInstanceTransform(RenderableHandle, int,
                                                const glm::mat4&) {
        throw std::runtime_error(
            "Render backend does not support instance editing");
    }
    virtual void setRenderableColors(RenderableHandle,
                                     const std::vector<glm::vec4>&) {
        throw std::runtime_error(
            "Render backend does not support instance colors");
    }
    // Positions/normals are mesh-local; empty normals retain existing normals.
    virtual void updateRenderableGeometry(RenderableHandle,
                                          const std::vector<glm::vec3>&,
                                          const std::vector<glm::vec3>&) {
        throw std::runtime_error(
            "Render backend does not support geometry updates");
    }
    virtual void
    updateRenderableSkinningMatrices(RenderableHandle,
                                     const std::vector<glm::mat4>&) {
        throw std::runtime_error(
            "Render backend does not support skinning updates");
    }
    // GLM column-major matrices; scene synchronization precedes interaction.
    virtual void syncFrame(const glm::mat4& view,
                           const glm::mat4& projection) = 0;
    virtual void prepareFrame(Camera& camera, UpAxis upAxis) = 0;
    // One synchronized scene. Leave presentation, selection and picks alone.
    virtual void renderViews(const RenderViewBatch&) {
        throw std::runtime_error("Render backend does not support multi-view RGB");
    }
    virtual void beginFrame() = 0;
    virtual void renderScene(const glm::mat4& view, const glm::mat4& projection,
                             bool wireframe) = 0;
    // Latest request supersedes earlier work. Polling never advances simulation
    // or renders another frame; immediate completion is allowed.
    virtual void requestPick(const RenderPickRequest&) {
        throw std::runtime_error(
            "Render backend does not support screen picking");
    }
    virtual std::optional<RenderPickResult> pollPick() { return std::nullopt; }
    virtual void endFrame(const RenderPickHit& selection,
                          bool presentToScreen) = 0;
    // Synchronous owned RGB8; flipY=true is top-down, false is bottom-up.
    virtual RenderImage readImage(bool flipY) = 0;
    virtual RenderImage readImageResized(int width, int height, bool flipY) = 0;
    // Capture the completed scene frame. Nullopt means the bounded queue is
    // full. Unsupported backends throw instead of falling back to a wait.
    virtual std::optional<uint64_t> requestImage(bool) {
        throw std::runtime_error("Asynchronous image readback is unsupported");
    }
    virtual std::optional<RenderImageCapture> pollImage() {
        throw std::runtime_error("Asynchronous image readback is unsupported");
    }
    // Borrowed GPU output; Native exposes its texture through Renderer instead.
    virtual const CudaRenderImage* cudaImage() const { return nullptr; }
};

} // namespace KE
