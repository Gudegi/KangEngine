#pragma once

#include "engine/graphics/renderer/render_pass_base.hpp"
#include "engine/graphics/renderer/renderer_types.hpp"
#include "engine/graphics/renderer/render_backend/render_view.hpp"

#include <array>
#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <memory>
#include <vector>

namespace KE {

class MeshInstancer;
class Camera;
class Rasterizer;
class ShaderLibrary;
struct RenderViewBatch;
struct CameraTiles;

// On-demand surface picking; source meshes and normal instance buffers stay
// intact.
class PickingPass : public RenderPassBase {
  public:
    PickingPass();
    ~PickingPass();
    RayPickResult pick(const std::vector<MeshInstancer*>& instancers,
                       ShaderLibrary& shaders, const glm::mat4& view,
                       const glm::mat4& projection, glm::vec2 ndc, int width,
                       int height);
    void requestPick(const std::vector<MeshInstancer*>& instancers,
                     ShaderLibrary& shaders, const glm::mat4& view,
                     const glm::mat4& projection, glm::vec2 ndc, int width,
                     int height);
    std::optional<RayPickResult> pollPick();
    Backend::Texture* inspect(const std::vector<MeshInstancer*>& instancers,
                              ShaderLibrary& shaders, const glm::mat4& view,
                              const glm::mat4& projection, int width,
                              int height, const RenderViewSettings& settings);
    // A dedicated instance shares the picking geometry and alpha rules without
    // changing viewport inspection or a pending pick.
    void prepareSurfaces(const std::vector<MeshInstancer*>& instancers,
                         ShaderLibrary& shaders, const RenderViewBatch& batch, const CameraTiles& tiles,
                         Backend::Buffer* tileCameras);
    const int32_t* tileLabels(size_t handle) const;
    Backend::RenderTarget* captureSurfaces(Camera* cameras,
                                           const RenderViewBatch& batch, const CameraTiles& tiles,
                                           size_t stripIdx);
    void releaseBatch(RenderableHandle handle);
    int32_t segmentationId(RenderableHandle handle, int row) const;

  private:
    struct Draw;
    void prepareDraw(Draw& draw, ShaderLibrary& shaders, RenderViewMode mode);
    void record(const std::vector<Draw>& draws);
    void initializeResources();
    void ensureFrame(Backend::Buffer* cameras);
    void resizeTarget(int width, int height, bool inspection);
    RayPickResult draw(const std::vector<MeshInstancer*>& instancers,
                       ShaderLibrary& shaders, const glm::mat4& view,
                       const glm::mat4& projection, glm::vec2 ndc, int width,
                       int height, const RenderViewSettings& settings,
                       bool asynchronous = false);
    Backend::GraphicsPipeline* pipeline(ShaderLibrary& shaders, bool skinned,
                                        bool textured, bool doubleSided,
                                        bool inspection);

    std::array<std::unique_ptr<Backend::BindGroupLayout>, 4> _layouts;
    std::unique_ptr<Backend::BindGroupLayout> _emptyLayout;
    std::array<std::unique_ptr<Backend::PipelineLayout>, 4> _pipelineLayouts;
    std::vector<std::unique_ptr<Backend::GraphicsPipeline>> _pipelines;
    std::unique_ptr<Backend::Buffer> _camera;
    std::unique_ptr<Backend::BindGroup> _frame, _tileFrame;
    bool _tiled = false;
    std::unique_ptr<Backend::Sampler> _sampler;
    std::array<std::unique_ptr<Backend::Texture>, 3> _colors;
    std::unique_ptr<Backend::Texture> _depth;
    std::array<std::unique_ptr<Backend::TextureView>, 3> _colorViews;
    std::unique_ptr<Backend::TextureView> _depthView;
    // Layouts with one to three outputs share the same textures and staging buffers.
    std::array<std::unique_ptr<Backend::RenderTarget>, 3> _targets;
    Backend::RenderTarget* _target = nullptr;
    int _width = 0, _height = 0;
    uint32_t _surfaceMask = 0;
    std::vector<Draw> _surfaceDraws;
    struct PendingPick {
        std::unique_ptr<Backend::PixelReadback> color, depth;
        std::optional<Backend::TextureReadback> colorResult, depthResult;
        // Freeze identities, never keep instancer/Prim pointers across GPU
        // completion.
        std::vector<RenderPickHit> hits;
        glm::mat4 inverse;
        glm::vec2 ndc;
    };
    std::unique_ptr<PendingPick> _pending;
    std::optional<RayPickResult> _ready;
};

} // namespace KE
