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
class ShaderLibrary;

// On-demand surface picking; source meshes and normal instance buffers stay
// intact.
class PickingPass : public RenderPassBase {
  public:
    PickingPass() : RenderPassBase("PickingPass") {}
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

  private:
    void initializeResources();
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
    std::array<std::unique_ptr<Backend::GraphicsPipeline>, 16> _pipelines;
    std::unique_ptr<Backend::Buffer> _camera;
    std::unique_ptr<Backend::BindGroup> _frame;
    std::unique_ptr<Backend::Sampler> _sampler;
    std::unique_ptr<Backend::Texture> _color;
    std::unique_ptr<Backend::Texture> _depth;
    std::unique_ptr<Backend::TextureView> _colorView;
    std::unique_ptr<Backend::TextureView> _depthView;
    std::unique_ptr<Backend::RenderTarget> _target;
    int _width = 0, _height = 0;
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
