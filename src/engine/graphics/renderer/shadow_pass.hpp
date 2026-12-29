#pragma once

#include "engine/graphics/backend/base/graphics_device.hpp"
#include "engine/graphics/renderer/render_pass_base.hpp"

#include <array>
#include <memory>
#include <unordered_map>
#include <vector>

namespace KE {

class MeshInstancer;
class ShaderLibrary;

class ShadowPass : public RenderPassBase {
  public:
    static constexpr size_t MaxCascades = 4;
    ShadowPass() : RenderPassBase("ShadowPass") {}
    struct PreparedDraw {
        MeshInstancer* instancer = nullptr;
        Backend::GraphicsPipeline* pipeline = nullptr;
        Backend::BindGroup* skinBindGroup = nullptr;
        Backend::BindGroup* alphaBindGroup = nullptr;
        bool alphaMask = false;
        bool skinned = false;
    };
    struct PreparedDraws {
        std::vector<PreparedDraw> draws;
    };

    void createPipeline(bool skinned, bool alphaMask, bool doubleSided,
                        const Backend::GraphicsPipelineDesc& desc);
    Backend::GraphicsPipeline* pipelineFor(bool skinned, bool alphaMask,
                                           bool doubleSided) const;
    void initializeResources(Backend::Buffer* shadowBuffer,
                             ShaderLibrary& shaderLibrary);
    const PreparedDraws& prepare(const std::vector<MeshInstancer*>& casters,
                          Backend::Texture* whiteTexture, bool tiled = false);
    Backend::RenderTarget* tileDepthTarget(int cascade, int width, int height);
    Backend::Texture* tileDepthTexture(int cascade) const {
        return _tiles[cascade].framebuffer->getDepthTexture();
    }
    void releaseBatch(const MeshInstancer& inst);
    void record(Backend::RenderPassEncoder& pass,
                const PreparedDraws& prepared) const;
    void initializeSampling();
    void
    rebuildSampling(const std::array<Backend::Texture*, MaxCascades>& textures,
                    bool debugCascadeTint);
    Backend::BindGroupLayout* samplingLayout() const {
        return _samplingLayout.get();
    }
    Backend::BindGroup* samplingBindGroup() const {
        return _samplingBindGroup.get();
    }
    void initializeDepthTargets(
        Backend::Framebuffer* single,
        const std::array<Backend::Framebuffer*, MaxCascades>& cascades);
    Backend::RenderTarget* singleDepthTarget() const {
        return _singleDepthTarget.get();
    }
    Backend::RenderTarget* cascadeDepthTarget(size_t index) const {
        return index < _cascadeDepthTargets.size()
                   ? _cascadeDepthTargets[index].get()
                   : nullptr;
    }

  private:
    static size_t index(bool skinned, bool alphaMask, bool doubleSided);

    std::array<std::unique_ptr<Backend::GraphicsPipeline>, 8> _pipelines;
    void setShader(Backend::GraphicsPipelineDesc& desc, bool skin, bool alpha, bool tiled);
    Backend::GraphicsPipeline* tilePipeline(bool skin, bool alpha, bool doubleSided);
    void createDepthTarget(Backend::Framebuffer* framebuffer, const std::string& label,
                           std::unique_ptr<Backend::TextureView>& view,
                           std::unique_ptr<Backend::RenderTarget>& target);
    struct AlphaBinding {
        uint64_t textureId = 0;
        std::unique_ptr<Backend::TextureView> view;
        std::unique_ptr<Backend::BindGroup> group;
    };
    std::unordered_map<const MeshInstancer*, AlphaBinding> _alphaBindings;
    PreparedDraws _prepared;
    std::array<std::unique_ptr<Backend::GraphicsPipeline>, 8> _tilePipelines;
    struct TileTarget {
        std::unique_ptr<Backend::Framebuffer> framebuffer;
        std::unique_ptr<Backend::TextureView> view;
        std::unique_ptr<Backend::RenderTarget> target;
    };
    std::array<TileTarget, MaxCascades> _tiles;
    ShaderLibrary* _shaderLibrary = nullptr;
    std::array<std::unique_ptr<Backend::BindGroupLayout>, 4> _groupLayouts;
    std::unique_ptr<Backend::BindGroupLayout> _alphaGroupLayout;
    std::unique_ptr<Backend::BindGroupLayout> _skinGroupLayout;
    std::array<std::unique_ptr<Backend::PipelineLayout>, 4> _pipelineLayouts;
    std::unique_ptr<Backend::BindGroup> _frameBindGroup;
    std::unique_ptr<Backend::Sampler> _alphaSampler;
    std::unique_ptr<Backend::BindGroupLayout> _samplingLayout;
    std::unique_ptr<Backend::Sampler> _samplingSampler;
    std::unique_ptr<Backend::Buffer> _samplingParamsBuffer;
    std::array<std::unique_ptr<Backend::TextureView>, MaxCascades>
        _samplingViews;
    std::unique_ptr<Backend::BindGroup> _samplingBindGroup;
    std::array<uint64_t, MaxCascades> _samplingTextureIds{};
    std::unique_ptr<Backend::TextureView> _singleDepthView;
    std::unique_ptr<Backend::RenderTarget> _singleDepthTarget;
    std::array<std::unique_ptr<Backend::TextureView>, MaxCascades>
        _cascadeDepthViews;
    std::array<std::unique_ptr<Backend::RenderTarget>, MaxCascades>
        _cascadeDepthTargets;
    // A batch keeps its bone buffer until releaseBatch().
    std::unordered_map<const MeshInstancer*, std::unique_ptr<Backend::BindGroup>>
        _skinBindGroups;
};

} // namespace KE
