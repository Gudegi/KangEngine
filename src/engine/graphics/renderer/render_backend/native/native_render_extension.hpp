#pragma once

// Native-only access and GPU resources for custom draws and offscreen targets.

#include "engine/graphics/renderer/renderer.hpp"
#include "engine/graphics/renderer/shader_library.hpp"

namespace KE {

// Each independent camera target keeps its own MSAA attachments and resolve
// views.
class OffscreenTarget {
  public:
    explicit OffscreenTarget(Backend::GraphicsDevice& device, bool msaa = true, bool raw = false)
        : _device(&device), _msaa(msaa), _raw(raw) {}
    void render(Rasterizer& rasterizer, const glm::mat4& view,
                const glm::mat4& proj, Backend::Framebuffer* target, int width,
                int height, const glm::vec4* clearColor, Backend::CommandEncoder* encoder);

  private:
    ShaderLibrary _shaders;
    void ensureSceneTarget(Backend::Framebuffer* target, int width, int height);
    void ensureClearTarget(const glm::vec4& clearColor, bool combined);
    void ensureFormatConversion(Backend::Texture* targetColor);
    void recordFormatConversion(int width, int height);
    Backend::GraphicsDevice* _device;
    const bool _msaa, _raw;
    uint64_t _resolvedColorId = 0;
    int _width = 0;
    int _height = 0;
    std::unique_ptr<Backend::Texture> _msaaColor;
    std::unique_ptr<Backend::Texture> _intermediateColor;
    std::unique_ptr<Backend::Texture> _msaaDepthStencil;
    std::unique_ptr<Backend::TextureView> _msaaColorView;
    std::unique_ptr<Backend::TextureView> _resolveColorView;
    std::unique_ptr<Backend::TextureView> _depthStencilView;
    std::unique_ptr<Backend::RenderTarget> _clearTarget;
    std::unique_ptr<Backend::RenderTarget> _drawTarget;
    std::unique_ptr<Backend::RenderTarget> _resolveTarget;
    std::unique_ptr<Backend::TextureView> _outputView;
    std::unique_ptr<Backend::RenderTarget> _outputTarget;
    std::array<std::unique_ptr<Backend::BindGroupLayout>, 4> _copyGroupLayouts;
    std::unique_ptr<Backend::PipelineLayout> _copyPipelineLayout;
    std::unique_ptr<Backend::GraphicsPipeline> _copyPipeline;
    std::unique_ptr<Backend::Sampler> _copySampler;
    std::unique_ptr<Backend::BindGroup> _copyBindGroup;
    Backend::TextureFormat _outputFormat = Backend::TextureFormat::Undefined;
};

class NativeRenderExtension {
  public:
    // Borrowed device, Rasterizer, and settings outlive this extension.
    NativeRenderExtension(Backend::GraphicsDevice& device,
                          Rasterizer& rasterizer,
                          const RendererSettings& settings);
    NativeRenderExtension(const NativeRenderExtension&) = delete;
    NativeRenderExtension& operator=(const NativeRenderExtension&) = delete;

    Rasterizer& rasterizer() { return *_rasterizer; }
    const Rasterizer& rasterizer() const { return *_rasterizer; }
    void setViewportSize(int width, int height);
    // Applies only to the main RGB clear pass. Offscreen cameras use their own backgrounds.
    bool viewportGradient = false;
    void recordViewportGradient(Backend::RenderPassEncoder& pass);
    std::unique_ptr<Backend::Texture>
    createTexture(const Scene::TextureSourceResource& source);
    std::unique_ptr<Backend::GraphicsPipeline>
    createSceneHookPipeline(const SceneHookPipelineDesc& desc);
    // The facade synchronizes scene sources before this draw.
    void renderSceneToFramebuffer(const glm::mat4& view,
                                  const glm::mat4& projection,
                                  Backend::Framebuffer* target, int width,
                                  int height, bool clear,
                                  OffscreenTarget* resources = nullptr,
                                  Backend::CommandEncoder* encoder = nullptr);

  private:
    Backend::GraphicsDevice* _device;
    Rasterizer* _rasterizer;
    const RendererSettings& _settings;
    int _viewportWidth = 0;
    int _viewportHeight = 0;
    OffscreenTarget _offscreen;
    std::unique_ptr<Backend::PipelineLayout> _sceneHookDefaultPipelineLayout;
    std::unique_ptr<Backend::PipelineLayout> _sceneHookFramePipelineLayout;
    std::unique_ptr<Backend::GraphicsPipeline> _gradient;
};

} // namespace KE
