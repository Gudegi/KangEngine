#include "native_render_extension.hpp"
#include "utils/asset_path.hpp"
#include "engine/graphics/renderer/rasterizer.hpp"
#include "engine/graphics/renderer/fullscreen_pass.hpp"
#include "engine/scene/scene_resource_manager.hpp"

namespace KE {

NativeRenderExtension::NativeRenderExtension(Backend::GraphicsDevice& device,
                                             Rasterizer& rasterizer,
                                             const RendererSettings& settings)
    : _device(&device), _rasterizer(&rasterizer), _settings(settings),
      _offscreen(device) {}

void NativeRenderExtension::setViewportSize(int width, int height) {
    _viewportWidth = width;
    _viewportHeight = height;
    _rasterizer->setViewportSize(width, height);
}

void NativeRenderExtension::recordViewportGradient(Backend::RenderPassEncoder& pass) {
    if (!_gradient) {
        ShaderLibrary shaders;
        SceneHookPipelineDesc desc;
        desc.label = "viewport_gradient";
        desc.depthTest = false;
        desc.blend = SceneHookBlendMode::Alpha;
        desc.shader = shaders.loadGraphics(
            _device->getBackendType(), getAssetPath("shaders/rhi/gl/fullscreen.vs"),
            getAssetPath("shaders/rhi/gl/viewport_gradient.fs"),
            getAssetPath("shaders/rhi/webgpu/viewport_gradient.wgsl"));
        _gradient = createSceneHookPipeline(desc);
    }
    FullscreenPass::record(pass, _gradient.get(), _viewportWidth, _viewportHeight);
}

std::unique_ptr<Backend::Texture> NativeRenderExtension::createTexture(
    const Scene::TextureSourceResource& source) {
    source.validate();
    if (!source.path.empty())
        return _device->createTexture(source.path, source.flip, source.sampler,
                                      source.srgb);
    const uint8_t* pixels = source.pixels.data();
    std::vector<uint8_t> flipped;
    if (source.flip) {
        flipped = source.copyPixelsForUpload(false);
        pixels = flipped.data();
    }
    Backend::TextureDesc desc{source.width, source.height, source.channels,
                              pixels,       "scene_image", source.srgb};
    return _device->createTexture(desc, source.sampler);
}

std::unique_ptr<Backend::GraphicsPipeline>
NativeRenderExtension::createSceneHookPipeline(
    const SceneHookPipelineDesc& hookDesc) {
    if (!_device || !_rasterizer)
        throw std::runtime_error(
            "scene hook pipeline requires a bound renderer");
    if (hookDesc.shader.stages.empty())
        throw std::invalid_argument(
            "scene hook pipeline requires shader stages");
    for (const Backend::ShaderStage& stage : hookDesc.shader.stages) {
        if (stage.type == Backend::ShaderType::Compute)
            throw std::invalid_argument(
                "compute shaders require a compute pipeline; scene hook "
                "pipelines are graphics-only");
    }

    Backend::PipelineLayout* pipelineLayout = hookDesc.pipelineLayout;
    if (!pipelineLayout && hookDesc.useSceneFrameBindings) {
        if (!_sceneHookFramePipelineLayout) {
            Backend::PipelineLayoutDesc layoutDesc;
            layoutDesc.label = "scene_hook_frame_pipeline_layout";
            layoutDesc.bindGroupLayouts = {
                _rasterizer->sceneFrameBindGroupLayout()};
            _sceneHookFramePipelineLayout =
                _device->createPipelineLayout(layoutDesc);
        }
        pipelineLayout = _sceneHookFramePipelineLayout.get();
    } else if (!pipelineLayout) {
        if (!_sceneHookDefaultPipelineLayout) {
            Backend::PipelineLayoutDesc layoutDesc;
            layoutDesc.label = "scene_hook_default_pipeline_layout";
            _sceneHookDefaultPipelineLayout =
                _device->createPipelineLayout(layoutDesc);
        }
        pipelineLayout = _sceneHookDefaultPipelineLayout.get();
    }

    Backend::GraphicsPipelineDesc pipelineDesc;
    pipelineDesc.label = hookDesc.label;
    pipelineDesc.shader = hookDesc.shader;
    pipelineDesc.pipelineLayout = pipelineLayout;
    pipelineDesc.vertexBuffers = hookDesc.vertexBuffers;
    pipelineDesc.primitive.topology = hookDesc.topology;
    pipelineDesc.primitive.cullMode = hookDesc.cullMode;
    pipelineDesc.depthStencil = Backend::DepthStencilState{
        Backend::TextureFormat::Depth24Stencil8, hookDesc.depthWrite,
        hookDesc.depthTest ? hookDesc.depthCompare
                           : Backend::CompareFunction::Always};

    Backend::ColorTargetState colorTarget;
    colorTarget.format = Backend::TextureFormat::RGBA16Float;
    if (hookDesc.blend != SceneHookBlendMode::Opaque) {
        Backend::BlendState blend;
        blend.color.srcFactor = Backend::BlendFactorValue::SrcAlpha;
        blend.alpha.srcFactor = Backend::BlendFactorValue::One;
        if (hookDesc.blend == SceneHookBlendMode::Alpha) {
            blend.color.dstFactor = Backend::BlendFactorValue::OneMinusSrcAlpha;
            blend.alpha.dstFactor = Backend::BlendFactorValue::OneMinusSrcAlpha;
        } else {
            blend.color.dstFactor = Backend::BlendFactorValue::One;
            blend.alpha.dstFactor = Backend::BlendFactorValue::One;
        }
        colorTarget.blend = blend;
    }
    pipelineDesc.colorTargets = {colorTarget};
    pipelineDesc.sampleCount = 4;
    return _device->createGraphicsPipeline(pipelineDesc);
}

void OffscreenTarget::ensureSceneTarget(Backend::Framebuffer* target, int width,
                                        int height) {
    Backend::Texture* resolvedColor =
        target ? target->getColorTexture() : nullptr;
    if (!resolvedColor)
        throw std::runtime_error("offscreen scene target has no color texture");
    if (_drawTarget && _resolvedColorId == resolvedColor->resourceId() &&
        _width == width && _height == height)
        return;

    _copyBindGroup.reset();
    _outputTarget.reset();
    _outputView.reset();
    _clearTarget.reset();
    _resolveTarget.reset();
    _drawTarget.reset();
    _depthStencilView.reset();
    _resolveColorView.reset();
    _msaaColorView.reset();
    _msaaDepthStencil.reset();
    _msaaColor.reset();
    _intermediateColor.reset();

    Backend::TextureResourceDesc colorDesc;
    colorDesc.extent = {static_cast<uint32_t>(width),
                        static_cast<uint32_t>(height), 1};
    colorDesc.format = _raw ? resolvedColor->getFormat() : Backend::TextureFormat::RGBA16Float;
    colorDesc.usage = Backend::TextureUsage::RenderAttachment;
    colorDesc.sampleCount = _msaa ? 4 : 1;
    colorDesc.label = "offscreen_scene_msaa_color";
    if (_msaa)
        _msaaColor = _device->createTexture(colorDesc);

    Backend::Texture* resolveColor = resolvedColor;
    if (resolvedColor->getFormat() != colorDesc.format) {
        Backend::TextureResourceDesc intermediateDesc = colorDesc;
        intermediateDesc.sampleCount = 1;
        intermediateDesc.usage = Backend::TextureUsage::RenderAttachment |
                                 Backend::TextureUsage::TextureBinding;
        intermediateDesc.label = "offscreen_scene_intermediate_color";
        _intermediateColor = _device->createTexture(intermediateDesc);
        resolveColor = _intermediateColor.get();
    }

    Backend::TextureResourceDesc depthDesc;
    depthDesc.extent = colorDesc.extent;
    depthDesc.format = Backend::TextureFormat::Depth24Stencil8;
    depthDesc.usage = Backend::TextureUsage::RenderAttachment;
    depthDesc.sampleCount = colorDesc.sampleCount;
    depthDesc.label = "offscreen_scene_msaa_depth_stencil";
    _msaaDepthStencil = _device->createTexture(depthDesc);

    Backend::TextureViewDesc viewDesc;
    viewDesc.format = colorDesc.format;
    if (_msaa) {
        viewDesc.label = "offscreen_scene_msaa_color_view";
        _msaaColorView = _device->createTextureView(_msaaColor.get(), viewDesc);
    }
    viewDesc.label = "offscreen_scene_resolve_color_view";
    _resolveColorView = _device->createTextureView(resolveColor, viewDesc);
    viewDesc.format = Backend::TextureFormat::Depth24Stencil8;
    viewDesc.aspect = Backend::TextureAspect::All;
    viewDesc.label = "offscreen_scene_depth_stencil_view";
    _depthStencilView =
        _device->createTextureView(_msaaDepthStencil.get(), viewDesc);

    Backend::RenderPassDesc passDesc;
    passDesc.label = "offscreen_scene_resolve_pass";
    passDesc.colorAttachments = {{_msaa ? _msaaColorView.get() : _resolveColorView.get(),
                                  _msaa ? _resolveColorView.get() : nullptr,
                                  Backend::LoadOp::Load,
                                  Backend::StoreOp::Store,
                                  {}}};
    passDesc.depthStencilAttachment =
        Backend::DepthStencilAttachmentDesc{_depthStencilView.get(),
                                            Backend::LoadOp::Load,
                                            Backend::StoreOp::Store,
                                            1.0f,
                                            Backend::LoadOp::Load,
                                            Backend::StoreOp::Store,
                                            0};
    if (_msaa)
        _resolveTarget = _device->createRenderTarget(passDesc);
    passDesc.label = "offscreen_scene_draw_pass";
    passDesc.colorAttachments[0].resolveTarget = nullptr;
    _drawTarget = _device->createRenderTarget(passDesc);

    if (_intermediateColor)
        ensureFormatConversion(resolvedColor);

    _resolvedColorId = resolvedColor->resourceId();
    _width = width;
    _height = height;
}

void OffscreenTarget::ensureClearTarget(const glm::vec4& clearColor, bool combined) {
    auto* resolve = combined && _msaa ? _resolveColorView.get() : nullptr;
    if (_clearTarget && _clearTarget->getDesc().colorAttachments[0].resolveTarget == resolve) {
        const auto& current =
            _clearTarget->getDesc().colorAttachments.front().clearValue;
        if (current.r == clearColor.r && current.g == clearColor.g &&
            current.b == clearColor.b && current.a == clearColor.a)
            return;
    }

    Backend::RenderPassDesc passDesc;
    passDesc.label = "offscreen_scene_clear_pass";
    passDesc.colorAttachments = {
        {_msaa ? _msaaColorView.get() : _resolveColorView.get(),
         resolve,
         Backend::LoadOp::Clear,
         Backend::StoreOp::Store,
         {clearColor.r, clearColor.g, clearColor.b, clearColor.a}}};
    passDesc.depthStencilAttachment =
        Backend::DepthStencilAttachmentDesc{_depthStencilView.get(),
                                            Backend::LoadOp::Clear,
                                            Backend::StoreOp::Store,
                                            1.0f,
                                            Backend::LoadOp::Clear,
                                            Backend::StoreOp::Store,
                                            0};
    _clearTarget = _device->createRenderTarget(passDesc);
}

void OffscreenTarget::ensureFormatConversion(Backend::Texture* targetColor) {
    const Backend::TextureFormat outputFormat = targetColor->getFormat();
    if (outputFormat != Backend::TextureFormat::RGBA8Unorm &&
        outputFormat != Backend::TextureFormat::RGBA8UnormSrgb) {
        throw std::runtime_error(
            "unsupported RHI offscreen output color format");
    }

    if (!_copyPipelineLayout) {
        for (size_t i = 0; i < 3; ++i) {
            Backend::BindGroupLayoutDesc emptyDesc;
            emptyDesc.label = "offscreen_copy_empty_group_" + std::to_string(i);
            _copyGroupLayouts[i] = _device->createBindGroupLayout(emptyDesc);
        }
        Backend::BindGroupLayoutDesc copyLayoutDesc;
        copyLayoutDesc.label = "offscreen_copy_group_layout";
        copyLayoutDesc.entries = {
            {0, Backend::BindingType::SampledTexture,
             Backend::ShaderStageVisibility::Fragment,
             Backend::TextureFormat::RGBA16Float},
            {1, Backend::BindingType::Sampler,
             Backend::ShaderStageVisibility::Fragment},
        };
        _copyGroupLayouts[3] = _device->createBindGroupLayout(copyLayoutDesc);

        Backend::PipelineLayoutDesc layoutDesc;
        layoutDesc.label = "offscreen_copy_pipeline_layout";
        for (const auto& layout : _copyGroupLayouts)
            layoutDesc.bindGroupLayouts.push_back(layout.get());
        _copyPipelineLayout = _device->createPipelineLayout(layoutDesc);

        Backend::SamplerDesc samplerDesc;
        samplerDesc.wrapU = Backend::TextureWrap::ClampToEdge;
        samplerDesc.wrapV = Backend::TextureWrap::ClampToEdge;
        samplerDesc.minFilter = Backend::TextureFilter::Linear;
        samplerDesc.magFilter = Backend::TextureFilter::Linear;
        samplerDesc.label = "offscreen_copy_sampler";
        _copySampler = _device->createSampler(samplerDesc);
    }

    if (!_copyPipeline || _outputFormat != outputFormat) {
        Backend::GraphicsPipelineDesc pipelineDesc;
        pipelineDesc.label = "offscreen_copy_pipeline";
        pipelineDesc.shader = _shaders.loadGraphics(
            _device->getBackendType(),
            KE::getAssetPath("shaders/rhi/gl/fullscreen.vs"),
            KE::getAssetPath("shaders/rhi/gl/offscreen_copy.fs"),
            KE::getAssetPath("shaders/rhi/webgpu/offscreen_copy.wgsl"));
        pipelineDesc.primitive.cullMode = Backend::CullMode::None;
        pipelineDesc.colorTargets = {{outputFormat}};
        pipelineDesc.pipelineLayout = _copyPipelineLayout.get();
        _copyPipeline = _device->createGraphicsPipeline(pipelineDesc);
        _outputFormat = outputFormat;
    }

    Backend::TextureViewDesc outputViewDesc;
    outputViewDesc.format = outputFormat;
    outputViewDesc.label = "offscreen_copy_output_view";
    _outputView = _device->createTextureView(targetColor, outputViewDesc);
    Backend::RenderPassDesc outputPassDesc;
    outputPassDesc.label = "offscreen_copy_pass";
    outputPassDesc.colorAttachments = {{_outputView.get(),
                                        nullptr,
                                        Backend::LoadOp::Clear,
                                        Backend::StoreOp::Store,
                                        {0.0f, 0.0f, 0.0f, 1.0f}}};
    _outputTarget = _device->createRenderTarget(outputPassDesc);

    Backend::BindGroupDesc bindDesc;
    bindDesc.layout = _copyGroupLayouts[3].get();
    bindDesc.label = "offscreen_copy_bind_group";
    bindDesc.entries = {
        {0, nullptr, 0, 0, _resolveColorView.get(), nullptr},
        {1, nullptr, 0, 0, nullptr, _copySampler.get()},
    };
    _copyBindGroup = _device->createBindGroup(bindDesc);
}

void OffscreenTarget::recordFormatConversion(int width, int height) {
    if (!_intermediateColor)
        return;
    auto encoder = _device->createCommandEncoder();
    auto pass = encoder->beginRenderPass(
        _outputTarget.get(), _device->profilePass("render/offscreen/convert"));
    FullscreenPass::record(*pass, _copyPipeline.get(),
                           static_cast<uint32_t>(width),
                           static_cast<uint32_t>(height), _copyBindGroup.get());
    pass->end();
    auto commands = encoder->finish();
    _device->submit(*commands);
}

void NativeRenderExtension::renderSceneToFramebuffer(
    const glm::mat4& view, const glm::mat4& proj, Backend::Framebuffer* target,
    int width, int height, bool clear, OffscreenTarget* resources,
    Backend::CommandEncoder* encoder) {
    if (!_rasterizer || !_device || !target || width <= 0 || height <= 0)
        return;

    struct RestoreViewport {
        Rasterizer& rasterizer;
        int width, height;
        ~RestoreViewport() { rasterizer.setViewportSize(width, height); }
    } restore{*_rasterizer, _viewportWidth, _viewportHeight};
    _rasterizer->setViewportSize(width, height);
    const auto color = _rasterizer->transparentBackground()
                           ? glm::vec4(0.f)
                           : _settings.background.backgroundColor;
    auto& output = resources ? *resources : _offscreen;
    output.render(*_rasterizer, view, proj, target, width, height,
                  clear ? &color : nullptr, encoder);
}

void OffscreenTarget::render(Rasterizer& rasterizer, const glm::mat4& view,
                             const glm::mat4& proj,
                             Backend::Framebuffer* target, int width,
                             int height, const glm::vec4* clearColor, Backend::CommandEncoder* shared) {
    ensureSceneTarget(target, width, height);
    if (clearColor) {
        ensureClearTarget(*clearColor, shared != nullptr);
        if (shared) {
            auto pass = shared->beginRenderPass(
                _clearTarget.get(), _device->profilePass("render/offscreen/camera"));
            rasterizer.recordCamera(view, proj, _clearTarget.get(), *pass);
            pass->end();
            return;
        }
        auto encoder = _device->createCommandEncoder();
        auto pass = encoder->beginRenderPass(
            _clearTarget.get(), _device->profilePass("render/offscreen/clear"));
        pass->end();
        auto commands = encoder->finish();
        _device->submit(*commands);
    }
    rasterizer.render(view, proj, _drawTarget.get());
    if (_resolveTarget) {
        auto encoder = _device->createCommandEncoder();
        auto pass = encoder->beginRenderPass(
            _resolveTarget.get(),
            _device->profilePass("render/offscreen/resolve"));
        pass->end();
        auto commands = encoder->finish();
        _device->submit(*commands);
    }
    recordFormatConversion(width, height);
}

} // namespace KE
