#include "post_processor.hpp"
#include "fullscreen_pass.hpp"
#include "utils/asset_path.hpp"
#include <algorithm>

namespace KE {

void PostProcessor::init(Backend::GraphicsDevice* device, int width,
                         int height) {
    _device = device;
    _width = width;
    _height = height;

    _outputFBO = device->createFramebuffer({width, height, false, false, 0});
    initToneMapRhi();
    initBrightExtractRhi();
    initBlurRhi();
    initBloomCompositeRhi();
}

void PostProcessor::initToneMapRhi() {
    for (size_t i = 0; i < 3; ++i) {
        Backend::BindGroupLayoutDesc emptyDesc;
        emptyDesc.label = "tone_map_empty_group_" + std::to_string(i);
        _toneMapGroupLayouts[i] =
            _device->createBindGroupLayout(emptyDesc);
    }
    Backend::BindGroupLayoutDesc passLayoutDesc;
    passLayoutDesc.label = "tone_map_pass_layout";
    passLayoutDesc.entries = {
        {0, Backend::BindingType::SampledTexture,
         Backend::ShaderStageVisibility::Fragment,
         Backend::TextureFormat::RGBA16Float},
        {1, Backend::BindingType::Sampler,
         Backend::ShaderStageVisibility::Fragment},
        {2, Backend::BindingType::UniformBuffer,
         Backend::ShaderStageVisibility::Fragment},
    };
    _toneMapGroupLayouts[3] =
        _device->createBindGroupLayout(passLayoutDesc);

    Backend::PipelineLayoutDesc pipelineLayoutDesc;
    pipelineLayoutDesc.label = "tone_map_pipeline_layout";
    for (const auto& layout : _toneMapGroupLayouts)
        pipelineLayoutDesc.bindGroupLayouts.push_back(layout.get());
    _toneMapPipelineLayout =
        _device->createPipelineLayout(pipelineLayoutDesc);

    Backend::GraphicsPipelineDesc pipelineDesc;
    pipelineDesc.label = "tone_map_pipeline";
    pipelineDesc.shader = _shaders.loadGraphics(
        _device->getBackendType(),
        KE::getAssetPath("shaders/rhi/gl/fullscreen.vs"),
        KE::getAssetPath("shaders/rhi/gl/tone_map.fs"),
        KE::getAssetPath("shaders/rhi/webgpu/tone_map.wgsl"));
    pipelineDesc.primitive.cullMode = Backend::CullMode::None;
    pipelineDesc.colorTargets = {{Backend::TextureFormat::RGBA8Unorm}};
    pipelineDesc.pipelineLayout = _toneMapPipelineLayout.get();
    _toneMapPipeline = _device->createGraphicsPipeline(pipelineDesc);

    Backend::SamplerDesc samplerDesc;
    samplerDesc.wrapU = Backend::TextureWrap::ClampToEdge;
    samplerDesc.wrapV = Backend::TextureWrap::ClampToEdge;
    samplerDesc.minFilter = Backend::TextureFilter::Linear;
    samplerDesc.magFilter = Backend::TextureFilter::Linear;
    samplerDesc.label = "tone_map_sampler";
    _toneMapSampler = _device->createSampler(samplerDesc);

    Backend::BufferDesc paramsDesc;
    paramsDesc.size = sizeof(ToneMapParams);
    paramsDesc.usage = Backend::BufferUsage::Uniform |
                       Backend::BufferUsage::CopyDst;
    paramsDesc.label = "tone_map_params";
    _toneMapParamsBuffer = _device->createBuffer(paramsDesc);
    rebuildToneMapOutputTarget();
}

void PostProcessor::rebuildToneMapOutputTarget() {
    _toneMapOutputTarget.reset();
    _toneMapOutputView.reset();
    if (!_outputFBO || _width <= 0 || _height <= 0)
        return;
    Backend::TextureViewDesc viewDesc;
    viewDesc.format = Backend::TextureFormat::RGBA8Unorm;
    viewDesc.label = "tone_map_output_view";
    _toneMapOutputView =
        _device->createTextureView(_outputFBO->getColorTexture(), viewDesc);
    Backend::RenderPassDesc passDesc;
    passDesc.label = "tone_map_pass";
    passDesc.colorAttachments = {{_toneMapOutputView.get(), nullptr, Backend::LoadOp::Clear,
                                  Backend::StoreOp::Store,
                                  {0.0f, 0.0f, 0.0f, 1.0f}}};
    _toneMapOutputTarget = _device->createRenderTarget(passDesc);
}

void PostProcessor::ensureToneMapBindings(Backend::Texture* source) {
    if (_toneMapBindGroup && _boundToneMapSource == source)
        return;
    Backend::TextureViewDesc sourceDesc;
    sourceDesc.format = Backend::TextureFormat::RGBA16Float;
    sourceDesc.label = "tone_map_source_view";
    _toneMapSourceView = _device->createTextureView(source, sourceDesc);
    Backend::BindGroupDesc bindDesc;
    bindDesc.layout = _toneMapGroupLayouts[3].get();
    bindDesc.label = "tone_map_pass_bind_group";
    bindDesc.entries = {
        {0, nullptr, 0, 0, _toneMapSourceView.get(), nullptr},
        {1, nullptr, 0, 0, nullptr, _toneMapSampler.get()},
        {2, _toneMapParamsBuffer.get(), 0, sizeof(ToneMapParams), nullptr,
         nullptr},
    };
    _toneMapBindGroup = _device->createBindGroup(bindDesc);
    _boundToneMapSource = source;
}

void PostProcessor::initBrightExtractRhi() {
    for (size_t i = 0; i < 3; ++i) {
        Backend::BindGroupLayoutDesc emptyDesc;
        emptyDesc.label = "bright_extract_empty_group_" + std::to_string(i);
        _brightExtractGroupLayouts[i] =
            _device->createBindGroupLayout(emptyDesc);
    }
    Backend::BindGroupLayoutDesc passLayoutDesc;
    passLayoutDesc.label = "bright_extract_pass_layout";
    passLayoutDesc.entries = {
        {0, Backend::BindingType::SampledTexture,
         Backend::ShaderStageVisibility::Fragment,
         Backend::TextureFormat::RGBA16Float},
        {1, Backend::BindingType::Sampler,
         Backend::ShaderStageVisibility::Fragment},
        {2, Backend::BindingType::UniformBuffer,
         Backend::ShaderStageVisibility::Fragment},
    };
    _brightExtractGroupLayouts[3] =
        _device->createBindGroupLayout(passLayoutDesc);

    Backend::PipelineLayoutDesc pipelineLayoutDesc;
    pipelineLayoutDesc.label = "bright_extract_pipeline_layout";
    for (const auto& layout : _brightExtractGroupLayouts)
        pipelineLayoutDesc.bindGroupLayouts.push_back(layout.get());
    _brightExtractPipelineLayout =
        _device->createPipelineLayout(pipelineLayoutDesc);

    Backend::GraphicsPipelineDesc pipelineDesc;
    pipelineDesc.label = "bright_extract_pipeline";
    pipelineDesc.shader = _shaders.loadGraphics(
        _device->getBackendType(),
        KE::getAssetPath("shaders/rhi/gl/fullscreen.vs"),
        KE::getAssetPath("shaders/rhi/gl/bright_extract.fs"),
        KE::getAssetPath("shaders/rhi/webgpu/bright_extract.wgsl"));
    pipelineDesc.primitive.cullMode = Backend::CullMode::None;
    pipelineDesc.colorTargets = {{Backend::TextureFormat::RGBA16Float}};
    pipelineDesc.pipelineLayout = _brightExtractPipelineLayout.get();
    _brightExtractPipeline = _device->createGraphicsPipeline(pipelineDesc);

    Backend::SamplerDesc samplerDesc;
    samplerDesc.wrapU = Backend::TextureWrap::ClampToEdge;
    samplerDesc.wrapV = Backend::TextureWrap::ClampToEdge;
    samplerDesc.minFilter = Backend::TextureFilter::Linear;
    samplerDesc.magFilter = Backend::TextureFilter::Linear;
    samplerDesc.label = "bright_extract_sampler";
    _brightExtractSampler = _device->createSampler(samplerDesc);

    Backend::BufferDesc paramsDesc;
    paramsDesc.size = sizeof(BrightExtractParams);
    paramsDesc.usage = Backend::BufferUsage::Uniform |
                       Backend::BufferUsage::CopyDst;
    paramsDesc.label = "bright_extract_params";
    _brightExtractParamsBuffer = _device->createBuffer(paramsDesc);
}

void PostProcessor::rebuildBrightExtractOutputTarget() {
    _brightExtractOutputTarget.reset();
    _brightExtractOutputView.reset();
    if (!_bloomPingPongFBO[0] || _bloomWidth <= 0 || _bloomHeight <= 0)
        return;
    Backend::TextureViewDesc viewDesc;
    viewDesc.format = Backend::TextureFormat::RGBA16Float;
    viewDesc.label = "bright_extract_output_view";
    _brightExtractOutputView = _device->createTextureView(
        _bloomPingPongFBO[0]->getColorTexture(), viewDesc);
    Backend::RenderPassDesc passDesc;
    passDesc.label = "bright_extract_pass";
    passDesc.colorAttachments = {{_brightExtractOutputView.get(), nullptr,
                                  Backend::LoadOp::Clear,
                                  Backend::StoreOp::Store,
                                  {0.0f, 0.0f, 0.0f, 1.0f}}};
    _brightExtractOutputTarget = _device->createRenderTarget(passDesc);
}

void PostProcessor::ensureBrightExtractBindings(Backend::Texture* source) {
    if (_brightExtractBindGroup && _boundBrightExtractSource == source)
        return;
    Backend::TextureViewDesc sourceDesc;
    sourceDesc.format = Backend::TextureFormat::RGBA16Float;
    sourceDesc.label = "bright_extract_source_view";
    _brightExtractSourceView = _device->createTextureView(source, sourceDesc);
    Backend::BindGroupDesc bindDesc;
    bindDesc.layout = _brightExtractGroupLayouts[3].get();
    bindDesc.label = "bright_extract_pass_bind_group";
    bindDesc.entries = {
        {0, nullptr, 0, 0, _brightExtractSourceView.get(), nullptr},
        {1, nullptr, 0, 0, nullptr, _brightExtractSampler.get()},
        {2, _brightExtractParamsBuffer.get(), 0, sizeof(BrightExtractParams),
         nullptr, nullptr},
    };
    _brightExtractBindGroup = _device->createBindGroup(bindDesc);
    _boundBrightExtractSource = source;
}

void PostProcessor::initBlurRhi() {
    for (size_t i = 0; i < 3; ++i) {
        Backend::BindGroupLayoutDesc emptyDesc;
        emptyDesc.label = "bloom_blur_empty_group_" + std::to_string(i);
        _blurGroupLayouts[i] = _device->createBindGroupLayout(emptyDesc);
    }
    Backend::BindGroupLayoutDesc passDesc;
    passDesc.label = "bloom_blur_pass_layout";
    passDesc.entries = {
        {0, Backend::BindingType::SampledTexture,
         Backend::ShaderStageVisibility::Fragment,
         Backend::TextureFormat::RGBA16Float},
        {1, Backend::BindingType::Sampler,
         Backend::ShaderStageVisibility::Fragment},
        {2, Backend::BindingType::UniformBuffer,
         Backend::ShaderStageVisibility::Fragment},
    };
    _blurGroupLayouts[3] = _device->createBindGroupLayout(passDesc);
    Backend::PipelineLayoutDesc layoutDesc;
    layoutDesc.label = "bloom_blur_pipeline_layout";
    for (const auto& layout : _blurGroupLayouts)
        layoutDesc.bindGroupLayouts.push_back(layout.get());
    _blurPipelineLayout = _device->createPipelineLayout(layoutDesc);
    Backend::GraphicsPipelineDesc pipelineDesc;
    pipelineDesc.label = "bloom_blur_pipeline";
    pipelineDesc.shader = _shaders.loadGraphics(
        _device->getBackendType(),
        KE::getAssetPath("shaders/rhi/gl/fullscreen.vs"),
        KE::getAssetPath("shaders/rhi/gl/bloom_blur.fs"),
        KE::getAssetPath("shaders/rhi/webgpu/bloom_blur.wgsl"));
    pipelineDesc.primitive.cullMode = Backend::CullMode::None;
    pipelineDesc.colorTargets = {{Backend::TextureFormat::RGBA16Float}};
    pipelineDesc.pipelineLayout = _blurPipelineLayout.get();
    _blurPipeline = _device->createGraphicsPipeline(pipelineDesc);
    Backend::SamplerDesc samplerDesc;
    samplerDesc.wrapU = Backend::TextureWrap::ClampToEdge;
    samplerDesc.wrapV = Backend::TextureWrap::ClampToEdge;
    samplerDesc.minFilter = Backend::TextureFilter::Linear;
    samplerDesc.magFilter = Backend::TextureFilter::Linear;
    samplerDesc.label = "bloom_blur_sampler";
    _blurSampler = _device->createSampler(samplerDesc);
    Backend::BufferDesc bufferDesc;
    bufferDesc.size = sizeof(BlurParams);
    bufferDesc.usage = Backend::BufferUsage::Uniform |
                       Backend::BufferUsage::CopyDst;
    bufferDesc.label = "bloom_blur_params";
    _blurParamsBuffer = _device->createBuffer(bufferDesc);
}

void PostProcessor::rebuildBlurOutputTargets() {
    for (size_t i = 0; i < 2; ++i) {
        _blurOutputTargets[i].reset();
        _blurOutputViews[i].reset();
        if (!_bloomPingPongFBO[i])
            continue;
        Backend::TextureViewDesc viewDesc;
        viewDesc.format = Backend::TextureFormat::RGBA16Float;
        viewDesc.label = "bloom_blur_output_view_" + std::to_string(i);
        _blurOutputViews[i] = _device->createTextureView(
            _bloomPingPongFBO[i]->getColorTexture(), viewDesc);
        Backend::RenderPassDesc passDesc;
        passDesc.label = "bloom_blur_pass_" + std::to_string(i);
        passDesc.colorAttachments = {{_blurOutputViews[i].get(), nullptr,
                                      Backend::LoadOp::Clear,
                                      Backend::StoreOp::Store,
                                      {0.0f, 0.0f, 0.0f, 1.0f}}};
        _blurOutputTargets[i] = _device->createRenderTarget(passDesc);
    }
}

Backend::BindGroup*
PostProcessor::ensureBlurBinding(Backend::Texture* source) {
    size_t slot = source == _bloomPingPongFBO[0]->getColorTexture() ? 0 : 1;
    if (_blurBindGroups[slot] && _boundBlurSources[slot] == source)
        return _blurBindGroups[slot].get();
    Backend::TextureViewDesc viewDesc;
    viewDesc.format = Backend::TextureFormat::RGBA16Float;
    viewDesc.label = "bloom_blur_source_view_" + std::to_string(slot);
    _blurSourceViews[slot] = _device->createTextureView(source, viewDesc);
    Backend::BindGroupDesc bindDesc;
    bindDesc.layout = _blurGroupLayouts[3].get();
    bindDesc.label = "bloom_blur_bind_group_" + std::to_string(slot);
    bindDesc.entries = {
        {0, nullptr, 0, 0, _blurSourceViews[slot].get(), nullptr},
        {1, nullptr, 0, 0, nullptr, _blurSampler.get()},
        {2, _blurParamsBuffer.get(), 0, sizeof(BlurParams), nullptr, nullptr},
    };
    _blurBindGroups[slot] = _device->createBindGroup(bindDesc);
    _boundBlurSources[slot] = source;
    return _blurBindGroups[slot].get();
}

void PostProcessor::initBloomCompositeRhi() {
    for (size_t i = 0; i < 3; ++i) {
        Backend::BindGroupLayoutDesc emptyDesc;
        emptyDesc.label = "bloom_composite_empty_group_" + std::to_string(i);
        _bloomCompositeGroupLayouts[i] =
            _device->createBindGroupLayout(emptyDesc);
    }
    Backend::BindGroupLayoutDesc passDesc;
    passDesc.label = "bloom_composite_pass_layout";
    passDesc.entries = {
        {0, Backend::BindingType::SampledTexture,
         Backend::ShaderStageVisibility::Fragment,
         Backend::TextureFormat::RGBA16Float},
        {1, Backend::BindingType::SampledTexture,
         Backend::ShaderStageVisibility::Fragment,
         Backend::TextureFormat::RGBA16Float},
        {2, Backend::BindingType::Sampler,
         Backend::ShaderStageVisibility::Fragment},
        {3, Backend::BindingType::UniformBuffer,
         Backend::ShaderStageVisibility::Fragment},
    };
    _bloomCompositeGroupLayouts[3] =
        _device->createBindGroupLayout(passDesc);
    Backend::PipelineLayoutDesc layoutDesc;
    layoutDesc.label = "bloom_composite_pipeline_layout";
    for (const auto& layout : _bloomCompositeGroupLayouts)
        layoutDesc.bindGroupLayouts.push_back(layout.get());
    _bloomCompositePipelineLayout =
        _device->createPipelineLayout(layoutDesc);
    Backend::GraphicsPipelineDesc pipelineDesc;
    pipelineDesc.label = "bloom_composite_pipeline";
    pipelineDesc.shader = _shaders.loadGraphics(
        _device->getBackendType(),
        KE::getAssetPath("shaders/rhi/gl/fullscreen.vs"),
        KE::getAssetPath("shaders/rhi/gl/bloom_composite.fs"),
        KE::getAssetPath("shaders/rhi/webgpu/bloom_composite.wgsl"));
    pipelineDesc.primitive.cullMode = Backend::CullMode::None;
    pipelineDesc.colorTargets = {{Backend::TextureFormat::RGBA16Float}};
    pipelineDesc.pipelineLayout = _bloomCompositePipelineLayout.get();
    _bloomCompositePipeline = _device->createGraphicsPipeline(pipelineDesc);
    Backend::SamplerDesc samplerDesc;
    samplerDesc.wrapU = Backend::TextureWrap::ClampToEdge;
    samplerDesc.wrapV = Backend::TextureWrap::ClampToEdge;
    samplerDesc.minFilter = Backend::TextureFilter::Linear;
    samplerDesc.magFilter = Backend::TextureFilter::Linear;
    samplerDesc.label = "bloom_composite_sampler";
    _bloomCompositeSampler = _device->createSampler(samplerDesc);
    Backend::BufferDesc bufferDesc;
    bufferDesc.size = sizeof(BloomCompositeParams);
    bufferDesc.usage = Backend::BufferUsage::Uniform |
                       Backend::BufferUsage::CopyDst;
    bufferDesc.label = "bloom_composite_params";
    _bloomCompositeParamsBuffer = _device->createBuffer(bufferDesc);
}

void PostProcessor::rebuildBloomCompositeOutputTarget() {
    _bloomCompositeOutputTarget.reset();
    _bloomCompositeOutputView.reset();
    if (!_bloomCompositeFBO)
        return;
    Backend::TextureViewDesc viewDesc;
    viewDesc.format = Backend::TextureFormat::RGBA16Float;
    viewDesc.label = "bloom_composite_output_view";
    _bloomCompositeOutputView = _device->createTextureView(
        _bloomCompositeFBO->getColorTexture(), viewDesc);
    Backend::RenderPassDesc passDesc;
    passDesc.label = "bloom_composite_pass";
    passDesc.colorAttachments = {{_bloomCompositeOutputView.get(), nullptr,
                                  Backend::LoadOp::Clear,
                                  Backend::StoreOp::Store,
                                  {0.0f, 0.0f, 0.0f, 1.0f}}};
    _bloomCompositeOutputTarget = _device->createRenderTarget(passDesc);
}

void PostProcessor::ensureBloomCompositeBindings(Backend::Texture* scene,
                                                 Backend::Texture* bloom) {
    if (_bloomCompositeBindGroup && _boundCompositeScene == scene &&
        _boundCompositeBloom == bloom)
        return;
    Backend::TextureViewDesc sceneDesc;
    sceneDesc.format = Backend::TextureFormat::RGBA16Float;
    sceneDesc.label = "bloom_composite_scene_view";
    _bloomCompositeSceneView = _device->createTextureView(scene, sceneDesc);
    Backend::TextureViewDesc bloomDesc;
    bloomDesc.format = Backend::TextureFormat::RGBA16Float;
    bloomDesc.label = "bloom_composite_bloom_view";
    _bloomCompositeBloomView = _device->createTextureView(bloom, bloomDesc);
    Backend::BindGroupDesc bindDesc;
    bindDesc.layout = _bloomCompositeGroupLayouts[3].get();
    bindDesc.label = "bloom_composite_bind_group";
    bindDesc.entries = {
        {0, nullptr, 0, 0, _bloomCompositeSceneView.get(), nullptr},
        {1, nullptr, 0, 0, _bloomCompositeBloomView.get(), nullptr},
        {2, nullptr, 0, 0, nullptr, _bloomCompositeSampler.get()},
        {3, _bloomCompositeParamsBuffer.get(), 0,
         sizeof(BloomCompositeParams), nullptr, nullptr},
    };
    _bloomCompositeBindGroup = _device->createBindGroup(bindDesc);
    _boundCompositeScene = scene;
    _boundCompositeBloom = bloom;
}

void PostProcessor::process(Backend::Texture* src, float gamma,
                            ToneMapMode toneMapMode, float tonemapExposure,
                            const BloomConfig& bloom, float exposure, bool straightAlpha, int tileRows,
                            Backend::CommandEncoder* shared) {
    if (!src || _width <= 0 || _height <= 0)
        return;

    _tileRows = tileRows;
    Backend::Texture* HDRSource = src;
    if (bloom.enabled) {
        ensureBloomBuffers(bloom);
        renderBrightExtractPass(src, _bloomPingPongFBO[0].get(),
                                bloom.threshold);
        Backend::Texture* blurredBloom =
            renderBloomBlurPass(_bloomPingPongFBO[0]->getColorTexture(), bloom);
        renderBloomCompositePass(src, blurredBloom, _bloomCompositeFBO.get(),
                                 bloom.intensity);
        HDRSource = _bloomCompositeFBO->getColorTexture();
    }

    renderToneMapPass(HDRSource, gamma, toneMapMode, tonemapExposure, exposure,
                      straightAlpha, shared);
}

void PostProcessor::ensureBloomBuffers(const BloomConfig& bloom) {
    const int downsample = std::max(1, bloom.downsample);
    const int width = std::max(1, _width / downsample);
    const int height = std::max(1, _height / _tileRows / downsample) * _tileRows;

    if (!_bloomPingPongFBO[0] || !_bloomPingPongFBO[1] || !_bloomCompositeFBO) {
        Backend::FramebufferDesc bloomDesc;
        bloomDesc.width = width;
        bloomDesc.height = height;
        bloomDesc.colorFormat = Backend::FramebufferColorFormat::RGBA16F;
        _bloomPingPongFBO[0] = _device->createFramebuffer(bloomDesc);
        _bloomPingPongFBO[1] = _device->createFramebuffer(bloomDesc);

        Backend::FramebufferDesc compositeDesc;
        compositeDesc.width = _width;
        compositeDesc.height = _height;
        compositeDesc.colorFormat = Backend::FramebufferColorFormat::RGBA16F;
        _bloomCompositeFBO = _device->createFramebuffer(compositeDesc);
        _bloomWidth = width;
        _bloomHeight = height;
        _bloomDownsample = downsample;
        rebuildBrightExtractOutputTarget();
        rebuildBlurOutputTargets();
        rebuildBloomCompositeOutputTarget();
        return;
    }

    if (_bloomWidth != width || _bloomHeight != height ||
        _bloomDownsample != downsample) {
        _brightExtractOutputTarget.reset();
        _brightExtractOutputView.reset();
        for (auto& target : _blurOutputTargets)
            target.reset();
        for (auto& view : _blurOutputViews)
            view.reset();
        for (size_t i = 0; i < 2; ++i) {
            _blurBindGroups[i].reset();
            _blurSourceViews[i].reset();
            _boundBlurSources[i] = nullptr;
        }
        _bloomPingPongFBO[0]->resize(width, height);
        _bloomPingPongFBO[1]->resize(width, height);
        _bloomWidth = width;
        _bloomHeight = height;
        _bloomDownsample = downsample;
        rebuildBrightExtractOutputTarget();
        rebuildBlurOutputTargets();
    }

    if (_bloomCompositeFBO->getColorTexture()->getWidth() != _width ||
        _bloomCompositeFBO->getColorTexture()->getHeight() != _height) {
        _bloomCompositeOutputTarget.reset();
        _bloomCompositeOutputView.reset();
        _bloomCompositeFBO->resize(_width, _height);
        rebuildBloomCompositeOutputTarget();
    }
}

void PostProcessor::renderBrightExtractPass(Backend::Texture* src,
                                            Backend::Framebuffer* target,
                                            float threshold) {
    if (!src || target != _bloomPingPongFBO[0].get() ||
        !_brightExtractOutputTarget || _bloomWidth <= 0 || _bloomHeight <= 0)
        return;
    ensureBrightExtractBindings(src);
    auto scope =
        _device->profileContext()->cpuScope("render/post/bloom/extract");
    BrightExtractParams params;
    params.values.x = threshold;
    _brightExtractParamsBuffer->setData(&params, sizeof(params));

    auto encoder = _device->createCommandEncoder();
    auto pass = encoder->beginRenderPass(
        _brightExtractOutputTarget.get(),
        _device->profilePass("render/post/bloom/extract"));
    FullscreenPass::record(*pass, _brightExtractPipeline.get(),
                           static_cast<uint32_t>(_bloomWidth),
                           static_cast<uint32_t>(_bloomHeight),
                           _brightExtractBindGroup.get());
    pass->end();
    auto commands = encoder->finish();
    _device->submit(*commands);
}

Backend::Texture* PostProcessor::renderBloomBlurPass(Backend::Texture* src,
                                                     const BloomConfig& bloom) {
    Backend::Texture* source = src;
    const int iterations = std::max(0, bloom.iterations);
    bool horizontal = true;

    for (int i = 0; i < iterations; ++i) {
        auto scope =
            _device->profileContext()->cpuScope("render/post/bloom/blur");
        const size_t targetIndex = horizontal ? 1 : 0;
        BlurParams params;
        params.values.x = horizontal ? 1.0f : 0.0f;
        params.values.y = float(_tileRows);
        _blurParamsBuffer->setData(&params, sizeof(params));
        auto encoder = _device->createCommandEncoder();
        auto pass = encoder->beginRenderPass(
            _blurOutputTargets[targetIndex].get(),
            _device->profilePass("render/post/bloom/blur"));
        FullscreenPass::record(*pass, _blurPipeline.get(),
                               static_cast<uint32_t>(_bloomWidth),
                               static_cast<uint32_t>(_bloomHeight),
                               ensureBlurBinding(source));
        pass->end();
        auto commands = encoder->finish();
        _device->submit(*commands);
        source = _bloomPingPongFBO[targetIndex]->getColorTexture();
        horizontal = !horizontal;
    }

    return source;
}

void PostProcessor::renderBloomCompositePass(Backend::Texture* scene,
                                             Backend::Texture* bloom,
                                             Backend::Framebuffer* target,
                                             float intensity) {
    if (!scene || !bloom || target != _bloomCompositeFBO.get() ||
        !_bloomCompositeOutputTarget)
        return;
    ensureBloomCompositeBindings(scene, bloom);
    auto scope =
        _device->profileContext()->cpuScope("render/post/bloom/composite");
    BloomCompositeParams params;
    params.values.x = intensity;
    params.values.y = float(_tileRows);
    _bloomCompositeParamsBuffer->setData(&params, sizeof(params));
    auto encoder = _device->createCommandEncoder();
    auto pass = encoder->beginRenderPass(
        _bloomCompositeOutputTarget.get(),
        _device->profilePass("render/post/bloom/composite"));
    FullscreenPass::record(*pass, _bloomCompositePipeline.get(),
                           static_cast<uint32_t>(_width),
                           static_cast<uint32_t>(_height),
                           _bloomCompositeBindGroup.get());
    pass->end();
    auto commands = encoder->finish();
    _device->submit(*commands);
}

void PostProcessor::renderToneMapPass(Backend::Texture* src, float gamma,
                                      ToneMapMode toneMapMode,
                                      float tonemapExposure, float exposure,
                                      bool straightAlpha, Backend::CommandEncoder* shared) {
    if (!src || !_toneMapOutputTarget || _width <= 0 || _height <= 0)
        return;
    ensureToneMapBindings(src);
    auto scope = _device->profileContext()->cpuScope("render/post/tone_map");
    ToneMapParams params;
    params.straightAlpha = straightAlpha ? 1.f : 0.f;
    params.values =
        glm::vec4(gamma < 0.01f ? 1.0f : gamma,
                  static_cast<float>(toneMapMode), tonemapExposure, exposure);
    _toneMapParamsBuffer->setData(&params, sizeof(params));

    auto local = shared ? nullptr : _device->createCommandEncoder();
    auto* encoder = shared ? shared : local.get();
    auto pass =
        encoder->beginRenderPass(_toneMapOutputTarget.get(),
                                 _device->profilePass("render/post/tone_map"));
    FullscreenPass::record(*pass, _toneMapPipeline.get(),
                           static_cast<uint32_t>(_width),
                           static_cast<uint32_t>(_height),
                           _toneMapBindGroup.get());
    pass->end();
    if (local) {
        auto commands = encoder->finish();
        _device->submit(*commands);
    }
}

Backend::Texture* PostProcessor::getResult() {
    return _outputFBO->getColorTexture();
}

Backend::Framebuffer* PostProcessor::getOutputFramebuffer() {
    return _outputFBO.get();
}

void PostProcessor::ensureScreenBindings() {
    if (_screenBindGroup)
        return;
    if (!_screenPipeline) {
        Backend::BindGroupLayoutDesc groupDesc;
        groupDesc.label = "screen_copy_group_layout";
        groupDesc.entries = {
            {0, Backend::BindingType::SampledTexture,
             Backend::ShaderStageVisibility::Fragment,
             Backend::TextureFormat::RGBA8Unorm},
            {1, Backend::BindingType::Sampler,
             Backend::ShaderStageVisibility::Fragment},
        };
        _screenGroupLayout = _device->createBindGroupLayout(groupDesc);

        // Reuse the empty groups preceding the fullscreen pass bindings.
        Backend::PipelineLayoutDesc layoutDesc;
        layoutDesc.label = "screen_copy_pipeline_layout";
        layoutDesc.bindGroupLayouts = {
            _toneMapGroupLayouts[0].get(), _toneMapGroupLayouts[1].get(),
            _toneMapGroupLayouts[2].get(), _screenGroupLayout.get()};
        _screenPipelineLayout = _device->createPipelineLayout(layoutDesc);

        Backend::GraphicsPipelineDesc pipelineDesc;
        pipelineDesc.label = "screen_copy_pipeline";
        pipelineDesc.shader = _shaders.loadGraphics(
            _device->getBackendType(),
            KE::getAssetPath("shaders/rhi/gl/fullscreen.vs"),
            KE::getAssetPath("shaders/rhi/gl/offscreen_copy.fs"),
            KE::getAssetPath("shaders/rhi/webgpu/offscreen_copy.wgsl"));
        pipelineDesc.primitive.cullMode = Backend::CullMode::None;
        pipelineDesc.colorTargets = {{Backend::TextureFormat::RGBA8Unorm}};
        pipelineDesc.pipelineLayout = _screenPipelineLayout.get();
        _screenPipeline = _device->createGraphicsPipeline(pipelineDesc);
    }

    Backend::BindGroupDesc bindDesc;
    bindDesc.layout = _screenGroupLayout.get();
    bindDesc.label = "screen_copy_bind_group";
    bindDesc.entries = {
        {0, nullptr, 0, 0, _toneMapOutputView.get(), nullptr},
        {1, nullptr, 0, 0, nullptr, _toneMapSampler.get()},
    };
    _screenBindGroup = _device->createBindGroup(bindDesc);
}

void PostProcessor::blitToScreen(int width, int height) {
    if (_device->getBackendType() != Backend::BackendType::OpenGL) {
        _outputFBO->blitToScreen(width, height);
        return;
    }

    // On macOS a framebuffer blit followed by the UI draw stalls the GL path.
    // Copy without blending so translucent scene pixels keep their original RGBA.
    if (!_toneMapOutputView || width <= 0 || height <= 0)
        return;
    auto target = _device->createPresentationTarget();
    if (!target)
        return;
    ensureScreenBindings();
    auto encoder = _device->createCommandEncoder();
    auto pass = encoder->beginRenderPass(target.get());
    pass->setScissor(0, 0, target->getWidth(), target->getHeight());
    pass->setPolygonMode(Backend::PolygonMode::Fill);
    FullscreenPass::record(*pass, _screenPipeline.get(), width, height,
                           _screenBindGroup.get());
    pass->end();
    auto commands = encoder->finish();
    _device->submit(*commands);
}

void PostProcessor::resize(int width, int height) {
    _width = width;
    _height = height;
    _screenBindGroup.reset();
    _toneMapBindGroup.reset();
    _toneMapSourceView.reset();
    _boundToneMapSource = nullptr;
    _brightExtractBindGroup.reset();
    _brightExtractSourceView.reset();
    _boundBrightExtractSource = nullptr;
    for (size_t i = 0; i < 2; ++i) {
        _blurBindGroups[i].reset();
        _blurSourceViews[i].reset();
        _boundBlurSources[i] = nullptr;
    }
    _bloomCompositeBindGroup.reset();
    _bloomCompositeSceneView.reset();
    _bloomCompositeBloomView.reset();
    _boundCompositeScene = nullptr;
    _boundCompositeBloom = nullptr;
    if (width <= 0 || height <= 0) {
        _toneMapOutputTarget.reset();
        _toneMapOutputView.reset();
        _brightExtractOutputTarget.reset();
        _brightExtractOutputView.reset();
        for (auto& target : _blurOutputTargets)
            target.reset();
        for (auto& view : _blurOutputViews)
            view.reset();
        _bloomCompositeOutputTarget.reset();
        _bloomCompositeOutputView.reset();
        return;
    }
    _toneMapOutputTarget.reset();
    _toneMapOutputView.reset();
    _outputFBO->resize(width, height);
    rebuildToneMapOutputTarget();
    if (_bloomCompositeFBO) {
        _bloomCompositeOutputTarget.reset();
        _bloomCompositeOutputView.reset();
        _bloomCompositeFBO->resize(width, height);
        rebuildBloomCompositeOutputTarget();
    }
}

} // namespace KE
