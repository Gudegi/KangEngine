#include "engine/graphics/renderer/shadow_pass.hpp"

#include "skinning_vertex_layout.hpp"
#include "engine/graphics/renderer/mesh_instancer.hpp"
#include "engine/graphics/renderer/shader_library.hpp"
#include "engine/scene/scene_backend.hpp"
#include "utils/asset_path.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <stdexcept>
#include <string>

namespace KE {

size_t ShadowPass::index(bool skinned, bool alphaMask, bool doubleSided) {
    return (skinned ? 4u : 0u) | (alphaMask ? 2u : 0u) |
           (doubleSided ? 1u : 0u);
}

void ShadowPass::createPipeline(bool skinned, bool alphaMask, bool doubleSided,
                                const Backend::GraphicsPipelineDesc& desc) {
    requireInitialized("creating pipelines");
    auto& pipeline = _pipelines[index(skinned, alphaMask, doubleSided)];
    if (pipeline)
        throw std::logic_error("ShadowPass received a duplicate pipeline key");
    auto nativeDesc = desc;
    if (skinned)
        setInterleavedSkinningLayout(nativeDesc);
    pipeline = _device->createGraphicsPipeline(nativeDesc);
}

Backend::GraphicsPipeline* ShadowPass::pipelineFor(bool skinned, bool alphaMask,
                                                   bool doubleSided) const {
    auto* pipeline = _pipelines[index(skinned, alphaMask, doubleSided)].get();
    if (!pipeline)
        throw std::logic_error(
            "ShadowPass has no pipeline for the requested key");
    return pipeline;
}

void ShadowPass::initializeResources(Backend::Buffer* shadowBuffer,
                                     ShaderLibrary& shaderLibrary) {
    requireInitialized("initializing resources");
    if (!shadowBuffer)
        throw std::invalid_argument("ShadowPass requires shadow frame data");
    _shaderLibrary = &shaderLibrary;

    Backend::BindGroupLayoutDesc frameDesc;
    frameDesc.label = "shadow_frame_layout";
    frameDesc.entries = {{0, Backend::BindingType::UniformBuffer,
                          Backend::ShaderStageVisibility::Vertex}};
    _groupLayouts[0] = _device->createBindGroupLayout(frameDesc);
    for (size_t i = 1; i < _groupLayouts.size(); ++i) {
        Backend::BindGroupLayoutDesc emptyDesc;
        emptyDesc.label = "shadow_empty_group_" + std::to_string(i);
        _groupLayouts[i] = _device->createBindGroupLayout(emptyDesc);
    }
    Backend::BindGroupLayoutDesc alphaDesc;
    alphaDesc.label = "shadow_alpha_group_layout";
    alphaDesc.entries = {{0, Backend::BindingType::SampledTexture,
                          Backend::ShaderStageVisibility::Fragment},
                         {1, Backend::BindingType::Sampler,
                          Backend::ShaderStageVisibility::Fragment},
                         {2, Backend::BindingType::UniformBuffer,
                          Backend::ShaderStageVisibility::Fragment}};
    _alphaGroupLayout = _device->createBindGroupLayout(alphaDesc);
    Backend::BindGroupLayoutDesc skinDesc;
    skinDesc.label = "shadow_skin_group_layout";
    skinDesc.entries = {{0, Backend::BindingType::UniformBuffer,
                         Backend::ShaderStageVisibility::Vertex}};
    _skinGroupLayout = _device->createBindGroupLayout(skinDesc);
    for (bool skin : {false, true}) {
        for (bool alpha : {false, true}) {
            Backend::PipelineLayoutDesc desc;
            desc.label = "shadow_pipeline_layout";
            desc.bindGroupLayouts = {
                _groupLayouts[0].get(), _groupLayouts[1].get(),
                skin ? _skinGroupLayout.get() : _groupLayouts[2].get(),
                alpha ? _alphaGroupLayout.get() : _groupLayouts[3].get()};
            _pipelineLayouts[(skin ? 2u : 0u) | (alpha ? 1u : 0u)] =
                _device->createPipelineLayout(desc);
        }
    }

    Backend::VertexBufferLayout position;
    position.arrayStride = sizeof(glm::vec3);
    position.attributes = {
        {Backend::VertexFormat::Float32x3, 0, RendererAttribute::Position}};
    Backend::VertexBufferLayout transforms;
    transforms.arrayStride = sizeof(glm::mat4);
    transforms.stepMode = Backend::VertexStepMode::Instance;
    for (uint32_t column = 0; column < 4; ++column)
        transforms.attributes.push_back(
            {Backend::VertexFormat::Float32x4, column * sizeof(glm::vec4),
             static_cast<uint32_t>(RendererAttribute::InstanceTransform0) +
                 column});
    Backend::VertexBufferLayout texCoords;
    texCoords.arrayStride = sizeof(glm::vec2);
    texCoords.attributes = {
        {Backend::VertexFormat::Float32x2, 0, RendererAttribute::TexCoord}};
    Backend::VertexBufferLayout boneIndices;
    boneIndices.arrayStride = sizeof(glm::ivec4);
    boneIndices.attributes = {
        {Backend::VertexFormat::Sint32x4, 0, RendererAttribute::BoneIndices}};
    Backend::VertexBufferLayout boneWeights;
    boneWeights.arrayStride = sizeof(glm::vec4);
    boneWeights.attributes = {
        {Backend::VertexFormat::Float32x4, 0, RendererAttribute::BoneWeights}};
    Backend::VertexBufferLayout empty;
    Backend::VertexBufferLayout color;
    color.arrayStride = sizeof(glm::vec4);
    color.stepMode = Backend::VertexStepMode::Instance;
    color.attributes = {{Backend::VertexFormat::Float32x4, 0,
                         RendererAttribute::InstanceColor}};
    for (bool skin : {false, true}) {
        for (bool alpha : {false, true}) {
            for (bool doubleSided : {false, true}) {
                Backend::GraphicsPipelineDesc desc;
                desc.label = "shadow_rhi_pipeline";
                setShader(desc, skin, alpha, false);
                desc.pipelineLayout =
                    _pipelineLayouts[(skin ? 2u : 0u) | (alpha ? 1u : 0u)]
                        .get();
                desc.vertexBuffers = {position,
                                      transforms,
                                      empty,
                                      alpha ? texCoords : empty,
                                      alpha ? color : empty,
                                      empty,
                                      skin ? boneIndices : empty,
                                      skin ? boneWeights : empty};
                desc.primitive.cullMode = doubleSided ? Backend::CullMode::None
                                                      : Backend::CullMode::Back;
                desc.depthStencil = Backend::DepthStencilState{
                    Backend::TextureFormat::Depth32Float,
                    true,
                    Backend::CompareFunction::Less,
                    1,
                    1.0f,
                    0.0f};
                createPipeline(skin, alpha, doubleSided, desc);
            }
        }
    }
    Backend::SamplerDesc samplerDesc;
    samplerDesc.wrapU = Backend::TextureWrap::Repeat;
    samplerDesc.wrapV = Backend::TextureWrap::Repeat;
    samplerDesc.minFilter = Backend::TextureFilter::Linear;
    samplerDesc.magFilter = Backend::TextureFilter::Linear;
    samplerDesc.label = "shadow_alpha_sampler";
    _alphaSampler = _device->createSampler(samplerDesc);
    Backend::BindGroupDesc frameGroupDesc;
    frameGroupDesc.layout = _groupLayouts[0].get();
    frameGroupDesc.label = "shadow_frame_bind_group";
    frameGroupDesc.entries = {
        {0, shadowBuffer, 0,
         MaxCascades * sizeof(glm::mat4) + 5 * sizeof(glm::vec4), nullptr,
         nullptr}};
    _frameBindGroup = _device->createBindGroup(frameGroupDesc);
}

void ShadowPass::setShader(Backend::GraphicsPipelineDesc& desc, bool skin,
                           bool alpha, bool tiled) {
    std::vector<std::string> defines;
    if (skin)
        defines.push_back("KE_SKINNED");
    if (alpha)
        defines.push_back("KE_ALPHA_MASK");
    if (tiled)
        defines.push_back("KE_TILED");
    desc.shader = _shaderLibrary->loadGraphics(
        _device->getBackendType(),
        KE::getAssetPath(skin ? "shaders/rhi/gl/skinned_shadow.vs"
                              : "shaders/rhi/gl/shadow.vs"),
        KE::getAssetPath(alpha ? "shaders/rhi/gl/shadow.fs"
                               : "shaders/rhi/gl/depth_only.fs"),
        KE::getAssetPath("shaders/rhi/webgpu/shadow.wgsl"),
        defines);
}

Backend::GraphicsPipeline* ShadowPass::tilePipeline(bool skin, bool alpha, bool doubleSided) {
    auto& pipeline = _tilePipelines[index(skin, alpha, doubleSided)];
    if (!pipeline) {
        auto desc = pipelineFor(skin, alpha, doubleSided)->getDesc();
        setShader(desc, skin, alpha, true);
        TileInstances::setLayout(desc);
        pipeline = _device->createGraphicsPipeline(desc);
    }
    return pipeline.get();
}

const ShadowPass::PreparedDraws&
ShadowPass::prepare(const std::vector<MeshInstancer*>& casters,
                     Backend::Texture* whiteTexture, bool tiled) {
    auto& prepared = _prepared;
    prepared.draws.clear();
    prepared.draws.reserve(casters.size());
    for (MeshInstancer* inst : casters) {
        PreparedDraw draw;
        draw.instancer = inst;
        draw.skinned = inst->hasSkinning();
        draw.alphaMask = inst->alphaMode() == AlphaMode::Mask;
        draw.pipeline = tiled
            ? tilePipeline(draw.skinned, draw.alphaMask, inst->isDoubleSided())
            : pipelineFor(draw.skinned, draw.alphaMask, inst->isDoubleSided());
        if (draw.alphaMask) {
            Backend::Texture* alphaTexture = inst->alphaMaskTexture();
            if (!alphaTexture)
                alphaTexture = whiteTexture;
            auto& binding = _alphaBindings[inst];
            if (binding.textureId != alphaTexture->resourceId() || !binding.group) {
                Backend::TextureViewDesc viewDesc;
                viewDesc.format = alphaTexture->getFormat();
                viewDesc.label = "shadow_alpha_view";
                binding.view = _device->createTextureView(alphaTexture, viewDesc);
                Backend::BindGroupDesc bindDesc;
                bindDesc.layout = _alphaGroupLayout.get();
                bindDesc.label = "shadow_alpha_bind_group";
                bindDesc.entries = {
                    {0, nullptr, 0, 0, binding.view.get(), nullptr},
                    {1, nullptr, 0, 0, nullptr, _alphaSampler.get()},
                    {2, inst->alphaParamsBuffer(), 0, sizeof(glm::vec4), nullptr, nullptr}};
                binding.group = _device->createBindGroup(bindDesc);
                binding.textureId = alphaTexture->resourceId();
            }
            draw.alphaBindGroup = binding.group.get();
        }
        if (draw.skinned) {
            auto& group = _skinBindGroups[inst];
            if (!group) {
                Backend::BindGroupDesc bindDesc;
                bindDesc.layout = _skinGroupLayout.get();
                bindDesc.label = "shadow_skin_bind_group";
                bindDesc.entries = {{0, inst->boneMatricesBuffer(), 0,
                                     sizeof(glm::mat4) * Scene::MaxSkinningBones,
                                     nullptr, nullptr}};
                group = _device->createBindGroup(bindDesc);
            }
            draw.skinBindGroup = group.get();
        }
        prepared.draws.push_back(draw);
    }
    return prepared;
}

void ShadowPass::releaseBatch(const MeshInstancer& inst) {
    _skinBindGroups.erase(&inst);
    _alphaBindings.erase(&inst);
}

void ShadowPass::record(Backend::RenderPassEncoder& pass,
                        const PreparedDraws& prepared) const {
    Backend::GraphicsPipeline* current = nullptr;
    for (const PreparedDraw& draw : prepared.draws) {
        if (draw.pipeline != current) {
            current = draw.pipeline;
            pass.setPipeline(current);
            pass.setBindGroup(0, _frameBindGroup.get());
        }
        if (draw.skinBindGroup)
            pass.setBindGroup(2, draw.skinBindGroup);
        if (draw.alphaBindGroup)
            pass.setBindGroup(3, draw.alphaBindGroup);
        draw.instancer->recordDraw(pass, draw.alphaMask, draw.skinned);
    }
}

void ShadowPass::initializeSampling() {
    requireInitialized("initializing shadow sampling");
    Backend::BindGroupLayoutDesc layoutDesc;
    layoutDesc.label = "shadow_sampling_group_layout";
    for (uint32_t binding = 0; binding < MaxCascades; ++binding)
        layoutDesc.entries.push_back({binding,
                                      Backend::BindingType::SampledTexture,
                                      Backend::ShaderStageVisibility::Fragment,
                                      Backend::TextureFormat::Depth32Float,
                                      Backend::TextureSampleType::Depth});
    layoutDesc.entries.push_back({4, Backend::BindingType::Sampler,
                                  Backend::ShaderStageVisibility::Fragment});
    layoutDesc.entries.push_back({5, Backend::BindingType::UniformBuffer,
                                  Backend::ShaderStageVisibility::Fragment});
    _samplingLayout = _device->createBindGroupLayout(layoutDesc);

    Backend::SamplerDesc samplerDesc;
    samplerDesc.wrapU = Backend::TextureWrap::ClampToEdge;
    samplerDesc.wrapV = Backend::TextureWrap::ClampToEdge;
    samplerDesc.minFilter = Backend::TextureFilter::Nearest;
    samplerDesc.magFilter = Backend::TextureFilter::Nearest;
    samplerDesc.label = "shadow_sampling_sampler";
    _samplingSampler = _device->createSampler(samplerDesc);

    Backend::BufferDesc paramsDesc;
    paramsDesc.size = sizeof(glm::vec4);
    paramsDesc.usage =
        Backend::BufferUsage::Uniform | Backend::BufferUsage::CopyDst;
    paramsDesc.label = "shadow_sampling_params";
    _samplingParamsBuffer = _device->createBuffer(paramsDesc);
}

void ShadowPass::createDepthTarget(Backend::Framebuffer* framebuffer,
                                   const std::string& label,
                                   std::unique_ptr<Backend::TextureView>& view,
                                   std::unique_ptr<Backend::RenderTarget>& target) {
    Backend::Texture* depth =
        framebuffer ? framebuffer->getDepthTexture() : nullptr;
    if (!depth)
        throw std::invalid_argument(
            "ShadowPass depth target requires a depth texture");
    Backend::TextureViewDesc viewDesc;
    viewDesc.format = depth->getFormat();
    viewDesc.aspect = Backend::TextureAspect::DepthOnly;
    viewDesc.label = label + "_view";
    view = _device->createTextureView(depth, viewDesc);
    Backend::RenderPassDesc passDesc;
    passDesc.label = label;
    passDesc.depthStencilAttachment = Backend::DepthStencilAttachmentDesc{
        view.get(), Backend::LoadOp::Clear, Backend::StoreOp::Store,
        1.0f,       Backend::LoadOp::Load,  Backend::StoreOp::Store,
        0};
    target = _device->createRenderTarget(passDesc);
}

Backend::RenderTarget* ShadowPass::tileDepthTarget(int cascade, int width, int height) {
    auto& tile = _tiles[cascade];
    if (!tile.framebuffer || tile.framebuffer->getDepthTexture()->getWidth() != width ||
        tile.framebuffer->getDepthTexture()->getHeight() != height) {
        tile.target.reset();
        tile.view.reset();
        tile.framebuffer = _device->createFramebuffer({width, height, true, false, 0});
        createDepthTarget(tile.framebuffer.get(), "shadow_tile_pass", tile.view, tile.target);
    }
    return tile.target.get();
}

void ShadowPass::initializeDepthTargets(
    Backend::Framebuffer* single,
    const std::array<Backend::Framebuffer*, MaxCascades>& cascades) {
    requireInitialized("initializing shadow depth targets");
    createDepthTarget(single, "shadow_depth_pass", _singleDepthView,
                 _singleDepthTarget);
    for (size_t i = 0; i < cascades.size(); ++i)
        createDepthTarget(cascades[i], "shadow_cascade_pass_" + std::to_string(i),
                     _cascadeDepthViews[i], _cascadeDepthTargets[i]);
}

void ShadowPass::rebuildSampling(
    const std::array<Backend::Texture*, MaxCascades>& textures,
    bool debugCascadeTint) {
    std::array<uint64_t, MaxCascades> textureIds{};
    for (size_t i = 0; i < textures.size(); ++i) {
        if (!textures[i])
            throw std::invalid_argument(
                "ShadowPass sampling requires every cascade texture");
        textureIds[i] = textures[i]->resourceId();
    }
    const glm::vec4 params{debugCascadeTint ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f};
    _samplingParamsBuffer->setData(&params, sizeof(params));
    if (_samplingBindGroup && textureIds == _samplingTextureIds)
        return;
    _samplingBindGroup.reset();
    for (size_t i = 0; i < textures.size(); ++i) {
        Backend::TextureViewDesc viewDesc;
        viewDesc.format = Backend::TextureFormat::Depth32Float;
        viewDesc.aspect = Backend::TextureAspect::DepthOnly;
        viewDesc.label = "shadow_sampling_view_" + std::to_string(i);
        _samplingViews[i] = _device->createTextureView(textures[i], viewDesc);
    }
    Backend::BindGroupDesc bindDesc;
    bindDesc.layout = _samplingLayout.get();
    bindDesc.label = "shadow_sampling_bind_group";
    for (uint32_t binding = 0; binding < MaxCascades; ++binding)
        bindDesc.entries.push_back(
            {binding, nullptr, 0, 0, _samplingViews[binding].get(), nullptr});
    bindDesc.entries.push_back(
        {4, nullptr, 0, 0, nullptr, _samplingSampler.get()});
    bindDesc.entries.push_back({5, _samplingParamsBuffer.get(), 0,
                                sizeof(glm::vec4), nullptr, nullptr});
    _samplingBindGroup = _device->createBindGroup(bindDesc);
    _samplingTextureIds = textureIds;
}

} // namespace KE
