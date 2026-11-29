#include "imgui_rhi_renderer.hpp"
#include "utils/asset_path.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace KE {
using namespace Backend;

ImGuiRhiRenderer::ImGuiRhiRenderer(GraphicsDevice& device) : _device(device) {
    auto& io = ImGui::GetIO();
    if (io.BackendRendererUserData)
        throw std::logic_error("ImGui already has a renderer");

    // Frame transforms and image bindings have independent update lifetimes.
    _frameLayout = device.createBindGroupLayout(
        {{{0, BindingType::UniformBuffer, ShaderStageVisibility::Vertex}},
         "ui_frame"});
    _params = device.createBuffer({sizeof(glm::vec4),
                                   BufferUsage::Uniform | BufferUsage::CopyDst,
                                   "ui_transform"});
    _frameGroup =
        device.createBindGroup({_frameLayout.get(),
                                {{0, _params.get(), 0, sizeof(glm::vec4)}},
                                "ui_frame"});

    SamplerDesc sampler;
    sampler.wrapU = sampler.wrapV = TextureWrap::ClampToEdge;
    sampler.minFilter = sampler.magFilter = TextureFilter::Linear;
    _sampler = device.createSampler(sampler);

    for (size_t depth = 0; depth < 2; ++depth) {
        BindGroupLayoutDesc layout;
        layout.label = depth ? "ui_depth_image" : "ui_image";
        layout.entries = {
            {0, BindingType::SampledTexture, ShaderStageVisibility::Fragment},
            {1, BindingType::Sampler, ShaderStageVisibility::Fragment}};
        layout.entries[0].textureSampleType =
            depth ? TextureSampleType::Depth : TextureSampleType::Float;
        _imageLayouts[depth] = device.createBindGroupLayout(layout);
        _layouts[depth] = device.createPipelineLayout(
            {{_frameLayout.get(), _imageLayouts[depth].get()}, "imgui"});
    }

    io.BackendRendererUserData = this;
    io.BackendRendererName = "kangengine_rhi";
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;
}

ImGuiRhiRenderer& ImGuiRhiRenderer::current() {
    if (!ImGui::GetCurrentContext())
        throw std::logic_error("UI rendering requires an ImGui context");
    auto& io = ImGui::GetIO();
    if (!io.BackendRendererUserData || !io.BackendRendererName ||
        std::strcmp(io.BackendRendererName, "kangengine_rhi") != 0)
        throw std::logic_error("ImGui context has no KangEngine RHI renderer");
    return *static_cast<ImGuiRhiRenderer*>(io.BackendRendererUserData);
}

ImGuiRhiRenderer::~ImGuiRhiRenderer() {
    auto& io = ImGui::GetIO();
    io.Fonts->SetTexID(0);
    io.BackendRendererUserData = nullptr;
    io.BackendRendererName = nullptr;
    io.BackendFlags &= ~ImGuiBackendFlags_RendererHasVtxOffset;
}

void ImGuiRhiRenderer::uploadFontAtlas() {
    unsigned char* pixels;
    int width, height;
    auto& fonts = *ImGui::GetIO().Fonts;
    fonts.GetTexDataAsRGBA32(&pixels, &width, &height);

    TextureResourceDesc desc;
    desc.extent = {static_cast<uint32_t>(width), static_cast<uint32_t>(height),
                   1};
    desc.format = TextureFormat::RGBA8Unorm;
    desc.usage = TextureUsage::TextureBinding | TextureUsage::CopyDst;
    desc.label = "imgui_font";
    TextureInitialData data{pixels, size_t(width) * height * 4,
                            size_t(width) * 4};
    auto font = _device.createTexture(desc, &data);
    auto image = createImage(font.get());
    _fontImage = std::move(image);
    _font = std::move(font);
    _fontTextureId = _nextTextureId++;
    _fontDirty = false;
}

void ImGuiRhiRenderer::newFrame() {
    // Rebuild transient bindings rather than retaining borrowed scene textures
    // across resize/destruction or relying on backend-native identity handles.
    _textureIds.clear();
    _images.clear();
    if (_fontDirty || !ImGui::GetIO().Fonts->IsBuilt())
        uploadFontAtlas();
    ImGui::GetIO().Fonts->SetTexID(_fontTextureId);
}

ImTextureID ImGuiRhiRenderer::textureId(Texture* texture) {
    if (!texture)
        throw std::invalid_argument("UI image requires a texture");
    if (texture == _font.get())
        return _fontTextureId;
    auto found = _textureIds.find(texture);
    if (found != _textureIds.end())
        return found->second;

    auto image = createImage(texture);
    const ImTextureID id = _nextTextureId++;
    _images.emplace(id, std::move(image));
    _textureIds.emplace(texture, id);
    return id;
}

ImGuiRhiRenderer::Image ImGuiRhiRenderer::createImage(Texture* texture) {
    if (texture->getSampleCount() != 1 ||
        texture->getDimension() != TextureDimension::D2)
        throw std::invalid_argument("UI images require resolved 2D textures");

    Image image;
    image.depth = texture->getFormat() == TextureFormat::Depth32Float ||
                  texture->getFormat() == TextureFormat::Depth24Stencil8;
    TextureViewDesc view;
    view.mipLevelCount = texture->getMipLevelCount();
    view.aspect = image.depth ? TextureAspect::DepthOnly : TextureAspect::All;
    image.view = _device.createTextureView(texture, view);
    image.group =
        _device.createBindGroup({_imageLayouts[image.depth].get(),
                                 {{0, nullptr, 0, 0, image.view.get()},
                                  {1, nullptr, 0, 0, nullptr, _sampler.get()}},
                                 "ui_image"});

    return image;
}

GraphicsPipeline* ImGuiRhiRenderer::pipeline(RenderTarget& target, bool depth) {
    if (target.getDesc().colorAttachments.size() != 1 ||
        target.getDesc().depthStencilAttachment)
        throw std::invalid_argument(
            "UI target requires one color attachment without depth");
    auto& result =
        _pipelines[{target.getColorFormat(0), target.getSampleCount(), depth}];
    if (result)
        return result.get();

    GraphicsPipelineDesc desc;
    desc.label = depth ? "imgui_depth" : "imgui";
    desc.shader = _shaders.loadGraphics(
        _device.getBackendType(), getAssetPath("shaders/rhi/gl/imgui.vs"),
        getAssetPath("shaders/rhi/gl/imgui.fs"),
        getAssetPath("shaders/rhi/webgpu/imgui.wgsl"),
        depth ? std::vector<std::string>{"KE_DEPTH"}
              : std::vector<std::string>{});
    desc.vertexBuffers = {
        {sizeof(ImDrawVert),
         VertexStepMode::Vertex,
         {{VertexFormat::Float32x2, offsetof(ImDrawVert, pos), 0},
          {VertexFormat::Float32x2, offsetof(ImDrawVert, uv), 1},
          {VertexFormat::Unorm8x4, offsetof(ImDrawVert, col), 2}}}};
    BlendState blend;
    blend.color.srcFactor = BlendFactorValue::SrcAlpha;
    blend.color.dstFactor = BlendFactorValue::OneMinusSrcAlpha;
    blend.alpha.srcFactor = BlendFactorValue::One;
    blend.alpha.dstFactor = BlendFactorValue::OneMinusSrcAlpha;
    desc.colorTargets = {{target.getColorFormat(0), blend}};
    desc.sampleCount = target.getSampleCount();
    desc.primitive.cullMode = CullMode::None;
    desc.pipelineLayout = _layouts[depth].get();
    result = _device.createGraphicsPipeline(desc);
    return result.get();
}

void ImGuiRhiRenderer::render(ImDrawData* data, RenderTarget* target) {
    if (!data || data->DisplaySize.x <= 0 || data->DisplaySize.y <= 0 ||
        data->TotalVtxCount <= 0 || data->TotalIdxCount <= 0)
        return;
    const int width = int(data->DisplaySize.x * data->FramebufferScale.x);
    const int height = int(data->DisplaySize.y * data->FramebufferScale.y);
    if (width <= 0 || height <= 0)
        return;

    // Explicit targets share the same draw path as the acquired window image.
    std::unique_ptr<RenderTarget> presentation;
    if (!target) {
        presentation = _device.createPresentationTarget(width, height);
        target = presentation.get();
        if (!target)
            return;
    }
    if (target->getWidth() != width || target->getHeight() != height)
        throw std::invalid_argument(
            "UI draw data and target dimensions differ");

    // Concatenate draw lists while keeping their index and base-vertex offsets.
    const size_t vertexBytes = size_t(data->TotalVtxCount) * sizeof(ImDrawVert);
    const size_t indexBytes = size_t(data->TotalIdxCount) * sizeof(ImDrawIdx);
    const size_t alignedIndexBytes = (indexBytes + 3) & ~size_t(3);
    if (!_vertexBuffer || _vertexBuffer->getSize() < vertexBytes)
        _vertexBuffer = _device.createBuffer(
            {vertexBytes + 5000 * sizeof(ImDrawVert),
             BufferUsage::Vertex | BufferUsage::CopyDst, "ui_vertexBuffer"});
    if (!_indexBuffer || _indexBuffer->getSize() < alignedIndexBytes)
        _indexBuffer = _device.createBuffer(
            {alignedIndexBytes + 10000 * sizeof(ImDrawIdx),
             BufferUsage::Index | BufferUsage::CopyDst, "ui_indexBuffer"});
    _vertices.clear();
    _vertices.reserve(data->TotalVtxCount);
    _indexData.resize(alignedIndexBytes);
    size_t indexOffset = 0;
    for (const auto* list : data->CmdLists) {
        _vertices.insert(_vertices.end(), list->VtxBuffer.begin(),
                         list->VtxBuffer.end());
        const size_t size = size_t(list->IdxBuffer.Size) * sizeof(ImDrawIdx);
        std::memcpy(_indexData.data() + indexOffset, list->IdxBuffer.Data,
                    size);
        indexOffset += size;
    }
    _vertexBuffer->setData(_vertices.data(), vertexBytes);
    _indexBuffer->setData(_indexData.data(), alignedIndexBytes);

    const glm::vec4 transform(
        2.0f / data->DisplaySize.x, -2.0f / data->DisplaySize.y,
        -1.0f - data->DisplayPos.x * 2.0f / data->DisplaySize.x,
        1.0f + data->DisplayPos.y * 2.0f / data->DisplaySize.y);
    _params->setData(&transform, sizeof(transform));

    // Clip rectangles use top-left framebuffer pixels on every RHI backend.
    auto encoder = _device.createCommandEncoder();
    auto pass = encoder->beginRenderPass(target);
    GraphicsPipeline* activePipeline = nullptr;
    const auto setup = [&](GraphicsPipeline* selectedPipeline) {
        pass->setPipeline(selectedPipeline);
        pass->setViewport(0, 0, float(width), float(height));
        pass->setScissor(0, 0, width, height);
        pass->setPolygonMode(PolygonMode::Fill);
        pass->setBindGroup(0, _frameGroup.get());
        pass->setVertexBuffer(0, _vertexBuffer.get());
        pass->setIndexBuffer(_indexBuffer.get(), sizeof(ImDrawIdx) == 2
                                                     ? IndexFormat::Uint16
                                                     : IndexFormat::Uint32);
        activePipeline = selectedPipeline;
    };

    uint32_t firstIndex = 0;
    int32_t baseVertex = 0;
    for (const auto* list : data->CmdLists) {
        for (const auto& command : list->CmdBuffer) {
            if (command.UserCallback) {
                if (command.UserCallback == ImDrawCallback_ResetRenderState)
                    setup(pipeline(*target, false));
                else {
                    command.UserCallback(list, &command);
                    activePipeline = nullptr;
                }
                continue;
            }
            const ImVec4 clip = command.ClipRect;
            const int x0 =
                std::clamp(int(std::floor((clip.x - data->DisplayPos.x) *
                                          data->FramebufferScale.x)),
                           0, width);
            const int y0 =
                std::clamp(int(std::floor((clip.y - data->DisplayPos.y) *
                                          data->FramebufferScale.y)),
                           0, height);
            const int x1 =
                std::clamp(int(std::ceil((clip.z - data->DisplayPos.x) *
                                         data->FramebufferScale.x)),
                           0, width);
            const int y1 =
                std::clamp(int(std::ceil((clip.w - data->DisplayPos.y) *
                                         data->FramebufferScale.y)),
                           0, height);
            if (!command.ElemCount || x1 <= x0 || y1 <= y0)
                continue;
            const Image* image = nullptr;
            if (_fontTextureId && command.GetTexID() == _fontTextureId) {
                image = &_fontImage;
            } else {
                const auto found = _images.find(command.GetTexID());
                if (found == _images.end())
                    throw std::invalid_argument(
                        "UI draw references an unregistered or expired texture "
                        "ID");
                image = &found->second;
            }
            auto* selectedPipeline = pipeline(*target, image->depth);
            if (activePipeline != selectedPipeline)
                setup(selectedPipeline);
            pass->setScissor(x0, y0, x1 - x0, y1 - y0);
            pass->setBindGroup(1, image->group.get());
            pass->drawIndexed(
                command.ElemCount, 1, firstIndex + command.IdxOffset,
                baseVertex + static_cast<int32_t>(command.VtxOffset));
        }
        firstIndex += list->IdxBuffer.Size;
        baseVertex += list->VtxBuffer.Size;
    }

    pass->end();
    auto commands = encoder->finish();
    _device.submit(*commands);
}
} // namespace KE
