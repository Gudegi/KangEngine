#include "engine/graphics/renderer/picking_pass.hpp"

#include "camera_tiles.hpp"
#include "rasterizer.hpp"
#include "skinning_vertex_layout.hpp"
#include "engine/scene/types/camera.hpp"
#include "engine/graphics/backend/base/surface_normal.hpp"
#include "engine/graphics/renderer/mesh_instancer.hpp"
#include "engine/graphics/renderer/render_backend/render_backend.hpp"
#include "engine/graphics/renderer/shader_library.hpp"
#include "utils/asset_path.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace KE {
namespace {
struct CameraParams {
    glm::mat4 viewProjection;
    glm::mat4 view;
    glm::vec4 depthRange;
};

constexpr uint32_t Depth = 1, Normals = 2, Segmentation = 4;

uint32_t decodePickId(const Backend::TextureReadback& color) {
    uint32_t id = 0;
    for (uint32_t i = 0; i < 4; ++i)
        id |= static_cast<uint32_t>(std::lround(color.values[i] * 255.0f))
              << (8 * i);
    return id;
}

void resolvePickPosition(RenderPickHit& hit, const glm::mat4& inverse,
                         glm::vec2 ndc, float depth) {
    glm::vec4 world = inverse * glm::vec4(ndc, depth * 2 - 1, 1);
    glm::vec4 near = inverse * glm::vec4(ndc, -1, 1);
    world /= world.w;
    near /= near.w;
    hit.position = glm::vec3(world);
    hit.distance = glm::length(glm::vec3(world - near));
}
} // namespace

struct PickingPass::Draw {
    MeshInstancer* instancer = nullptr;
    RenderableHandle handle = InvalidHandle;
    uint32_t firstId = 0;
    MeshInstancer::PickInstances instances;
    Backend::GraphicsPipeline* pipeline = nullptr;
    struct Params {
        glm::uvec4 ids;
        glm::vec4 alpha;
    } values{};
    std::unique_ptr<Backend::Buffer> params;
    std::unique_ptr<Backend::BindGroup> batch, skin;
    Backend::Texture* source = nullptr;
    std::unique_ptr<Backend::TextureView> texture;
    std::unique_ptr<Backend::BindGroup> alpha;
    std::vector<int32_t> labels;
    // External batches keep IDs for temporarily removed rows.
    size_t capturedRows = 0;
    std::unique_ptr<Backend::Buffer> labelBuffer;
    void updateLabels(Backend::GraphicsDevice& device, bool tiled);
};

PickingPass::PickingPass() : RenderPassBase("PickingPass") {}
PickingPass::~PickingPass() = default;

void PickingPass::initializeResources() {
    using namespace Backend;
    requireInitialized("creating resources");
    BindGroupLayoutDesc layout;
    layout.entries = {
        {0, BindingType::UniformBuffer, ShaderStageVisibility::Vertex}};
    _layouts[0] = _device->createBindGroupLayout(layout);
    layout.entries[0].visibility =
        ShaderStageVisibility::Vertex | ShaderStageVisibility::Fragment;
    _layouts[1] = _device->createBindGroupLayout(layout);
    layout.entries[0].visibility = ShaderStageVisibility::Vertex;
    _layouts[2] = _device->createBindGroupLayout(layout);
    layout.entries = {
        {0, BindingType::SampledTexture, ShaderStageVisibility::Fragment},
        {1, BindingType::Sampler, ShaderStageVisibility::Fragment}};
    _layouts[3] = _device->createBindGroupLayout(layout);
    _emptyLayout = _device->createBindGroupLayout({});
    for (int skin = 0; skin < 2; ++skin) {
        for (int textured = 0; textured < 2; ++textured) {
            PipelineLayoutDesc pipelineLayout;
            pipelineLayout.bindGroupLayouts = {
                _layouts[0].get(), _layouts[1].get(),
                skin ? _layouts[2].get() : _emptyLayout.get(),
                textured ? _layouts[3].get() : _emptyLayout.get()};
            _pipelineLayouts[skin * 2 + textured] =
                _device->createPipelineLayout(pipelineLayout);
        }
    }

    SamplerDesc sampler;
    sampler.minFilter = TextureFilter::Linear;
    sampler.magFilter = TextureFilter::Linear;
    sampler.wrapU = sampler.wrapV = TextureWrap::Repeat;
    _sampler = _device->createSampler(sampler);
}

void PickingPass::ensureFrame(Backend::Buffer* cameras) {
    using namespace Backend;
    if (!_layouts[0])
        initializeResources();
    _tiled = cameras != nullptr;
    auto& frame = _tiled ? _tileFrame : _frame;
    if (frame)
        return;
    if (!cameras) {
        BufferDesc buffer;
        buffer.size = sizeof(CameraParams);
        buffer.usage = BufferUsage::Uniform | BufferUsage::CopyDst;
        buffer.label = "picking_camera";
        _camera = _device->createBuffer(buffer);
        cameras = _camera.get();
    }
    BindGroupDesc group;
    group.layout = _layouts[0].get();
    group.entries = {{0, cameras, 0, cameras->getSize(), nullptr, nullptr}};
    frame = _device->createBindGroup(group);
}

void PickingPass::resizeTarget(int width, int height, bool inspection) {
    using namespace Backend;
    const size_t count = _surfaceMask ? bool(_surfaceMask & Depth) +
        bool(_surfaceMask & Normals) + bool(_surfaceMask & Segmentation) : 1;
    if (_width != width || _height != height) {
        _targets = {};
        _colorViews = {};
        _colors = {};
        _depthView.reset();
        _depth.reset();
        _width = width;
        _height = height;
    }
    auto& layout = _targets[count - 1];
    _target = layout.get();
    if (_target)
        return;
    TextureResourceDesc texture;
    texture.extent = {uint32_t(width), uint32_t(height), 1};
    texture.usage = TextureUsage::RenderAttachment | TextureUsage::CopySrc |
                    TextureUsage::TextureBinding;
    texture.format =
        inspection ? TextureFormat::RGBA16Float : TextureFormat::RGBA8Unorm;
    RenderPassDesc target;
    target.label = _surfaceMask ? "camera_surfaces" : "picking";
    target.colorAttachments.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (!_colorViews[i]) {
            _colors[i] = _device->createTexture(texture);
            _colorViews[i] = _device->createTextureView(_colors[i].get(), {});
        }
        target.colorAttachments.push_back(
            {_colorViews[i].get(), nullptr, LoadOp::Clear, StoreOp::Store, {}});
    }
    if (!_depthView) {
        texture.format = TextureFormat::Depth32Float;
        _depth = _device->createTexture(texture);
        TextureViewDesc depthView;
        depthView.aspect = TextureAspect::DepthOnly;
        _depthView = _device->createTextureView(_depth.get(), depthView);
    }
    DepthStencilAttachmentDesc depth;
    depth.view = _depthView.get();
    depth.depthLoadOp = LoadOp::Clear;
    target.depthStencilAttachment = depth;
    layout = _device->createRenderTarget(target);
    _target = layout.get();
}

Backend::GraphicsPipeline* PickingPass::pipeline(ShaderLibrary& shaders,
                                                 bool skinned, bool textured,
                                                 bool doubleSided,
                                                 bool inspection) {
    using namespace Backend;
    const auto variant = _surfaceMask ? _surfaceMask + (_tiled ? 8 : 1) : uint32_t(inspection);
    const auto key = variant * 8 + (skinned ? 4 : 0) + (textured ? 2 : 0) + doubleSided;
    if (_pipelines.size() <= key)
        _pipelines.resize((variant + 1) * 8);
    auto& result = _pipelines[key];
    if (result)
        return result.get();
    GraphicsPipelineDesc desc;
    desc.label = _target->getDesc().label;
    std::vector<std::string> defines;
    if (_surfaceMask) {
        defines.push_back("KE_SURFACE");
        if (_tiled)
            defines.push_back("KE_TILED");
        if (_surfaceMask & Depth)
            defines.push_back("KE_DEPTH");
        if (_surfaceMask & Normals)
            defines.push_back("KE_NORMALS");
        if (_surfaceMask & Segmentation)
            defines.push_back("KE_SEGMENTATION");
        if (_target->getDesc().colorAttachments.size() == 2)
            defines.push_back("KE_TWO_OUTPUTS");
        if (_target->getDesc().colorAttachments.size() == 3)
            defines.push_back("KE_THREE_OUTPUTS");
    }
    if (inspection || (_surfaceMask & Normals))
        defines.push_back("KE_WORLD_POSITION");
    if (inspection)
        defines.push_back("KE_INSPECTION");
    if (skinned)
        defines.push_back("KE_SKINNED");
    if (textured)
        defines.push_back("KE_TEXTURED");
    desc.shader = shaders.loadGraphics(
        _device->getBackendType(),
        KE::getAssetPath("shaders/rhi/gl/picking.vs"),
        KE::getAssetPath("shaders/rhi/gl/picking.fs"),
        KE::getAssetPath("shaders/rhi/webgpu/picking.wgsl"), defines);
    desc.pipelineLayout =
        _pipelineLayouts[(skinned ? 2 : 0) | (textured ? 1 : 0)].get();
    desc.vertexBuffers.resize(8);
    desc.vertexBuffers[0] = {
        sizeof(glm::vec3),
        VertexStepMode::Vertex,
        {{VertexFormat::Float32x3, 0, RendererAttribute::Position}}};
    auto& transforms = desc.vertexBuffers[1];
    transforms.arrayStride = sizeof(glm::mat4);
    transforms.stepMode = VertexStepMode::Instance;
    for (uint32_t i = 0; i < 4; ++i)
        transforms.attributes.push_back(
            {VertexFormat::Float32x4, i * sizeof(glm::vec4),
             RendererAttribute::InstanceTransform0 + i});
    if (textured)
        desc.vertexBuffers[3] = {
            sizeof(glm::vec2),
            VertexStepMode::Vertex,
            {{VertexFormat::Float32x2, 0, RendererAttribute::TexCoord}}};
    // Sensor views borrow the existing color buffer instead of uploading
    // a picking-specific opacity stream for every camera.
    desc.vertexBuffers[4] = {
        _surfaceMask ? sizeof(glm::vec4) : sizeof(float), VertexStepMode::Instance,
        {{VertexFormat::Float32, _surfaceMask ? 3 * sizeof(float) : 0,
          RendererAttribute::InstanceColor}}};
    if (_tiled)
        TileInstances::setLayout(desc, _surfaceMask & Segmentation);
    else if (_surfaceMask & Segmentation)
        desc.vertexBuffers[2] = {sizeof(int32_t), VertexStepMode::Instance,
                                {{VertexFormat::Unorm8x4, 0, 1}}};
    if (skinned) {
        desc.vertexBuffers[6] = {
            sizeof(glm::ivec4),
            VertexStepMode::Vertex,
            {{VertexFormat::Sint32x4, 0, RendererAttribute::BoneIndices}}};
        desc.vertexBuffers[7] = {
            sizeof(glm::vec4),
            VertexStepMode::Vertex,
            {{VertexFormat::Float32x4, 0, RendererAttribute::BoneWeights}}};
    }
    desc.primitive.cullMode = doubleSided ? CullMode::None : CullMode::Back;
    desc.depthStencil = DepthStencilState{};
    desc.colorTargets.resize(_target->getDesc().colorAttachments.size(),
                             {_target->getColorFormat(0)});
    if (skinned)
        setInterleavedSkinningLayout(desc);
    result = _device->createGraphicsPipeline(desc);
    return result.get();
}

void PickingPass::prepareDraw(Draw& draw, ShaderLibrary& shaders, RenderViewMode mode) {
    using namespace Backend;
    auto* inst = draw.instancer;
    Material* material = inst->material();
    const bool useAlpha =
        inst->alphaMode() == AlphaMode::Mask || inst->hasTransparent();
    Texture* texture = material->alphaTexture();
    if (material->shadingModel() == MaterialShadingModel::Color &&
        (material->isUnlit() ||
         material->colorStyle() == ColorStyle::Textured))
        texture = inst->textureAtSlot(RendererTextureSlot::BaseColor);
    if (!useAlpha)
        texture = nullptr;
    draw.pipeline =
        pipeline(shaders, inst->hasSkinning(), texture != nullptr,
                 inst->isDoubleSided(), mode != RenderViewMode::RGB);
    Draw::Params params;
    params.ids = {draw.firstId, uint32_t(mode), uint32_t(draw.handle), 0};
    params.alpha = {
        inst->alphaMode() == AlphaMode::Mask ? inst->alphaCutoff() : -1.0f,
        inst->alphaMaskUsesRedChannel() ? 1.0f : 0.0f, 1.0f, 0.0f};
    if (useAlpha) {
        if (auto* pbr = dynamic_cast<PBRMaterial*>(material))
            params.alpha.z = pbr->baseColor.a;
    }

    BindGroupDesc group;
    if (!draw.batch) {
        BufferDesc buffer;
        buffer.size = sizeof(params);
        buffer.usage = BufferUsage::Uniform | BufferUsage::CopyDst;
        draw.params = _device->createBuffer(buffer, &params);
        group.layout = _layouts[1].get();
        group.entries = {{0, draw.params.get(), 0, sizeof(params), nullptr, nullptr}};
        draw.batch = _device->createBindGroup(group);
    } else if (params.ids != draw.values.ids || params.alpha != draw.values.alpha) {
        draw.params->setData(&params, sizeof(params));
    }
    draw.values = params;
    if (inst->hasSkinning() && !draw.skin) {
        group.layout = _layouts[2].get();
        group.entries = {{0, inst->boneMatricesBuffer(), 0,
                          sizeof(glm::mat4) * Scene::MaxSkinningBones,
                          nullptr, nullptr}};
        draw.skin = _device->createBindGroup(group);
    }
    if (texture != draw.source) {
        draw.alpha.reset();
        draw.texture.reset();
        if (texture) {
            draw.texture = _device->createTextureView(texture, {});
            group.layout = _layouts[3].get();
            group.entries = {{0, nullptr, 0, 0, draw.texture.get(), nullptr},
                             {1, nullptr, 0, 0, nullptr, _sampler.get()}};
            draw.alpha = _device->createBindGroup(group);
        }
        draw.source = texture;
    }
}

void PickingPass::record(const std::vector<Draw>& draws) {
    using namespace Backend;
    auto encoder = _device->createCommandEncoder();
    auto pass = encoder->beginRenderPass(_target);
    pass->setPolygonMode(PolygonMode::Fill);
    pass->setViewport(0, 0, _width, _height);
    pass->setScissor(0, 0, _width, _height);
    GraphicsPipeline* pipeline = nullptr;
    for (const auto& draw : draws) {
        if (!draw.instancer || (_surfaceMask && !draw.instancer->visibleCount()))
            continue;
        if (pipeline != draw.pipeline) {
            pipeline = draw.pipeline;
            pass->setPipeline(pipeline);
            pass->setBindGroup(0, (_tiled ? _tileFrame : _frame).get());
        }
        pass->setBindGroup(1, draw.batch.get());
        if (draw.skin)
            pass->setBindGroup(2, draw.skin.get());
        if (draw.alpha)
            pass->setBindGroup(3, draw.alpha.get());
        if (_surfaceMask)
            draw.instancer->recordSurfaceDraw(*pass, draw.alpha != nullptr,
                (_surfaceMask & Segmentation) ? draw.labelBuffer.get() : nullptr);
        else
            draw.instancer->recordPickDraw(*pass, draw.instances, draw.alpha != nullptr);
    }
    pass->end();
    auto commands = encoder->finish();
    _device->submit(*commands);
}

void PickingPass::Draw::updateLabels(Backend::GraphicsDevice& device, bool tiled) {
    // Scene rows can compact when their owners become hidden. External rows
    // instead keep their source order, including across disjoint view ranges.
    const size_t count = instancer->visibleCount();
    const bool external = instancer->transformSource() == TransformSource::ExternalBuffer;
    const auto previous = labels.size();
    if (external && previous >= count && (tiled || labelBuffer))
        return;
    bool changed = previous < count;
    labels.resize(external ? std::max(previous, count) : count);
    if (external && changed) {
        const auto first = Scene::allocateRenderInstanceIds(count - previous);
        if (first + count - previous - 1 > INT32_MAX)
            throw std::overflow_error("Segmentation IDs exceed int32");
        for (size_t i = previous; i < count; ++i)
            labels[i] = static_cast<int32_t>(first + i - previous);
    } else if (!external) {
        for (size_t i = 0; i < count; ++i) {
            auto id = instancer->sceneInstanceId(int(i));
            // Directly registered skinned meshes may have no scene bridge.
            if (!id)
                id = labels[i] ? labels[i] : Scene::allocateRenderInstanceIds(1);
            if (id > INT32_MAX)
                throw std::overflow_error("Segmentation IDs exceed int32");
            changed |= labels[i] != int32_t(id);
            labels[i] = int32_t(id);
        }
    }

    if (tiled) {
        if (changed)
            labelBuffer.reset();
        return;
    }
    const size_t bytes = labels.size() * sizeof(int32_t);
    if (!labelBuffer || labelBuffer->getSize() < bytes) {
        Backend::BufferDesc desc;
        desc.size = bytes;
        desc.usage = Backend::BufferUsage::Vertex | Backend::BufferUsage::CopyDst;
        desc.label = "segmentation_ids";
        labelBuffer = device.createBuffer(desc, labels.data());
    } else if (changed) {
        labelBuffer->setData(labels.data(), bytes);
    }
}

void PickingPass::releaseBatch(RenderableHandle handle) {
    if (handle < _surfaceDraws.size())
        _surfaceDraws[handle] = {};
}

int32_t PickingPass::segmentationId(RenderableHandle handle, int row) const {
    if (handle >= _surfaceDraws.size() || row < 0 ||
        size_t(row) >= _surfaceDraws[handle].capturedRows)
        throw std::out_of_range("No captured segmentation ID for this instance");
    const auto& draw = _surfaceDraws[handle];
    const auto id = draw.labels[row];
    // A viewport update can compact the scene after the last capture.
    const auto current = draw.instancer->sceneInstanceId(row);
    if (current && current != static_cast<Scene::RenderInstanceId>(id))
        throw std::logic_error("Scene rows changed, capture segmentation again");
    return id;
}

const int32_t* PickingPass::tileLabels(size_t handle) const {
    return _surfaceDraws[handle].labels.data();
}

void PickingPass::prepareSurfaces(const std::vector<MeshInstancer*>& instancers,
                                  ShaderLibrary& shaders, const RenderViewBatch& batch, const CameraTiles& tiles,
                                  Backend::Buffer* tileCameras) {
    ensureFrame(tileCameras);
    const auto& outputs = batch.surfaces;
    _surfaceMask = (outputs.depth ? Depth : 0) | (outputs.normals ? Normals : 0) |
                   (outputs.segmentation ? Segmentation : 0);
    resizeTarget(batch.width * tiles.columns, batch.height * tiles.rows, false);
    _surfaceDraws.resize(instancers.size());
    for (size_t i = 0; i < instancers.size(); ++i) {
        auto* inst = instancers[i];
        auto& draw = _surfaceDraws[i];
        draw.instancer = inst;
        if (outputs.segmentation)
            draw.capturedRows = 0;
        if (!inst || !inst->visibleCount())
            continue;
        draw.handle = static_cast<RenderableHandle>(i);
        if (outputs.segmentation) {
            draw.updateLabels(*_device, _tiled);
            draw.capturedRows = inst->visibleCount();
        }
        prepareDraw(draw, shaders, RenderViewMode::RGB);
    }
}

// Expand backwards in the caller's array so the packed prefix needs no scratch.
static void unpackNormals(float* normals, size_t count) {
    while (count) {
        --count;
        uint32_t bits;
        std::memcpy(&bits, normals + count, sizeof(bits));
        const auto n = Backend::decodeSurfaceNormal(bits);
        std::memcpy(normals + 3 * count, &n, 3 * sizeof(float));
    }
}

Backend::RenderTarget* PickingPass::captureSurfaces(
    Camera* cameras, const RenderViewBatch& batch, const CameraTiles& tiles, size_t stripIdx) {
    if (!_tiled) {
        const auto vp = cameras->getProjMatrix() * cameras->getViewMatrix();
        _camera->setData(&vp, sizeof(vp));
    }
    record(_surfaceDraws);
    if (batch.cuda)
        return _target;

    const auto& outputs = batch.surfaces;
    uint32_t attachment = 0;
    for (void* dst : {static_cast<void*>(outputs.depth), static_cast<void*>(outputs.normals),
                      static_cast<void*>(outputs.segmentation)}) {
        if (!dst)
            continue;
        tiles.read(static_cast<uint8_t*>(dst), size_t(batch.width) * batch.height * 4, stripIdx,
                   [&](uint8_t* pixels, size_t bytes, size_t index, size_t count, int tail) {
                       _target->readRgba8Into(attachment, pixels, bytes, index, count, tail);
                   });
        ++attachment;
    }
    if (outputs.normals && stripIdx + 1 == tiles.count)
        unpackNormals(outputs.normals, outputs.pixelCount);
    return _target;
}

RayPickResult PickingPass::pick(const std::vector<MeshInstancer*>& instancers,
                                ShaderLibrary& shaders, const glm::mat4& view,
                                const glm::mat4& projection, glm::vec2 ndc,
                                int width, int height) {
    return draw(instancers, shaders, view, projection, ndc, width, height, {});
}

void PickingPass::requestPick(const std::vector<MeshInstancer*>& instancers,
                              ShaderLibrary& shaders, const glm::mat4& view,
                              const glm::mat4& projection, glm::vec2 ndc,
                              int width, int height) {
    _pending.reset();
    _ready = RayPickResult{};
    draw(instancers, shaders, view, projection, ndc, width, height, {}, true);
}

std::optional<RayPickResult> PickingPass::pollPick() {
    if (_pending) {
        auto& pending = *_pending;
        if (!pending.colorResult)
            pending.colorResult = pending.color->poll();
        if (!pending.depthResult)
            pending.depthResult = pending.depth->poll();
        if (!pending.colorResult || !pending.depthResult)
            return std::nullopt;
        const uint32_t id = decodePickId(*pending.colorResult);
        RayPickResult result;
        if (id && id <= pending.hits.size()) {
            static_cast<RenderPickHit&>(result) = pending.hits[id - 1];
            resolvePickPosition(result, pending.inverse, pending.ndc,
                                pending.depthResult->values[0]);
        }
        _ready = result;
        _pending.reset();
    }
    auto result = _ready;
    _ready.reset();
    return result;
}

Backend::Texture*
PickingPass::inspect(const std::vector<MeshInstancer*>& instancers,
                     ShaderLibrary& shaders, const glm::mat4& view,
                     const glm::mat4& projection, int width, int height,
                     const RenderViewSettings& settings) {
    draw(instancers, shaders, view, projection, {}, width, height, settings);
    return _colors[0].get();
}

RayPickResult PickingPass::draw(const std::vector<MeshInstancer*>& instancers,
                                ShaderLibrary& shaders, const glm::mat4& view,
                                const glm::mat4& projection, glm::vec2 ndc,
                                int width, int height,
                                const RenderViewSettings& settings,
                                bool asynchronous) {
    using namespace Backend;
    const bool inspection = settings.mode != RenderViewMode::RGB;
    if (width <= 0 || height <= 0 || !std::isfinite(ndc.x) ||
        !std::isfinite(ndc.y) || ndc.x < -1 || ndc.x >= 1 || ndc.y <= -1 ||
        ndc.y > 1)
        return {};
    ensureFrame(nullptr);
    resizeTarget(inspection ? width : 1, inspection ? height : 1, inspection);

    // Crop one viewport pixel into a 1x1 target; retain the original depth
    // mapping.
    const int x = std::min(width - 1, int((ndc.x + 1) * 0.5f * width));
    const int y = std::min(height - 1, int((ndc.y + 1) * 0.5f * height));
    ndc = {2.0f * (x + 0.5f) / width - 1, 2.0f * (y + 0.5f) / height - 1};
    glm::mat4 crop(1.0f);
    crop[0][0] = float(width);
    crop[1][1] = float(height);
    crop[3][0] = -ndc.x * width;
    crop[3][1] = -ndc.y * height;
    CameraParams camera{};
    camera.viewProjection = (inspection ? glm::mat4(1) : crop) * projection * view;
    camera.view = view;
    camera.depthRange = glm::vec4(settings.depthMax, 0, 0, 0);
    _camera->setData(&camera, sizeof(camera));

    std::vector<Draw> draws;
    uint64_t nextId = 1;
    for (size_t handle = 0; handle < instancers.size(); ++handle) {
        auto* inst = instancers[handle];
        if (!inst)
            continue;
        auto instances = inst->preparePickInstances(!inspection);
        if (!instances.count)
            continue;
        if (nextId + instances.count >
            uint64_t(std::numeric_limits<uint32_t>::max()))
            throw std::overflow_error("Picking instance IDs exceed 32 bits");
        Draw draw{};
        draw.instancer = inst;
        draw.handle = static_cast<RenderableHandle>(handle);
        draw.firstId = static_cast<uint32_t>(nextId);
        nextId += instances.count;
        draw.instances = std::move(instances);
        prepareDraw(draw, shaders, settings.mode);
        draws.push_back(std::move(draw));
    }
    record(draws);
    if (inspection)
        return {};
    if (asynchronous) {
        auto pending = std::make_unique<PendingPick>();
        pending->inverse = glm::inverse(projection * view);
        pending->ndc = ndc;
        pending->hits.reserve(nextId - 1);
        for (const auto& draw : draws) {
            for (uint32_t i = 0; i < draw.instances.count; ++i) {
                RenderPickHit hit = draw.instancer->pickInstance(int(i));
                hit.handle = draw.handle;
                pending->hits.push_back(hit);
            }
        }
        pending->color = _device->requestPixelReadback(_colorViews[0].get());
        pending->depth = _device->requestPixelReadback(_depthView.get());
        _pending = std::move(pending);
        _ready.reset();
        return {};
    }
    const uint32_t id = decodePickId(_device->readTexture(_colorViews[0].get()));
    if (!id)
        return {};

    const float depth = _device->readTexture(_depthView.get()).values[0];
    for (const auto& draw : draws) {
        if (id < draw.firstId || id - draw.firstId >= draw.instances.count)
            continue;
        auto result = draw.instancer->pickInstance(int(id - draw.firstId));
        result.handle = draw.handle;
        resolvePickPosition(result, glm::inverse(projection * view), ndc,
                            depth);
        return result;
    }
    return {};
}

} // namespace KE
