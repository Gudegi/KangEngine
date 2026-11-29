#include "engine/graphics/renderer/debug_renderer.hpp"
#include "engine/graphics/renderer/shader_library.hpp"
#include "utils/asset_path.hpp"
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace KE {
namespace {

glm::vec4 pickColor(const std::vector<glm::vec4>& colors, size_t i) {
    if (colors.empty())
        return glm::vec4(1.0f);
    if (colors.size() == 1)
        return colors.front();
    return colors[std::min(i, colors.size() - 1)];
}

size_t growVertexCapacity(size_t requested) {
    if (requested == 0)
        return 0;
    return std::max<size_t>(requested * 2, 8);
}

} // namespace

void DebugRenderer::init(Backend::GraphicsDevice* device,
                         Backend::BindGroupLayout* frameGroupLayout,
                         Backend::BindGroup* frameBindGroup,
                         ShaderLibrary* shaderLibrary) {
    _device = device;
    if (!_device)
        return;

    _frameBindGroup = frameBindGroup;
    if (!frameGroupLayout || !_frameBindGroup)
        return;
    if (!shaderLibrary)
        throw std::invalid_argument("DebugRenderer requires ShaderLibrary");
    for (size_t i = 0; i < _reservedGroupLayouts.size(); ++i) {
        Backend::BindGroupLayoutDesc desc;
        desc.label = "debug_reserved_group_" + std::to_string(i + 1);
        if (i == 0)
            desc.entries = {{0, Backend::BindingType::UniformBuffer,
                             Backend::ShaderStageVisibility::Vertex}};
        _reservedGroupLayouts[i] = _device->createBindGroupLayout(desc);
    }
    Backend::PipelineLayoutDesc layoutDesc;
    layoutDesc.label = "debug_pipeline_layout";
    layoutDesc.bindGroupLayouts = {
        frameGroupLayout, _reservedGroupLayouts[0].get(),
        _reservedGroupLayouts[1].get(), _reservedGroupLayouts[2].get()};
    _pipelineLayout = _device->createPipelineLayout(layoutDesc);
    Backend::BufferDesc buffer;
    buffer.size = sizeof(glm::vec4);
    buffer.usage =
        Backend::BufferUsage::Uniform | Backend::BufferUsage::CopyDst;
    _viewportBuffer = _device->createBuffer(buffer);
    Backend::BindGroupDesc group;
    group.layout = _reservedGroupLayouts[0].get();
    group.entries = {{0, _viewportBuffer.get(), 0, buffer.size}};
    _viewportBindGroup = _device->createBindGroup(group);

    Backend::BlendState blend;
    blend.color.srcFactor = Backend::BlendFactorValue::SrcAlpha;
    blend.color.dstFactor = Backend::BlendFactorValue::OneMinusSrcAlpha;
    blend.alpha.srcFactor = Backend::BlendFactorValue::SrcAlpha;
    blend.alpha.dstFactor = Backend::BlendFactorValue::OneMinusSrcAlpha;
    Backend::VertexBufferLayout lineLayout;
    lineLayout.arrayStride = sizeof(LineVertex) * 2;
    lineLayout.stepMode = Backend::VertexStepMode::Instance;
    lineLayout.attributes = {
        {Backend::VertexFormat::Float32x3, offsetof(LineVertex, position), 0},
        {Backend::VertexFormat::Float32x4, offsetof(LineVertex, color), 1},
        {Backend::VertexFormat::Float32x3,
         sizeof(LineVertex) + offsetof(LineVertex, position), 2},
        {Backend::VertexFormat::Float32, offsetof(LineVertex, width), 3}};
    Backend::GraphicsPipelineDesc desc;
    desc.label = "debug_line_pipeline";
    desc.shader = shaderLibrary->loadGraphics(
        _device->getBackendType(), KE::getAssetPath("shaders/rhi/gl/debug.vs"),
        KE::getAssetPath("shaders/rhi/gl/debug_line.fs"),
        KE::getAssetPath("shaders/rhi/webgpu/debug.wgsl"));
    desc.pipelineLayout = _pipelineLayout.get();
    desc.vertexBuffers = {lineLayout};
    desc.primitive.topology = Backend::PrimitiveTopology::TriangleList;
    desc.primitive.cullMode = Backend::CullMode::None;
    desc.depthStencil =
        Backend::DepthStencilState{Backend::TextureFormat::Depth24Stencil8,
                                   true, Backend::CompareFunction::Less};
    desc.colorTargets = {{Backend::TextureFormat::RGBA16Float, blend}};
    desc.sampleCount = 4;
    _linePipeline = _device->createGraphicsPipeline(desc);
    desc.label = "debug_line_overlay_pipeline";
    desc.depthStencil->depthWriteEnabled = false;
    desc.depthStencil->depthCompare = Backend::CompareFunction::Always;
    _lineOverlayPipeline = _device->createGraphicsPipeline(desc);
    desc.depthStencil->depthWriteEnabled = true;
    desc.depthStencil->depthCompare = Backend::CompareFunction::Less;

    Backend::VertexBufferLayout pointLayout;
    pointLayout.arrayStride = sizeof(PointVertex);
    pointLayout.stepMode = Backend::VertexStepMode::Instance;
    pointLayout.attributes = {
        {Backend::VertexFormat::Float32x3, offsetof(PointVertex, position), 0},
        {Backend::VertexFormat::Float32x4, offsetof(PointVertex, color), 1},
        {Backend::VertexFormat::Float32, offsetof(PointVertex, size), 2}};
    desc.label = "debug_point_pipeline";
    desc.shader = shaderLibrary->loadGraphics(
        _device->getBackendType(), KE::getAssetPath("shaders/rhi/gl/debug.vs"),
        KE::getAssetPath("shaders/rhi/gl/debug_point.fs"),
        KE::getAssetPath("shaders/rhi/webgpu/debug.wgsl"), {"KE_POINTS"});
    desc.vertexBuffers = {pointLayout};
    _pointPipeline = _device->createGraphicsPipeline(desc);
    desc.label = "debug_point_overlay_pipeline";
    desc.depthStencil->depthWriteEnabled = false;
    desc.depthStencil->depthCompare = Backend::CompareFunction::Always;
    _pointOverlayPipeline = _device->createGraphicsPipeline(desc);
}

void DebugRenderer::ensureLineBatchGpu(LineBatch& batch) {
    if (!_device)
        return;

    const size_t bytes = batch.vertices.size() * sizeof(LineVertex);
    if (batch.vertices.size() > batch.allocatedVertices) {
        batch.allocatedVertices = growVertexCapacity(batch.vertices.size());
        Backend::BufferDesc desc;
        desc.size = batch.allocatedVertices * sizeof(LineVertex);
        desc.usage =
            Backend::BufferUsage::Vertex | Backend::BufferUsage::CopyDst;
        desc.label = "debug_line_vertices";
        batch.vertexBuffer = _device->createBuffer(desc);
    }

    if (bytes > 0)
        batch.vertexBuffer->setData(batch.vertices.data(), bytes);
}

void DebugRenderer::ensurePointBatchGpu(PointBatch& batch) {
    if (!_device)
        return;

    const size_t bytes = batch.vertices.size() * sizeof(PointVertex);
    if (batch.vertices.size() > batch.allocatedVertices) {
        batch.allocatedVertices = growVertexCapacity(batch.vertices.size());
        Backend::BufferDesc desc;
        desc.size = batch.allocatedVertices * sizeof(PointVertex);
        desc.usage =
            Backend::BufferUsage::Vertex | Backend::BufferUsage::CopyDst;
        desc.label = "debug_point_vertices";
        batch.vertexBuffer = _device->createBuffer(desc);
    }

    if (bytes > 0)
        batch.vertexBuffer->setData(batch.vertices.data(), bytes);
}

void DebugRenderer::setLines(const std::string& path,
                            const std::vector<glm::vec3>& starts,
                            const std::vector<glm::vec3>& ends,
                            const std::vector<glm::vec4>& colors, float width,
                            bool hidden, bool overlay) {
    auto& batch = _lineBatches[path];
    batch.vertices.clear();
    batch.vertices.reserve(starts.size() * 2);
    batch.hidden = hidden;
    batch.overlay = overlay;

    for (size_t i = 0; i < starts.size(); ++i) {
        const glm::vec4 color = pickColor(colors, i);
        batch.vertices.push_back({starts[i], color, width});
        batch.vertices.push_back({ends[i], color, width});
    }

    ensureLineBatchGpu(batch);
}

void DebugRenderer::clearLines(const std::string& path) {
    auto it = _lineBatches.find(path);
    if (it == _lineBatches.end())
        return;
    it->second.vertices.clear();
}

void DebugRenderer::setPoints(const std::string& path,
                             const std::vector<glm::vec3>& points,
                             const std::vector<glm::vec4>& colors, float size,
                             bool hidden, bool overlay) {
    auto& batch = _pointBatches[path];
    batch.vertices.clear();
    batch.vertices.reserve(points.size());
    batch.hidden = hidden;
    batch.overlay = overlay;

    for (size_t i = 0; i < points.size(); ++i)
        batch.vertices.push_back({points[i], pickColor(colors, i), size});

    ensurePointBatchGpu(batch);
}

void DebugRenderer::clearPoints(const std::string& path) {
    auto it = _pointBatches.find(path);
    if (it == _pointBatches.end())
        return;
    it->second.vertices.clear();
}

void DebugRenderer::setVisible(const std::string& path, bool visible) {
    if (auto it = _lineBatches.find(path); it != _lineBatches.end())
        it->second.hidden = !visible;
    if (auto it = _pointBatches.find(path); it != _pointBatches.end())
        it->second.hidden = !visible;
}

void DebugRenderer::remove(const std::string& path) {
    _lineBatches.erase(path);
    _pointBatches.erase(path);
}

void DebugRenderer::removeAll() {
    _lineBatches.clear();
    _pointBatches.clear();
}

bool DebugRenderer::hasDraws() const {
    bool hasRenderable = false;
    for (const auto& [path, batch] : _lineBatches)
        hasRenderable =
            hasRenderable ||
            (!batch.hidden && !batch.vertices.empty() && batch.vertexBuffer);
    for (const auto& [path, batch] : _pointBatches)
        hasRenderable =
            hasRenderable ||
            (!batch.hidden && !batch.vertices.empty() && batch.vertexBuffer);
    return hasRenderable;
}

void DebugRenderer::prepare(int width, int height) {
    if (_viewportBuffer && hasDraws()) {
        const glm::vec4 size{std::max(width, 1), std::max(height, 1), 0, 0};
        _viewportBuffer->setData(&size, sizeof(size));
    }
}

void DebugRenderer::record(Backend::RenderPassEncoder& pass) const {
    // Editor guides draw last without testing or changing scene depth.
    for (bool overlay : {false, true}) {
        for (const auto& [path, batch] : _lineBatches) {
            if (batch.overlay != overlay || batch.hidden ||
                batch.vertices.empty() || !batch.vertexBuffer)
                continue;
            pass.setPipeline(overlay ? _lineOverlayPipeline.get()
                                     : _linePipeline.get());
            pass.setBindGroup(0, _frameBindGroup);
            pass.setVertexBuffer(0, batch.vertexBuffer.get());
            pass.setBindGroup(1, _viewportBindGroup.get());
            pass.draw(6, static_cast<uint32_t>(batch.vertices.size() / 2));
        }
        for (const auto& [path, batch] : _pointBatches) {
            if (batch.overlay != overlay || batch.hidden ||
                batch.vertices.empty() || !batch.vertexBuffer)
                continue;
            pass.setPipeline(overlay ? _pointOverlayPipeline.get()
                                     : _pointPipeline.get());
            pass.setBindGroup(0, _frameBindGroup);
            pass.setVertexBuffer(0, batch.vertexBuffer.get());
            pass.setBindGroup(1, _viewportBindGroup.get());
            pass.draw(6, static_cast<uint32_t>(batch.vertices.size()));
        }
    }
}

} // namespace KE
