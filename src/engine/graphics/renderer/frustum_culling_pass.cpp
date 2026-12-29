#include "frustum_culling_pass.hpp"
#include "camera_tiles.hpp"
#include "mesh_instancer.hpp"
#include "shader_library.hpp"
#include "utils/asset_path.hpp"
#include <glm/common.hpp>
#include <limits>

namespace KE {

using namespace Backend;

void FrustumCullingPass::initialize(GraphicsDevice& device, ShaderLibrary& shaders) {
    static_assert(sizeof(Geometry::Frustum) == 6 * sizeof(glm::vec4));
    static_assert(sizeof(TileInstances::Attribute) == 6 * sizeof(uint32_t));
    _frusta = device.createBuffer({TileCamera::Capacity * sizeof(Geometry::Frustum),
                                  BufferUsage::Storage | BufferUsage::CopyDst, "frusta"});
    BindGroupLayoutDesc desc;
    for (uint32_t i = 0; i < 8; ++i)
        desc.entries.push_back({i, i < 5 ? BindingType::ReadOnlyStorageBuffer :
                                           BindingType::StorageBuffer,
                                ShaderStageVisibility::Compute});
    _bindings = device.createBindGroupLayout(desc);
    _layout = device.createPipelineLayout({{_bindings.get()}, "frustum_culling"});
    const char* path = device.getBackendType() == BackendType::WebGPU
        ? "shaders/rhi/webgpu/frustum_culling.wgsl" : "shaders/rhi/gl/frustum_culling.glsl";
    _pipeline = device.createComputePipeline({
        {shaders.load(getAssetPath(path)), ShaderType::Compute}, _layout.get(), "frustum_culling"});
}

void FrustumCullingPass::reserve(GraphicsDevice& device, size_t inputs, size_t outputs) {
    static_assert(sizeof(Draw) == 4 * sizeof(glm::uvec4));
    auto grow = [&](auto& buffer, size_t bytes, BufferUsage usage, const char* label) {
        if (buffer && buffer->getSize() >= bytes)
            return;
        _group.reset();
        if (buffer && buffer->getSize() <= device.maxStorageBufferBindingSize() / 2)
            bytes = std::max(bytes, buffer->getSize() * 2);
        buffer = device.createBuffer({bytes, BufferUsage::Storage | usage, label});
    };
    // The binding version also changes when a mesh is removed and another
    // allocation reuses its address.
    auto* single = _sources.size() == 1 ? _sources.front() : nullptr;
    if (single) {
        if (single->_cullBinding != _bindingVersion)
            _group.reset();
    } else {
        if (_direct)
            _group.reset();
        grow(_poses, inputs * sizeof(glm::mat4), BufferUsage::CopyDst, "cull_poses");
        grow(_colors, inputs * sizeof(glm::vec4), BufferUsage::CopyDst, "cull_colors");
    }
    // A linear viewport reads no explicit rows, but the shader still needs a binding.
    grow(_rows, std::max(size_t(1), _candidates.size()) * sizeof(glm::uvec4),
         BufferUsage::CopyDst, "frustum_candidates");
    grow(_commands, _draws.size() * sizeof(Draw), BufferUsage::CopyDst, "cull_draws");
    grow(_output.poses, outputs * sizeof(glm::mat4), BufferUsage::Vertex, "visible_poses");
    grow(_output.attributes, outputs * sizeof(TileInstances::Attribute),
         BufferUsage::Vertex, "visible_attributes");
    grow(_output.arguments, _draws.size() * CulledInstances::DrawBytes,
         BufferUsage::Indirect, "visible_draws");
    if (!_group) {
        auto* poses = single ? single->_transformVBO.get() : _poses.get();
        auto* colors = single ? single->_colorVBO.get() : _colors.get();
        // A single mesh can have more reserved vertex capacity than fits in one storage binding.
        auto source = [&](uint32_t slot, Buffer* buffer) {
            const auto limit = device.maxStorageBufferBindingSize();
            return BindGroupEntry{slot, buffer, 0, buffer->getSize() > limit ? limit : 0};
        };
        _group = device.createBindGroup({
            _bindings.get(), {{0, _frusta.get()}, source(1, poses), source(2, colors),
                              {3, _rows.get()}, {4, _commands.get()}, {5, _output.poses.get()},
                              {6, _output.attributes.get()}, {7, _output.arguments.get()}},
            "frustum_culling"});
        ++_bindingVersion;
        _direct = single != nullptr;
        if (single)
            single->_cullBinding = _bindingVersion;
    }
}

bool FrustumCullingPass::Batch::select(MeshInstancer& mesh, const int32_t* labels,
                                       TileInstances* tiles, const int* envIds,
                                       bool keepCasters) {
    if (mesh._culled)
        return true;
    if (!_owner.enabled.value_or(mesh._usesGpuExternalTransforms) ||
        mesh._transformSource != TransformSource::ExternalBuffer ||
        mesh._hasSkinning || mesh._hasTransparent || mesh._hasGeometryUpdates ||
        !mesh._localBounds.isValid() || !_device.supportsCompute())
        return false;

    // Matrices are the largest per-instance stream. Leave oversized inputs
    // on the regular draw path without changing the source layout between strips.
    const auto maxPoses = _device.maxStorageBufferBindingSize() / sizeof(glm::mat4);
    if (size_t(mesh._visibleCount) > maxPoses - _inputCount)
        return false;

    // Assign source ranges before filtering by environment. A mesh absent
    // from this strip can still be needed by a later camera.
    const size_t input = _inputCount;
    _inputCount += mesh._visibleCount;
    _tiled = tiles != nullptr;
    if (!_owner._tileInputsReady)
        _owner._sources.push_back(&mesh);

    const auto remaining = maxPoses - _outputCount;
    if (tiles && size_t(mesh._visibleCount) > remaining / _rows) {
        if (!envIds)
            return false;
        // Only count ranges when the full strip could overflow. Shared rows
        // may repeat across cameras, even with environment filtering.
        uint64_t selected = 0;
        mesh._visitTiles(_rows, envIds, nullptr,
                         [&](int, int, int count) { selected += count; });
        if (selected > remaining)
            return false;
    }

    auto& data = _owner._candidates;
    const size_t firstRow = data.size();
    auto append = [&](int row, int first, int count) {
        for (int i = first; i < first + count; ++i)
            data.emplace_back(i, row, labels ? labels[i] : 0, 0);
    };
    // The full viewport addresses instance buffers linearly. Skip the
    // per-instance CPU walk and upload when there are no row attributes.
    const bool linear = !tiles && !labels && mesh._viewCount < 0;
    if (keepCasters)
        mesh.selectTiles(*tiles, _rows, envIds, labels, nullptr, &data);
    else if (tiles)
        mesh._visitTiles(_rows, envIds, nullptr, append);
    else if (!linear)
        mesh._visitSelection(0, append);
    const size_t count = linear ? size_t(mesh._visibleCount) : data.size() - firstRow;
    if (count > size_t(std::numeric_limits<int>::max()) ||
        _inputCount > std::numeric_limits<uint32_t>::max() ||
        _outputCount + count > std::numeric_limits<uint32_t>::max() / 6)
        throw std::overflow_error("Too many instances for frustum culling");
    if (tiles)
        mesh._viewCount = int(count);
    if (!count)
        return true;

    mesh._tiles = tiles;
    mesh._culled = &_owner._output;
    mesh._cullFirst = uint32_t(_outputCount);
    mesh._cullCount = uint32_t(count);
    mesh._cullDraw = uint32_t(_owner._draws.size());
    _owner._draws.push_back({
        glm::vec4(mesh._localBounds.center(), 1.f),
        glm::vec4(mesh._localBounds.extents(), 0.f),
        glm::uvec4(count, mesh._numIndices, linear ? 2 : int(_tiled), 0),
        glm::uvec4(input, firstRow, _outputCount, 0)});
    _outputCount += count;
    return true;
}

void FrustumCullingPass::Batch::submit() {
    if (_owner._draws.empty())
        return;
    if (_owner._draws.size() > 65535)
        throw std::overflow_error("Too many draws in a frustum culling dispatch");
    if (!_owner._pipeline)
        _owner.initialize(_device, _shaders);
    _owner.reserve(_device, _inputCount, _outputCount);
    auto encoder = _device.createCommandEncoder();

    // External VBOs remain independently owned and CUDA-mappable. Gather on
    // device once for all strips, without waiting for visibility on the host.
    if (!_owner._direct && !_owner._tileInputsReady) {
        size_t first = 0;
        for (const auto* mesh : _owner._sources) {
            const size_t count = mesh->_visibleCount;
            encoder->copyBufferToBuffer(*mesh->_transformVBO, 0, *_owner._poses,
                                        first * sizeof(glm::mat4), count * sizeof(glm::mat4));
            encoder->copyBufferToBuffer(*mesh->_colorVBO, 0, *_owner._colors,
                                        first * sizeof(glm::vec4), count * sizeof(glm::vec4));
            first += count;
        }
    }

    _owner._frusta->setData(_planes, _rows * sizeof(Geometry::Frustum));
    _owner._commands->setData(_owner._draws.data(), _owner._draws.size() * sizeof(Draw));
    if (!_owner._candidates.empty())
        _owner._rows->setData(_owner._candidates.data(),
                              _owner._candidates.size() * sizeof(glm::uvec4));
    auto pass = encoder->beginComputePass();
    pass->setPipeline(_owner._pipeline.get());
    pass->setBindGroup(0, _owner._group.get());
    pass->dispatch(uint32_t(_owner._draws.size()));
    pass->end();
    auto commands = encoder->finish();
    _device.submit(*commands);
    _owner._tileInputsReady = _tiled;
}

} // namespace KE
