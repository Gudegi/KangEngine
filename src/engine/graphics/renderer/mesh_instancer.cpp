#include "mesh_instancer.hpp"
#include "skinning_vertex_layout.hpp"
#include "engine/graphics/material/material.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "geometry/mesh_utils.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <glm/glm.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace KE {

namespace {

// With nonnegative weights the transformed influence boxes enclose every
// blended vertex. Build the bind-pose boxes once, outside the frame loop.
std::vector<Geometry::AABB> skinInfluenceBounds(const Scene::SkinnedMeshData& skin) {
    std::vector<Geometry::AABB> bounds(1, Geometry::AABB::empty());
    for (size_t i = 0; i < skin.mesh.vertices.size(); ++i) {
        bool weighted = false;
        for (int j = 0; j < 4; ++j) {
            const int bone = skin.boneIndices[i][j];
            const float weight = skin.boneWeights[i][j];
            if (bone < 0 || weight == 0.0f)
                continue;
            const size_t slot = static_cast<size_t>(bone) + 1;
            if (weight < 0.0f || slot > Scene::MaxSkinningBones)
                return {};
            if (slot >= bounds.size())
                bounds.resize(slot + 1, Geometry::AABB::empty());
            bounds[slot].expand(skin.mesh.vertices[i]);
            weighted = true;
        }
        if (!weighted)
            bounds[0].expand(skin.mesh.vertices[i]);
    }
    return bounds;
}

} // namespace

MeshInstancer::Attributes
MeshInstancer::prepareAttributes(const Scene::MeshData& mesh) {
    const auto count = mesh.vertices.size();
    if (mesh.uvs.size() == count && mesh.tangents.size() == count)
        return {};

    Scene::MeshData scratch;
    scratch.vertices = mesh.vertices;
    scratch.normals = mesh.normals;
    scratch.indices = mesh.indices;
    if (mesh.uvs.size() == count)
        scratch.uvs = mesh.uvs;
    else
        scratch.uvs.assign(count, glm::vec2(0.0f));
    if (scratch.normals.size() == count)
        Geometry::computeTangents(scratch);
    else
        scratch.tangents = mesh.tangents;
    if (scratch.tangents.size() != count)
        scratch.tangents.assign(count, glm::vec4(1.0f, 0.0f, 0.0f, 1.0f));
    return {std::move(scratch.uvs), std::move(scratch.tangents)};
}

void MeshInstancer::_initMeshData(const Scene::MeshData& mesh,
                                  const Attributes* prepared) {
    if (!mesh.colors.empty() && mesh.colors.size() != mesh.vertices.size())
        throw std::invalid_argument(
            "Mesh colors must be empty or match the vertex count");
    _vertexColors.reset();
    if (!mesh.colors.empty()) {
        Backend::BufferDesc colorDesc;
        colorDesc.size = mesh.colors.size() * sizeof(glm::vec3);
        colorDesc.usage = Backend::BufferUsage::Vertex;
        colorDesc.label = "mesh_vertex_colors";
        _vertexColors = _device->createBuffer(colorDesc, mesh.colors.data());
    }

    _vertexCount = mesh.vertices.size();
    _localBounds = mesh.computeLocalAABB();
    // Reserved for future sphere culling / LOD paths; current culling uses
    // AABB.
    _localSphere = Geometry::computeBoundingSphere(_localBounds);

    Attributes local;
    if (!prepared) {
        local = prepareAttributes(mesh);
        prepared = &local;
    }
    const auto& uvs = prepared->uvs.empty() ? mesh.uvs : prepared->uvs;
    const auto& tangents =
        prepared->tangents.empty() ? mesh.tangents : prepared->tangents;
    if (uvs.size() != _vertexCount || tangents.size() != _vertexCount)
        throw std::invalid_argument("Upload attributes must match the mesh");

    Backend::BufferDesc indexDesc;
    indexDesc.size = sizeof(unsigned int) * mesh.indices.size();
    indexDesc.usage = Backend::BufferUsage::Index;
    indexDesc.label = "mesh_indices";
    _indexBuffer = _device->createBuffer(indexDesc, mesh.indices.data());
    _numIndices = (int)mesh.indices.size();
    _wireframeIndexBuffer.reset();
    _wireframeTriangleIds.clear();
    if (!_device->supportsWireframe())
        _wireframeTriangleIds = mesh.indices;
    _hasTangents = true;

    Backend::BufferDesc alphaParamsDesc;
    alphaParamsDesc.size = sizeof(glm::vec4);
    alphaParamsDesc.usage =
        Backend::BufferUsage::Uniform | Backend::BufferUsage::CopyDst;
    alphaParamsDesc.label = "mesh_alpha_params";
    _alphaParamsUBO = _device->createBuffer(alphaParamsDesc);
    _updateAlphaParamsBuffer();

    auto addGeomAttr = [&](const auto& data, int location, int size) {
        if (data.empty())
            return;
        Backend::BufferDesc desc;
        desc.size = sizeof(data[0]) * data.size();
        desc.usage = Backend::BufferUsage::Vertex |
                     Backend::BufferUsage::CopyDst;
        desc.label = "mesh_vertex_attribute_" + std::to_string(location);
        auto buf = _device->createBuffer(desc, data.data());
        Backend::VertexAttribute attr{
            location,        size, Backend::VertexAttributeType::Float, false,
            sizeof(data[0]), 0};
        Backend::Buffer* rawBuffer = buf.get();
        _vbos.push_back(std::move(buf));
        _vertexBufferBindings.push_back({rawBuffer, attr});
    };

    addGeomAttr(mesh.vertices, RendererAttribute::Position, 3);
    addGeomAttr(mesh.normals, RendererAttribute::Normal, 3);
    addGeomAttr(uvs, RendererAttribute::TexCoord, 2);
    addGeomAttr(tangents, RendererAttribute::Tangent, 4);
}

void MeshInstancer::_setupSkinningAttribs(
    const Scene::SkinnedMeshData& skinnedMesh) {
    if (!skinnedMesh.hasValidVertexSkinning())
        return;
    if (skinnedMesh.inverseBindMatrices.size() > Scene::MaxSkinningBones ||
        skinnedMesh.boneNodeIndices.size() > Scene::MaxSkinningBones) {
        throw std::runtime_error(
            "Skinned mesh has " +
            std::to_string(std::max(skinnedMesh.inverseBindMatrices.size(),
                                    skinnedMesh.boneNodeIndices.size())) +
            " bones, but GPU skinning supports at most " +
            std::to_string(Scene::MaxSkinningBones));
    }
    _hasSkinning = true;
    _skinBounds = skinInfluenceBounds(skinnedMesh);

    std::vector<SkinningVertex> vertices(skinnedMesh.boneIndices.size());
    for (size_t i = 0; i < vertices.size(); ++i)
        vertices[i] = {skinnedMesh.boneIndices[i], skinnedMesh.boneWeights[i]};
    Backend::BufferDesc desc;
    desc.size = vertices.size() * sizeof(SkinningVertex);
    desc.usage = Backend::BufferUsage::Vertex;
    desc.label = "mesh_skinning_vertices";
    auto buffer = _device->createBuffer(desc, vertices.data());
    _vertexBufferBindings.push_back(
        {buffer.get(),
         {RendererAttribute::BoneIndices, 4, Backend::VertexAttributeType::Int,
          false, sizeof(SkinningVertex), offsetof(SkinningVertex, boneIds)}});
    _vertexBufferBindings.push_back(
        {buffer.get(),
         {RendererAttribute::BoneWeights, 4,
          Backend::VertexAttributeType::Float, false, sizeof(SkinningVertex),
          offsetof(SkinningVertex, weights)}});
    _vbos.push_back(std::move(buffer));
}

void MeshInstancer::init(Backend::GraphicsDevice* device,
                         const Scene::MeshData& mesh,
                         TransformSource transformSource, Material* material,
                         const Attributes* prepared) {
    _device = device;
    _material = material;
    _transformSource = transformSource;

    _initMeshData(mesh, prepared);
    _initOverrideInstanceData();
}

void MeshInstancer::init(Backend::GraphicsDevice* device,
                         const Scene::SkinnedMeshData& skinnedMesh,
                         TransformSource transformSource, Material* material,
                         const Attributes* prepared) {
    _device = device;
    _material = material;
    _transformSource = transformSource;

    _initMeshData(skinnedMesh.mesh, prepared);
    _setupSkinningAttribs(skinnedMesh);

    Backend::BufferDesc boneBufferDesc;
    boneBufferDesc.size = sizeof(glm::mat4) * Scene::MaxSkinningBones;
    boneBufferDesc.usage =
        Backend::BufferUsage::Uniform | Backend::BufferUsage::CopyDst;
    boneBufferDesc.label = "mesh_skinning_matrices";
    std::vector<glm::mat4> identityBones(Scene::MaxSkinningBones,
                                         glm::mat4(1.0f));
    _boneMatricesUBO =
        _device->createBuffer(boneBufferDesc, identityBones.data());

    _initOverrideInstanceData();
}

void MeshInstancer::addPrim(Scene::Prim* prim) { _prims.push_back(prim); }

void MeshInstancer::removePrim(Scene::Prim* prim) {
    _prims.erase(std::remove(_prims.begin(), _prims.end(), prim), _prims.end());
    if (!_prims.empty())
        return;

    // Direct instance transforms are batch-owned rather than Prim-owned.
    // Clear them when the final owner Prim is removed; otherwise component-
    // backed debug geometry remains visible after its SceneGraph Prim is gone.
    _externalBufferDesc = ExternalBufferDesc{};
    _hasExternalBufferDesc = false;
    _externalBufferLoaded = false;
    _externalBufferVersion = 0;
    _hasDirectCudaTransforms = false;
    _usesGpuExternalTransforms = false;
    _useExternalTransforms = false;
    _transforms.clear();
    _colors.clear();
    _instancePrims.clear();
    _worldBounds.clear();
    _combinedWorldBounds = Geometry::AABB::empty();
    _visibleCount = 0;
}

void MeshInstancer::_initOverrideInstanceData() {
    // Selection mask draws upload one transform without mutating the main
    // instance buffer. Geometry binding is recorded explicitly by the RHI.
    Backend::BufferDesc desc;
    desc.size = sizeof(glm::mat4);
    desc.usage = Backend::BufferUsage::Vertex |
                 Backend::BufferUsage::CopyDst;
    desc.label = "mesh_override_transform";
    _overrideTransformVBO = _device->createBuffer(desc);
}

MeshInstancer::InstanceBuffers MeshInstancer::_createInstanceBuffers(int capacity) const {
    Backend::BufferDesc desc;
    desc.size = sizeof(glm::mat4) * capacity;
    desc.usage = Backend::BufferUsage::Vertex |
                 Backend::BufferUsage::CopyDst;
    if (_transformSource == TransformSource::ExternalBuffer && _device->supportsCompute())
        desc.usage = desc.usage | Backend::BufferUsage::CopySrc | Backend::BufferUsage::Storage;
    desc.label = "mesh_instance_transforms";
    auto transforms = _device->createBuffer(desc);
    desc.size = sizeof(glm::vec4) * capacity;
    desc.label = "mesh_instance_colors";
    return {std::move(transforms), _device->createBuffer(desc)};
}

void MeshInstancer::_installInstanceBuffers(InstanceBuffers buffers) {
    _culled = nullptr;
    _cullBinding = 0;
    _allocatedInstances = int(buffers.transforms->getSize() / sizeof(glm::mat4));
    _transformVBO = std::move(buffers.transforms);
    _colorVBO = std::move(buffers.colors);
}

void MeshInstancer::_updateWorldBounds(
    const std::vector<glm::mat4>& transforms) {
    auto scope = _device->profileContext()->cpuScope("upload/world_bounds");
    _worldBoundsDirty = false;
    _worldBounds.clear();
    _combinedWorldBounds = Geometry::AABB::empty();

    if (!_localBounds.isValid())
        return;

    if (_worldBounds.capacity() < transforms.size())
        _worldBounds.reserve(transforms.size());
    for (const glm::mat4& transform : transforms) {
        Geometry::AABB world = Geometry::transformAABB(_localBounds, transform);
        _worldBounds.push_back(world);
        _combinedWorldBounds.expand(world);
    }
}

bool MeshInstancer::_hasVisibleOwnerPrim() const {
    if (_sceneInstances)
        return !_sceneInstances->ids.empty();
    if (_prims.empty())
        return true;

    // ExternalBuffer batches use owner Prim visibility as a batch-level toggle.
    // Individual external instances are not mapped to individual Prim
    // visibility.
    for (const auto* prim : _prims) {
        if (prim && prim->isActiveInHierarchy() && prim->isVisibleInHierarchy())
            return true;
    }
    return false;
}

void MeshInstancer::_uploadInstanceData(
    const std::vector<glm::mat4>& transforms,
    const std::vector<glm::vec4>& colors) {
    auto scope = _device->profileContext()->cpuScope("upload/instance_data");
    // A failed upload must not leave a full count that frame sync can reuse.
    const int count = static_cast<int>(transforms.size());
    _instanceDataCulled = false;
    _visibleCount = 0;
    if (count == 0)
        return;

    if (count > _allocatedInstances)
        _installInstanceBuffers(_createInstanceBuffers(count * 2));

    _transformVBO->setData(transforms.data(), sizeof(glm::mat4) * count);
    if (!colors.empty())
        _colorVBO->setData(colors.data(), sizeof(glm::vec4) * count);
    _visibleCount = count;
}

void MeshInstancer::_uploadOverrideTransform(const glm::mat4& transform) {
    _overrideTransformVBO->setData(&transform, sizeof(glm::mat4));
}

void MeshInstancer::_updateTransparency() {
    _hasTransparent = _alphaMode == AlphaMode::Blend;
    if (_alphaMode == AlphaMode::Mask)
        return;

    // Preserve legacy color-alpha behavior for renderables that have not opted
    // into an explicit Mask or Blend mode.
    for (const auto& color : colors()) {
        if (color.a < 1.0f) {
            _hasTransparent = true;
            break;
        }
    }
}

void MeshInstancer::_updateAlphaParamsBuffer() {
    if (!_alphaParamsUBO)
        return;
    const glm::vec4 params{
        _alphaCutoff,
        (_material && _material->alphaTextureUsesRedChannel()) ? 1.0f : 0.0f,
        0.0f, 0.0f};
    _alphaParamsUBO->setData(&params, sizeof(params));
}

void MeshInstancer::setAlphaMode(AlphaMode mode, float cutoff) {
    _alphaMode = mode;
    _alphaCutoff = std::clamp(cutoff, 0.0f, 1.0f);
    _updateTransparency();
    _updateAlphaParamsBuffer();
}

Backend::Texture* MeshInstancer::alphaMaskTexture() const {
    Backend::Texture* texture = _material ? _material->alphaTexture() : nullptr;
    for (const auto& [candidate, slot] : _textures) {
        if (slot == RendererTextureSlot::BaseColor) {
            texture = candidate;
            break;
        }
    }
    return texture;
}

void MeshInstancer::setColors(const std::vector<glm::vec4>& colors) {
    const size_t count = _hasExternalBufferDesc
                             ? static_cast<size_t>(_externalBufferDesc.count)
                             : (_hasDirectCudaTransforms ? _colors.size()
                                                         : transforms().size());
    if (!colors.empty() && colors.size() != 1 && colors.size() != count)
        throw std::invalid_argument(
            "colors must be empty, length 1, or match the instance count");
    if (colors.empty())
        _colors.assign(count, glm::vec4(1.0f));
    else if (colors.size() == 1)
        _colors.assign(count, colors.front());
    else
        _colors = colors;
    _colorsDirty = true;
    _updateTransparency();
    // Color-only updates must not overwrite device-owned transform data or
    // change the visible instance count after culling.
    if (!_colors.empty() && _colors.size() <= static_cast<size_t>(_allocatedInstances)) {
        _colorVBO->setData(_colors.data(), sizeof(glm::vec4) * _colors.size());
        if (_hasDirectCudaTransforms ||
            (_hasExternalBufferDesc && _externalBufferDesc.view.isCuda()))
            _colorsDirty = false;
    }
}

void MeshInstancer::updateFromTransforms(
    const std::vector<glm::mat4>& transforms,
    const std::vector<glm::vec4>* colors) {
    _transforms = transforms;
    _instancePrims.clear();
    if (colors)
        _colors = *colors;
    if (_colors.size() != _transforms.size())
        _colors.assign(_transforms.size(), glm::vec4(1.0f));

    _useExternalTransforms = true;
    _updateTransparency();
    _updateWorldBounds(_transforms);
    _uploadInstanceData(_transforms, _colors);
}

void MeshInstancer::setExternalBuffer(const ExternalBufferDesc& desc) {
    const bool sameStorage =
        _hasExternalBufferDesc &&
        _externalBufferDesc.view.data == desc.view.data &&
        _externalBufferDesc.view.memoryType == desc.view.memoryType &&
        _externalBufferDesc.view.dtype == desc.view.dtype &&
        _externalBufferDesc.format == desc.format &&
        _externalBufferDesc.count == desc.count &&
        _externalBufferDesc.strideBytes == desc.strideBytes &&
        _externalBufferDesc.syncPolicy == desc.syncPolicy;
    _externalBufferDesc = desc;
    _hasExternalBufferDesc = true;
    _hasDirectCudaTransforms = false;
    if (!sameStorage)
        _externalBufferLoaded = false;
    _useExternalTransforms = false;
}

MeshInstancer::InstanceBuffers MeshInstancer::prepareGpuTransforms(int count) {
    // Keep the published buffers and their contents intact until mapping succeeds.
    _colors.reserve(count);
    if (count > _allocatedInstances || !_transformVBO)
        return _createInstanceBuffers(std::max(1, count * 2));
    return {};
}

void MeshInstancer::_setGpuTransforms(int count, InstanceBuffers buffers) {
    _visibleCount = count;
    const bool reallocated = buffers.transforms != nullptr;
    if (reallocated)
        _installInstanceBuffers(std::move(buffers));
    const bool colorsResized = _colors.size() != static_cast<size_t>(count);
    if (colorsResized)
        _colors.assign(static_cast<size_t>(count), glm::vec4(1.0f));
    if (count > 0 && (reallocated || colorsResized || _colorsDirty)) {
        _colorVBO->setData(_colors.data(), sizeof(glm::vec4) * count);
        _colorsDirty = false;
    }
    _transforms.clear();
    _worldBounds.clear();
    _combinedWorldBounds = Geometry::AABB::empty();
    _usesGpuExternalTransforms = true;
}

void MeshInstancer::commitDirectCudaTransforms(int count, InstanceBuffers buffers) {
    _setGpuTransforms(count, std::move(buffers));
    _hasExternalBufferDesc = false;
    _externalBufferLoaded = false;
    _useExternalTransforms = false;
    _hasDirectCudaTransforms = true;
}

void MeshInstancer::_consumeExternalBuffer() {
    auto scope =
        _device->profileContext()->cpuScope("upload/external_buffer_consume");
    const ExternalBufferDesc& desc = _externalBufferDesc;
    const Sim::GpuArrayView& view = desc.view;

    if (view.empty())
        throw std::runtime_error("External transform buffer is empty");
    if (desc.format != ExternalBufferFormat::Mat4)
        throw std::runtime_error(
            "Only ExternalBufferFormat::Mat4 is currently supported");
    if (view.dtype != Sim::SimDType::Float32)
        throw std::runtime_error(
            "External Mat4 transform buffer must use float32 elements");
    if (desc.syncPolicy == ExternalSyncPolicy::Fence)
        throw std::runtime_error(
            "ExternalSyncPolicy::Fence is not implemented by this backend");
    if (desc.syncPolicy == ExternalSyncPolicy::Event &&
        view.readyEventHandle == 0)
        throw std::runtime_error(
            "ExternalSyncPolicy::Event requires ready_event_handle");

    if (desc.syncPolicy == ExternalSyncPolicy::Versioned &&
        _externalBufferLoaded && _externalBufferVersion == view.version) {
        // Geometry-only edits reuse CPU poses without an upload.
        if (_worldBoundsDirty && view.isCpu())
            _updateWorldBounds(_transforms);
        if (view.isCpu())
            restoreCulledInstances();
        return;
    }

    int count = desc.count;
    if (count == 0) {
        if (view.shape.size() < 2)
            throw std::runtime_error(
                "External Mat4 buffer count requires shape [N, 16] or "
                "[N, 4, 4]");
        count = static_cast<int>(view.shape[0]);
    }
    if (count < 0)
        throw std::runtime_error(
            "External transform buffer count cannot be negative");
    if (!view.shape.empty() && view.shape[0] < count)
        throw std::runtime_error(
            "External transform buffer count exceeds view.shape[0]");
    if (view.shape.size() == 2 && view.shape[1] != 16)
        throw std::runtime_error(
            "External Mat4 buffer shape must be [N, 16] or [N, 4, 4]");
    if (view.shape.size() == 3 && (view.shape[1] != 4 || view.shape[2] != 4))
        throw std::runtime_error(
            "External Mat4 buffer shape must be [N, 16] or [N, 4, 4]");
    if (view.shape.size() > 3)
        throw std::runtime_error(
            "External Mat4 buffer shape must be [N, 16] or [N, 4, 4]");
    if (view.strides.size() == 2 && view.strides[1] != 1)
        throw std::runtime_error(
            "External [N, 16] matrices must be contiguous per instance");
    if (view.strides.size() == 3 &&
        (view.strides[1] != 4 || view.strides[2] != 1))
        throw std::runtime_error(
            "External [N, 4, 4] matrices must be contiguous per instance");

    int64_t strideBytes = desc.strideBytes;
    if (strideBytes == 0 && !view.strides.empty())
        strideBytes = view.strides[0] *
                      static_cast<int64_t>(Sim::simDTypeSize(view.dtype));
    if (strideBytes == 0)
        strideBytes = sizeof(glm::mat4);
    if (strideBytes < static_cast<int64_t>(sizeof(glm::mat4)))
        throw std::runtime_error(
            "External Mat4 buffer stride is smaller than one matrix");

    _instancePrims.clear();
    if (view.isCpu()) {
        _usesGpuExternalTransforms = false;
        _transforms.resize(static_cast<size_t>(count));
        const auto* source = static_cast<const unsigned char*>(view.data);
        for (int i = 0; i < count; ++i) {
            std::memcpy(&_transforms[static_cast<size_t>(i)],
                        source + static_cast<int64_t>(i) * strideBytes,
                        sizeof(glm::mat4));
        }

        const bool colorsResized = _colors.size() != _transforms.size();
        if (colorsResized)
            _colors.assign(_transforms.size(), glm::vec4(1.0f));
        _updateTransparency();
        _updateWorldBounds(_transforms);

        // Staged poses can reuse the full color buffer until culling compacts it.
        if (_externalBufferLoaded && !_instanceDataCulled && _visibleCount == count &&
            !colorsResized && !_colorsDirty) {
            _uploadInstanceData(_transforms, {});
        } else {
            _uploadInstanceData(_transforms, _colors);
            _colorsDirty = false;
        }
    } else {
        _setGpuTransforms(count, prepareGpuTransforms(count));
        if (!_transformVBO->setExternalData(view, static_cast<size_t>(count),
                                            sizeof(glm::mat4),
                                            static_cast<size_t>(strideBytes)))
            throw std::runtime_error(
                "The active graphics backend cannot consume this external "
                "GPU buffer");
    }
    _externalBufferVersion = view.version;
    _externalBufferLoaded = true;
}

void MeshInstancer::update() {
    _culled = nullptr;
    if (usesSceneData()) {
        const bool instancesChanged =
            _sceneInstances->version == 0 ||
            _sceneInstanceVersion != _sceneInstances->version;
        const bool refreshInstanceData = instancesChanged || _colorsDirty;
        _colorsDirty = false;
        if (refreshInstanceData)
            _updateTransparency();
        if (instancesChanged || _worldBoundsDirty)
            _updateWorldBounds(transforms());

        // Restore all instances before shadows if the last camera pass culled.
        if (refreshInstanceData || _instanceDataCulled)
            _uploadInstanceData(transforms(), colors());
        _sceneInstanceVersion = _sceneInstances->version;
        return;
    }
    if (_hasDirectCudaTransforms) {
        if (!_hasVisibleOwnerPrim())
            _visibleCount = 0;
        return;
    }
    if (_hasExternalBufferDesc) {
        if (!_hasVisibleOwnerPrim()) {
            static const std::vector<glm::mat4> emptyTransforms;
            static const std::vector<glm::vec4> emptyColors;
            _updateWorldBounds(emptyTransforms);
            _uploadInstanceData(emptyTransforms, emptyColors);
            _externalBufferLoaded = false;
            return;
        }
        _consumeExternalBuffer();
        return;
    }

    if (_useExternalTransforms) {
        if (!_hasVisibleOwnerPrim()) {
            static const std::vector<glm::mat4> emptyTransforms;
            static const std::vector<glm::vec4> emptyColors;
            _updateWorldBounds(emptyTransforms);
            _uploadInstanceData(emptyTransforms, emptyColors);
            return;
        }

        // Direct setters already uploaded every row. Hiding clears the bounds
        // and count, while CPU frustum culling only compacts the draw buffers.
        if (_worldBoundsDirty || _worldBounds.size() != _transforms.size())
            _updateWorldBounds(_transforms);
        if (_visibleCount != static_cast<int>(_transforms.size()))
            _uploadInstanceData(_transforms, _colors);
        return;
    }

    _transforms.clear();
    _colors.clear();
    _instancePrims.clear();
    if (_transforms.capacity() < _prims.size())
        _transforms.reserve(_prims.size());
    if (_colors.capacity() < _prims.size())
        _colors.reserve(_prims.size());
    if (_instancePrims.capacity() < _prims.size())
        _instancePrims.reserve(_prims.size());

    for (auto* prim : _prims) {
        if (!prim || !prim->isActiveInHierarchy() ||
            !prim->isVisibleInHierarchy())
            continue;
        auto col = prim->getDisplayColorAlpha();
        glm::vec4 c = col ? *col : glm::vec4(1.f);
        _transforms.push_back(prim->computeModelMatrix());
        _colors.push_back(c);
        _instancePrims.push_back(prim);
    }

    _updateTransparency();
    _updateWorldBounds(_transforms);
    _uploadInstanceData(_transforms, _colors);
}

void MeshInstancer::updateGeometry(const std::vector<glm::vec3>& positions,
                                   const std::vector<glm::vec3>& normals) {
    // _vbos[0] = positions (location 0), _vbos[1] = normals (location 1)
    if (positions.size() != _vertexCount)
        throw std::runtime_error(
            "Dynamic geometry vertex count must match the uploaded mesh");
    if (!normals.empty() && normals.size() != _vertexCount)
        throw std::runtime_error(
            "Dynamic geometry normals must match the uploaded mesh");
    _hasGeometryUpdates = true;
    if (!_vbos.empty())
        _vbos[0]->setData(positions.data(),
                          sizeof(glm::vec3) * positions.size());
    if (_vbos.size() > 1 && !normals.empty())
        _vbos[1]->setData(normals.data(), sizeof(glm::vec3) * normals.size());
    _localBounds = Geometry::computeAABB(positions);
    _localSphere = Geometry::computeBoundingSphere(_localBounds);
    _worldBoundsDirty = true;
}

void MeshInstancer::updateRenderableSkinningMatrices(
    const std::vector<glm::mat4>& boneMatrices) {
    if (!_hasSkinning)
        return;
    if (boneMatrices.size() > Scene::MaxSkinningBones) {
        throw std::runtime_error(
            "Skinned mesh update has " + std::to_string(boneMatrices.size()) +
            " bone matrices, but GPU skinning supports at most " +
            std::to_string(Scene::MaxSkinningBones));
    }
    _boneMatrices = boneMatrices;
    if (_boneMatricesUBO && !_boneMatrices.empty())
        _boneMatricesUBO->setData(_boneMatrices.data(),
                                  sizeof(glm::mat4) * _boneMatrices.size());
}

void MeshInstancer::restoreCulledInstances() {
    _culled = nullptr;
    if (_instanceDataCulled && !_usesGpuExternalTransforms)
        _uploadInstanceData(transforms(), colors());
}

void MeshInstancer::selectEnvironment(int envId, const Geometry::Frustum* frustum) {
    _culled = nullptr;
    if ((envId < 0 && !frustum) || !_visibleCount) {
        _viewCount = -1;
        return;
    }
    // The color pass can reuse the shadow selection directly for GPU poses.
    if (frustum && (_usesGpuExternalTransforms || _hasSkinning ||
                    _worldBounds.size() != size_t(_visibleCount)))
        return;
    const auto* rows = envId >= 0 && _sceneInstances ? _sceneInstances->environments.get() : nullptr;
    if (!rows && !frustum) {
        _viewCount = -1;
        return;
    }
    if (rows && rows->size != _visibleCount)
        throw std::invalid_argument(
            "Environment layout must match the number of instance transforms");

    // A contiguous selection needs neither scratch storage nor a second lookup.
    const bool contiguous = frustum && _viewCount > 0 && _extraViewRanges.empty();
    _extraViewRanges.clear();
    _viewCount = 0;
    auto append = [&](int first, int count) {
        auto& last = _extraViewRanges.empty() ? _firstViewRange : _extraViewRanges.back();
        if (_viewCount == 0)
            _firstViewRange = {first, count};
        else if (last.first + last.count == first)
            last.count += count;
        else
            _extraViewRanges.push_back({first, count});
        _viewCount += count;
    };
    auto select = [&](int first, int count) {
        if (!frustum) {
            append(first, count);
            return;
        }
        for (int i = first; i < first + count; ++i)
            if (Geometry::intersects(*frustum, _worldBounds[i]))
                append(i, 1);
    };
    if (contiguous) {
        select(_firstViewRange.first, _firstViewRange.count);
        return;
    }
    if (!rows) {
        select(0, _visibleCount);
        return;
    }

    // Merge shared and local runs in original draw order, including alpha draws.
    const auto& runs = rows->runs;
    auto shared = runs.begin();
    auto local = std::lower_bound(
        runs.begin(), runs.end(), envId,
        [](const auto& run, int id) { return run.envId < id; });
    while (local != runs.end() && local->envId == envId) {
        while (shared != runs.end() && shared->envId < 0 &&
               shared->first < local->first) {
            select(shared->first, shared->count);
            ++shared;
        }
        select(local->first, local->count);
        ++local;
    }
    while (shared != runs.end() && shared->envId < 0) {
        select(shared->first, shared->count);
        ++shared;
    }
}

void TileInstances::clear() {
    attributes.clear();
    poses.clear();
    runs.clear();
}

void TileInstances::upload(Backend::GraphicsDevice& device) {
    auto write = [&](auto& buffer, const auto& data, const char* name) {
        if (data.empty())
            return;
        const size_t bytes = data.size() * sizeof(data.front());
        if (!buffer || buffer->getSize() < bytes) {
            Backend::BufferDesc desc;
            desc.size = data.capacity() * sizeof(data.front());
            desc.usage = Backend::BufferUsage::Vertex | Backend::BufferUsage::CopyDst;
            desc.label = name;
            buffer = device.createBuffer(desc);
        }
        buffer->setData(data.data(), bytes);
    };
    write(attributeBuffer, attributes, "camera_tile_attributes");
    write(poseBuffer, poses, "camera_tile_transforms");
}

void TileInstances::setLayout(Backend::GraphicsPipelineDesc& desc, bool labels) {
    using namespace Backend;
    auto& stream = desc.vertexBuffers.at(vertexBufferSlot(MeshVertexBufferSlot::InstanceColor));
    stream.arrayStride = sizeof(Attribute);
    stream.stepMode = VertexStepMode::Instance;
    stream.attributes.push_back(
        {VertexFormat::Float32, offsetof(Attribute, row), RendererAttribute::CameraRow});
    if (labels)
        stream.attributes.push_back({VertexFormat::Unorm8x4, offsetof(Attribute, label), 1});
}

void MeshInstancer::selectTiles(TileInstances& tiles, int rows, const int* envIds,
                                const int32_t* labels, const Geometry::Frustum* frusta,
                                std::vector<glm::uvec4>* candidates) {
    _tiles = &tiles;
    _tileFirst = tiles.attributes.size();
    _runFirst = tiles.runs.size();
    if (_usesGpuExternalTransforms || _hasSkinning || _hasTransparent ||
        _worldBounds.size() != size_t(_visibleCount))
        frusta = nullptr;
    const auto& tint = colors();
    auto append = [&](int row, int first, int count) {
        if (tiles.runs.size() > _runFirst &&
            tiles.runs.back().first + tiles.runs.back().count == first)
            tiles.runs.back().count += count;
        else
            tiles.runs.push_back({first, count});
        for (int i = first; i < first + count; ++i) {
            const int32_t label = labels ? labels[i] : 0;
            tiles.attributes.push_back({i < int(tint.size()) ? tint[i] : glm::vec4(1),
                                        float(row), label});
            // Collect the camera candidates in the same walk as the full shadow runs.
            if (candidates)
                candidates->emplace_back(i, row, label, 0);
        }
    };

    _visitTiles(rows, envIds, frusta, append);
    if (tiles.attributes.size() - _tileFirst > size_t(std::numeric_limits<int>::max()))
        throw std::overflow_error("Too many instances in a camera tile group");
    _viewCount = int(tiles.attributes.size() - _tileFirst);
    _runCount = tiles.runs.size() - _runFirst;
    if (_runCount <= 1 || _usesGpuExternalTransforms)
        return;

    // Reordered or repeated host rows share one upload across all mesh batches.
    const auto& source = transforms();
    if (source.size() < size_t(_visibleCount))
        throw std::logic_error("Missing CPU transforms for camera tiles");
    const size_t first = tiles.poses.size();
    for (size_t i = _runFirst; i < tiles.runs.size(); ++i) {
        const auto& run = tiles.runs[i];
        auto start = source.begin() + run.first;
        tiles.poses.insert(tiles.poses.end(), start, start + run.count);
    }
    tiles.runs.resize(_runFirst);
    _runCount = 0;
    _runFirst = first;
}

void MeshInstancer::applyFrustumCulling(const Geometry::Frustum* frustum) {
    if (_usesGpuExternalTransforms)
        return;
    const auto& instanceTransforms = transforms();
    const auto& instanceColors = colors();
    if (!frustum || _hasSkinning ||
        _worldBounds.size() != instanceTransforms.size()) {
        restoreCulledInstances();
        return;
    }

    // Fully visible batches already have the right buffers after update().
    size_t firstCulled = 0;
    while (firstCulled < _worldBounds.size() &&
           Geometry::intersects(*frustum, _worldBounds[firstCulled]))
        ++firstCulled;
    if (firstCulled == _worldBounds.size() &&
        instanceColors.size() == instanceTransforms.size()) {
        restoreCulledInstances();
        return;
    }

    _culledTransforms.clear();
    _culledColors.clear();
    if (_culledTransforms.capacity() < instanceTransforms.size())
        _culledTransforms.reserve(instanceTransforms.size());
    if (_culledColors.capacity() < instanceColors.size())
        _culledColors.reserve(instanceColors.size());

    for (size_t i = 0; i < instanceTransforms.size(); ++i) {
        if (i == firstCulled ||
            (i > firstCulled && !Geometry::intersects(*frustum, _worldBounds[i])))
            continue;
        _culledTransforms.push_back(instanceTransforms[i]);
        _culledColors.push_back(i < instanceColors.size() ? instanceColors[i]
                                                   : glm::vec4(1.0f));
    }

    _uploadInstanceData(_culledTransforms, _culledColors);
    _instanceDataCulled = _culledTransforms.size() != instanceTransforms.size();
}

bool MeshInstancer::findRayIntersection(const Geometry::Ray& ray,
                                        const Geometry::MeshBVH& mesh,
                                        int& outInstanceIndex,
                                        float& outDistance,
                                        Geometry::AABB* outBounds,
                                        Scene::Prim** outPrim) const {
    outInstanceIndex = -1;
    outDistance = std::numeric_limits<float>::infinity();
    if (_hasSkinning || _hasGeometryUpdates || _usesGpuExternalTransforms ||
        _worldBounds.empty() || !_hasVisibleOwnerPrim())
        return false;

    auto pickable = [](const Scene::Prim* prim) {
        if (!prim || !prim->isActiveInHierarchy() ||
            !prim->isVisibleInHierarchy())
            return false;
        const auto selection = prim->getSelectionComponent();
        return !selection || selection->isPickable();
    };
    if (_transformSource == TransformSource::ExternalBuffer) {
        const bool ownerPickable =
            _sceneInstances
                ? std::any_of(_sceneInstances->pickable.begin(),
                              _sceneInstances->pickable.end(),
                              [](uint8_t value) { return value != 0; })
                : std::any_of(_prims.begin(), _prims.end(), pickable);
        if (!ownerPickable)
            return false;
    }

    bool hit = false;
    const auto& instanceTransforms = transforms();
    for (size_t i = 0; i < _worldBounds.size(); ++i) {
        if (usesSceneData() && !_sceneInstances->pickable[i])
            continue;
        Scene::Prim* prim = i < _instancePrims.size() ? _instancePrims[i]
                                                    : nullptr;
        if (prim && !pickable(prim))
            continue;
        float distance = 0.0f;
        if (!Geometry::intersects(ray, _worldBounds[i], distance))
            continue;
        if (distance >= outDistance)
            continue;

        const glm::mat4& transform = instanceTransforms[i];
        if (!mesh.intersectWorld(ray, transform, distance))
            continue;
        if (distance >= outDistance)
            continue;

        hit = true;
        outDistance = distance;
        outInstanceIndex = static_cast<int>(i);
        if (outBounds)
            *outBounds = _worldBounds[i];
        if (outPrim)
            *outPrim = prim;
    }
    return hit;
}

bool MeshInstancer::findPrimInstance(Scene::Prim* prim, int& outInstanceIndex,
                                     Geometry::AABB* outBounds) const {
    outInstanceIndex = -1;
    if (!prim)
        return false;
    for (size_t i = 0; i < _instancePrims.size(); ++i) {
        if (_instancePrims[i] != prim)
            continue;
        outInstanceIndex = static_cast<int>(i);
        if (outBounds && i < _worldBounds.size())
            *outBounds = _worldBounds[i];
        return true;
    }
    return false;
}

bool MeshInstancer::getInstanceTransform(int instanceIndex,
                                         glm::mat4& outTransform) const {
    if (instanceIndex < 0 ||
        instanceIndex >= static_cast<int>(transforms().size()))
        return false;
    outTransform = transforms()[static_cast<size_t>(instanceIndex)];
    return true;
}

bool MeshInstancer::setInstanceTransform(int instanceIndex,
                                         const glm::mat4& transform) {
    if (instanceIndex < 0 ||
        instanceIndex >= static_cast<int>(_transforms.size()))
        return false;

    _transforms[static_cast<size_t>(instanceIndex)] = transform;
    if (_colors.size() != _transforms.size())
        _colors.assign(_transforms.size(), glm::vec4(1.0f));

    _updateWorldBounds(_transforms);
    _uploadInstanceData(_transforms, _colors);
    _useExternalTransforms = true;
    _instancePrims.clear();
    return true;
}

void MeshInstancer::_recordGeometry(Backend::RenderPassEncoder& pass,
                                    Backend::Buffer* transformBuffer,
                                    uint32_t instanceCount,
                                    bool includeTexCoord,
                                    bool includeSkinning,
                                    uint64_t transformOffset) const {
    if (!transformBuffer)
        throw std::runtime_error("RHI mesh draw is missing transforms");
    _bindGeometry(pass, includeTexCoord, includeSkinning);
    pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::InstanceTransform),
                         transformBuffer, transformOffset);
    pass.drawIndexed(static_cast<uint32_t>(_numIndices), instanceCount);
}

void MeshInstancer::_bindGeometry(Backend::RenderPassEncoder& pass,
                                  bool includeTexCoord, bool includeSkinning) const {
    Backend::Buffer* positionBuffer = nullptr;
    Backend::Buffer* texCoordBuffer = nullptr;
    Backend::Buffer* boneIndexBuffer = nullptr;
    Backend::Buffer* boneWeightBuffer = nullptr;
    for (const auto& binding : _vertexBufferBindings) {
        if (binding.attribute.location == RendererAttribute::Position) {
            positionBuffer = binding.buffer;
        } else if (binding.attribute.location == RendererAttribute::TexCoord)
            texCoordBuffer = binding.buffer;
        else if (binding.attribute.location == RendererAttribute::BoneIndices)
            boneIndexBuffer = binding.buffer;
        else if (binding.attribute.location == RendererAttribute::BoneWeights)
            boneWeightBuffer = binding.buffer;
    }
    if (!positionBuffer || !_indexBuffer)
        throw std::runtime_error("RHI mesh draw is missing geometry buffers");

    pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::Position),
                         positionBuffer);
    if (includeTexCoord) {
        if (!texCoordBuffer)
            throw std::runtime_error(
                "RHI alpha-mask draw is missing texture coordinates");
        pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::TexCoord),
                             texCoordBuffer);
    }
    if (includeSkinning) {
        if (!boneIndexBuffer || !boneWeightBuffer)
            throw std::runtime_error(
                "RHI skinned mask draw is missing bone vertex buffers");
        pass.setVertexBuffer(
            vertexBufferSlot(MeshVertexBufferSlot::BoneIndices),
            boneIndexBuffer);
        pass.setVertexBuffer(
            vertexBufferSlot(MeshVertexBufferSlot::BoneWeights),
            boneWeightBuffer);
    }
    pass.setIndexBuffer(_indexBuffer.get(), Backend::IndexFormat::Uint32);
}

void MeshInstancer::_drawInstances(Backend::RenderPassEncoder& pass,
                                   uint32_t indexCount, bool withColor,
                                   Backend::Buffer* labels, bool shadow) const {
    if (_culled && !shadow) {
        const size_t offset = size_t(_cullFirst) * sizeof(TileInstances::Attribute);
        pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::InstanceTransform),
                             _culled->poses.get(), size_t(_cullFirst) * sizeof(glm::mat4));
        pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::InstanceColor),
                             _culled->attributes.get(), offset);
        if (labels && !_tiles)
            pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::Normal),
                                 _culled->attributes.get(), offset + _cullCount * sizeof(glm::vec4));
        pass.drawIndexedIndirect(_culled->arguments.get(), _cullDraw * CulledInstances::DrawBytes);
        return;
    }
    if (_tiles) {
        size_t offset = _tileFirst;
        auto drawTile = [&](Backend::Buffer* transforms, size_t first, int count) {
            pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::InstanceTransform),
                                 transforms, first * sizeof(glm::mat4));
            pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::InstanceColor),
                                 _tiles->attributeBuffer.get(), offset * sizeof(TileInstances::Attribute));
            pass.drawIndexed(indexCount, uint32_t(count));
            offset += count;
        };
        if (!_runCount)
            drawTile(_tiles->poseBuffer.get(), _runFirst, _viewCount);
        for (size_t i = 0; i < _runCount; ++i) {
            const auto& run = _tiles->runs[_runFirst + i];
            drawTile(_transformVBO.get(), run.first, run.count);
        }
        return;
    }
    // Vertex offsets work on both RHIs, including OpenGL without baseInstance.
    auto draw = [&](int first, int count) {
        pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::InstanceTransform),
                             _transformVBO.get(), size_t(first) * sizeof(glm::mat4));
        if (withColor)
            pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::InstanceColor),
                                 _colorVBO.get(), size_t(first) * sizeof(glm::vec4));
        // Surface passes use face normals, leaving the normal slot for row IDs.
        if (labels)
            pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::Normal),
                                 labels, size_t(first) * sizeof(int32_t));
        pass.drawIndexed(indexCount, static_cast<uint32_t>(count));
    };
    _visitSelection(0, [&](int, int first, int count) { draw(first, count); });
}

void MeshInstancer::recordDraw(Backend::RenderPassEncoder& pass,
                               bool includeTexCoord,
                               bool includeSkinning) const {
    if (visibleCount() <= 0)
        return;
    _bindGeometry(pass, includeTexCoord, includeSkinning);
    _drawInstances(pass, static_cast<uint32_t>(_numIndices), includeTexCoord, nullptr, true);
}

void MeshInstancer::prepareWireframe() {
    if (_wireframeIndexBuffer || _wireframeTriangleIds.empty())
        return;
    if (_wireframeTriangleIds.size() % 3)
        throw std::invalid_argument("wireframe requires triangle-list indices");

    // Retain vertex streams so skinning and dynamic geometry use the same
    // positions. Deduplicate shared edges to avoid alpha overdraw.
    std::vector<std::pair<unsigned int, unsigned int>> edges;
    edges.reserve(_wireframeTriangleIds.size());
    for (size_t idx = 0; idx < _wireframeTriangleIds.size(); idx += 3) {
        for (size_t edge = 0; edge < 3; ++edge) {
            const auto a = _wireframeTriangleIds[idx + edge];
            const auto b = _wireframeTriangleIds[idx + (edge + 1) % 3];
            edges.emplace_back(std::min(a, b), std::max(a, b));
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    std::vector<unsigned int> edgeIds;
    edgeIds.reserve(edges.size() * 2);
    for (const auto& edge : edges) {
        edgeIds.push_back(edge.first);
        edgeIds.push_back(edge.second);
    }
    Backend::BufferDesc desc;
    desc.size = edgeIds.size() * sizeof(unsigned int);
    desc.usage = Backend::BufferUsage::Index;
    desc.label = "mesh_wireframe_edges";
    _wireframeIndexBuffer = _device->createBuffer(desc, edgeIds.data());
    std::vector<unsigned int>().swap(_wireframeTriangleIds);
}

void MeshInstancer::_recordForwardIndices(Backend::RenderPassEncoder& pass,
                                          bool wireframeEdges) const {
    auto* buffer =
        wireframeEdges ? _wireframeIndexBuffer.get() : _indexBuffer.get();
    if (!buffer)
        throw std::logic_error("forward index buffer was not prepared");
    pass.setIndexBuffer(buffer, Backend::IndexFormat::Uint32);
    _drawInstances(pass, static_cast<uint32_t>(buffer->getSize() / sizeof(unsigned int)),
                   true);
}

void MeshInstancer::recordForwardDraw(Backend::RenderPassEncoder& pass,
                                      bool wireframeEdges) const {
    if (_visibleCount <= 0)
        return;
    if (_vertexColors)
        pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::VertexColor),
                             _vertexColors.get());
    Backend::Buffer* position = nullptr;
    Backend::Buffer* normal = nullptr;
    for (const auto& binding : _vertexBufferBindings) {
        if (binding.attribute.location == RendererAttribute::Position)
            position = binding.buffer;
        else if (binding.attribute.location == RendererAttribute::Normal)
            normal = binding.buffer;
    }
    if (!position || !normal || !_transformVBO || !_colorVBO || !_indexBuffer)
        throw std::runtime_error("RHI forward draw is missing mesh buffers");
    pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::Position),
                         position);
    pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::Normal), normal);
    _recordForwardIndices(pass, wireframeEdges);
}

void MeshInstancer::recordSkinnedForwardDraw(Backend::RenderPassEncoder& pass,
                                             bool wireframeEdges) const {
    if (_visibleCount <= 0)
        return;
    if (_vertexColors)
        pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::VertexColor),
                             _vertexColors.get());
    Backend::Buffer* position = nullptr;
    Backend::Buffer* normal = nullptr;
    Backend::Buffer* boneIndices = nullptr;
    Backend::Buffer* boneWeights = nullptr;
    for (const auto& binding : _vertexBufferBindings) {
        switch (binding.attribute.location) {
        case RendererAttribute::Position: position = binding.buffer; break;
        case RendererAttribute::Normal: normal = binding.buffer; break;
        case RendererAttribute::BoneIndices: boneIndices = binding.buffer; break;
        case RendererAttribute::BoneWeights: boneWeights = binding.buffer; break;
        default: break;
        }
    }
    if (!position || !normal || !boneIndices || !boneWeights ||
        !_transformVBO || !_colorVBO || !_indexBuffer)
        throw std::runtime_error("RHI skinned forward draw is missing buffers");
    pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::Position), position);
    pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::Normal), normal);
    pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::BoneIndices),
                         boneIndices);
    pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::BoneWeights),
                         boneWeights);
    _recordForwardIndices(pass, wireframeEdges);
}

void MeshInstancer::recordMaterialDraw(Backend::RenderPassEncoder& pass,
                                       bool requireTexCoord,
                                       bool requireTangent,
                                       bool includeSkinning,
                                       bool wireframeEdges) const {
    if (_visibleCount <= 0)
        return;
    if (_vertexColors)
        pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::VertexColor),
                             _vertexColors.get());
    Backend::Buffer* position = nullptr;
    Backend::Buffer* normal = nullptr;
    Backend::Buffer* texCoord = nullptr;
    Backend::Buffer* tangent = nullptr;
    Backend::Buffer* boneIndices = nullptr;
    Backend::Buffer* boneWeights = nullptr;
    for (const auto& binding : _vertexBufferBindings) {
        switch (binding.attribute.location) {
        case RendererAttribute::Position:
            position = binding.buffer;
            break;
        case RendererAttribute::Normal:
            normal = binding.buffer;
            break;
        case RendererAttribute::TexCoord:
            texCoord = binding.buffer;
            break;
        case RendererAttribute::Tangent:
            tangent = binding.buffer;
            break;
        case RendererAttribute::BoneIndices:
            boneIndices = binding.buffer;
            break;
        case RendererAttribute::BoneWeights:
            boneWeights = binding.buffer;
            break;
        default:
            break;
        }
    }
    if (!position || !normal || !_transformVBO || !_colorVBO || !_indexBuffer)
        throw std::runtime_error(
            "RHI material draw is missing common mesh buffers");
    if (requireTexCoord && !texCoord)
        throw std::runtime_error(
            "RHI textured material draw is missing texture coordinates");
    if (requireTangent && !tangent)
        throw std::runtime_error(
            "RHI normal-mapped material draw is missing tangents");
    if (includeSkinning && (!boneIndices || !boneWeights))
        throw std::runtime_error(
            "RHI skinned material draw is missing bone vertex buffers");

    pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::Position),
                         position);
    pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::Normal), normal);
    if (texCoord)
        pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::TexCoord),
                             texCoord);
    if (tangent)
        pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::Tangent),
                             tangent);
    if (includeSkinning) {
        pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::BoneIndices),
                             boneIndices);
        pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::BoneWeights),
                             boneWeights);
    }
    _recordForwardIndices(pass, wireframeEdges);
}

void MeshInstancer::recordSkinnedMaterialDraw(Backend::RenderPassEncoder& pass,
                                              bool requireTangent,
                                              bool wireframeEdges) const {
    recordMaterialDraw(pass, true, requireTangent, true, wireframeEdges);
}

MeshInstancer::PickInstances
MeshInstancer::preparePickInstances(bool pickableOnly) const {
    const auto& instanceTransforms = transforms();
    const auto& instanceColors = colors();
    PickInstances result;
    if (!_hasVisibleOwnerPrim())
        return result;
    if (pickableOnly && _transformSource == TransformSource::ExternalBuffer) {
        const bool pickable =
            _sceneInstances
                ? std::any_of(_sceneInstances->pickable.begin(),
                              _sceneInstances->pickable.end(),
                              [](uint8_t value) { return value != 0; })
                : _prims.empty() ||
                      std::any_of(
                          _prims.begin(), _prims.end(), [](const auto* prim) {
                              if (!prim || !prim->isActiveInHierarchy() ||
                                  !prim->isVisibleInHierarchy())
                                  return false;
                              auto selection = prim->getSelectionComponent();
                              return !selection || selection->isPickable();
                          });
        if (!pickable)
            return result;
    }
    result.count = _usesGpuExternalTransforms
                       ? static_cast<uint32_t>(_visibleCount)
                       : static_cast<uint32_t>(instanceTransforms.size());
    if (result.count == 0)
        return result;

    // Picking uses original instance order, independent of frustum compaction.
    Backend::BufferDesc desc;
    desc.usage = Backend::BufferUsage::Vertex | Backend::BufferUsage::CopyDst;
    if (!_usesGpuExternalTransforms) {
        desc.size = result.count * sizeof(glm::mat4);
        desc.label = "pick_transforms";
        result.transforms = _device->createBuffer(desc);
        result.transforms->setData(instanceTransforms.data(), desc.size);
    }
    std::vector<float> opacity(result.count, 1.0f);
    for (uint32_t i = 0; i < result.count; ++i) {
        if (i < instanceColors.size())
            opacity[i] = instanceColors[i].a;
        if (pickableOnly && usesSceneData() && !_sceneInstances->pickable[i])
            opacity[i] = -1.0f;
        Scene::Prim* prim = i < _instancePrims.size() ? _instancePrims[i]
                                                    : nullptr;
        if (pickableOnly && prim) {
            auto selection = prim->getSelectionComponent();
            if (selection && !selection->isPickable())
                opacity[i] = -1.0f;
        }
    }
    desc.size = opacity.size() * sizeof(float);
    desc.label = "pick_opacity";
    result.opacity = _device->createBuffer(desc);
    result.opacity->setData(opacity.data(), desc.size);
    return result;
}

void MeshInstancer::recordPickDraw(Backend::RenderPassEncoder& pass,
                                   const PickInstances& instances,
                                   bool textured) const {
    pass.setVertexBuffer(vertexBufferSlot(MeshVertexBufferSlot::InstanceColor),
                         instances.opacity.get());
    _recordGeometry(pass, instances.transforms ? instances.transforms.get()
                                               : _transformVBO.get(),
                    instances.count, textured, _hasSkinning);
}

void MeshInstancer::recordSurfaceDraw(Backend::RenderPassEncoder& pass, bool textured,
                                       Backend::Buffer* labels) const {
    _bindGeometry(pass, textured, _hasSkinning);
    _drawInstances(pass, static_cast<uint32_t>(_numIndices), true, labels);
}

Scene::RenderInstanceId MeshInstancer::sceneInstanceId(int instanceIndex) const {
    if (_transformSource != TransformSource::SceneGraph || !usesSceneData() ||
        instanceIndex < 0 ||
        static_cast<size_t>(instanceIndex) >= _sceneInstances->ids.size())
        return Scene::InvalidRenderInstance;
    return _sceneInstances->ids[static_cast<size_t>(instanceIndex)];
}

RayPickResult MeshInstancer::pickInstance(int instanceIndex) const {
    RayPickResult result;
    result.hit = true;
    result.sceneInstanceId = sceneInstanceId(instanceIndex);
    result.instanceIndex = instanceIndex;
    result.transformSource = _transformSource;
    const size_t i = static_cast<size_t>(instanceIndex);
    if (_transformSource == TransformSource::SceneGraph &&
        i < _instancePrims.size())
        result.prim = _instancePrims[i];
    if (i < _worldBounds.size())
        result.bounds = _worldBounds[i];
    return result;
}

Geometry::AABB MeshInstancer::selectionLocalBounds() const {
    if (!_hasSkinning)
        return _localBounds;
    if (_skinBounds.empty() || _skinBounds.size() > _boneMatrices.size() + 1)
        return Geometry::AABB::empty();

    // Geometry updates replace the bind positions, so only the updated
    // whole-mesh box is safe for each influence in that case.
    auto bounds = Geometry::AABB::empty();
    for (size_t i = 0; i < _skinBounds.size(); ++i) {
        if (!_skinBounds[i].isValid())
            continue;
        const auto& box = _hasGeometryUpdates ? _localBounds : _skinBounds[i];
        bounds.expand(i == 0 ? box : Geometry::transformAABB(box, _boneMatrices[i - 1]));
    }
    return bounds;
}

void MeshInstancer::recordInstanceMask(Backend::RenderPassEncoder& pass,
                                       int instanceIndex, bool includeTexCoord,
                                       bool includeSkinning) {
    if (_usesGpuExternalTransforms) {
        if (instanceIndex >= 0 && instanceIndex < _visibleCount)
            _recordGeometry(pass, _transformVBO.get(), 1, includeTexCoord,
                            includeSkinning, sizeof(glm::mat4) * instanceIndex);
        return;
    }
    if (instanceIndex < 0 ||
        instanceIndex >= static_cast<int>(transforms().size()))
        return;
    _uploadOverrideTransform(transforms()[static_cast<size_t>(instanceIndex)]);
    _recordGeometry(pass, _overrideTransformVBO.get(), 1, includeTexCoord,
                    includeSkinning);
}

} // namespace KE
