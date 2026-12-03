#pragma once

#include "engine/graphics/renderer/mesh_instancer.hpp"

namespace KE {
// Pack bone IDs and weights to stay within eight vertex-buffer slots.
struct SkinningVertex {
    glm::ivec4 boneIds;
    glm::vec4 weights;
};

inline void setInterleavedSkinningLayout(Backend::GraphicsPipelineDesc& desc) {
    auto& layout = desc.vertexBuffers.at(
        vertexBufferSlot(MeshVertexBufferSlot::BoneIndices));
    layout.arrayStride = sizeof(SkinningVertex);
    layout.attributes = {
        {Backend::VertexFormat::Sint32x4, offsetof(SkinningVertex, boneIds),
         RendererAttribute::BoneIndices},
        {Backend::VertexFormat::Float32x4, offsetof(SkinningVertex, weights),
         RendererAttribute::BoneWeights}};
    desc.vertexBuffers.at(
        vertexBufferSlot(MeshVertexBufferSlot::BoneWeights)) = {};
}

} // namespace KE
