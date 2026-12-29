#pragma once

#include "engine/graphics/backend/base/graphics_device.hpp"
#include "geometry/bounds.hpp"
#include <optional>

namespace KE {

class MeshInstancer;
class ShaderLibrary;
struct TileInstances;

// One set of streams per view, shared by the surface and forward passes.
struct CulledInstances {
    std::unique_ptr<Backend::Buffer> poses, attributes, arguments;
    static constexpr size_t DrawBytes = 5 * sizeof(uint32_t);
};

class FrustumCullingPass {
  public:
    // Auto uses compute for GPU-owned transforms. Host poses already have CPU bounds.
    std::optional<bool> enabled;
    bool initialized() const { return _pipeline != nullptr; }
    void endTiles() { _tileInputsReady = false; }

    // One submission per view or tile group. Empty groups skip GPU work.
    class Batch {
      public:
        Batch(FrustumCullingPass& owner, Backend::GraphicsDevice& device,
              ShaderLibrary& shaders, const Geometry::Frustum* planes, int rows = 1)
            : _owner(owner), _device(device), _shaders(shaders), _planes(planes), _rows(rows) {
            owner._draws.clear();
            owner._candidates.clear();
            if (!owner._tileInputsReady)
                owner._sources.clear();
        }
        bool select(MeshInstancer& mesh, const int32_t* labels = nullptr,
                    TileInstances* tiles = nullptr, const int* envIds = nullptr,
                    bool keepCasters = false);
        void submit();

      private:
        FrustumCullingPass& _owner;
        Backend::GraphicsDevice& _device;
        ShaderLibrary& _shaders;
        const Geometry::Frustum* _planes;
        int _rows;
        size_t _inputCount = 0;
        size_t _outputCount = 0;
        bool _tiled = false;
    };

  private:
    void initialize(Backend::GraphicsDevice& device, ShaderLibrary& shaders);
    void reserve(Backend::GraphicsDevice& device, size_t inputs, size_t outputs);
    struct Draw {
        glm::vec4 center, extent;
        glm::uvec4 params;
        glm::uvec4 offsets;
    };
    std::unique_ptr<Backend::BindGroupLayout> _bindings;
    std::unique_ptr<Backend::PipelineLayout> _layout;
    std::unique_ptr<Backend::ComputePipeline> _pipeline;
    std::unique_ptr<Backend::Buffer> _frusta, _poses, _colors, _rows, _commands;
    CulledInstances _output;
    std::unique_ptr<Backend::BindGroup> _group;
    uint64_t _bindingVersion = 0;
    bool _direct = false;
    // Tile strips select different rows of the same immutable camera batch.
    bool _tileInputsReady = false;
    std::vector<MeshInstancer*> _sources;
    std::vector<Draw> _draws;
    std::vector<glm::uvec4> _candidates;
};

} // namespace KE
