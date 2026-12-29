#pragma once

#include "engine/graphics/renderer/raster_pipeline_library.hpp"
#include "engine/graphics/renderer/render_pass_base.hpp"
#include "engine/scene/render/render_material_data.hpp"

#include <array>
#include <glm/vec4.hpp>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

namespace KE {

class MeshInstancer;
class PhongMaterial;
class PBRMaterial;
class ShaderLibrary;
struct BackgroundSettings;

// Owns forward descriptors, immutable pipeline variants, shared material
// resources, preparation caches, and read-only draw recording. Rasterizer only
// supplies the visible opaque/transparent draw lists and submits commands.
class ForwardPass : public RenderPassBase {
  public:
    ForwardPass() : RenderPassBase("ForwardPass") {}
    void initializeResources(Backend::Buffer* cameraBuffer,
                             Backend::Buffer* lightBuffer,
                             Backend::Buffer* shadowBuffer,
                             Backend::BindGroupLayout* shadowSamplingLayout,
                             ShaderLibrary& shaderLibrary);
    void initializeTileFrame(Backend::Buffer* cameras, Backend::Buffer* lights,
                             Backend::Buffer* shadows);
    void setBackgroundSettings(const BackgroundSettings& settings);
    Backend::BindGroupLayout* frameLayout() const { return _groupLayouts[0]; }
    Backend::BindGroup* frameBindGroup(bool tiled = false) const {
        return tiled ? _tileFrame : _frameBindGroup;
    }
    Backend::Texture* whiteTexture() const { return _whiteTexture; }
    enum class DrawKind {
        Forward,
        Material,
        SkinnedForward,
        SkinnedMaterial,
    };
    struct PreparedDraw {
        MeshInstancer* instancer = nullptr;
        Backend::GraphicsPipeline* pipeline = nullptr;
        Backend::BindGroup* skinBindGroup = nullptr;
        Backend::BindGroup* materialBindGroup = nullptr;
        DrawKind kind = DrawKind::Forward;
        bool normalMapped = false;
    };
    struct PreparedDraws {
        std::vector<PreparedDraw> draws;
        Backend::BindGroup* frame = nullptr;
    };

    Backend::BindGroupLayout*
    createBindGroupLayout(const Backend::BindGroupLayoutDesc& desc);
    Backend::PipelineLayout*
    createPipelineLayout(const Backend::PipelineLayoutDesc& desc);
    Backend::BindGroup* createBindGroup(const Backend::BindGroupDesc& desc);
    Backend::Buffer* createBuffer(const Backend::BufferDesc& desc);
    Backend::Sampler* createSampler(const Backend::SamplerDesc& desc);
    Backend::Texture*
    createTexture(const Backend::TextureResourceDesc& desc,
                  const Backend::TextureInitialData* initialData = nullptr);
    void registerPipeline(RasterPipelineKey key,
                          const Backend::GraphicsPipelineDesc& desc);
    Backend::GraphicsPipeline*
    pipelineFor(const MeshInstancer& inst, bool transparent,
                const Scene::RenderMaterialData& input,
                bool wireframeEdges, bool captureAlpha, bool tiled,
                         const Backend::RenderTarget& target);
    void configureMaterialBindings(
        Backend::BindGroupLayout* texturedColorLayout,
        Backend::BindGroupLayout* phongLayout,
        Backend::BindGroupLayout* pbrLayout, Backend::Sampler* sampler,
        Backend::Texture* whiteTexture, Backend::Texture* normalTexture);
    Backend::BindGroup*
    updatePhongMaterial(PhongMaterial& material, const MeshInstancer& inst,
                        const Scene::RenderMaterialData& input);
    Backend::BindGroup*
    updatePbrMaterial(PBRMaterial& material, const MeshInstancer& inst,
                      const Scene::RenderMaterialData& input);
    Backend::BindGroup* updateTexturedColorMaterial(const MeshInstancer& inst);
    Backend::BindGroup*
    updateUnlitMaterial(const MeshInstancer& inst,
                        const Scene::RenderMaterialData& input);
    const PreparedDraws& prepare(const std::vector<MeshInstancer*>& drawables,
                          bool transparent, bool wireframeEdges, bool captureAlpha,
                          bool tiled, const Backend::RenderTarget& target);
    // Drop cached bindings before a batch's material or textures are destroyed.
    void releaseBatch(const MeshInstancer& inst);
    void record(Backend::RenderPassEncoder& pass, const PreparedDraws& prepared,
                Backend::BindGroup* shadowBindGroup) const;

  private:
    struct UnlitResources {
        struct alignas(16) Params {
            glm::vec4 baseColor{1.0f};
            // x: alpha mode, y: cutoff, z: separate red-channel opacity.
            glm::vec4 alpha{0.0f};
        } values;
        std::unique_ptr<Backend::Buffer> params;
        std::array<std::unique_ptr<Backend::TextureView>, 2> views;
        std::unique_ptr<Backend::BindGroup> bindGroup;
        std::array<uint64_t, 2> textureIds{};
    };
    struct TexturedColorResources {
        std::unique_ptr<Backend::Buffer> params;
        std::array<std::unique_ptr<Backend::TextureView>, 2> views;
        std::unique_ptr<Backend::BindGroup> bindGroup;
        std::array<uint64_t, 2> textureIds{};
    };
    struct PhongResources {
        std::unique_ptr<Backend::Buffer> params;
        std::array<std::unique_ptr<Backend::TextureView>, 4> views;
        std::unique_ptr<Backend::BindGroup> bindGroup;
        std::array<uint64_t, 4> textureIds{};
    };
    struct PbrResources {
        std::unique_ptr<Backend::Buffer> params;
        std::array<std::unique_ptr<Backend::TextureView>, 9> views;
        std::unique_ptr<Backend::BindGroup> bindGroup;
        std::array<uint64_t, 9> textureIds{};
    };

    Backend::BindGroupLayout* _texturedColorLayout = nullptr;
    Backend::BindGroupLayout* _phongLayout = nullptr;
    Backend::BindGroupLayout* _pbrLayout = nullptr;
    Backend::Sampler* _materialSampler = nullptr;
    Backend::Texture* _whiteTexture = nullptr;
    Backend::Texture* _normalTexture = nullptr;
    std::array<Backend::BindGroupLayout*, 3> _groupLayouts{};
    Backend::PipelineLayout* _forwardPipelineLayout = nullptr;
    Backend::BindGroup* _frameBindGroup = nullptr;
    Backend::BindGroup* _tileFrame = nullptr;
    PreparedDraws _prepared;
    Backend::BindGroupLayout* _skinGroupLayout = nullptr;
    Backend::PipelineLayout* _skinPipelineLayout = nullptr;
    Backend::BindGroupLayout* _unlitGroupLayout = nullptr;
    std::array<Backend::PipelineLayout*, 2> _unlitPipelineLayouts{};
    Backend::BindGroupLayout* _texturedColorGroupLayout = nullptr;
    std::array<Backend::PipelineLayout*, 2>
        _texturedColorPipelineLayouts{};
    Backend::BindGroupLayout* _groundGroupLayout = nullptr;
    Backend::PipelineLayout* _groundPipelineLayout = nullptr;
    Backend::Buffer* _groundParamsBuffer = nullptr;
    Backend::BindGroup* _groundBindGroup = nullptr;
    Backend::BindGroupLayout* _phongMaterialGroupLayout = nullptr;
    Backend::PipelineLayout* _phongPipelineLayout = nullptr;
    Backend::BindGroupLayout* _pbrMaterialGroupLayout = nullptr;
    Backend::PipelineLayout* _pbrPipelineLayout = nullptr;
    std::array<Backend::PipelineLayout*, 2> _skinnedMaterialPipelineLayouts{};
    std::vector<std::unique_ptr<Backend::BindGroupLayout>> _bindGroupLayouts;
    std::vector<std::unique_ptr<Backend::PipelineLayout>> _pipelineLayouts;
    std::vector<std::unique_ptr<Backend::BindGroup>> _bindGroups;
    std::vector<std::unique_ptr<Backend::Buffer>> _buffers;
    std::vector<std::unique_ptr<Backend::Sampler>> _samplers;
    std::vector<std::unique_ptr<Backend::Texture>> _textures;
    RasterPipelineLibrary _pipelines;
    std::map<RasterPipelineKey, Backend::GraphicsPipelineDesc> _pipelineDescs;
    std::optional<RasterPassSignature> _passSignature;
    ShaderLibrary* _shaderLibrary = nullptr;
    uint64_t _shaderGeneration = 0;
    bool _useGroundPbr = false;
    // Per-batch alpha settings can differ even when the material is shared.
    std::unordered_map<const MeshInstancer*, UnlitResources> _unlitResources;
    std::unordered_map<const MeshInstancer*, TexturedColorResources>
        _texturedColorResources;
    std::unordered_map<const PhongMaterial*, PhongResources> _phongResources;
    std::unordered_map<const PBRMaterial*, PbrResources> _pbrResources;
    // A batch keeps its bone buffer until releaseBatch().
    std::unordered_map<const MeshInstancer*, std::unique_ptr<Backend::BindGroup>>
        _skinBindGroups;
};

} // namespace KE
