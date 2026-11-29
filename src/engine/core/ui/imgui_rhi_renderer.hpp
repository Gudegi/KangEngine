#pragma once

#include "engine/graphics/renderer/shader_library.hpp"
#include <imgui.h>
#include <array>
#include <map>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace KE {

// Consumes ImGui draw data through the same RHI on every graphics backend.
class ImGuiRhiRenderer {
  public:
    explicit ImGuiRhiRenderer(Backend::GraphicsDevice& device);
    ~ImGuiRhiRenderer();
    // Access the renderer attached to the current ImGui context.
    static ImGuiRhiRenderer& current();
    void newFrame();
    void invalidateFontAtlas() { _fontDirty = true; }
    // IDs and borrowed textures are valid for the current UI frame only.
    ImTextureID textureId(Backend::Texture* texture);
    // An explicit target supports offscreen UI composition and validation.
    void render(ImDrawData* data, Backend::RenderTarget* target = nullptr);

  private:
    struct Image {
        bool depth = false;
        std::unique_ptr<Backend::TextureView> view;
        std::unique_ptr<Backend::BindGroup> group;
    };
    Backend::GraphicsPipeline* pipeline(Backend::RenderTarget& target,
                                        bool depth);
    Image createImage(Backend::Texture* texture);
    void uploadFontAtlas();

    Backend::GraphicsDevice& _device;
    ShaderLibrary _shaders;
    std::unique_ptr<Backend::BindGroupLayout> _frameLayout;
    std::array<std::unique_ptr<Backend::BindGroupLayout>, 2> _imageLayouts;
    std::array<std::unique_ptr<Backend::PipelineLayout>, 2> _layouts;
    std::unique_ptr<Backend::Buffer> _params;
    std::unique_ptr<Backend::BindGroup> _frameGroup;
    std::unique_ptr<Backend::Sampler> _sampler;
    std::unique_ptr<Backend::Texture> _font;
    Image _fontImage;
    ImTextureID _fontTextureId = 0;
    std::unique_ptr<Backend::Buffer> _vertexBuffer;
    std::unique_ptr<Backend::Buffer> _indexBuffer;
    std::vector<ImDrawVert> _vertices;
    std::vector<uint8_t> _indexData;
    std::map<std::tuple<Backend::TextureFormat, uint32_t, bool>,
             std::unique_ptr<Backend::GraphicsPipeline>>
        _pipelines;
    std::unordered_map<Backend::Texture*, ImTextureID> _textureIds;
    std::unordered_map<ImTextureID, Image> _images;
    ImTextureID _nextTextureId = 1;
    bool _fontDirty = true;
};
} // namespace KE
