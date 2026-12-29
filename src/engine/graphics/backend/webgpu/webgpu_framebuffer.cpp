#include "webgpu_device.hpp"

#ifdef KANGENGINE_USE_WEBGPU
#include "engine/graphics/backend/base/shader_preprocessor.hpp"
#include "utils/asset_path.hpp"
#include <algorithm>
#include <cmath>
#include <map>

namespace KE::Backend {

// Compatibility resource owner: all rendering still uses explicit RHI passes.
class WebGPUFramebuffer final : public Framebuffer {
  public:
    WebGPUFramebuffer(WebGPUDevice& device, FramebufferDesc desc)
        : _device(device), _desc(desc) {
        if (desc.msaaSamples > 1)
            throw std::invalid_argument("WebGPU framebuffer MSAA uses explicit "
                                        "RHI resolve attachments");
        resize(desc.width, desc.height);
    }
    void bind() override {
        throw std::logic_error(
            "WebGPU framebuffers require explicit render passes");
    }
    void unbind() override {
        throw std::logic_error(
            "WebGPU framebuffers require explicit render passes");
    }
    void resolve() override {}
    Texture* getColorTexture() override { return _color.get(); }
    Texture* getDepthTexture() override {
        return _desc.stencil ? nullptr : _depth.get();
    }
    Texture* getStencilTexture() override {
        return _desc.stencil ? _depth.get() : nullptr;
    }
    Texture* getDepthStencilTexture() override {
        return _desc.stencil ? _depth.get() : nullptr;
    }

    void resize(int width, int height) override {
        if (width <= 0 || height <= 0)
            throw std::invalid_argument(
                "framebuffer dimensions must be positive");
        _copyGroup.reset();
        _colorView.reset();
        _desc.width = width;
        _desc.height = height;
        TextureResourceDesc desc;
        desc.extent = {static_cast<uint32_t>(width),
                       static_cast<uint32_t>(height), 1};
        desc.usage = TextureUsage::RenderAttachment |
                     TextureUsage::TextureBinding | TextureUsage::CopySrc;
        if (!_desc.depthOnly) {
            desc.format = _desc.colorFormat == FramebufferColorFormat::RGBA16F
                              ? TextureFormat::RGBA16Float
                              : TextureFormat::RGBA8Unorm;
            _color = _device.createTexture(desc);
            _colorView = _device.createTextureView(_color.get());
        }
        desc.format = _desc.stencil ? TextureFormat::Depth24Stencil8
                                    : TextureFormat::Depth32Float;
        desc.usage =
            TextureUsage::RenderAttachment | TextureUsage::TextureBinding;
        _depth = _device.createTexture(desc);
    }

    void blitToScreen(int, int) override {
        if (auto* view = _device.acquireSurfaceView())
            copyTo(view);
    }

    std::vector<uint8_t> readColorPixels(bool flipY, bool withAlpha = false) override {
        std::vector<uint8_t> result(size_t(_desc.width) * _desc.height *
                                    colorChannels(withAlpha));
        readColorPixelsInto(result.data(), result.size(), flipY, withAlpha);
        return result;
    }

    void readColorChunk(const ColorReadback& readback) override {
        if (_desc.colorFormat != FramebufferColorFormat::RGBA16F)
            return _device.readColorBytes(_color.get(), readback);

        const auto image = _device.readTexture(_colorView.get());
        const uint32_t channels = colorChannels(readback.withAlpha);
        auto* result = readback.pixels +
                       readback.imageIdx * image.width * image.height * channels;
        if (image.componentCount < channels)
            throw std::logic_error("Framebuffer has too few color channels");
        for (uint32_t y = 0; y < image.height; ++y) {
            // Preserve the existing API: flipY=true returns a top-down image.
            const auto sourceY = readback.flipY ? y : image.height - 1 - y;
            for (uint32_t x = 0; x < image.width; ++x)
                for (uint32_t c = 0; c < channels; ++c)
                    result[(size_t(y) * image.width + x) * channels + c] =
                        static_cast<uint8_t>(std::lround(
                            std::clamp(
                                image.values[(size_t(sourceY) * image.width +
                                              x) *
                                                 image.componentCount +
                                             c],
                                0.0f, 1.0f) *
                            255));
        }
    }

    std::vector<uint8_t> readColorPixelsResized(int width, int height,
                                                bool flipY) override {
        if (width == _desc.width && height == _desc.height)
            return readColorPixels(flipY);
        WebGPUFramebuffer target(_device, {width, height});
        copyTo(target._colorView.get());
        return target.readColorPixels(flipY);
    }

  private:
    void copyTo(TextureView* destination) {
        if (!_colorView)
            throw std::logic_error(
                "depth-only framebuffer cannot present color");
        if (!_copyLayout) {
            BindGroupLayoutDesc desc;
            desc.entries = {
                {0, BindingType::SampledTexture,
                 ShaderStageVisibility::Fragment},
                {1, BindingType::Sampler, ShaderStageVisibility::Fragment}};
            _copyGroupLayout = _device.createBindGroupLayout(desc);
            _copyLayout = _device.createPipelineLayout(
                {{_copyGroupLayout.get()}, "framebuffer_copy"});
            SamplerDesc sampler;
            sampler.wrapU = sampler.wrapV = TextureWrap::ClampToEdge;
            _sampler = _device.createSampler(sampler);
        }
        if (!_copyGroup) {
            BindGroupDesc desc;
            desc.layout = _copyGroupLayout.get();
            desc.entries = {{0, nullptr, 0, 0, _colorView.get()},
                            {1, nullptr, 0, 0, nullptr, _sampler.get()}};
            _copyGroup = _device.createBindGroup(desc);
        }
        const auto format = destination->getDesc().format;
        auto& pipeline = _copyPipelines[format];
        if (!pipeline) {
            GraphicsPipelineDesc desc;
            desc.pipelineLayout = _copyLayout.get();
            const std::string copyShader = loadShaderSource(
                KE::getAssetPath("shaders/rhi/webgpu/framebuffer_copy.wgsl"));
            desc.shader.stages = {{copyShader, ShaderType::Vertex, "vs"},
                                  {copyShader, ShaderType::Fragment, "fs"}};
            desc.primitive.cullMode = CullMode::None;
            desc.colorTargets = {{format}};
            pipeline = _device.createGraphicsPipeline(desc);
        }
        RenderPassDesc desc;
        desc.colorAttachments = {
            {destination, nullptr, LoadOp::Clear, StoreOp::Store}};
        auto target = _device.createRenderTarget(desc);
        auto encoder = _device.createCommandEncoder();
        auto pass = encoder->beginRenderPass(target.get());
        pass->setPipeline(pipeline.get());
        pass->setBindGroup(0, _copyGroup.get());
        pass->draw(3);
        pass->end();
        auto commands = encoder->finish();
        _device.submit(*commands);
    }
    WebGPUDevice& _device;
    FramebufferDesc _desc;
    std::unique_ptr<Texture> _color, _depth;
    std::unique_ptr<TextureView> _colorView;
    std::unique_ptr<BindGroupLayout> _copyGroupLayout;
    std::unique_ptr<PipelineLayout> _copyLayout;
    std::unique_ptr<Sampler> _sampler;
    std::map<TextureFormat, std::unique_ptr<GraphicsPipeline>> _copyPipelines;
    std::unique_ptr<BindGroup> _copyGroup;
};

std::unique_ptr<Framebuffer>
WebGPUDevice::createFramebuffer(const FramebufferDesc& desc) {
    return std::make_unique<WebGPUFramebuffer>(*this, desc);
}
} // namespace KE::Backend
#endif
