#ifndef _WEBGPU_DEVICE_HPP_
#define _WEBGPU_DEVICE_HPP_

#include "../base/graphics_device.hpp"

struct GLFWwindow;
#ifdef __EMSCRIPTEN__
namespace wgpu {
class Instance;
class Adapter;
class Device;
class Surface;
} // namespace wgpu
#endif

namespace KE {
namespace Backend {

// Owns Dawn device/queue and an optional native surface behind the common RHI.
class WebGPUDevice : public GraphicsDevice {
  private:
    friend class WebGPUFramebuffer;
    void readColorBytes(Texture* source, const ColorReadback& readback);
    struct Impl;
    std::unique_ptr<Impl> _impl;
    bool _validationEnabled = false;
    void generateMipmaps(Texture* texture);

  public:
    WebGPUDevice();
    ~WebGPUDevice() override;

    void initialize() override;
    // The no-API GLFW window must outlive this device and its surface.
    void initialize(GLFWwindow* window) override;
#ifdef __EMSCRIPTEN__
    // The browser host requests the device asynchronously and owns error
    // handling.
    void initializeCanvas(wgpu::Instance instance, wgpu::Adapter adapter,
                          wgpu::Device device, wgpu::Surface surface,
                          const std::string& selector);
#endif
    void shutdown() override;
    BackendType getBackendType() const override { return BackendType::WebGPU; }
#if defined(KANGENGINE_USE_CUDA) && defined(KANGENGINE_USE_WEBGPU) && defined(__linux__)
    bool supportsCudaImageBatch() const override;
    std::unique_ptr<CudaImageOutput> createCudaImageOutput(int deviceId) override;
    bool canMapCudaBuffers(int deviceId, const std::vector<size_t>& sizes) const override;
    bool mapCudaBuffers(const std::vector<Buffer*>& buffers,
                        std::vector<Sim::GpuArrayView>& views, int deviceId,
                        uint64_t streamHandle) override;
    void unmapCudaBuffers(const std::vector<Buffer*>& buffers, int deviceId,
                          uint64_t streamHandle) override;
#endif
    bool supportsCompute() const override;
    void setValidationEnabled(bool enabled) override;
    bool isValidationEnabled() const override { return _validationEnabled; }
    bool renderTargetTopDown() const override { return true; }
    std::unique_ptr<ComputePipeline>
    createComputePipeline(const ComputePipelineDesc& desc) override;
    std::vector<uint8_t> readBuffer(Buffer* buffer, size_t size,
                                    size_t offset = 0) override;
    // Acquire at most once per frame, immediately before drawing to the screen.
    // Borrowed until endFrame; null when presentation is unavailable.
    TextureView* acquireSurfaceView();
    // Null until acquireSurfaceView() succeeds in the current frame.
    TextureView* currentSurfaceView() const;
    std::string adapterName() const;

    void beginFrame() override;
    void endFrame() override;
    void abortFrame() noexcept override;
    bool setVSync(bool enabled) override;
    void clear(float r, float g, float b, float a) override;
    void setViewport(int x, int y, int width, int height) override;
    void drawIndexed(size_t indexCount) override;
    void drawLines(size_t vertexCount) override;
    void drawPoints(size_t vertexCount) override;
    void drawIndexedInstanced(size_t indexCount, size_t instanceCount) override;
    void checkError() override;

    void setDepthTest(bool enable) override;
    void setDepthWrite(bool enable) override;
    void setColorWrite(bool enable) override;
    void setBlend(bool enable) override;
    void setBlendFunc(BlendFactor src, BlendFactor dst) override;
    void setStencilTest(bool enable) override;
    void setStencilFunc(StencilFunc func, int ref, uint32_t mask) override;
    void setStencilOp(StencilOp stencilFail, StencilOp depthFail,
                      StencilOp depthPass) override;
    void setStencilWriteMask(uint32_t mask) override;
    void setPolygonMode(PolygonMode mode) override;
    void setLineWidth(float width) override;
    void setCullFace(bool enable) override;
    void setCullFaceMode(CullFaceMode mode) override;
    void setClearColor(float r, float g, float b, float a) override;

    std::unique_ptr<Buffer> createBuffer(const BufferDesc& desc,
                                         const void* data = nullptr) override;
    void bindUniformBuffer(Buffer* buffer, int slot) override;
    std::unique_ptr<Texture> createTexture(const TextureDesc& desc) override;
    void uploadTextureRows(Texture* texture, const TextureDesc& image,
                           int first, int count) override;
    std::unique_ptr<Texture> createTexture(const TextureDesc& desc,
                                           const SamplerDesc& sampler) override;
    std::unique_ptr<Texture>
    createTexture(const TextureResourceDesc& desc,
                  const TextureInitialData* initialData = nullptr) override;
    std::unique_ptr<TextureView>
    createTextureView(Texture* texture,
                      const TextureViewDesc& desc = {}) override;
    std::unique_ptr<Sampler>
    createSampler(const SamplerDesc& desc = {}) override;
    std::unique_ptr<RenderTarget>
    createRenderTarget(const RenderPassDesc& desc) override;
    std::unique_ptr<RenderTarget>
    createPresentationTarget(LoadOp loadOp = LoadOp::Load,
                             ClearColor clearValue = {}) override;
    std::unique_ptr<GraphicsPipeline>
    createGraphicsPipeline(const GraphicsPipelineDesc& desc) override;
    std::unique_ptr<BindGroupLayout>
    createBindGroupLayout(const BindGroupLayoutDesc& desc) override;
    std::unique_ptr<PipelineLayout>
    createPipelineLayout(const PipelineLayoutDesc& desc) override;
    std::unique_ptr<BindGroup>
    createBindGroup(const BindGroupDesc& desc) override;
    TextureReadback readTexture(TextureView* view) override;
    std::unique_ptr<PixelReadback>
    requestPixelReadback(TextureView* view) override;
    bool supportsImageReadback() const override;
    std::unique_ptr<ImageReadback> createImageReadback() override;
    std::unique_ptr<CommandEncoder> createCommandEncoder() override;
    void submit(CommandBuffer& commandBuffer) override;

    std::unique_ptr<Texture> createTexture(const std::string path,
                                           bool flip = false) override;
    std::unique_ptr<Texture> createTexture(const std::string path, bool flip,
                                           const SamplerDesc& sampler,
                                           bool srgb = false) override;
    std::unique_ptr<Texture> createTexture(const std::string path, bool flip,
                                           float warpParam,
                                           float minFilferParam,
                                           float maxFilterParam) override;

    std::unique_ptr<Framebuffer>
    createFramebuffer(const FramebufferDesc& desc) override;
    std::unique_ptr<Texture>
    createCubemapTexture(const std::string& path) override;
    std::unique_ptr<Texture>
    createCubemapTexture(const std::vector<std::string>& paths) override;
};

} // namespace Backend
} // namespace KE

#endif
