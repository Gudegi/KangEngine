///
/// Author Kyungwon Kang, 2024/11
///

#ifndef _OPENGL_DEVICE_HPP_
#define _OPENGL_DEVICE_HPP_

#include <cstddef>
#include <cstdint>
#include <glad/glad.h>
#include <memory>
#include <thread>
#include <unordered_set>
#ifdef KANGENGINE_USE_CUDA_GL_INTEROP
#include <cuda_gl_interop.h>
#endif
#include "../base/graphics_device.hpp"
#include "utils/types.hpp"

namespace KE {
namespace Backend {
class OpenGLTimestampPool;
class OpenGLDevice;

class OpenGLBuffer : public Buffer {
  private:
    GLuint _buffer;
    GLenum _target;
    BufferUsage _usage = BufferUsage::None;
    size_t _size;
    std::shared_ptr<ProfileContext> _profileContext;
#ifdef KANGENGINE_USE_CUDA_GL_INTEROP
    cudaGraphicsResource* _cudaResource = nullptr;
#endif

  public:
    OpenGLBuffer(const BufferDesc& desc, const void* data = nullptr,
                 std::shared_ptr<ProfileContext> profileContext = {});
    ~OpenGLBuffer() override;

    void bind() override;
    void unbind() override;
    void setData(const void* data, size_t size, size_t offset = 0) override;
#ifdef KANGENGINE_USE_CUDA_GL_INTEROP
    bool setExternalData(const Sim::GpuArrayView& view, size_t count,
                         size_t elementSize, size_t sourceStrideBytes) override;
    cudaGraphicsResource* cudaResource();
#endif
    BufferUsage getUsage() const override { return _usage; }
    size_t getSize() const override { return _size; }
    GLuint getHandle() const { return _buffer; }
    size_t size() const { return _size; }
};

class OpenGLShader {
  private:
    GLuint _shaderProgram;
    ShaderDesc _desc;

    std::string loadFile(const std::string& path);
    GLuint compile(const std::string& source, GLenum type);
    GLuint link(GLuint vertexShader, GLuint fragmentShader);
    void checkCompileError(GLuint shader);
    void checkLinkError(GLuint shaderProgram);

  public:
    OpenGLShader(const ShaderDesc& desc);
    ~OpenGLShader();

    void bind();
    GLuint getHandle() const { return _shaderProgram; }
};

class OpenGLTexture : public Texture {
    friend class OpenGLDevice;

  private:
    GLuint _textureID;
    OpenGLDevice* _device = nullptr;
    GLenum _target = GL_TEXTURE_2D;
    int _width, _height, _channels;
    TextureFormat _format = TextureFormat::Undefined;
    TextureUsage _usage = TextureUsage::None;
    uint32_t _mipLevelCount = 1;
    uint32_t _sampleCount = 1;
    uint32_t _depthOrArrayLayers = 1;
    TextureDimension _dimension = TextureDimension::D2;
    bool _portableResource = false;
    float _warpParam, _filterMinParam, _filterMaxParam;
    // Reuse one pack buffer across targets that share this attachment.
    GLuint _packBuffer = 0;
    size_t _packCapacity = 0;

    void release();

  public:
    OpenGLTexture(const TextureDesc& desc);
    OpenGLTexture(const TextureDesc& desc, const SamplerDesc& sampler);
    OpenGLTexture(const TextureDesc& desc, float warpParam,
                  float filterMinParam, float filterMaxParam);
    OpenGLTexture(const TextureResourceDesc& desc,
                  const TextureInitialData* initialData);
    OpenGLTexture(GLuint cubemapHandle, int faceWidth, int faceHeight);
    // Empty color texture for FBO color attachment.
    OpenGLTexture(int w, int h, FramebufferColorFormat colorFormat);
    // Depth (or depth+stencil) texture for FBO attachment
    OpenGLTexture(int w, int h, bool stencil);
    ~OpenGLTexture() override;
    void readBatch(GLuint fbo, GLenum attachment, const ColorReadback& readback);

    void bind(int slot = 0) override;
    void unbind() override;
    void setWrapParam(GLenum wrapU, GLenum wrapV) const;
    void setWarpParam(GLfloat warpParam = GL_REPEAT) const;
    void setFilterParam(GLfloat filterMinParam = GL_LINEAR_MIPMAP_LINEAR,
                        GLfloat filterMaxParam = GL_LINEAR) const;
    int getWidth() const override { return _width; }
    int getHeight() const override { return _height; }
    TextureFormat getFormat() const override { return _format; }
    TextureUsage getUsage() const override { return _usage; }
    uint32_t getMipLevelCount() const override { return _mipLevelCount; }
    uint32_t getSampleCount() const override { return _sampleCount; }
    uint32_t getDepthOrArrayLayers() const override {
        return _depthOrArrayLayers;
    }
    TextureDimension getDimension() const override { return _dimension; }
    GLenum getTarget() const { return _target; }
    void setSize(int w, int h) {
        _width = w;
        _height = h;
    }
    GLuint getHandle() const { return _textureID; }
    TextureFormat format() const { return _format; }
    TextureUsage usage() const { return _usage; }
    uint32_t mipLevelCount() const { return _mipLevelCount; }
    uint32_t sampleCount() const { return _sampleCount; }
    bool isPortableResource() const { return _portableResource; }
    uintptr_t getNativeHandle() const override {
        return static_cast<uintptr_t>(_textureID);
    }
};

class OpenGLTextureView : public TextureView {
  private:
    OpenGLTexture* _texture = nullptr;
    TextureViewDesc _desc;

  public:
    OpenGLTextureView(OpenGLTexture* texture, TextureViewDesc desc);
    Texture* getTexture() const override { return _texture; }
    const TextureViewDesc& getDesc() const override { return _desc; }
    GLuint getHandle() const { return _texture->getHandle(); }
    GLenum getTarget() const { return _texture->getTarget(); }
};

class OpenGLSampler : public Sampler {
  private:
    GLuint _sampler = 0;

  public:
    explicit OpenGLSampler(const SamplerDesc& desc);
    ~OpenGLSampler() override;
    GLuint getHandle() const { return _sampler; }
};

class OpenGLRenderTarget : public RenderTarget {
  private:
    GLuint _fbo = 0;
    GLuint _resolveFbo = 0;
    RenderPassDesc _desc;
    int _width = 0;
    int _height = 0;
    uint32_t _sampleCount = 1;
    std::vector<GLenum> _drawBuffers;
    std::vector<OpenGLTexture*> _resolveTextures;
    void readAttachment(uint32_t attachment, const ColorReadback& readback) override;

  public:
    explicit OpenGLRenderTarget(const RenderPassDesc& desc);
    OpenGLRenderTarget(uint32_t width, uint32_t height, LoadOp loadOp,
                       ClearColor clearValue);
    ~OpenGLRenderTarget() override;

    const RenderPassDesc& getDesc() const override { return _desc; }
    int getWidth() const override { return _width; }
    int getHeight() const override { return _height; }
    uint32_t getSampleCount() const override { return _sampleCount; }
    TextureFormat getColorFormat(uint32_t index) const override {
        return _fbo ? RenderTarget::getColorFormat(index)
                    : TextureFormat::RGBA8Unorm;
    }
    GLuint getHandle() const { return _fbo; }

    // Backend execution hooks. OpenGLDevice::submit owns thread validation.
    void beginPass();
    void endPass();
};

class OpenGLBindGroupLayout : public BindGroupLayout {
    BindGroupLayoutDesc _desc;
  public:
    explicit OpenGLBindGroupLayout(BindGroupLayoutDesc desc);
    const BindGroupLayoutDesc& getDesc() const override { return _desc; }
};

class OpenGLPipelineLayout : public PipelineLayout {
    PipelineLayoutDesc _desc;
  public:
    explicit OpenGLPipelineLayout(PipelineLayoutDesc desc);
    const PipelineLayoutDesc& getDesc() const override { return _desc; }
};

class OpenGLBindGroup : public BindGroup {
    BindGroupDesc _desc;
  public:
    explicit OpenGLBindGroup(BindGroupDesc desc);
    const BindGroupDesc& getDesc() const override { return _desc; }
};

class OpenGLGraphicsPipeline : public GraphicsPipeline {
  private:
    GraphicsPipelineDesc _desc;
    std::unique_ptr<OpenGLShader> _shader;
    GLuint _vao = 0;
    struct CachedBinding {
        uint32_t group = 0;
        uint32_t binding = 0;
        BindingType type = BindingType::UniformBuffer;
        GLint location = -1;
        GLuint slot = 0;
    };
    std::vector<CachedBinding> _bindings;

  public:
    explicit OpenGLGraphicsPipeline(const GraphicsPipelineDesc& desc);
    ~OpenGLGraphicsPipeline() override;
    const GraphicsPipelineDesc& getDesc() const override { return _desc; }
    void apply() const;
    void bindVertexBuffer(uint32_t slot, OpenGLBuffer* buffer,
                          uint64_t offset) const;
    void bindIndexBuffer(OpenGLBuffer* buffer) const;
    void bindGroup(uint32_t index, OpenGLBindGroup* group) const;
    std::vector<GLuint> textureSlots() const;
    std::vector<GLuint> uniformSlots() const;
};

class OpenGLFramebuffer : public Framebuffer {
  private:
    // --- Texture FBO (non-MSAA scene FBO) ---
    GLuint _fbo = 0;
    std::unique_ptr<OpenGLTexture> _colorTexObj;
    std::unique_ptr<OpenGLTexture>
        _depthTexObj; // depth (or depth+stencil) texture

    // --- [SIMPLE RBO] non-MSAA depth+stencil renderbuffer ---
    // GLuint _rbo = 0; // GL_DEPTH24_STENCIL8
    // attach: glFramebufferRenderbuffer(GL_DEPTH_STENCIL_ATTACHMENT, _rbo)
    // faster than texture when depth sampling not needed

    // --- MSAA FBO (RBO-based) ---
    GLuint _msaaFbo = 0;
    GLuint _msaaColorRbo = 0;
    GLuint _msaaDepthRbo = 0; // GL_DEPTH_COMPONENT32

    FramebufferDesc _desc;
    void readColorChunk(const ColorReadback& readback) override;
    std::unique_ptr<OpenGLFramebuffer> _scaledReadbackFramebuffer;

  public:
    OpenGLFramebuffer(const FramebufferDesc& desc);
    ~OpenGLFramebuffer() override;
    GLuint getHandle() const { return _fbo; }

    void bind() override;
    void unbind() override;
    void resize(int scrWidth, int scrHeight) override;
    Texture* getColorTexture() override;
    Texture* getDepthTexture() override;
    Texture* getStencilTexture() override;
    Texture* getDepthStencilTexture() override;

    // MSAA resolve: blit _msaaFbo -> _fbo (If msaaSamples == 0, no-op)
    void resolve() override;
    // Final blit: _fbo -> default framebuffer (screen)
    void blitToScreen(int scrWidth, int scrHeight) override;
    std::vector<uint8_t> readColorPixels(bool flipY = true,
                                         bool withAlpha = false) override;
    std::vector<uint8_t> readColorPixelsResized(int width, int height,
                                                bool flipY = true) override;
};

class OpenGLDevice : public GraphicsDevice {
    friend class OpenGLTexture;

  private:
    bool _initialized;
    GLFWwindow* _window = nullptr;
    bool _validationEnabled = false;
    std::thread::id _renderThread;
    std::shared_ptr<OpenGLTimestampPool> _timestampPool;
    std::vector<ProfileQueryResult> _retiredProfileResults;
    bool _timestampSupported = false;
    uint64_t _profileFrameIndex = 0;
    // Borrowed texture wrappers may outlive the device and its window.
    std::unordered_set<OpenGLTexture*> _textures;
#ifdef KANGENGINE_USE_CUDA_GL_INTEROP
    std::vector<cudaGraphicsResource*> _cudaResources;
    void collectCudaResources(const std::vector<Buffer*>& buffers);
#endif

    std::unique_ptr<Texture>
    trackTexture(std::unique_ptr<OpenGLTexture> texture);

    // 6 individual face images: +X, -X, +Y, -Y, +Z, -Z(OpenGL Y up frame)
    GLuint loadCubemap(const std::vector<std::string>& paths);
    // Single cross-layout image (horizontal 4:3 or vertical 3:4)
    GLuint loadCubemapCross(const std::string& path);

  public:
    OpenGLDevice();
    ~OpenGLDevice() override;

    void initialize() override;
    void initialize(GLFWwindow* window) override;
    void shutdown() override;
    BackendType getBackendType() const override { return BackendType::OpenGL; }
#ifdef KANGENGINE_USE_CUDA_GL_INTEROP
    bool supportsCudaImageBatch() const override;
    std::unique_ptr<CudaImageOutput> createCudaImageOutput(int deviceId) override;
#endif
    bool supportsWireframe() const override { return true; }
    bool setVSync(bool enabled) override;
    bool renderTargetTopDown() const override { return false; }
    ProfilerCapabilities profilerCapabilities() const override;
    void prepareProfiler() override;
    std::unique_ptr<ExternalProfileScope>
    profileExternalScope(std::string_view path) override;
    std::vector<ProfileQueryResult>
    pollProfileResults(uint64_t frameIndex) override;
    void setValidationEnabled(bool enabled) override {
        _validationEnabled = enabled;
    }
    bool isValidationEnabled() const override { return _validationEnabled; }

    // Rendering
    void beginFrame() override;
    void endFrame() override;
    void clear(float r, float g, float b, float a) override;
    void setViewport(int x, int y, int width, int height) override;
    bool supportsCompute() const override;
    std::unique_ptr<ComputePipeline>
    createComputePipeline(const ComputePipelineDesc& desc) override;
    void drawIndexed(size_t indexCount) override;
    void drawLines(size_t vertexCount) override;
    void drawPoints(size_t vertexCount) override;
    void drawIndexedInstanced(size_t indexCount, size_t instanceCount) override;
    void checkError() override;

    // Render State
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

    // Resource creation
    std::unique_ptr<Buffer>
    createBuffer(const BufferDesc& desc, const void* data = nullptr) override;
    std::unique_ptr<Texture> createTexture(const TextureDesc& desc) override;
    void uploadTextureRows(Texture* texture, const TextureDesc& image,
                           int first, int count) override;
    std::unique_ptr<Texture> createTexture(const TextureDesc& desc,
                                           const SamplerDesc& sampler) override;
    std::unique_ptr<Texture>
    createTexture(const TextureResourceDesc& desc,
                  const TextureInitialData* initialData = nullptr) override;
    std::unique_ptr<Texture>
    createCubemapTexture(const std::string& crossPath) override;
    std::unique_ptr<Texture> createCubemapTexture(
        const std::vector<std::string>& facePaths) override;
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
    std::unique_ptr<CommandEncoder> createCommandEncoder() override;
    void submit(CommandBuffer& commandBuffer) override;
    std::unique_ptr<Texture> createTexture(const std::string path,
                                           bool flip = false) override;
    std::unique_ptr<Texture> createTexture(const std::string path, bool flip,
                                           const SamplerDesc& sampler, bool srgb = false) override;
    std::unique_ptr<Texture>
    createTexture(const std::string path, bool flip = false,
                  float warpParam = GL_REPEAT,
                  float minFilferParam = GL_LINEAR_MIPMAP_LINEAR,
                  float maxFilterParam = GL_LINEAR) override;
    std::unique_ptr<Framebuffer>
    createFramebuffer(const FramebufferDesc& desc) override;
#ifdef KANGENGINE_USE_CUDA_GL_INTEROP
    bool canMapCudaBuffers(int, const std::vector<size_t>&) const override {
        return true;
    }
    bool mapCudaBuffers(const std::vector<Buffer*>& buffers,
                        std::vector<Sim::GpuArrayView>& views, int deviceId,
                        uint64_t streamHandle) override;
    void unmapCudaBuffers(const std::vector<Buffer*>& buffers, int deviceId,
                          uint64_t streamHandle) override;
#endif

    void bindUniformBuffer(Buffer* buffer, int slot) override;

};

} // namespace Backend
} // namespace KE

#endif
