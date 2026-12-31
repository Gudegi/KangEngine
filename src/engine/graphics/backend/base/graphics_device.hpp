///
/// Author Kyungwon Kang, 2024/11
///

#ifndef _GRAPHICS_DEVICE_HPP_
#define _GRAPHICS_DEVICE_HPP_

#include "rhi_types.hpp"
#include "cuda_image_batch.hpp"
#include "profile_types.hpp"
#include "shader_preprocessor.hpp"
#include "sim/gpu_array_view.hpp"
#include "utils/types.hpp"
#include <glm/glm.hpp>
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct GLFWwindow;

namespace KE {
namespace Backend {

using std::string;
using std::unique_ptr;
using std::vector;

enum class ShaderType { Vertex, Fragment, Geometry, Compute };

enum class UniformType { Int, Float, Vec2, Vec3, Vec4, Mat3, Mat4 };

enum class VertexAttributeType { Float, Int, UnsignedInt, Byte, UnsignedByte };

enum class PolygonMode { Fill, Line, Point };

enum class CullFaceMode { Front, Back };

enum class StencilFunc {
    Never,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
    Always,
};

enum class StencilOp {
    Keep,
    Zero,
    Replace,
    IncrementClamp,
    DecrementClamp,
    Invert,
    IncrementWrap,
    DecrementWrap,
};

enum class BlendFactor {
    Zero,
    One,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
};

enum class FramebufferColorFormat {
    RGBA8,
    RGBA16F,
};

enum class TextureWrap {
    Repeat,
    ClampToEdge,
    MirroredRepeat,
};

enum class TextureFilter {
    Nearest,
    Linear,
    LinearMipmapLinear,
};

struct VertexAttribute {
    int location;
    int size;
    VertexAttributeType type;
    bool normalized;
    size_t stride;
    size_t offset;
    int divisor = 0; // 0=per-vertex, 1=per-instance
};

struct ShaderStage {
    std::string source;
    ShaderType type;
    std::string entryPoint = "main";
};

struct ShaderDesc {
    std::vector<ShaderStage> stages;
    std::string name;
};

class Buffer;
class TextureView;
class Sampler;
class BindGroupLayout;
class PipelineLayout;

struct PipelineLayoutDesc {
    std::vector<BindGroupLayout*> bindGroupLayouts;
    std::string label;
};

struct BindGroupEntry {
    uint32_t binding = 0;
    Buffer* buffer = nullptr;
    uint64_t offset = 0;
    uint64_t size = 0;
    TextureView* textureView = nullptr;
    Sampler* sampler = nullptr;
};

struct BindGroupDesc {
    BindGroupLayout* layout = nullptr;
    std::vector<BindGroupEntry> entries;
    std::string label;
};

struct GraphicsPipelineDesc {
    ShaderDesc shader;
    std::vector<VertexBufferLayout> vertexBuffers;
    PrimitiveState primitive;
    RasterState raster;
    std::optional<DepthStencilState> depthStencil;
    std::vector<ColorTargetState> colorTargets;
    uint32_t sampleCount = 1;
    // WP6 replaces this placeholder with a typed PipelineLayout reference.
    PipelineLayout* pipelineLayout = nullptr;
    std::string label;
};

struct ComputePipelineDesc {
    ShaderStage shader{{}, ShaderType::Compute};
    PipelineLayout* pipelineLayout = nullptr;
    std::string label;
};

// Legacy image-upload descriptor. New portable allocations use
// TextureResourceDesc with explicit format and usage.
struct TextureDesc {
    int width, height;
    int channels = 4;
    const void* data = nullptr;
    std::string name;
    bool srgb = false;
};

struct SamplerDesc {
    TextureWrap wrapU = TextureWrap::Repeat;
    TextureWrap wrapV = TextureWrap::Repeat;
    TextureFilter minFilter = TextureFilter::LinearMipmapLinear;
    TextureFilter magFilter = TextureFilter::Linear;
    std::string label;
};

// Legacy single-color framebuffer descriptor. Do not extend this for MRT; new
// rendering uses explicit color/depth attachment descriptions.
struct FramebufferDesc {
    int width, height;
    bool depthOnly = false; // shadow FBO: no color attachment
    bool stencil = false;   // use depth+stencil
    int msaaSamples = 0;    // 0 means No MSAA
    FramebufferColorFormat colorFormat = FramebufferColorFormat::RGBA8;
};

// Forward declarations
class Buffer;
class Texture;
class TextureView;
class Sampler;
class RenderTarget;
class GraphicsPipeline;
class ComputePipeline;
class ComputePassEncoder;
class BindGroup;
class CommandEncoder;
class CommandBuffer;
class Framebuffer;

struct ImageReadbackResult {
    uint64_t requestId = 0;
    int width = 0, height = 0;
    std::vector<uint8_t> pixels;
};

// Bounded RGB8 capture queue, used only on its creating thread. Requests copy
// mip/layer zero of a single-sample RGBA8/BGRA8 CopySrc texture. Results own
// packed RGB bytes; flipY=true means top-down rows. Destruction cancels work.
class ImageReadback {
  public:
    virtual ~ImageReadback() = default;
    // False means full; never wait for a free slot. Source may be released
    // after submission. Results retain their original size across resize.
    virtual bool request(Texture* source, uint64_t requestId, bool flipY) = 0;
    // Return the oldest completed request, or nullopt without waiting.
    // Drives completion without requiring another rendered frame.
    virtual std::optional<ImageReadbackResult> poll() = 0;
};

// One owned pixel copy. Poll on the creating thread; destruction cancels it.
class PixelReadback {
  public:
    virtual ~PixelReadback() = default;
    virtual std::optional<TextureReadback> poll() = 0;
};

class GraphicsDevice {
  public:
    const std::shared_ptr<ProfileContext>& profileContext() const {
        return _profileContext;
    }
    virtual ~GraphicsDevice() = default;
    virtual ProfilerCapabilities profilerCapabilities() const { return {}; }
    // Called on the render thread; GPU readback is always nonblocking.
    virtual void prepareProfiler() {}
    virtual std::vector<ProfileQueryResult> pollProfileResults(uint64_t) {
        return {};
    }
    ProfilePassOptions profilePass(std::string_view path) const {
        return {_profileContext.get(), path};
    }
    // Does not imply support for arbitrary recorded/in-pass timestamps.
    virtual std::unique_ptr<ExternalProfileScope>
    profileExternalScope(std::string_view path) {
        _profileContext->gpuSample(path, ProfileSampleStatus::Unsupported);
        return {};
    }

    virtual void initialize() = 0;
    // The presentation window must outlive the device. Null means offscreen.
    virtual void initialize(GLFWwindow* window) = 0;
    virtual void shutdown() = 0;
    virtual BackendType getBackendType() const = 0;
    virtual bool supportsCompute() const { return false; }
    uint64_t maxStorageBufferBindingSize() const { return _maxStorageBufferBindingSize; }
    // Native polygon-line rasterization; scene rendering may emulate edges.
    virtual bool supportsWireframe() const { return false; }
    // Texture coordinates (0, 0) address the top row of rendered attachments.
    virtual bool renderTargetTopDown() const = 0;
    virtual std::unique_ptr<ComputePipeline>
    createComputePipeline(const ComputePipelineDesc&);
    // Explicit synchronous diagnostic copy. Normal compute/draw stays on GPU.
    virtual std::vector<uint8_t> readBuffer(Buffer*, size_t, size_t = 0) {
        throw std::runtime_error("buffer readback is unsupported");
    }
    // Extra RHI diagnostics; mandatory backend validation remains enabled.
    virtual void setValidationEnabled(bool) {}
    virtual bool isValidationEnabled() const { return false; }

    // Rendering
    virtual void beginFrame() = 0;
    virtual void endFrame() = 0;
    // Release an acquired image without presenting after a frame failure.
    virtual void abortFrame() noexcept {}
    // Returns the applied setting; FIFO-only surfaces keep VSync enabled.
    // A change during a frame takes effect on the next acquisition.
    virtual bool setVSync(bool enabled) = 0;
    virtual void clear(float r, float g, float b, float a) = 0;
    virtual void setViewport(int x, int y, int width, int height) = 0;
    virtual void drawIndexed(size_t indexCount) = 0;
    virtual void drawLines(size_t vertexCount) = 0;
    virtual void drawPoints(size_t vertexCount) = 0;
    // instanced rendering
    virtual void drawIndexedInstanced(size_t indexCount,
                                      size_t instanceCount) = 0;
    virtual void checkError() = 0;

    // Render State
    virtual void setDepthTest(bool enable) = 0;
    virtual void setDepthWrite(bool enable) = 0;
    virtual void setColorWrite(bool enable) = 0;
    virtual void setBlend(bool enable) = 0;
    virtual void setBlendFunc(BlendFactor src, BlendFactor dst) = 0;
    virtual void setStencilTest(bool enable) = 0;
    virtual void setStencilFunc(StencilFunc func, int ref, uint32_t mask) = 0;
    virtual void setStencilOp(StencilOp stencilFail, StencilOp depthFail,
                              StencilOp depthPass) = 0;
    virtual void setStencilWriteMask(uint32_t mask) = 0;
    virtual void setPolygonMode(PolygonMode mode) = 0;
    virtual void setLineWidth(float width) = 0;
    virtual void setCullFace(bool enable) = 0;
    virtual void setCullFaceMode(CullFaceMode mode) = 0;
    virtual void setClearColor(float r, float g, float b, float a) = 0;

    // Resource creation
    virtual std::unique_ptr<Buffer>
    createBuffer(const BufferDesc& desc, const void* data = nullptr) = 0;
    virtual void bindUniformBuffer(Buffer* buffer, int slot) = 0;
    virtual std::unique_ptr<Texture> createTexture(const TextureDesc& desc) = 0;
    // Reserve image storage with createTexture(desc, sampler) and null data.
    // Upload contiguous R8 or RGBA8 rows in order from the full decoded
    // image. The final strip generates mipmaps before publication.
    virtual void uploadTextureRows(Texture* texture, const TextureDesc& image,
                                   int first, int count) = 0;
    virtual std::unique_ptr<Texture> createTexture(const TextureDesc& desc,
                                                   const SamplerDesc&) {
        return createTexture(desc);
    }
    virtual std::unique_ptr<Texture>
    createTexture(const TextureResourceDesc& desc,
                  const TextureInitialData* initialData = nullptr) = 0;
    virtual std::unique_ptr<Texture>
    createCubemapTexture(const std::string& crossPath) {
        throw std::runtime_error("cubemap textures are unsupported");
    }
    virtual std::unique_ptr<Texture>
    createCubemapTexture(const std::vector<std::string>& facePaths) {
        throw std::runtime_error("cubemap textures are unsupported");
    }
    virtual std::unique_ptr<TextureView>
    createTextureView(Texture* texture, const TextureViewDesc& desc = {}) = 0;
    virtual std::unique_ptr<Sampler>
    createSampler(const SamplerDesc& desc = {}) = 0;
    virtual std::unique_ptr<RenderTarget>
    createRenderTarget(const RenderPassDesc& desc) = 0;
    // Null when no drawable is available. Defaults to preserving its contents.
    // Its dimensions come from the drawable, which can change during resize.
    // The target and its commands must be consumed before endFrame().
    virtual std::unique_ptr<RenderTarget>
    createPresentationTarget(LoadOp loadOp = LoadOp::Load,
                             ClearColor clearValue = {}) {
        throw std::runtime_error("presentation targets are unsupported");
    }
    virtual std::unique_ptr<GraphicsPipeline>
    createGraphicsPipeline(const GraphicsPipelineDesc& desc) = 0;
    virtual std::unique_ptr<BindGroupLayout>
    createBindGroupLayout(const BindGroupLayoutDesc& desc) = 0;
    virtual std::unique_ptr<PipelineLayout>
    createPipelineLayout(const PipelineLayoutDesc& desc) = 0;
    virtual std::unique_ptr<BindGroup>
    createBindGroup(const BindGroupDesc& desc) = 0;
    virtual TextureReadback readTexture(TextureView* view) = 0;
    // Single-sample 1x1 RGBA8 or Depth32Float, used by asynchronous picking.
    virtual std::unique_ptr<PixelReadback> requestPixelReadback(TextureView*) {
        throw std::runtime_error("Asynchronous pixel readback is unsupported");
    }
    virtual bool supportsImageReadback() const { return false; }
    virtual std::unique_ptr<ImageReadback> createImageReadback() {
        throw std::runtime_error("Asynchronous image readback is unsupported");
    }
    virtual std::unique_ptr<CommandEncoder> createCommandEncoder() = 0;
    virtual void submit(CommandBuffer& commandBuffer) = 0;

    virtual std::unique_ptr<Texture> createTexture(const std::string path,
                                                   bool flip = false) = 0;
    virtual std::unique_ptr<Texture>
    createTexture(const std::string path, bool flip,
                  const SamplerDesc& sampler, bool srgb = false) = 0;
    virtual std::unique_ptr<Texture> createTexture(const std::string path,
                                                   bool flip, float warpParam,
                                                   float minFilferParam,
                                                   float maxFilterParam) = 0;

    virtual std::unique_ptr<Framebuffer>
    createFramebuffer(const FramebufferDesc& desc) = 0;

    virtual bool supportsCudaImageBatch() const { return false; }
    virtual std::unique_ptr<CudaImageOutput> createCudaImageOutput(int) {
        throw std::runtime_error("CUDA camera output is unavailable on this device");
    }

    // Query once per batch, before choosing GPU mapping or host staging.
    virtual bool canMapCudaBuffers(int, const std::vector<size_t>&) const {
        return false;
    }
    // The caller supplies the element layout of each view. Mapped addresses
    // are borrowed until unmap, which must precede graphics use.
    virtual bool mapCudaBuffers(const std::vector<Buffer*>&,
                                std::vector<Sim::GpuArrayView>&,
                                int, uint64_t) {
        return false;
    }
    virtual void unmapCudaBuffers(const std::vector<Buffer*>&, int, uint64_t) {
        throw std::runtime_error(
            "CUDA buffer unmap is unsupported by this graphics backend");
    }

  protected:
    uint64_t _maxStorageBufferBindingSize = 0;

  private:
    std::shared_ptr<ProfileContext> _profileContext =
        std::make_shared<ProfileContext>();
};

class Buffer {
  public:
    virtual ~Buffer() = default;
    virtual void bind() = 0;
    virtual void unbind() = 0;
    virtual void setData(const void* data, size_t size, size_t offset = 0) = 0;
    // Upload external device memory without staging through CPU memory.
    // Backends return false when the source memory type is unsupported.
    virtual bool setExternalData(const Sim::GpuArrayView&, size_t, size_t,
                                 size_t) {
        return false;
    }
    virtual BufferUsage getUsage() const = 0;
    virtual size_t getSize() const = 0;
};

// GPU execution starts at submit; referenced resources must outlive submission.
// Recording thread support is backend-specific. OpenGL defers native calls to
// submit, while WebGPU records native command objects immediately.
class RenderPassEncoder {
  public:
    virtual ~RenderPassEncoder() = default;
    virtual void setViewport(float x, float y, float width, float height,
                             float minDepth = 0.0f, float maxDepth = 1.0f) = 0;
    // Framebuffer pixels, with a top-left origin on every backend.
    virtual void setScissor(uint32_t x, uint32_t y, uint32_t width,
                            uint32_t height) = 0;
    // Optional wide-line state for debug rendering. Portable production
    // geometry must not depend on widths above 1; WebGPU may clamp or expand
    // debug lines into triangles.
    virtual void setLineWidth(float width) = 0;
    // Optional native rasterization mode. WebGPU backends may support only
    // Fill and must report/ignore unsupported editor wireframe requests.
    virtual void setPolygonMode(PolygonMode mode) = 0;
    virtual void setPipeline(GraphicsPipeline* pipeline) = 0;
    virtual void setBindGroup(uint32_t index, BindGroup* bindGroup) = 0;
    virtual void setVertexBuffer(uint32_t slot, Buffer* buffer,
                                 uint64_t offset = 0) = 0;
    virtual void setIndexBuffer(Buffer* buffer, IndexFormat format,
                                uint64_t offset = 0) = 0;
    virtual void draw(uint32_t vertexCount, uint32_t instanceCount = 1,
                      uint32_t firstVertex = 0, uint32_t firstInstance = 0) = 0;
    virtual void drawIndexed(uint32_t indexCount, uint32_t instanceCount = 1,
                             uint32_t firstIndex = 0, int32_t baseVertex = 0,
                             uint32_t firstInstance = 0) = 0;
    // Five 32-bit fields in DrawElementsIndirectCommand order.
    virtual void drawIndexedIndirect(Buffer* arguments, uint64_t offset = 0) = 0;
    virtual void end() = 0;

  protected:
    static void validateIndirect(Buffer* arguments, uint64_t offset) {
        if (!arguments || !hasFlag(arguments->getUsage(), BufferUsage::Indirect) ||
            offset % sizeof(uint32_t) || offset > arguments->getSize() ||
            arguments->getSize() - offset < 5 * sizeof(uint32_t))
            throw std::invalid_argument("invalid indexed indirect arguments");
    }
};

class CommandBuffer {
  public:
    virtual ~CommandBuffer() = default;
};

class ComputePipeline {
  public:
    virtual ~ComputePipeline() = default;
    virtual const ComputePipelineDesc& getDesc() const = 0;
};

inline std::unique_ptr<ComputePipeline>
GraphicsDevice::createComputePipeline(const ComputePipelineDesc&) {
    throw std::runtime_error("compute pipelines are unsupported");
}

class ComputePassEncoder {
  public:
    virtual ~ComputePassEncoder() = default;
    virtual void setPipeline(ComputePipeline* pipeline) = 0;
    virtual void setBindGroup(uint32_t index, BindGroup* group) = 0;
    // Counts workgroups, not individual shader invocations.
    virtual void dispatch(uint32_t x, uint32_t y = 1, uint32_t z = 1) = 0;
    virtual void end() = 0;
};

class CommandEncoder {
  public:
    virtual ~CommandEncoder() = default;
    virtual void copyBufferToBuffer(Buffer&, size_t, Buffer&, size_t, size_t) {
        throw std::runtime_error("buffer copies are unsupported");
    }
    virtual std::unique_ptr<ComputePassEncoder> beginComputePass() {
        throw std::runtime_error("compute passes are unsupported");
    }
    virtual std::unique_ptr<RenderPassEncoder>
    beginRenderPass(RenderTarget* target) = 0;
    virtual std::unique_ptr<RenderPassEncoder>
    beginRenderPass(RenderTarget* target, const ProfilePassOptions& options) {
        if (options.context)
            options.context->gpuSample(options.path,
                                       ProfileSampleStatus::Unsupported);
        return beginRenderPass(target);
    }
    virtual std::unique_ptr<CommandBuffer> finish() = 0;

  protected:
    static void validateCopy(Buffer& source, size_t sourceOffset, Buffer& destination,
                             size_t destinationOffset, size_t size) {
        if (&source == &destination || !hasFlag(source.getUsage(), BufferUsage::CopySrc) ||
            !hasFlag(destination.getUsage(), BufferUsage::CopyDst) ||
            (sourceOffset | destinationOffset | size) % 4 || !size ||
            sourceOffset > source.getSize() || size > source.getSize() - sourceOffset ||
            destinationOffset > destination.getSize() ||
            size > destination.getSize() - destinationOffset)
            throw std::invalid_argument("invalid buffer copy range or usage");
    }
};

// CPU framebuffer reads return tightly packed RGB8 or RGBA8.
constexpr int colorChannels(bool withAlpha) { return withAlpha ? 4 : 3; }

// One copy within a bounded group. The last copy maps all images into pixels.
struct ColorReadback {
    uint8_t* pixels;
    bool flipY;
    bool withAlpha;
    size_t imageIdx = 0;
    size_t count = 1;
    // A partial final strip only writes its top rows. Zero means full height.
    int lastHeight = 0;

    bool last() const { return imageIdx + 1 == count; }
};

class Framebuffer {
  public:
    virtual ~Framebuffer() = default;
    virtual void bind() = 0;
    virtual void unbind() = 0;
    virtual void resize(int scrWidth, int scrHeight) = 0;
    virtual void resolve() = 0;
    virtual void blitToScreen(int scrWidth, int scrHeight) = 0;
    virtual std::vector<uint8_t> readColorPixels(bool flipY = true,
                                                 bool withAlpha = false) = 0;
    // Submit consecutive images of this framebuffer in order. The final call
    // completes the entire caller-owned array. No host pointer is retained.
    void readColorPixelsInto(uint8_t* pixels, size_t bytes, bool flipY,
                             bool withAlpha = false, size_t imageIdx = 0,
                             size_t count = 1, int lastHeight = 0);
    virtual std::vector<uint8_t> readColorPixelsResized(int width, int height,
                                                        bool flipY = true) = 0;
    virtual Texture* getColorTexture() = 0;
    virtual Texture* getDepthTexture() = 0;
    virtual Texture* getStencilTexture() = 0;
    virtual Texture* getDepthStencilTexture() = 0;

  private:
    virtual void readColorChunk(const ColorReadback& readback) = 0;
};

class Texture {
  private:
    inline static std::atomic<uint64_t> _nextResourceId{1};
    const uint64_t _resourceId =
        _nextResourceId.fetch_add(1, std::memory_order_relaxed);

  public:
    Texture() = default;
    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;
    virtual ~Texture() = default;
    // Independent of native handle reuse; valid for this resource's lifetime.
    uint64_t resourceId() const { return _resourceId; }
    virtual void bind(int slot = 0) = 0;
    virtual void unbind() = 0;
    virtual int getWidth() const = 0;
    virtual int getHeight() const = 0;
    virtual TextureFormat getFormat() const = 0;
    virtual TextureUsage getUsage() const = 0;
    virtual uint32_t getMipLevelCount() const = 0;
    virtual uint32_t getSampleCount() const = 0;
    virtual uint32_t getDepthOrArrayLayers() const = 0;
    virtual TextureDimension getDimension() const = 0;
    // Backend-native resource handle (GLuint, etc.) for external use
    virtual uintptr_t getNativeHandle() const = 0;
};

class TextureView {
  public:
    virtual ~TextureView() = default;
    virtual Texture* getTexture() const = 0;
    virtual const TextureViewDesc& getDesc() const = 0;
};

class Sampler {
  public:
    virtual ~Sampler() = default;
};

class RenderTarget {
  public:
    virtual ~RenderTarget() = default;
    virtual const RenderPassDesc& getDesc() const = 0;
    virtual int getWidth() const = 0;
    virtual int getHeight() const = 0;
    virtual uint32_t getSampleCount() const = 0;
    // Read RGBA8 in top-down order, optionally trimming the last strip.
    void readRgba8Into(uint32_t attachment, uint8_t* pixels, size_t bytes,
                       size_t imageIdx, size_t count, int lastHeight = 0);
    virtual TextureFormat getColorFormat(uint32_t index) const {
        return getDesc()
            .colorAttachments.at(index)
            .view->getTexture()
            ->getFormat();
    }

  private:
    virtual void readAttachment(uint32_t attachment, const ColorReadback& readback) = 0;
};

class GraphicsPipeline {
  public:
    virtual ~GraphicsPipeline() = default;
    virtual const GraphicsPipelineDesc& getDesc() const = 0;
};

class BindGroupLayout {
  public:
    virtual ~BindGroupLayout() = default;
    virtual const BindGroupLayoutDesc& getDesc() const = 0;
};

class PipelineLayout {
  public:
    virtual ~PipelineLayout() = default;
    virtual const PipelineLayoutDesc& getDesc() const = 0;
};

class BindGroup {
  public:
    virtual ~BindGroup() = default;
    virtual const BindGroupDesc& getDesc() const = 0;
};

} // namespace Backend
} // namespace KE

#endif
