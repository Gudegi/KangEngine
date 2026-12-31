#include "webgpu_device.hpp"

#ifdef KANGENGINE_USE_WEBGPU
#include "../base/base_utils.hpp"
#include <webgpu/webgpu_cpp.h>
#if defined(KANGENGINE_USE_CUDA) && defined(__linux__)
#include "vulkan_cuda_image.hpp"
#include "vulkan_cuda_transforms.hpp"
#endif
#ifdef __EMSCRIPTEN__
#include <emscripten/html5.h>
#else
#include "webgpu_glfw_surface.hpp"
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#endif

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <glm/gtc/packing.hpp>
#include <mutex>
#include <map>
#include <utility>
#include <thread>
#include "utils/asset_path.hpp"

namespace KE::Backend {

namespace {

[[noreturn]] void unsupported(const char* operation) {
    throw std::runtime_error(
        std::string("WebGPU: ") + operation +
        " is unsupported; use the explicit RHI command API");
}

std::string stringOf(wgpu::StringView value) {
    if (!value.data)
        return {};
    return value.length == WGPU_STRLEN ? std::string(value.data)
                                       : std::string(value.data, value.length);
}

struct WebGPUErrorState {
    std::mutex mutex;
    std::string error;
    bool lost = false;
};

// Resource wrappers retain the device; callbacks own their diagnostic storage.
struct WebGPUContext {
    std::shared_ptr<WebGPUErrorState> errors =
        std::make_shared<WebGPUErrorState>();
    std::shared_ptr<ProfileContext> profile;
    bool validationEnabled = false;
#if defined(KANGENGINE_USE_CUDA) && defined(__linux__)
    bool cudaImages = false;
#endif
    wgpu::Instance instance;
    wgpu::Adapter adapter;
    wgpu::Device device;
    wgpu::Queue queue;
    wgpu::Limits limits{};

    ~WebGPUContext() { destroyDevice(); }

    void initializeQueue() {
        queue = device.GetQueue();
        device.GetLimits(&limits);
    }

    void destroyDevice() {
        if (device) {
            device.Destroy();
            device = nullptr;
        }
    }

    void check() {
        std::lock_guard<std::mutex> lock(errors->mutex);
        if (!errors->error.empty()) {
            auto message = std::exchange(errors->error, {});
            throw std::runtime_error("WebGPU: " + message);
        }
        if (errors->lost)
            throw std::runtime_error("WebGPU device was lost");
    }

    void wait(wgpu::Future future) {
#ifdef __EMSCRIPTEN__
        throw std::runtime_error(
            "Synchronous WebGPU readback is unavailable in the browser");
#else
        if (instance.WaitAny(future, UINT64_MAX) != wgpu::WaitStatus::Success)
            throw std::runtime_error("WebGPU callback wait failed");
        check();
#endif
    }
};

template <class T, class Base>
T& requireWebGPUObject(Base* value,
                       const std::shared_ptr<WebGPUContext>& context) {
    auto* result = dynamic_cast<T*>(value);
    if (!result || result->context != context)
        throw std::invalid_argument(
            "WebGPU resource is null or belongs to another device");
    return *result;
}

wgpu::TextureFormat toWGPUTextureFormat(TextureFormat value) {
    switch (value) {
    case TextureFormat::R8Unorm:
        return wgpu::TextureFormat::R8Unorm;
    case TextureFormat::RGBA8Unorm:
        return wgpu::TextureFormat::RGBA8Unorm;
    case TextureFormat::RGBA8UnormSrgb:
        return wgpu::TextureFormat::RGBA8UnormSrgb;
    case TextureFormat::BGRA8Unorm:
        return wgpu::TextureFormat::BGRA8Unorm;
    case TextureFormat::BGRA8UnormSrgb:
        return wgpu::TextureFormat::BGRA8UnormSrgb;
    case TextureFormat::RGBA16Float:
        return wgpu::TextureFormat::RGBA16Float;
    case TextureFormat::Depth24Stencil8:
        return wgpu::TextureFormat::Depth24PlusStencil8;
    case TextureFormat::Depth32Float:
        return wgpu::TextureFormat::Depth32Float;
    default:
        throw std::invalid_argument("WebGPU texture format must be explicit");
    }
}

wgpu::TextureAspect toWGPUTextureAspect(TextureAspect value) {
    switch (value) {
    case TextureAspect::DepthOnly:
        return wgpu::TextureAspect::DepthOnly;
    case TextureAspect::StencilOnly:
        return wgpu::TextureAspect::StencilOnly;
    default:
        return wgpu::TextureAspect::All;
    }
}

wgpu::CompareFunction toWGPUCompareFunction(CompareFunction value) {
    switch (value) {
    case CompareFunction::Never:
        return wgpu::CompareFunction::Never;
    case CompareFunction::Less:
        return wgpu::CompareFunction::Less;
    case CompareFunction::LessEqual:
        return wgpu::CompareFunction::LessEqual;
    case CompareFunction::Greater:
        return wgpu::CompareFunction::Greater;
    case CompareFunction::GreaterEqual:
        return wgpu::CompareFunction::GreaterEqual;
    case CompareFunction::Equal:
        return wgpu::CompareFunction::Equal;
    case CompareFunction::NotEqual:
        return wgpu::CompareFunction::NotEqual;
    case CompareFunction::Always:
        return wgpu::CompareFunction::Always;
    }
    throw std::invalid_argument("invalid depth comparison");
}

wgpu::VertexFormat toWGPUVertexFormat(VertexFormat value) {
    switch (value) {
    case VertexFormat::Float32:
        return wgpu::VertexFormat::Float32;
    case VertexFormat::Float32x2:
        return wgpu::VertexFormat::Float32x2;
    case VertexFormat::Float32x3:
        return wgpu::VertexFormat::Float32x3;
    case VertexFormat::Float32x4:
        return wgpu::VertexFormat::Float32x4;
    case VertexFormat::Unorm8x4:
        return wgpu::VertexFormat::Unorm8x4;
    case VertexFormat::Sint32x4:
        return wgpu::VertexFormat::Sint32x4;
    }
    throw std::invalid_argument("invalid vertex format");
}

wgpu::BufferUsage toWGPUBufferUsage(BufferUsage value) {
    wgpu::BufferUsage result = wgpu::BufferUsage::None;
    if (hasFlag(value, BufferUsage::Vertex))
        result |= wgpu::BufferUsage::Vertex;
    if (hasFlag(value, BufferUsage::Index))
        result |= wgpu::BufferUsage::Index;
    if (hasFlag(value, BufferUsage::Uniform))
        result |= wgpu::BufferUsage::Uniform;
    if (hasFlag(value, BufferUsage::CopySrc))
        result |= wgpu::BufferUsage::CopySrc;
    if (hasFlag(value, BufferUsage::CopyDst))
        result |= wgpu::BufferUsage::CopyDst;
    if (hasFlag(value, BufferUsage::Storage))
        result |= wgpu::BufferUsage::Storage;
    if (hasFlag(value, BufferUsage::Indirect))
        result |= wgpu::BufferUsage::Indirect;
    return result;
}

wgpu::TextureUsage toWGPUTextureUsage(TextureUsage value) {
    wgpu::TextureUsage result = wgpu::TextureUsage::None;
    if (hasFlag(value, TextureUsage::TextureBinding))
        result |= wgpu::TextureUsage::TextureBinding;
    if (hasFlag(value, TextureUsage::RenderAttachment))
        result |= wgpu::TextureUsage::RenderAttachment;
    if (hasFlag(value, TextureUsage::CopySrc))
        result |= wgpu::TextureUsage::CopySrc;
    if (hasFlag(value, TextureUsage::CopyDst))
        result |= wgpu::TextureUsage::CopyDst;
    return result;
}

struct WebGPUBuffer final : Buffer {
    std::shared_ptr<WebGPUContext> context;
    BufferDesc desc;
    wgpu::Buffer handle;
#if defined(KANGENGINE_USE_CUDA) && defined(__linux__)
    std::unique_ptr<VulkanCudaTransforms> cudaTransforms;
    bool cudaMapped = false;
#endif

    WebGPUBuffer(std::shared_ptr<WebGPUContext> ctx, BufferDesc input,
                 const void* data)
        : context(std::move(ctx)), desc(std::move(input)) {
        if (const auto valid = validate(desc); !valid)
            throw std::invalid_argument(valid.message);
        if (desc.size % 4 != 0)
            throw std::invalid_argument(
                "WebGPU buffer size must be a multiple of four");
        wgpu::BufferDescriptor native;
        native.label = desc.label.c_str();
        native.size = desc.size;
        native.usage = toWGPUBufferUsage(desc.usage);
        native.mappedAtCreation = data != nullptr;
        handle = context->device.CreateBuffer(&native);
        context->check();
        if (data) {
            void* mapped = handle.GetMappedRange(0, desc.size);
            if (!mapped)
                throw std::runtime_error(
                    "WebGPU initial buffer mapping failed");
            std::memcpy(mapped, data, desc.size);
            handle.Unmap();
        }
        context->profile->recordBufferAllocation(desc.size);
        if (data)
            context->profile->recordBufferUpload(desc.size);
    }

    void bind() override { unsupported("Buffer::bind"); }
    void unbind() override { unsupported("Buffer::unbind"); }
    void setData(const void* data, size_t size, size_t offset) override {
        auto scope = context->profile->cpuScope("upload/buffer");
        if (!hasFlag(desc.usage, BufferUsage::CopyDst) || !data ||
            offset > desc.size || size > desc.size - offset || size % 4 ||
            offset % 4)
            throw std::invalid_argument(
                "invalid WebGPU buffer upload range/usage");
        context->queue.WriteBuffer(handle, offset, data, size);
        context->check();
        context->profile->recordBufferUpload(size);
    }

    BufferUsage getUsage() const override { return desc.usage; }
    size_t getSize() const override { return desc.size; }
};

class WebGPUImageReadback;

struct WebGPUTexture final : Texture {
    std::shared_ptr<WebGPUContext> context;
    TextureResourceDesc desc;
    wgpu::Texture handle;
    // A partial camera batch must survive reads from other framebuffers.
    std::unique_ptr<WebGPUImageReadback> batchReadback;
    void readBatch(const ColorReadback& readback);
    WebGPUTexture(std::shared_ptr<WebGPUContext> ctx, TextureResourceDesc input,
                  wgpu::Texture texture)
        : context(std::move(ctx)), desc(std::move(input)),
          handle(std::move(texture)) {}
    void bind(int) override { unsupported("Texture::bind"); }
    void unbind() override { unsupported("Texture::unbind"); }
    int getWidth() const override {
        return static_cast<int>(desc.extent.width);
    }

    int getHeight() const override {
        return static_cast<int>(desc.extent.height);
    }
    TextureFormat getFormat() const override { return desc.format; }
    TextureUsage getUsage() const override { return desc.usage; }
    uint32_t getMipLevelCount() const override { return desc.mipLevelCount; }
    uint32_t getSampleCount() const override { return desc.sampleCount; }
    uint32_t getDepthOrArrayLayers() const override {
        return desc.extent.depthOrArrayLayers;
    }
    TextureDimension getDimension() const override { return desc.dimension; }
    uintptr_t getNativeHandle() const override {
        return reinterpret_cast<uintptr_t>(handle.Get());
    }
};

struct WebGPUTextureView final : TextureView {
    std::shared_ptr<WebGPUContext> context;
    WebGPUTexture* texture;
    TextureViewDesc desc;
    wgpu::TextureView handle;
    WebGPUTextureView(WebGPUTexture& source, TextureViewDesc input)
        : context(source.context), texture(&source), desc(std::move(input)) {
        if (const auto valid = validate(desc, source.desc); !valid)
            throw std::invalid_argument(valid.message);
        if (desc.format == TextureFormat::Undefined)
            desc.format = source.desc.format;
        wgpu::TextureViewDescriptor native;
        native.label = desc.label.c_str();
        native.format = toWGPUTextureFormat(desc.format);
        native.aspect = toWGPUTextureAspect(desc.aspect);
        native.baseMipLevel = desc.baseMipLevel;
        native.mipLevelCount = desc.mipLevelCount;
        native.baseArrayLayer = desc.baseArrayLayer;
        native.arrayLayerCount = desc.arrayLayerCount;
        native.dimension = desc.dimension == TextureViewDimension::Cube
                               ? wgpu::TextureViewDimension::Cube
                               : wgpu::TextureViewDimension::e2D;
        handle = source.handle.CreateView(&native);
        context->check();
    }
    Texture* getTexture() const override { return texture; }
    const TextureViewDesc& getDesc() const override { return desc; }
};

template <class Base, class Desc, class Handle>
struct WebGPUObject final : Base {
    std::shared_ptr<WebGPUContext> context;
    Desc desc;
    Handle handle;
    WebGPUObject(std::shared_ptr<WebGPUContext> ctx, Desc input, Handle native)
        : context(std::move(ctx)), desc(std::move(input)),
          handle(std::move(native)) {}
    const Desc& getDesc() const override { return desc; }
};
using WebGPUBindGroupLayout =
    WebGPUObject<BindGroupLayout, BindGroupLayoutDesc, wgpu::BindGroupLayout>;
using WebGPUPipelineLayout =
    WebGPUObject<PipelineLayout, PipelineLayoutDesc, wgpu::PipelineLayout>;
using WebGPUBindGroup = WebGPUObject<BindGroup, BindGroupDesc, wgpu::BindGroup>;
struct WebGPUGraphicsPipeline final : GraphicsPipeline {
    std::shared_ptr<WebGPUContext> context;
    GraphicsPipelineDesc desc;
    wgpu::RenderPipeline handle;
    // The RHI reserves sparse mesh slots; Dawn counts only populated slots.
    std::vector<uint32_t> vertexSlots;
    WebGPUGraphicsPipeline(std::shared_ptr<WebGPUContext> ctx,
                           GraphicsPipelineDesc input,
                           wgpu::RenderPipeline native)
        : context(std::move(ctx)), desc(std::move(input)),
          handle(std::move(native)) {
        for (uint32_t i = 0; i < desc.vertexBuffers.size(); ++i)
            if (!desc.vertexBuffers[i].attributes.empty())
                vertexSlots.push_back(i);
    }

    const GraphicsPipelineDesc& getDesc() const override { return desc; }
};
using WebGPUComputePipeline =
    WebGPUObject<ComputePipeline, ComputePipelineDesc, wgpu::ComputePipeline>;

struct WebGPUSampler final : Sampler {
    std::shared_ptr<WebGPUContext> context;
    wgpu::Sampler handle;
    WebGPUSampler(std::shared_ptr<WebGPUContext> ctx, wgpu::Sampler native)
        : context(std::move(ctx)), handle(std::move(native)) {}
};

struct WebGPURenderTarget final : RenderTarget {
    std::shared_ptr<WebGPUContext> context;
    RenderPassDesc desc;
    int width = 0, height = 0;
    uint32_t samples = 0;
    WebGPURenderTarget(std::shared_ptr<WebGPUContext> ctx, RenderPassDesc input)
        : context(std::move(ctx)), desc(std::move(input)) {
        auto include = [&](TextureView* view) {
            auto& texture =
                *requireWebGPUObject<WebGPUTextureView>(view, context).texture;
            const auto& viewDesc = view->getDesc();
            int w = std::max(1, texture.getWidth() >> viewDesc.baseMipLevel);
            int h = std::max(1, texture.getHeight() >> viewDesc.baseMipLevel);
            if (!hasFlag(texture.getUsage(), TextureUsage::RenderAttachment))
                throw std::invalid_argument(
                    "attachment requires RenderAttachment usage");
            if (samples && (width != w || height != h ||
                            samples != texture.getSampleCount()))
                throw std::invalid_argument(
                    "attachment sizes/sample counts differ");
            width = w;
            height = h;
            samples = texture.getSampleCount();
        };
        for (const auto& color : desc.colorAttachments)
            include(color.view);
        if (desc.depthStencilAttachment)
            include(desc.depthStencilAttachment->view);
        if (!samples)
            throw std::invalid_argument("render pass has no attachments");
    }

    const RenderPassDesc& getDesc() const override { return desc; }
    int getWidth() const override { return width; }
    int getHeight() const override { return height; }
    uint32_t getSampleCount() const override { return samples; }
    void readAttachment(uint32_t attachment, const ColorReadback& readback) override {
        auto* source = desc.colorAttachments[attachment].view->getTexture();
        requireWebGPUObject<WebGPUTexture>(source, context).readBatch(readback);
    }
};

struct WebGPUEncoderState {
    bool active = false;
    bool finished = false;
    RenderCounters counters;
};

struct WebGPURenderPassEncoder final : RenderPassEncoder {
    std::shared_ptr<WebGPUContext> context;
    std::shared_ptr<WebGPUEncoderState> state;
    wgpu::RenderPassEncoder handle;
    std::vector<uint32_t> vertexSlots;
    using VertexBinding = std::pair<wgpu::Buffer, uint64_t>;
    std::map<uint32_t, VertexBinding> vertexBindings;
    std::vector<VertexBinding> appliedVertexBindings;
    bool verticesDirty = true;
    PrimitiveTopology topology = PrimitiveTopology::TriangleList;
    bool ended = false;

    void bindVertices() {
        if (!verticesDirty)
            return;
        appliedVertexBindings.resize(vertexSlots.size());
        for (uint32_t i = 0; i < vertexSlots.size(); ++i) {
            const auto found = vertexBindings.find(vertexSlots[i]);
            if (found == vertexBindings.end())
                throw std::logic_error("missing vertex buffer for WebGPU draw");
            if (appliedVertexBindings[i].first.Get() ==
                    found->second.first.Get() &&
                appliedVertexBindings[i].second == found->second.second)
                continue;
            handle.SetVertexBuffer(i, found->second.first,
                                   found->second.second);
            appliedVertexBindings[i] = found->second;
        }
        verticesDirty = false;
    }

    void check() const {
        if (ended || state->finished)
            throw std::logic_error("render pass has ended");
        if (context->validationEnabled)
            context->check();
    }

    void setViewport(float x, float y, float w, float h, float near,
                     float far) override {
        check();
        handle.SetViewport(x, y, w, h, near, far);
    }

    void setScissor(uint32_t x, uint32_t y, uint32_t w, uint32_t h) override {
        check();
        handle.SetScissorRect(x, y, w, h);
    }

    void setLineWidth(float width) override {
        check();
        if (width != 1)
            unsupported("wide lines");
    }

    void setPolygonMode(PolygonMode mode) override {
        check();
        if (mode != PolygonMode::Fill)
            unsupported("wireframe rasterization");
    }

    void setPipeline(GraphicsPipeline* pipeline) override {
        check();
        auto& native =
            requireWebGPUObject<WebGPUGraphicsPipeline>(pipeline, context);
        handle.SetPipeline(native.handle);
        topology = native.desc.primitive.topology;
        if (vertexSlots != native.vertexSlots) {
            vertexSlots = native.vertexSlots;
            verticesDirty = true;
        }
    }

    void setBindGroup(uint32_t groupIdx, BindGroup* group) override {
        check();
        handle.SetBindGroup(
            groupIdx,
            requireWebGPUObject<WebGPUBindGroup>(group, context).handle);
    }

    void setVertexBuffer(uint32_t slot, Buffer* buffer,
                         uint64_t offset) override {
        check();
        const VertexBinding binding{
            requireWebGPUObject<WebGPUBuffer>(buffer, context).handle, offset};
        auto& current = vertexBindings[slot];
        if (current.first.Get() != binding.first.Get() ||
            current.second != binding.second) {
            current = binding;
            verticesDirty = true;
        }
    }

    void setIndexBuffer(Buffer* buffer, IndexFormat format,
                        uint64_t offset) override {
        check();
        handle.SetIndexBuffer(
            requireWebGPUObject<WebGPUBuffer>(buffer, context).handle,
            format == IndexFormat::Uint16 ? wgpu::IndexFormat::Uint16
                                          : wgpu::IndexFormat::Uint32,
            offset);
    }

    void draw(uint32_t count, uint32_t instances, uint32_t first,
              uint32_t firstInstance) override {
        check();
        bindVertices();
        handle.Draw(count, instances, first, firstInstance);
        state->counters.recordDraw(topology, count, instances, false);
    }

    void drawIndexed(uint32_t count, uint32_t instances, uint32_t first,
                     int32_t base, uint32_t firstInstance) override {
        check();
        bindVertices();
        handle.DrawIndexed(count, instances, first, base, firstInstance);
        state->counters.recordDraw(topology, count, instances, true);
    }

    void drawIndexedIndirect(Buffer* arguments, uint64_t offset) override {
        check();
        validateIndirect(arguments, offset);
        bindVertices();
        handle.DrawIndexedIndirect(
            requireWebGPUObject<WebGPUBuffer>(arguments, context).handle, offset);
        // The indirect instance count stays on the device.
        ++state->counters.drawCalls;
        ++state->counters.indexedDrawCalls;
    }

    void end() override {
        check();
        handle.End();
        ended = true;
        state->active = false;
    }
};

struct WebGPUComputePassEncoder final : ComputePassEncoder {
    std::shared_ptr<WebGPUContext> context;
    std::shared_ptr<WebGPUEncoderState> state;
    wgpu::ComputePassEncoder handle;
    bool ended = false;
    void check() const {
        if (ended || state->finished)
            throw std::logic_error("compute pass has ended");
        if (context->validationEnabled)
            context->check();
    }

    void setPipeline(ComputePipeline* pipeline) override {
        check();
        handle.SetPipeline(
            requireWebGPUObject<WebGPUComputePipeline>(pipeline, context)
                .handle);
    }

    void setBindGroup(uint32_t groupIdx, BindGroup* group) override {
        check();
        handle.SetBindGroup(
            groupIdx,
            requireWebGPUObject<WebGPUBindGroup>(group, context).handle);
    }

    void dispatch(uint32_t x, uint32_t y, uint32_t z) override {
        check();
        handle.DispatchWorkgroups(x, y, z);
    }

    void end() override {
        check();
        handle.End();
        ended = true;
        state->active = false;
    }
};

struct WebGPUCommandBuffer final : CommandBuffer {
    std::shared_ptr<WebGPUContext> context;
    wgpu::CommandBuffer handle;
    bool submitted = false;
    RenderCounters counters;
};

struct WebGPUCommandEncoder final : CommandEncoder {
    std::shared_ptr<WebGPUContext> context;
    std::shared_ptr<WebGPUEncoderState> state =
        std::make_shared<WebGPUEncoderState>();
    wgpu::CommandEncoder handle;
    ProfileContext::CpuScope recordScope;
    explicit WebGPUCommandEncoder(std::shared_ptr<WebGPUContext> ctx)
        : context(std::move(ctx)),
          recordScope(context->profile->cpuScope("command_record")) {
        handle = context->device.CreateCommandEncoder();
    }

    void check() const {
        if (state->finished || state->active)
            throw std::logic_error(
                "command encoder is finished or has an active pass");
        if (context->validationEnabled)
            context->check();
    }

    void copyBufferToBuffer(Buffer& source, size_t sourceOffset, Buffer& destination,
                            size_t destinationOffset, size_t size) override {
        check();
        validateCopy(source, sourceOffset, destination, destinationOffset, size);
        handle.CopyBufferToBuffer(requireWebGPUObject<WebGPUBuffer>(&source, context).handle,
                                  sourceOffset,
                                  requireWebGPUObject<WebGPUBuffer>(&destination, context).handle,
                                  destinationOffset, size);
    }

    std::unique_ptr<ComputePassEncoder> beginComputePass() override {
        check();
        auto pass = std::make_unique<WebGPUComputePassEncoder>();
        pass->context = context;
        pass->state = state;
        pass->handle = handle.BeginComputePass();
        state->active = true;
        return pass;
    }

    std::unique_ptr<RenderPassEncoder>
    beginRenderPass(RenderTarget* target,
                    const ProfilePassOptions& options) override {
        if (options.context && options.context != context->profile.get())
            throw std::invalid_argument("render pass uses a foreign profiler");
        return CommandEncoder::beginRenderPass(target, options);
    }

    std::unique_ptr<RenderPassEncoder>
    beginRenderPass(RenderTarget* target) override {
        check();
        const auto& desc =
            requireWebGPUObject<WebGPURenderTarget>(target, context).desc;
        std::vector<wgpu::RenderPassColorAttachment> colors;
        for (const auto& color : desc.colorAttachments) {
            wgpu::RenderPassColorAttachment native;
            native.view =
                requireWebGPUObject<WebGPUTextureView>(color.view, context)
                    .handle;
            if (color.resolveTarget)
                native.resolveTarget = requireWebGPUObject<WebGPUTextureView>(
                                           color.resolveTarget, context)
                                           .handle;
            native.loadOp = color.loadOp == LoadOp::Clear ? wgpu::LoadOp::Clear
                                                          : wgpu::LoadOp::Load;
            native.storeOp = color.storeOp == StoreOp::Store
                                 ? wgpu::StoreOp::Store
                                 : wgpu::StoreOp::Discard;
            native.clearValue = {color.clearValue.r, color.clearValue.g,
                                 color.clearValue.b, color.clearValue.a};
            colors.push_back(native);
        }
        wgpu::RenderPassDescriptor native;
        native.label = desc.label.c_str();
        native.colorAttachmentCount = colors.size();
        native.colorAttachments = colors.data();
        wgpu::RenderPassDepthStencilAttachment depth;
        if (desc.depthStencilAttachment) {
            const auto& input = *desc.depthStencilAttachment;
            auto& view =
                requireWebGPUObject<WebGPUTextureView>(input.view, context);
            depth.view = view.handle;
            depth.depthLoadOp = input.depthLoadOp == LoadOp::Clear
                                    ? wgpu::LoadOp::Clear
                                    : wgpu::LoadOp::Load;
            depth.depthStoreOp = input.depthStoreOp == StoreOp::Store
                                     ? wgpu::StoreOp::Store
                                     : wgpu::StoreOp::Discard;
            depth.depthClearValue = input.depthClearValue;
            if (hasStencilAspect(view.desc.format)) {
                depth.stencilLoadOp = input.stencilLoadOp == LoadOp::Clear
                                          ? wgpu::LoadOp::Clear
                                          : wgpu::LoadOp::Load;
                depth.stencilStoreOp = input.stencilStoreOp == StoreOp::Store
                                           ? wgpu::StoreOp::Store
                                           : wgpu::StoreOp::Discard;
                depth.stencilClearValue = input.stencilClearValue;
            }
            native.depthStencilAttachment = &depth;
        }
        auto pass = std::make_unique<WebGPURenderPassEncoder>();
        pass->context = context;
        pass->state = state;
        pass->handle = handle.BeginRenderPass(&native);
        state->active = true;
        return pass;
    }

    std::unique_ptr<CommandBuffer> finish() override {
        auto result = std::make_unique<WebGPUCommandBuffer>();
        result->context = context;
        result->handle = finishNative();
        result->counters = state->counters;
        return result;
    }

    wgpu::CommandBuffer finishNative() {
        check();
        auto scope = context->profile->cpuScope("webgpu/finish_commands");
        auto result = handle.Finish();
        state->finished = true;
        context->check();
        scope.end();
        recordScope.end();
        return result;
    }
};

wgpu::ShaderModule shaderModule(WebGPUContext& ctx, const ShaderStage& stage) {
    wgpu::ShaderSourceWGSL wgsl;
    wgsl.code = stage.source.c_str();
    wgpu::ShaderModuleDescriptor desc;
    desc.nextInChain = &wgsl;
    auto module = ctx.device.CreateShaderModule(&desc);
    ctx.check();
    return module;
}

std::vector<uint8_t> mappedBytes(WebGPUContext& ctx, const wgpu::Buffer& buffer,
                                 size_t size) {
#ifdef __EMSCRIPTEN__
    // Reject before registering callbacks that borrow this stack frame.
    throw std::runtime_error(
        "Synchronous WebGPU readback is unavailable in the browser");
#else
    bool mapped = false;
    std::string message;
    ctx.wait(buffer.MapAsync(
        wgpu::MapMode::Read, 0, size, wgpu::CallbackMode::WaitAnyOnly,
        [&](wgpu::MapAsyncStatus status, wgpu::StringView reason) {
            mapped = status == wgpu::MapAsyncStatus::Success;
            message = stringOf(reason);
        }));
    if (!mapped)
        throw std::runtime_error("WebGPU readback failed: " + message);
    const void* data = buffer.GetConstMappedRange(0, size);
    if (!data)
        throw std::runtime_error("WebGPU mapped readback is empty");
    std::vector<uint8_t> bytes(size);
    std::memcpy(bytes.data(), data, size);
    buffer.Unmap();
    return bytes;
#endif
}

class WebGPUPixelReadback final : public PixelReadback {
  public:
    WebGPUPixelReadback(std::shared_ptr<WebGPUContext> context,
                        TextureView* view)
        : _context(std::move(context)),
          _completion(std::make_shared<Completion>()) {
        const auto& source =
            requireWebGPUObject<WebGPUTextureView>(view, _context);
        const auto& texture = *source.texture;
        _result.format = source.desc.format;
        _result.aspect = source.desc.aspect;
        const bool depth = _result.format == TextureFormat::Depth32Float;
        if ((!depth && _result.format != TextureFormat::RGBA8Unorm) ||
            !hasFlag(texture.getUsage(), TextureUsage::CopySrc) ||
            texture.getSampleCount() != 1 || source.desc.arrayLayerCount != 1 ||
            source.desc.mipLevelCount != 1 ||
            std::max(1, texture.getWidth() >> source.desc.baseMipLevel) != 1 ||
            std::max(1, texture.getHeight() >> source.desc.baseMipLevel) != 1)
            throw std::invalid_argument("Pixel readback requires a 1x1 RGBA8 "
                                        "or Depth32Float CopySrc view");
        _result.width = _result.height = 1;
        _result.componentCount = depth ? 1 : 4;
        wgpu::BufferDescriptor desc;
        desc.size = 256;
        desc.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
        _buffer = _context->device.CreateBuffer(&desc);
        wgpu::TexelCopyTextureInfo origin;
        origin.texture = texture.handle;
        origin.mipLevel = source.desc.baseMipLevel;
        origin.origin.z = source.desc.baseArrayLayer;
        origin.aspect = toWGPUTextureAspect(source.desc.aspect);
        wgpu::TexelCopyBufferInfo destination;
        destination.buffer = _buffer;
        destination.layout.bytesPerRow = 256;
        destination.layout.rowsPerImage = 1;
        wgpu::Extent3D extent{1, 1, 1};
        auto encoder = _context->device.CreateCommandEncoder();
        encoder.CopyTextureToBuffer(&origin, &destination, &extent);
        auto commands = encoder.Finish();
        _context->queue.Submit(1, &commands);
        // The browser event loop completes mapping; no WaitAny or CPU wait.
        _buffer.MapAsync(
            wgpu::MapMode::Read, 0, 256, wgpu::CallbackMode::AllowSpontaneous,
            [completion = _completion](wgpu::MapAsyncStatus status,
                                       wgpu::StringView reason) {
                completion->status = status;
                completion->message = stringOf(reason);
                completion->done.store(true, std::memory_order_release);
            });
    }
    ~WebGPUPixelReadback() override { _buffer.Destroy(); }
    std::optional<TextureReadback> poll() override {
        if (std::this_thread::get_id() != _ownerThread)
            throw std::runtime_error(
                "Pixel readback must use its creating thread");
        _context->check();
        if (_consumed || !_completion->done.load(std::memory_order_acquire))
            return std::nullopt;
        if (_completion->status != wgpu::MapAsyncStatus::Success)
            throw std::runtime_error("Pixel readback failed: " +
                                     _completion->message);
        const auto* bytes =
            static_cast<const uint8_t*>(_buffer.GetConstMappedRange(0, 256));
        if (!bytes)
            throw std::runtime_error("Mapped pixel is empty");
        _result.values.resize(_result.componentCount);
        if (_result.componentCount == 1)
            std::memcpy(_result.values.data(), bytes, sizeof(float));
        else
            for (int i = 0; i < 4; ++i)
                _result.values[i] = bytes[i] / 255.0f;
        _buffer.Unmap();
        _consumed = true;
        return std::move(_result);
    }

  private:
    struct Completion {
        std::atomic<bool> done{false};
        wgpu::MapAsyncStatus status = wgpu::MapAsyncStatus::Error;
        std::string message;
    };
    std::shared_ptr<WebGPUContext> _context;
    std::shared_ptr<Completion> _completion;
    wgpu::Buffer _buffer;
    TextureReadback _result;
    const std::thread::id _ownerThread = std::this_thread::get_id();
    bool _consumed = false;
};

class WebGPUImageReadback final : public ImageReadback {
  public:
    explicit WebGPUImageReadback(std::shared_ptr<WebGPUContext> context,
                                 size_t capacity = 3)
        : _context(std::move(context)), _slots(capacity) {}

    ~WebGPUImageReadback() override {
        // Cancel pending maps. Callbacks retain only their completion storage,
        // so late cancellation cannot access this queue or the source texture.
        for (auto& slot : _slots)
            if (slot.buffer)
                slot.buffer.Destroy();
    }

    bool request(Texture* source, uint64_t requestId, bool flipY) override {
        auto& texture = requireWebGPUObject<WebGPUTexture>(source, _context);
        return enqueue(texture, requestId, {nullptr, flipY, false});
    }

    std::optional<ImageReadbackResult> poll() override {
        return collect(false, false);
    }

    void read(const WebGPUTexture& texture, const ColorReadback& readback) {
#ifdef __EMSCRIPTEN__
        throw std::runtime_error(
            "Synchronous WebGPU readback is unavailable in the browser");
#else
        if (!enqueue(texture, 0, readback))
            throw std::logic_error("WebGPU synchronous readback is already pending");
        if (readback.last())
            collect(true, readback.withAlpha, readback.pixels, readback.lastHeight);
#endif
    }

  private:
    bool enqueue(const WebGPUTexture& texture, uint64_t requestId,
                 const ColorReadback& readback) {
        requireOwnerThread();
        _context->check();
        if (_pending == _slots.size())
            return false;
        const auto format = texture.getFormat();
        const bool bgra = format == TextureFormat::BGRA8Unorm ||
                          format == TextureFormat::BGRA8UnormSrgb;
        if ((!bgra && format != TextureFormat::RGBA8Unorm &&
             format != TextureFormat::RGBA8UnormSrgb) ||
            texture.getSampleCount() != 1 ||
            texture.getDimension() != TextureDimension::D2 ||
            !hasFlag(texture.getUsage(), TextureUsage::CopySrc))
            throw std::invalid_argument(
                "Image readback requires a single-sample RGBA8/BGRA8 CopySrc texture");

        auto& slot = _slots[_write];
        // WebGPU texture-to-buffer copies require 256-byte row alignment.
        const uint64_t pitch =
            (uint64_t(texture.getWidth()) * 4 + 255) & ~uint64_t(255);
        if (pitch > UINT32_MAX)
            throw std::invalid_argument("Image readback row pitch overflow");
        const uint64_t imageBytes = pitch * texture.getHeight();
        const uint64_t size = imageBytes * readback.count;
        if (!slot.buffer || slot.buffer.GetSize() < size) {
            wgpu::BufferDescriptor desc;
            desc.size = size;
            desc.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
            slot.buffer = _context->device.CreateBuffer(&desc);
        }
        slot.size = size;
        slot.count = readback.count;
        slot.width = texture.getWidth();
        slot.height = texture.getHeight();
        slot.pitch = static_cast<uint32_t>(pitch);
        slot.requestId = requestId;
        slot.flipY = readback.flipY;
        slot.bgra = bgra;
        slot.completion->status = wgpu::MapAsyncStatus::Error;
        slot.completion->message.clear();

        wgpu::TexelCopyTextureInfo origin;
        origin.texture = texture.handle;
        wgpu::TexelCopyBufferInfo destination;
        destination.buffer = slot.buffer;
        destination.layout.offset = readback.imageIdx * imageBytes;
        destination.layout.bytesPerRow = slot.pitch;
        destination.layout.rowsPerImage = slot.height;
        wgpu::Extent3D extent{uint32_t(slot.width), uint32_t(slot.height), 1};
        auto encoder = _context->device.CreateCommandEncoder();
        encoder.CopyTextureToBuffer(&origin, &destination, &extent);
        auto commands = encoder.Finish();
        _context->queue.Submit(1, &commands);
        // Reuse the texture for the next view. Map the buffer only once.
        if (!readback.last())
            return true;
#ifdef __EMSCRIPTEN__
        // The browser resolves maps between animation frames without WaitAny.
        slot.completion->done.store(false, std::memory_order_relaxed);
        constexpr auto mode = wgpu::CallbackMode::AllowSpontaneous;
#else
        constexpr auto mode = wgpu::CallbackMode::WaitAnyOnly;
#endif
        slot.future = slot.buffer.MapAsync(
            wgpu::MapMode::Read, 0, size, mode,
            [completion = slot.completion](wgpu::MapAsyncStatus status,
                                            wgpu::StringView reason) {
                completion->status = status;
                completion->message = stringOf(reason);
#ifdef __EMSCRIPTEN__
                completion->done.store(true, std::memory_order_release);
#endif
            });
        _write = (_write + 1) % _slots.size();
        ++_pending;
        return true;
    }

    std::optional<ImageReadbackResult> collect(bool wait, bool withAlpha,
                                                uint8_t* destination = nullptr,
                                                int lastHeight = 0) {
        requireOwnerThread();
        _context->check();
        if (!_pending)
            return std::nullopt;
        auto& slot = _slots[_read];
#ifdef __EMSCRIPTEN__
        if (!slot.completion->done.load(std::memory_order_acquire))
            return std::nullopt;
#else
        const auto status =
            _context->instance.WaitAny(slot.future, wait ? UINT64_MAX : 0);
        if (!wait && status == wgpu::WaitStatus::TimedOut)
            return std::nullopt;
        if (status != wgpu::WaitStatus::Success) {
            consume(slot);
            throw std::runtime_error("WebGPU image readback wait failed");
        }
#endif
        if (slot.completion->status != wgpu::MapAsyncStatus::Success) {
            const auto message = slot.completion->message;
            consume(slot);
            throw std::runtime_error("WebGPU image readback failed: " + message);
        }
        const auto* bytes = static_cast<const uint8_t*>(
            slot.buffer.GetConstMappedRange(0, slot.size));
        if (!bytes) {
            consume(slot);
            throw std::runtime_error("WebGPU mapped image is empty");
        }

        ImageReadbackResult result;
        result.requestId = slot.requestId;
        result.width = slot.width;
        result.height = slot.height;
        if (!destination) {
            result.pixels.resize(size_t(slot.width) * slot.height * slot.count *
                                 colorChannels(withAlpha));
            destination = result.pixels.data();
        }
        copyColorRows(bytes, destination, slot.width, slot.height, slot.pitch,
                      slot.count, !slot.flipY,
                      slot.bgra ? ReadbackLayout::BGRA : ReadbackLayout::RGBA,
                      withAlpha, lastHeight);
        consume(slot);
        return result;
    }

    struct Completion {
#ifdef __EMSCRIPTEN__
        std::atomic<bool> done{false};
#endif
        wgpu::MapAsyncStatus status = wgpu::MapAsyncStatus::Error;
        std::string message;
    };
    struct Slot {
        wgpu::Buffer buffer;
        wgpu::Future future;
        // Reuse after completion; pending callbacks retain it if the queue dies.
        std::shared_ptr<Completion> completion = std::make_shared<Completion>();
        uint64_t size = 0, requestId = 0;
        size_t count = 1;
        int width = 0, height = 0;
        uint32_t pitch = 0;
        bool flipY = true, bgra = false;
    };
    void consume(Slot& slot) {
        slot.buffer.Unmap();
        _read = (_read + 1) % _slots.size();
        --_pending;
    }
    void requireOwnerThread() const {
        if (std::this_thread::get_id() != _ownerThread)
            throw std::runtime_error("Image readback must use its creating thread");
    }
    std::shared_ptr<WebGPUContext> _context;
    const std::thread::id _ownerThread = std::this_thread::get_id();
    std::vector<Slot> _slots;
    size_t _read = 0, _write = 0, _pending = 0;
};

void WebGPUTexture::readBatch(const ColorReadback& readback) {
    if (!batchReadback)
        batchReadback = std::make_unique<WebGPUImageReadback>(context, 1);
    batchReadback->read(*this, readback);
}

} // namespace

struct WebGPUDevice::Impl {
    std::shared_ptr<WebGPUContext> context;
#if defined(KANGENGINE_USE_CUDA) && defined(__linux__)
    std::vector<VulkanCudaTransforms::Part> cudaParts;
#endif
    std::unique_ptr<WebGPUImageReadback> syncReadback;
    GLFWwindow* window = nullptr;
#ifdef __EMSCRIPTEN__
    std::string canvasSelector;
#endif
    wgpu::Surface surface;
    wgpu::SurfaceConfiguration config;
    wgpu::PresentMode unsynchronizedMode = wgpu::PresentMode::Fifo;
    bool presentationDirty = false;
    bool frameActive = false;
    bool surfaceAcquisitionAttempted = false;
    bool surfaceWasVisible = false;
    std::unique_ptr<WebGPUTexture> currentSurfaceTexture;
    std::unique_ptr<WebGPUTextureView> currentSurfaceView;
    std::string adapter;
    std::map<TextureFormat, wgpu::RenderPipeline> mipmapPipelines;
    wgpu::Sampler mipmapSampler;
};

WebGPUDevice::WebGPUDevice() = default;
WebGPUDevice::~WebGPUDevice() { shutdown(); }
void WebGPUDevice::initialize() { initialize(nullptr); }

void WebGPUDevice::initialize(GLFWwindow* window) {
#ifdef __EMSCRIPTEN__
    throw std::logic_error(
        "Browser WebGPU requires asynchronous canvas initialization");
#else
    if (_impl) {
        if (_impl->window != window)
            throw std::logic_error("WebGPU device is already initialized");
        return;
    }

    // Create the instance and optional platform surface before adapter
    // selection.
    auto impl = std::make_unique<Impl>();
    auto ctx = std::make_shared<WebGPUContext>();
    ctx->profile = profileContext();
    ctx->validationEnabled = _validationEnabled;
    impl->context = ctx;
    impl->window = window;
    const auto timedWait = wgpu::InstanceFeatureName::TimedWaitAny;
    wgpu::InstanceDescriptor instanceDesc;
    instanceDesc.requiredFeatureCount = 1;
    instanceDesc.requiredFeatures = &timedWait;
    ctx->instance = wgpu::CreateInstance(&instanceDesc);
    if (!ctx->instance)
        throw std::runtime_error("Dawn instance creation failed");
    if (window) {
        if (glfwGetWindowAttrib(window, GLFW_CLIENT_API) != GLFW_NO_API)
            throw std::invalid_argument("WebGPU requires a GLFW_NO_API window");
        impl->surface = createGlfwSurface(ctx->instance, window);
    }

    wgpu::RequestAdapterOptions options;
#ifdef __APPLE__
    options.backendType = wgpu::BackendType::Metal;
#else
    options.backendType = wgpu::BackendType::Vulkan;
#endif
    options.compatibleSurface = impl->surface;
    options.powerPreference = wgpu::PowerPreference::HighPerformance;
    std::string failure;
    ctx->wait(ctx->instance.RequestAdapter(
        &options, wgpu::CallbackMode::WaitAnyOnly,
        [&](wgpu::RequestAdapterStatus status, wgpu::Adapter adapter,
            wgpu::StringView message) {
            if (status == wgpu::RequestAdapterStatus::Success)
                ctx->adapter = std::move(adapter);
            else
                failure = stringOf(message);
        }));
    if (!ctx->adapter)
        throw std::runtime_error("Dawn adapter request failed: " + failure);
    wgpu::AdapterInfo info;
    ctx->adapter.GetInfo(&info);
    if (info.adapterType == wgpu::AdapterType::CPU)
        throw std::runtime_error("WebGPU requires a hardware GPU adapter");
    impl->adapter = stringOf(info.device) + " / " + stringOf(info.description);
    ctx->profile->setDeviceMetadata(
        {{"gpu", stringOf(info.device)},
         {"vendor", stringOf(info.vendor)},
         {"driver_description", stringOf(info.description)},
         {"native_backend", options.backendType == wgpu::BackendType::Metal
                                ? "metal"
                                : "vulkan"}});

    // Error callbacks retain their storage for the entire native device
    // lifetime.
    wgpu::DeviceDescriptor deviceDesc;
#if defined(KANGENGINE_USE_CUDA) && defined(__linux__)
    const wgpu::FeatureName sharing[] = {wgpu::FeatureName::SharedTextureMemoryOpaqueFD,
                                        wgpu::FeatureName::SharedFenceVkSemaphoreOpaqueFD};
    ctx->cudaImages = info.vendorID == 0x10de && ctx->adapter.HasFeature(sharing[0]) &&
                      ctx->adapter.HasFeature(sharing[1]);
    if (ctx->cudaImages) {
        deviceDesc.requiredFeatures = sharing;
        deviceDesc.requiredFeatureCount = std::size(sharing);
    }
#endif
    deviceDesc.SetUncapturedErrorCallback(
        [](const wgpu::Device&, wgpu::ErrorType, wgpu::StringView message,
           WebGPUErrorState* state) {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->error += stringOf(message) + "\n";
        },
        ctx->errors.get());
    deviceDesc.SetDeviceLostCallback(
        wgpu::CallbackMode::AllowSpontaneous,
        [state = ctx->errors](const wgpu::Device&,
                              wgpu::DeviceLostReason reason,
                              wgpu::StringView message) {
            if (reason == wgpu::DeviceLostReason::Destroyed ||
                reason == wgpu::DeviceLostReason::CallbackCancelled)
                return;
            std::lock_guard<std::mutex> lock(state->mutex);
            state->lost = true;
            state->error += stringOf(message) + "\n";
        });
    ctx->wait(ctx->adapter.RequestDevice(
        &deviceDesc, wgpu::CallbackMode::WaitAnyOnly,
        [&](wgpu::RequestDeviceStatus status, wgpu::Device device,
            wgpu::StringView message) {
            if (status == wgpu::RequestDeviceStatus::Success)
                ctx->device = std::move(device);
            else
                failure = stringOf(message);
        }));
    if (!ctx->device)
        throw std::runtime_error("Dawn device request failed: " + failure);
    ctx->initializeQueue();
    _maxStorageBufferBindingSize = ctx->limits.maxStorageBufferBindingSize;

    // Scene output is already gamma encoded before presentation.
    if (impl->surface) {
        wgpu::SurfaceCapabilities caps;
        if (impl->surface.GetCapabilities(ctx->adapter, &caps) !=
            wgpu::Status::Success)
            throw std::runtime_error("Dawn surface capabilities unavailable");
        auto end = caps.formats + caps.formatCount;
        if (std::find(caps.formats, end, wgpu::TextureFormat::BGRA8Unorm) !=
            end)
            impl->config.format = wgpu::TextureFormat::BGRA8Unorm;
        else if (std::find(caps.formats, end,
                           wgpu::TextureFormat::RGBA8Unorm) != end)
            impl->config.format = wgpu::TextureFormat::RGBA8Unorm;
        else
            throw std::runtime_error(
                "surface has no supported linear RGBA/BGRA format");
        impl->config.device = ctx->device;
        impl->config.usage = wgpu::TextureUsage::RenderAttachment;
        impl->config.presentMode = wgpu::PresentMode::Fifo;
        const auto modesEnd = caps.presentModes + caps.presentModeCount;
        for (auto mode :
             {wgpu::PresentMode::Immediate, wgpu::PresentMode::Mailbox}) {
            if (std::find(caps.presentModes, modesEnd, mode) != modesEnd) {
                impl->unsynchronizedMode = mode;
                break;
            }
        }
        impl->config.alphaMode = wgpu::CompositeAlphaMode::Auto;
    }
    _impl = std::move(impl);
    std::cout << "WebGPU Device initialized" << std::endl;
#endif
}

#ifdef __EMSCRIPTEN__
void WebGPUDevice::initializeCanvas(wgpu::Instance instance,
                                    wgpu::Adapter adapter, wgpu::Device device,
                                    wgpu::Surface surface,
                                    const std::string& selector) {
    if (_impl)
        throw std::logic_error("WebGPU device is already initialized");
    if (!instance || !adapter || !device || !surface || selector.empty())
        throw std::invalid_argument(
            "Canvas initialization requires ready WebGPU handles");
    auto impl = std::make_unique<Impl>();
    auto ctx = std::make_shared<WebGPUContext>();
    ctx->instance = std::move(instance);
    ctx->adapter = std::move(adapter);
    ctx->device = std::move(device);
    ctx->initializeQueue();
    _maxStorageBufferBindingSize = ctx->limits.maxStorageBufferBindingSize;
    ctx->profile = profileContext();
    ctx->validationEnabled = _validationEnabled;
    impl->context = ctx;
    impl->surface = std::move(surface);
    impl->canvasSelector = selector;

    wgpu::AdapterInfo info;
    ctx->adapter.GetInfo(&info);
    impl->adapter = stringOf(info.vendor) + " / " + stringOf(info.architecture);
    wgpu::SurfaceCapabilities caps;
    if (impl->surface.GetCapabilities(ctx->adapter, &caps) !=
            wgpu::Status::Success ||
        caps.formatCount == 0)
        throw std::runtime_error("Canvas surface capabilities unavailable");
    // Emdawnwebgpu lists the browser's preferred canvas format first.
    impl->config.format = caps.formats[0];
    if (impl->config.format != wgpu::TextureFormat::BGRA8Unorm &&
        impl->config.format != wgpu::TextureFormat::RGBA8Unorm)
        throw std::runtime_error("Canvas requires a linear RGBA/BGRA format");
    impl->config.device = ctx->device;
    impl->config.usage = wgpu::TextureUsage::RenderAttachment;
    impl->config.presentMode = wgpu::PresentMode::Fifo;
    impl->config.alphaMode = wgpu::CompositeAlphaMode::Opaque;
    _impl = std::move(impl);
}
#endif

void WebGPUDevice::shutdown() {
    if (!_impl)
        return;
    _impl->currentSurfaceView.reset();
    _impl->currentSurfaceTexture.reset();
    if (_impl->surface && _impl->config.width)
        _impl->surface.Unconfigure();
    // Dawn's surface destructor can enqueue swapchain releases even after
    // Unconfigure. Drain them before GLFW closes the display, even when a
    // texture wrapper still holds the context.
    auto context = std::move(_impl->context);
    _impl.reset();
    context->destroyDevice();
    std::cout << "WebGPU Device shutdown" << std::endl;
}

std::unique_ptr<RenderTarget>
WebGPUDevice::createPresentationTarget(LoadOp loadOp, ClearColor clearValue) {
    auto* view = acquireSurfaceView();
    if (!view)
        return nullptr;
    RenderPassDesc desc;
    desc.label = "presentation";
    desc.colorAttachments = {
        {view, nullptr, loadOp, StoreOp::Store, clearValue}};
    return createRenderTarget(desc);
}

bool WebGPUDevice::supportsCompute() const { return true; }

#if defined(KANGENGINE_USE_CUDA) && defined(__linux__)
namespace {
class WebGPUImageOutput final : public CudaImageOutput {
  public:
    WebGPUImageOutput(std::shared_ptr<WebGPUContext> context, int deviceId)
        : CudaImageOutput(deviceId), _context(std::move(context)) {
        _limit = _context->limits.maxTextureDimension2D;
    }

    void capture(const CudaImageBatch& batch, size_t view, Framebuffer* color,
                 RenderTarget* surfaces, CommandEncoder* shared) override {
        if (!view)
            prepare(batch);
        const size_t slot = view % _capacity;
        const bool flush = slot + 1 == _capacity || view + 1 == batch.count;
        const wgpu::Extent3D extent{uint32_t(batch.width), uint32_t(batch.height), 1};
        auto* group = shared ? &requireWebGPUObject<WebGPUCommandEncoder>(shared, _context) : nullptr;
        auto encoder = group ? group->handle : _context->device.CreateCommandEncoder();
        uint32_t tile = uint32_t(slot * batch.planes());
        wgpu::TexelCopyTextureInfo target;
        target.texture = _stage && !flush ? _local : _image->texture;
        // Copy the staged prefix first. The final atlas overwrites any row padding.
        if (_stage && flush && slot) {
            wgpu::TexelCopyTextureInfo src;
            src.texture = _local;
            const auto used = tileExtent(tile, extent.width, extent.height);
            encoder.CopyTextureToTexture(&src, &target, &used);
        }
        auto copy = [&](Texture* source) {
            wgpu::TexelCopyTextureInfo origin;
            origin.texture = requireWebGPUObject<WebGPUTexture>(source, _context).handle;
            target.origin = {(tile % _columns) * extent.width, (tile / _columns) * extent.height, 0};
            encoder.CopyTextureToTexture(&origin, &target, &extent);
            ++tile;
        };
        if (color)
            copy(color->getColorTexture());
        if (surfaces)
            for (const auto& attachment : surfaces->getDesc().colorAttachments)
                copy(attachment.view->getTexture());

        auto commands = group ? group->finishNative() : encoder.Finish();
        if (group)
            _context->profile->recordDrawCounters(group->state->counters);
        // Direct writes keep WebGPU ownership across ordered submits to disjoint slots.
        if (_stage ? flush : slot == 0)
            _image->begin();
        _context->queue.Submit(1, &commands);
        _context->check();
        if (flush)
            _image->finish(batch, view - slot, slot + 1, _columns);
    }

  private:
    wgpu::Extent3D tileExtent(uint32_t tiles, uint32_t width, uint32_t height) const {
        return {std::min(tiles, _columns) * width, ((tiles + _columns - 1) / _columns) * height, 1};
    }

    void prepare(const CudaImageBatch& batch) {
        const uint32_t width = batch.width, height = batch.height;
        const uint32_t planes = batch.planes();
        const uint32_t columns = _limit / width;
        _capacity = std::min(cudaImageCapacity(batch),
                             size_t(columns) * (_limit / height) / planes);
        if (!_capacity)
            throw std::invalid_argument("Camera outputs exceed the WebGPU shared texture limit");
        // Grow only if the existing allocation cannot hold the new tile grid.
        _columns = _image ? _image->texture.GetWidth() / width : 0;
        const uint32_t tiles = uint32_t(_capacity) * planes;
        if (!_columns || size_t(_columns) * (_image->texture.GetHeight() / height) < tiles) {
            const uint32_t rows = (tiles + columns - 1) / columns;
            _columns = (tiles + rows - 1) / rows;
            auto image = std::make_unique<VulkanCudaImage>();
            image->initialize(_context->device, _context->adapter, deviceId,
                              width * _columns, height * rows);
            _context->check();
            _image = std::move(image);
        }

        // Dawn exports a semaphore per submit touching shared memory. Combine
        // small copies locally, but never allocate a second large shared-image-sized texture.
        const auto prefix = tileExtent(tiles - planes, width, height);
        _stage = _capacity > 1 && size_t(prefix.width) * prefix.height * 4 <= CudaImageStagingBytes;
        if (_stage && (!_local || _local.GetWidth() < prefix.width || _local.GetHeight() < prefix.height)) {
            wgpu::TextureDescriptor desc;
            desc.size = prefix;
            desc.format = wgpu::TextureFormat::RGBA8Unorm;
            desc.usage = wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::CopySrc;
            _local = _context->device.CreateTexture(&desc);
            _context->check();
        }
    }

    std::shared_ptr<WebGPUContext> _context;
    std::unique_ptr<VulkanCudaImage> _image;
    uint32_t _limit = 0, _columns = 0;
    size_t _capacity = 0;
    bool _stage = false;
    wgpu::Texture _local;
};
} // namespace

bool WebGPUDevice::supportsCudaImageBatch() const {
    return _impl && _impl->context->cudaImages;
}

std::unique_ptr<CudaImageOutput> WebGPUDevice::createCudaImageOutput(int deviceId) {
    return std::make_unique<WebGPUImageOutput>(_impl->context, deviceId);
}

bool WebGPUDevice::canMapCudaBuffers(int deviceId,
                                     const std::vector<size_t>& sizes) const {
    if (!supportsCudaImageBatch() || sizes.empty())
        return false;
    const auto& ctx = *_impl->context;
    size_t remaining = ctx.limits.maxTextureDimension2D;
    for (size_t bytes : sizes) {
        const size_t rows = VulkanCudaTransforms::rows(bytes);
        if (!bytes || bytes > ctx.limits.maxBufferSize || bytes % 4 ||
            rows > remaining)
            return false;
        remaining -= rows;
    }
    return VulkanImageExport(ctx.device).findAdapter(deviceId, ctx.adapter) !=
           VK_NULL_HANDLE;
}

bool WebGPUDevice::mapCudaBuffers(const std::vector<Buffer*>& buffers,
                                  std::vector<Sim::GpuArrayView>& views,
                                  int deviceId, uint64_t streamHandle) {
    if (buffers.size() != views.size())
        throw std::invalid_argument(
            "CUDA mapping requires one view per buffer");
    if (buffers.empty())
        return true;
    if (!supportsCudaImageBatch())
        return false;

    const auto& ctx = _impl->context;
    auto& parts = _impl->cudaParts;
    parts.resize(views.size());
    size_t height = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        auto& dst = requireWebGPUObject<WebGPUBuffer>(buffers[i], ctx);
        const size_t bytes = views[i].byteSize();
        if (dst.cudaMapped || !hasFlag(dst.desc.usage, BufferUsage::CopyDst) ||
            !bytes || bytes % 4 || bytes > dst.getSize())
            throw std::invalid_argument(
                "Invalid WebGPU CUDA transform destination");
        parts[i] = {bytes, height};
        height += VulkanCudaTransforms::rows(bytes);
    }
    if (height > ctx->limits.maxTextureDimension2D)
        throw std::invalid_argument(
            "CUDA transforms exceed the WebGPU shared texture limit");

    CudaInteropDevice device(deviceId);
    checkCudaInterop(device.status, "select CUDA mapping device");
    auto stream = reinterpret_cast<cudaStream_t>(streamHandle);
    auto& batch = static_cast<WebGPUBuffer*>(buffers.front())->cudaTransforms;
    if (!batch || batch->capacity() < height || batch->deviceId != deviceId) {
        auto next = std::make_unique<VulkanCudaTransforms>(deviceId);
        next->initialize(ctx->device, ctx->adapter, ctx->queue,
                         uint32_t(height), stream);
        ctx->check();
        batch = std::move(next);

        // Retire standalone allocations only when growing the shared batch.
        // Subsequent individual syncs can keep their own allocations again.
        for (size_t i = 1; i < buffers.size(); ++i)
            static_cast<WebGPUBuffer*>(buffers[i])->cudaTransforms.reset();
    }
    batch->map(buffers, views, parts, uint32_t(height), stream);
    for (auto* buffer : buffers)
        static_cast<WebGPUBuffer*>(buffer)->cudaMapped = true;
    return true;
}

void WebGPUDevice::unmapCudaBuffers(const std::vector<Buffer*>& buffers,
                                    int deviceId, uint64_t streamHandle) {
    if (buffers.empty())
        return;
    const auto& ctx = _impl->context;
    auto& first = requireWebGPUObject<WebGPUBuffer>(buffers.front(), ctx);
    auto stream = reinterpret_cast<cudaStream_t>(streamHandle);
    if (!first.cudaMapped || !first.cudaTransforms ||
        !first.cudaTransforms->matches(buffers, deviceId, stream))
        throw std::invalid_argument(
            "CUDA unmap must match the mapped buffers, device and stream");

    CudaInteropDevice device(deviceId);
    checkCudaInterop(device.status, "select CUDA unmapping device");
    for (auto* buffer : buffers)
        static_cast<WebGPUBuffer*>(buffer)->cudaMapped = false;
    try {
        first.cudaTransforms->unmap(
            ctx->device, ctx->queue, [](Buffer* buffer) {
                return static_cast<WebGPUBuffer*>(buffer)->handle;
            });
        ctx->check();
        if (ctx->profile->active()) {
            ctx->profile->setMetadata("cuda_transform_path",
                                      "vulkan_shared_texture");
            ctx->profile->recordExternalCopy(
                first.cudaTransforms->payloadBytes());
        }
    } catch (...) {
        cudaStreamSynchronize(stream);
        first.cudaTransforms.reset();
        throw;
    }
}
#endif
bool WebGPUDevice::supportsImageReadback() const { return true; }
std::unique_ptr<ImageReadback> WebGPUDevice::createImageReadback() {
    checkError();
    return std::make_unique<WebGPUImageReadback>(_impl->context);
}
void WebGPUDevice::setValidationEnabled(bool enabled) {
    _validationEnabled = enabled;
    if (_impl)
        _impl->context->validationEnabled = enabled;
}
std::string WebGPUDevice::adapterName() const {
    return _impl ? _impl->adapter : std::string{};
}

TextureView* WebGPUDevice::currentSurfaceView() const {
    return _impl ? _impl->currentSurfaceView.get() : nullptr;
}

void WebGPUDevice::beginFrame() {
    checkError();
    if (_impl->frameActive)
        throw std::logic_error("WebGPU frame is already active");
    _impl->frameActive = true;
    _impl->surfaceAcquisitionAttempted = false;
}

TextureView* WebGPUDevice::acquireSurfaceView() {
    checkError();
    if (!_impl->frameActive)
        throw std::logic_error("WebGPU presentation requires an active frame");
    if (_impl->surfaceAcquisitionAttempted)
        return currentSurfaceView();
    _impl->surfaceAcquisitionAttempted = true;
    if (!_impl->surface)
        return nullptr;

    int width, height;
#ifdef __EMSCRIPTEN__
    if (emscripten_get_canvas_element_size(_impl->canvasSelector.c_str(),
                                           &width, &height) !=
        EMSCRIPTEN_RESULT_SUCCESS)
        throw std::runtime_error("Canvas size is unavailable");
#else
    // Previously visible Metal drawables can stall while their window is
    // occluded. Preserve initial hidden-window rendering for offscreen callers.
    // See https://github.com/gfx-rs/wgpu/issues/8309.
    if (isGlfwSurfaceVisible(_impl->window))
        _impl->surfaceWasVisible = true;
    else if (_impl->surfaceWasVisible)
        return nullptr;

    glfwGetFramebufferSize(_impl->window, &width, &height);
#endif
    if (width <= 0 || height <= 0)
        return nullptr;

    if (_impl->presentationDirty ||
        _impl->config.width != static_cast<uint32_t>(width) ||
        _impl->config.height != static_cast<uint32_t>(height)) {
        _impl->config.width = width;
        _impl->config.height = height;
        _impl->surface.Configure(&_impl->config);
        _impl->presentationDirty = false;
    }

    wgpu::SurfaceTexture current;
    {
        auto scope = profileContext()->cpuScope("webgpu/acquire_surface");
        _impl->surface.GetCurrentTexture(&current);
    }
    if (current.status == wgpu::SurfaceGetCurrentTextureStatus::Timeout)
        return nullptr;
    if (current.status == wgpu::SurfaceGetCurrentTextureStatus::Outdated ||
        current.status == wgpu::SurfaceGetCurrentTextureStatus::Lost) {
        _impl->surface.Configure(&_impl->config);
        return nullptr;
    }
    if (current.status !=
            wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal &&
        current.status !=
            wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal)
        throw std::runtime_error("Dawn surface acquisition failed");

    TextureResourceDesc desc;
    desc.extent = {current.texture.GetWidth(), current.texture.GetHeight(), 1};
    desc.format = _impl->config.format == wgpu::TextureFormat::BGRA8Unorm
                      ? TextureFormat::BGRA8Unorm
                      : TextureFormat::RGBA8Unorm;
    desc.usage = TextureUsage::RenderAttachment;
    _impl->currentSurfaceTexture = std::make_unique<WebGPUTexture>(
        _impl->context, desc, std::move(current.texture));
    _impl->currentSurfaceView = std::make_unique<WebGPUTextureView>(
        *_impl->currentSurfaceTexture, TextureViewDesc{});
    return currentSurfaceView();
}

void WebGPUDevice::endFrame() {
    checkError();
    if (_impl->currentSurfaceView) {
#ifndef __EMSCRIPTEN__
        _impl->surface.Present();
#endif
        _impl->currentSurfaceView.reset();
        _impl->currentSurfaceTexture.reset();
    }
    _impl->frameActive = false;

#ifndef __EMSCRIPTEN__
    // ProcessEvents can flush Metal uploads; poll after presentation instead
    // of splitting uploads after every RHI operation.
    {
        auto scope = profileContext()->cpuScope("webgpu/process_events");
        _impl->context->instance.ProcessEvents();
    }
#endif
    checkError();
}

void WebGPUDevice::abortFrame() noexcept {
    if (!_impl)
        return;
    _impl->frameActive = false;
    if (!_impl->currentSurfaceTexture)
        return;
    _impl->currentSurfaceView.reset();
    _impl->currentSurfaceTexture.reset();
    // Unconfigure discards the surface's acquired image. Reacquire next frame.
    _impl->surface.Unconfigure();
    _impl->config.width = 0;
    _impl->config.height = 0;
}

bool WebGPUDevice::setVSync(bool enabled) {
    checkError();
    if (!_impl->surface)
        return false;
    const auto mode =
        enabled ? wgpu::PresentMode::Fifo : _impl->unsynchronizedMode;
    if (_impl->config.presentMode != mode) {
        _impl->config.presentMode = mode;
        _impl->presentationDirty = true;
    }
    const char* name = mode == wgpu::PresentMode::Immediate ? "immediate"
                       : mode == wgpu::PresentMode::Mailbox ? "mailbox"
                                                            : "fifo";
    auto metadata = profileContext()->deviceMetadata();
    metadata["present_mode"] = name;
    profileContext()->setDeviceMetadata(std::move(metadata));
    return mode == wgpu::PresentMode::Fifo;
}

void WebGPUDevice::checkError() {
    if (!_impl)
        throw std::logic_error("WebGPU device is not initialized");
    _impl->context->check();
}

std::unique_ptr<Buffer> WebGPUDevice::createBuffer(const BufferDesc& desc,
                                                   const void* data) {
    checkError();
    return std::make_unique<WebGPUBuffer>(_impl->context, desc, data);
}

std::unique_ptr<Texture>
WebGPUDevice::createTexture(const TextureResourceDesc& desc,
                            const TextureInitialData* data) {
    auto scope = profileContext()->cpuScope("upload/texture");
    checkError();
    if (const auto valid = validate(desc); !valid)
        throw std::invalid_argument(valid.message);
    wgpu::TextureDescriptor native;
    native.label = desc.label.c_str();
    native.size = {desc.extent.width, desc.extent.height,
                   desc.extent.depthOrArrayLayers};
    native.format = toWGPUTextureFormat(desc.format);
    native.usage = toWGPUTextureUsage(desc.usage);
    native.dimension =
        desc.dimension == TextureDimension::D1   ? wgpu::TextureDimension::e1D
        : desc.dimension == TextureDimension::D3 ? wgpu::TextureDimension::e3D
                                                 : wgpu::TextureDimension::e2D;
    native.mipLevelCount = desc.mipLevelCount;
    native.sampleCount = desc.sampleCount;
    auto handle = _impl->context->device.CreateTexture(&native);
    checkError();
    if (data) {
        if (!data->data || !hasFlag(desc.usage, TextureUsage::CopyDst) ||
            isDepthFormat(desc.format))
            throw std::invalid_argument(
                "texture upload needs color data and CopyDst usage");
        size_t pixelSize = desc.format == TextureFormat::RGBA16Float ? 8
                           : desc.format == TextureFormat::R8Unorm   ? 1
                                                                     : 4;
        wgpu::TexelCopyTextureInfo dest;
        dest.texture = handle;
        wgpu::TexelCopyBufferLayout layout;
        size_t pitch = data->bytesPerRow ? data->bytesPerRow
                                         : desc.extent.width * pixelSize;
        if (pitch > UINT32_MAX || pitch < desc.extent.width * pixelSize)
            throw std::invalid_argument("invalid texture row pitch");
        layout.bytesPerRow = static_cast<uint32_t>(pitch);
        layout.rowsPerImage = desc.extent.height;
        _impl->context->queue.WriteTexture(&dest, data->data, data->size,
                                           &layout, &native.size);
        checkError();
        profileContext()->recordTextureUpload(
            uint64_t(desc.extent.width) * desc.extent.height *
            desc.extent.depthOrArrayLayers * pixelSize);
    }
    return std::make_unique<WebGPUTexture>(_impl->context, desc,
                                           std::move(handle));
}

std::unique_ptr<TextureView>
WebGPUDevice::createTextureView(Texture* texture, const TextureViewDesc& desc) {
    checkError();
    return std::make_unique<WebGPUTextureView>(
        requireWebGPUObject<WebGPUTexture>(texture, _impl->context), desc);
}

void WebGPUDevice::uploadTextureRows(Texture* texture, const TextureDesc& image,
                                     int first, int count) {
    checkError();
    auto& target = requireWebGPUObject<WebGPUTexture>(texture, _impl->context);
    const auto format = image.channels == 1 ? TextureFormat::R8Unorm
                        : image.srgb        ? TextureFormat::RGBA8UnormSrgb
                                            : TextureFormat::RGBA8Unorm;
    if (!image.data || first < 0 || count <= 0 ||
        first > target.getHeight() - count ||
        image.width != target.getWidth() ||
        image.height != target.getHeight() ||
        (image.channels != 1 && image.channels != 4) ||
        target.getFormat() != format ||
        !hasFlag(target.getUsage(), TextureUsage::CopyDst))
        throw std::invalid_argument("Invalid image rows for " + image.name);

    auto scope = profileContext()->cpuScope("upload/texture");
    const auto stride = uint32_t(image.width) * image.channels;
    const size_t bytes = size_t(stride) * count;
    const auto* pixels =
        static_cast<const uint8_t*>(image.data) + size_t(first) * stride;
    wgpu::TexelCopyTextureInfo dest;
    dest.texture = target.handle;
    dest.origin.y = static_cast<uint32_t>(first);
    wgpu::TexelCopyBufferLayout layout;
    layout.bytesPerRow = stride;
    layout.rowsPerImage = static_cast<uint32_t>(count);
    const wgpu::Extent3D size{target.desc.extent.width, layout.rowsPerImage, 1};
    _impl->context->queue.WriteTexture(&dest, pixels, bytes, &layout, &size);
    checkError();
    profileContext()->recordTextureUpload(bytes);
    if (first + count == image.height)
        generateMipmaps(texture);
}

void WebGPUDevice::generateMipmaps(Texture* texture) {
    auto& image = requireWebGPUObject<WebGPUTexture>(texture, _impl->context);
    if (image.desc.mipLevelCount == 1)
        return;
    auto& ctx = *_impl->context;
    auto& pipeline = _impl->mipmapPipelines[image.desc.format];
    if (!pipeline) {
        const auto source = loadShaderSource(
            KE::getAssetPath("shaders/rhi/webgpu/mipmap.wgsl"));
        wgpu::ShaderSourceWGSL code;
        code.code = source.c_str();
        wgpu::ShaderModuleDescriptor moduleDesc;
        moduleDesc.nextInChain = &code;
        auto module = ctx.device.CreateShaderModule(&moduleDesc);
        wgpu::ColorTargetState target;
        target.format = toWGPUTextureFormat(image.desc.format);
        wgpu::FragmentState fragment;
        fragment.module = module;
        fragment.entryPoint = "fs";
        fragment.targetCount = 1;
        fragment.targets = &target;
        wgpu::RenderPipelineDescriptor desc;
        desc.label = "image_mipmap";
        desc.vertex.module = module;
        desc.vertex.entryPoint = "vs";
        desc.fragment = &fragment;
        pipeline = ctx.device.CreateRenderPipeline(&desc);
        checkError();
    }
    if (!_impl->mipmapSampler) {
        wgpu::SamplerDescriptor desc;
        desc.minFilter = wgpu::FilterMode::Linear;
        desc.magFilter = wgpu::FilterMode::Linear;
        desc.addressModeU = wgpu::AddressMode::ClampToEdge;
        desc.addressModeV = wgpu::AddressMode::ClampToEdge;
        _impl->mipmapSampler = ctx.device.CreateSampler(&desc);
    }

    // Each level samples the preceding level. sRGB views decode/encode in
    // hardware, so averaging happens in linear color without a CPU readback.
    auto encoder = ctx.device.CreateCommandEncoder();
    for (uint32_t level = 1; level < image.desc.mipLevelCount; ++level) {
        wgpu::TextureViewDescriptor viewDesc;
        viewDesc.baseMipLevel = level - 1;
        viewDesc.mipLevelCount = 1;
        auto source = image.handle.CreateView(&viewDesc);
        viewDesc.baseMipLevel = level;
        auto target = image.handle.CreateView(&viewDesc);
        wgpu::BindGroupEntry entries[2];
        entries[0].binding = 0;
        entries[0].textureView = source;
        entries[1].binding = 1;
        entries[1].sampler = _impl->mipmapSampler;
        wgpu::BindGroupDescriptor groupDesc;
        groupDesc.layout = pipeline.GetBindGroupLayout(0);
        groupDesc.entryCount = 2;
        groupDesc.entries = entries;
        auto group = ctx.device.CreateBindGroup(&groupDesc);
        wgpu::RenderPassColorAttachment color;
        color.view = target;
        color.loadOp = wgpu::LoadOp::Clear;
        color.storeOp = wgpu::StoreOp::Store;
        wgpu::RenderPassDescriptor passDesc;
        passDesc.colorAttachmentCount = 1;
        passDesc.colorAttachments = &color;
        auto pass = encoder.BeginRenderPass(&passDesc);
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, group);
        pass.Draw(3);
        pass.End();
    }
    auto commands = encoder.Finish();
    ctx.queue.Submit(1, &commands);
    checkError();
}

std::unique_ptr<RenderTarget>
WebGPUDevice::createRenderTarget(const RenderPassDesc& desc) {
    checkError();
    return std::make_unique<WebGPURenderTarget>(_impl->context, desc);
}

std::unique_ptr<BindGroupLayout>
WebGPUDevice::createBindGroupLayout(const BindGroupLayoutDesc& desc) {
    checkError();
    std::vector<wgpu::BindGroupLayoutEntry> entries;
    for (const auto& entry : desc.entries) {
        wgpu::BindGroupLayoutEntry native;
        native.binding = entry.binding;
        if (hasFlag(entry.visibility, ShaderStageVisibility::Vertex))
            native.visibility |= wgpu::ShaderStage::Vertex;
        if (hasFlag(entry.visibility, ShaderStageVisibility::Fragment))
            native.visibility |= wgpu::ShaderStage::Fragment;
        if (hasFlag(entry.visibility, ShaderStageVisibility::Compute))
            native.visibility |= wgpu::ShaderStage::Compute;
        switch (entry.type) {
        case BindingType::UniformBuffer:
            native.buffer.type = wgpu::BufferBindingType::Uniform;
            break;
        case BindingType::StorageBuffer:
            native.buffer.type = wgpu::BufferBindingType::Storage;
            break;
        case BindingType::ReadOnlyStorageBuffer:
            native.buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;
            break;
        case BindingType::SampledTexture:
            native.texture.sampleType =
                entry.textureSampleType == TextureSampleType::Depth
                    ? wgpu::TextureSampleType::Depth
                    : wgpu::TextureSampleType::Float;
            native.texture.viewDimension =
                entry.textureViewDimension == TextureViewDimension::Cube
                    ? wgpu::TextureViewDimension::Cube
                    : wgpu::TextureViewDimension::e2D;
            break;
        case BindingType::Sampler:
            native.sampler.type = wgpu::SamplerBindingType::Filtering;
            break;
        }
        entries.push_back(native);
    }
    wgpu::BindGroupLayoutDescriptor native;
    native.label = desc.label.c_str();
    native.entryCount = entries.size();
    native.entries = entries.data();
    auto handle = _impl->context->device.CreateBindGroupLayout(&native);
    checkError();
    return std::make_unique<WebGPUBindGroupLayout>(_impl->context, desc,
                                                   std::move(handle));
}

std::unique_ptr<PipelineLayout>
WebGPUDevice::createPipelineLayout(const PipelineLayoutDesc& desc) {
    checkError();
    std::vector<wgpu::BindGroupLayout> layouts;
    for (auto* layout : desc.bindGroupLayouts)
        layouts.push_back(
            requireWebGPUObject<WebGPUBindGroupLayout>(layout, _impl->context)
                .handle);
    wgpu::PipelineLayoutDescriptor native;
    native.label = desc.label.c_str();
    native.bindGroupLayoutCount = layouts.size();
    native.bindGroupLayouts = layouts.data();
    auto handle = _impl->context->device.CreatePipelineLayout(&native);
    checkError();
    return std::make_unique<WebGPUPipelineLayout>(_impl->context, desc,
                                                  std::move(handle));
}

std::unique_ptr<BindGroup>
WebGPUDevice::createBindGroup(const BindGroupDesc& desc) {
    checkError();
    std::vector<wgpu::BindGroupEntry> entries;
    for (const auto& entry : desc.entries) {
        wgpu::BindGroupEntry native;
        native.binding = entry.binding;
        if (entry.buffer) {
            auto& buffer =
                requireWebGPUObject<WebGPUBuffer>(entry.buffer, _impl->context);
            if (entry.offset > buffer.desc.size ||
                entry.size > buffer.desc.size - entry.offset)
                throw std::invalid_argument(
                    "bind group buffer range is out of bounds");
            native.buffer = buffer.handle;
            native.offset = entry.offset;
            native.size =
                entry.size ? entry.size : buffer.desc.size - entry.offset;
        }
        if (entry.textureView)
            native.textureView = requireWebGPUObject<WebGPUTextureView>(
                                     entry.textureView, _impl->context)
                                     .handle;
        if (entry.sampler)
            native.sampler = requireWebGPUObject<WebGPUSampler>(entry.sampler,
                                                                _impl->context)
                                 .handle;
        entries.push_back(native);
    }
    wgpu::BindGroupDescriptor native;
    native.label = desc.label.c_str();
    native.layout =
        requireWebGPUObject<WebGPUBindGroupLayout>(desc.layout, _impl->context)
            .handle;
    native.entryCount = entries.size();
    native.entries = entries.data();
    auto handle = _impl->context->device.CreateBindGroup(&native);
    checkError();
    return std::make_unique<WebGPUBindGroup>(_impl->context, desc,
                                             std::move(handle));
}

std::unique_ptr<ComputePipeline>
WebGPUDevice::createComputePipeline(const ComputePipelineDesc& desc) {
    checkError();
    if (desc.shader.type != ShaderType::Compute)
        throw std::invalid_argument(
            "compute pipeline requires a compute shader");
    wgpu::ComputePipelineDescriptor native;
    native.label = desc.label.c_str();
    native.layout = requireWebGPUObject<WebGPUPipelineLayout>(
                        desc.pipelineLayout, _impl->context)
                        .handle;
    native.compute.module = shaderModule(*_impl->context, desc.shader);
    native.compute.entryPoint = desc.shader.entryPoint.c_str();
    auto handle = _impl->context->device.CreateComputePipeline(&native);
    checkError();
    return std::make_unique<WebGPUComputePipeline>(_impl->context, desc,
                                                   std::move(handle));
}

std::unique_ptr<GraphicsPipeline>
WebGPUDevice::createGraphicsPipeline(const GraphicsPipelineDesc& desc) {
    checkError();
    wgpu::RenderPipelineDescriptor native;
    native.label = desc.label.c_str();
    native.layout = requireWebGPUObject<WebGPUPipelineLayout>(
                        desc.pipelineLayout, _impl->context)
                        .handle;
    wgpu::FragmentState fragment;
    const ShaderStage* vertexStage = nullptr;
    const ShaderStage* fragmentStage = nullptr;
    for (const auto& stage : desc.shader.stages) {
        if (stage.type == ShaderType::Vertex && !vertexStage) {
            vertexStage = &stage;
        } else if (stage.type == ShaderType::Fragment && !fragmentStage) {
            fragmentStage = &stage;
        } else
            throw std::invalid_argument(
                "invalid or duplicate graphics shader stage");
    }
    if (!vertexStage)
        throw std::invalid_argument("graphics pipeline needs a vertex shader");
    native.vertex.module = shaderModule(*_impl->context, *vertexStage);
    native.vertex.entryPoint = vertexStage->entryPoint.c_str();
    if (fragmentStage) {
        fragment.module = fragmentStage->source == vertexStage->source
                              ? native.vertex.module
                              : shaderModule(*_impl->context, *fragmentStage);
        fragment.entryPoint = fragmentStage->entryPoint.c_str();
    }

    // Preserve shader locations while compacting the RHI's sparse buffer slots.
    std::vector<std::vector<wgpu::VertexAttribute>> attributes(
        desc.vertexBuffers.size());
    std::vector<wgpu::VertexBufferLayout> buffers;
    for (size_t i = 0; i < desc.vertexBuffers.size(); ++i) {
        const auto& input = desc.vertexBuffers[i];
        if (input.attributes.empty())
            continue;
        for (const auto& attr : input.attributes) {
            wgpu::VertexAttribute nativeAttr;
            nativeAttr.format = toWGPUVertexFormat(attr.format);
            nativeAttr.offset = attr.offset;
            nativeAttr.shaderLocation = attr.shaderLocation;
            attributes[i].push_back(nativeAttr);
        }
        wgpu::VertexBufferLayout buffer;
        buffer.arrayStride = input.arrayStride;
        buffer.stepMode = input.stepMode == VertexStepMode::Instance
                              ? wgpu::VertexStepMode::Instance
                              : wgpu::VertexStepMode::Vertex;
        buffer.attributeCount = attributes[i].size();
        buffer.attributes = attributes[i].data();
        buffers.push_back(buffer);
    }
    native.vertex.bufferCount = buffers.size();
    native.vertex.buffers = buffers.data();

    switch (desc.primitive.topology) {
    case PrimitiveTopology::PointList:
        native.primitive.topology = wgpu::PrimitiveTopology::PointList;
        break;
    case PrimitiveTopology::LineList:
        native.primitive.topology = wgpu::PrimitiveTopology::LineList;
        break;
    case PrimitiveTopology::LineStrip:
        native.primitive.topology = wgpu::PrimitiveTopology::LineStrip;
        break;
    case PrimitiveTopology::TriangleList:
        native.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        break;
    case PrimitiveTopology::TriangleStrip:
        native.primitive.topology = wgpu::PrimitiveTopology::TriangleStrip;
        break;
    }
    native.primitive.frontFace = desc.primitive.frontFace == FrontFace::CCW
                                     ? wgpu::FrontFace::CCW
                                     : wgpu::FrontFace::CW;
    native.primitive.cullMode =
        desc.primitive.cullMode == CullMode::Back    ? wgpu::CullMode::Back
        : desc.primitive.cullMode == CullMode::Front ? wgpu::CullMode::Front
                                                     : wgpu::CullMode::None;
    if (desc.raster.depthClamp)
        unsupported("depth clamp");
    native.multisample.count = desc.sampleCount;
    wgpu::DepthStencilState depth;
    if (desc.depthStencil) {
        depth.format = toWGPUTextureFormat(desc.depthStencil->format);
        depth.depthWriteEnabled = desc.depthStencil->depthWriteEnabled;
        depth.depthCompare =
            toWGPUCompareFunction(desc.depthStencil->depthCompare);
        depth.depthBias = desc.depthStencil->depthBias;
        depth.depthBiasSlopeScale = desc.depthStencil->depthBiasSlopeScale;
        depth.depthBiasClamp = desc.depthStencil->depthBiasClamp;
        native.depthStencil = &depth;
    }

    auto blendFactor = [](BlendFactorValue value) {
        switch (value) {
        case BlendFactorValue::Zero:
            return wgpu::BlendFactor::Zero;
        case BlendFactorValue::One:
            return wgpu::BlendFactor::One;
        case BlendFactorValue::Src:
            return wgpu::BlendFactor::Src;
        case BlendFactorValue::OneMinusSrc:
            return wgpu::BlendFactor::OneMinusSrc;
        case BlendFactorValue::SrcAlpha:
            return wgpu::BlendFactor::SrcAlpha;
        case BlendFactorValue::OneMinusSrcAlpha:
            return wgpu::BlendFactor::OneMinusSrcAlpha;
        case BlendFactorValue::Dst:
            return wgpu::BlendFactor::Dst;
        case BlendFactorValue::OneMinusDst:
            return wgpu::BlendFactor::OneMinusDst;
        case BlendFactorValue::DstAlpha:
            return wgpu::BlendFactor::DstAlpha;
        case BlendFactorValue::OneMinusDstAlpha:
            return wgpu::BlendFactor::OneMinusDstAlpha;
        }
        throw std::invalid_argument("invalid blend factor");
    };
    auto blendComponent = [&](const BlendComponent& input) {
        wgpu::BlendComponent result;
        result.srcFactor = blendFactor(input.srcFactor);
        result.dstFactor = blendFactor(input.dstFactor);
        switch (input.operation) {
        case BlendOperation::Add:
            result.operation = wgpu::BlendOperation::Add;
            break;
        case BlendOperation::Subtract:
            result.operation = wgpu::BlendOperation::Subtract;
            break;
        case BlendOperation::ReverseSubtract:
            result.operation = wgpu::BlendOperation::ReverseSubtract;
            break;
        case BlendOperation::Min:
            result.operation = wgpu::BlendOperation::Min;
            break;
        case BlendOperation::Max:
            result.operation = wgpu::BlendOperation::Max;
            break;
        }
        return result;
    };
    std::vector<wgpu::ColorTargetState> colors(desc.colorTargets.size());
    std::vector<wgpu::BlendState> blends(colors.size());
    for (size_t i = 0; i < colors.size(); ++i) {
        const auto& input = desc.colorTargets[i];
        colors[i].format = toWGPUTextureFormat(input.format);
        colors[i].writeMask =
            static_cast<wgpu::ColorWriteMask>(input.writeMask);
        if (input.blend) {
            blends[i].color = blendComponent(input.blend->color);
            blends[i].alpha = blendComponent(input.blend->alpha);
            colors[i].blend = &blends[i];
        }
    }
    fragment.targetCount = colors.size();
    fragment.targets = colors.data();
    if (fragmentStage)
        native.fragment = &fragment;

    auto handle = _impl->context->device.CreateRenderPipeline(&native);
    checkError();
    return std::make_unique<WebGPUGraphicsPipeline>(_impl->context, desc,
                                                    std::move(handle));
}

std::unique_ptr<Sampler> WebGPUDevice::createSampler(const SamplerDesc& desc) {
    checkError();
    auto address = [](TextureWrap wrap) {
        switch (wrap) {
        case TextureWrap::Repeat:
            return wgpu::AddressMode::Repeat;
        case TextureWrap::ClampToEdge:
            return wgpu::AddressMode::ClampToEdge;
        case TextureWrap::MirroredRepeat:
            return wgpu::AddressMode::MirrorRepeat;
        }
        throw std::invalid_argument("invalid texture wrap");
    };
    wgpu::SamplerDescriptor native;
    native.label = desc.label.c_str();
    native.addressModeU = address(desc.wrapU);
    native.addressModeV = address(desc.wrapV);
    native.magFilter = desc.magFilter == TextureFilter::Nearest
                           ? wgpu::FilterMode::Nearest
                           : wgpu::FilterMode::Linear;
    native.minFilter = desc.minFilter == TextureFilter::Nearest
                           ? wgpu::FilterMode::Nearest
                           : wgpu::FilterMode::Linear;
    native.mipmapFilter = desc.minFilter == TextureFilter::LinearMipmapLinear
                              ? wgpu::MipmapFilterMode::Linear
                              : wgpu::MipmapFilterMode::Nearest;
    if (desc.minFilter != TextureFilter::LinearMipmapLinear)
        native.lodMaxClamp = 0;
    auto handle = _impl->context->device.CreateSampler(&native);
    checkError();
    return std::make_unique<WebGPUSampler>(_impl->context, std::move(handle));
}

std::unique_ptr<PixelReadback>
WebGPUDevice::requestPixelReadback(TextureView* view) {
    checkError();
    return std::make_unique<WebGPUPixelReadback>(_impl->context, view);
}

void WebGPUDevice::readColorBytes(Texture* source, const ColorReadback& readback) {
    // Synchronous camera captures must never consume pending recording frames.
    auto& texture = requireWebGPUObject<WebGPUTexture>(source, _impl->context);
    if (readback.count > 1 || texture.batchReadback)
        return texture.readBatch(readback);
    auto& queue = _impl->syncReadback;
    if (!queue)
        queue = std::make_unique<WebGPUImageReadback>(_impl->context, 1);
    queue->read(texture, readback);
}

TextureReadback WebGPUDevice::readTexture(TextureView* view) {
    checkError();
    const auto& source =
        requireWebGPUObject<WebGPUTextureView>(view, _impl->context);
    const auto& texture = *source.texture;
    if (!hasFlag(texture.getUsage(), TextureUsage::CopySrc) ||
        texture.getSampleCount() != 1 || source.desc.arrayLayerCount != 1 ||
        source.desc.mipLevelCount != 1)
        throw std::invalid_argument(
            "readTexture requires a single-sample CopySrc mip/layer");

    TextureReadback result;
    result.width = std::max(1, texture.getWidth() >> source.desc.baseMipLevel);
    result.height =
        std::max(1, texture.getHeight() >> source.desc.baseMipLevel);
    result.format = source.desc.format;
    result.aspect = source.desc.aspect;
    bool bgra = result.format == TextureFormat::BGRA8Unorm ||
                result.format == TextureFormat::BGRA8UnormSrgb;
    const bool depth = result.format == TextureFormat::Depth32Float;
    const bool half = result.format == TextureFormat::RGBA16Float;
    if (result.format != TextureFormat::RGBA8Unorm &&
        result.format != TextureFormat::RGBA8UnormSrgb &&
        result.format != TextureFormat::R8Unorm && !bgra && !depth && !half)
        unsupported("readback of this texture format");
    result.componentCount =
        result.format == TextureFormat::R8Unorm || depth ? 1 : 4;
    const uint32_t pixelBytes = depth  ? sizeof(float)
                                : half ? 8
                                       : result.componentCount;
    uint64_t pitch =
        (uint64_t(result.width) * pixelBytes + 255) & ~uint64_t(255);
    if (pitch > UINT32_MAX)
        throw std::invalid_argument("readback row pitch overflow");

    // Texture copies require padded rows; map only after the copy is submitted.
    auto& ctx = *_impl->context;
    wgpu::BufferDescriptor bufferDesc;
    bufferDesc.size = pitch * result.height;
    bufferDesc.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
    auto staging = ctx.device.CreateBuffer(&bufferDesc);
    wgpu::TexelCopyTextureInfo origin;
    origin.texture = texture.handle;
    origin.mipLevel = source.desc.baseMipLevel;
    origin.origin.z = source.desc.baseArrayLayer;
    origin.aspect = toWGPUTextureAspect(source.desc.aspect);
    wgpu::TexelCopyBufferInfo destination;
    destination.buffer = staging;
    destination.layout.bytesPerRow = static_cast<uint32_t>(pitch);
    destination.layout.rowsPerImage = result.height;
    wgpu::Extent3D extent{result.width, result.height, 1};
    auto encoder = ctx.device.CreateCommandEncoder();
    encoder.CopyTextureToBuffer(&origin, &destination, &extent);
    auto commands = encoder.Finish();
    ctx.queue.Submit(1, &commands);
    auto bytes = mappedBytes(ctx, staging, bufferDesc.size);

    // Unpack padded GPU rows into the RHI's tightly packed float
    // representation.
    result.values.resize(size_t(result.width) * result.height *
                         result.componentCount);
    for (uint32_t y = 0; y < result.height; ++y)
        for (uint32_t x = 0; x < result.width; ++x)
            for (uint32_t c = 0; c < result.componentCount; ++c) {
                if (depth) {
                    std::memcpy(&result.values[size_t(y) * result.width + x],
                                bytes.data() + size_t(y) * pitch +
                                    x * pixelBytes,
                                sizeof(float));
                    continue;
                }
                if (half) {
                    uint16_t value;
                    std::memcpy(&value,
                                bytes.data() + size_t(y) * pitch +
                                    x * pixelBytes + c * 2,
                                sizeof(value));
                    result.values[(size_t(y) * result.width + x) * 4 + c] =
                        glm::unpackHalf1x16(value);
                    continue;
                }
                const auto channel = bgra && c < 3 ? 2 - c : c;
                result.values[(size_t(y) * result.width + x) *
                                  result.componentCount +
                              c] = bytes[size_t(y) * pitch +
                                         x * result.componentCount + channel] /
                                   255.0f;
            }
    return result;
}

std::unique_ptr<CommandEncoder> WebGPUDevice::createCommandEncoder() {
    checkError();
    return std::make_unique<WebGPUCommandEncoder>(_impl->context);
}

void WebGPUDevice::submit(CommandBuffer& commands) {
    auto scope = profileContext()->cpuScope("submit");
    checkError();
    auto& buffer =
        requireWebGPUObject<WebGPUCommandBuffer>(&commands, _impl->context);
    if (buffer.submitted)
        throw std::logic_error("command buffer was submitted twice");
    _impl->context->queue.Submit(1, &buffer.handle);
    buffer.submitted = true;
    checkError();
    profileContext()->recordDrawCounters(buffer.counters);
}

std::vector<uint8_t> WebGPUDevice::readBuffer(Buffer* buffer, size_t size,
                                              size_t offset) {
    checkError();
    auto& source = requireWebGPUObject<WebGPUBuffer>(buffer, _impl->context);
    if (!hasFlag(source.desc.usage, BufferUsage::CopySrc) || !size ||
        size % 4 || offset % 4 || offset > source.desc.size ||
        size > source.desc.size - offset)
        throw std::invalid_argument(
            "invalid WebGPU buffer readback range/usage");
    auto& ctx = *_impl->context;
    wgpu::BufferDescriptor desc;
    desc.size = size;
    desc.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
    auto staging = ctx.device.CreateBuffer(&desc);
    auto encoder = ctx.device.CreateCommandEncoder();
    encoder.CopyBufferToBuffer(source.handle, offset, staging, 0, size);
    auto commands = encoder.Finish();
    ctx.queue.Submit(1, &commands);
    return mappedBytes(ctx, staging, size);
}

// Legacy immediate state has no implicit equivalent in an immutable pipeline.
void WebGPUDevice::clear(float, float, float, float) { unsupported("clear"); }
void WebGPUDevice::setViewport(int, int, int, int) {
    unsupported("setViewport");
}

void WebGPUDevice::drawIndexed(size_t) { unsupported("drawIndexed"); }
void WebGPUDevice::drawLines(size_t) { unsupported("drawLines"); }
void WebGPUDevice::drawPoints(size_t) { unsupported("drawPoints"); }
void WebGPUDevice::drawIndexedInstanced(size_t, size_t) {
    unsupported("drawIndexedInstanced");
}

void WebGPUDevice::setDepthTest(bool) { unsupported("setDepthTest"); }
void WebGPUDevice::setDepthWrite(bool) { unsupported("setDepthWrite"); }
void WebGPUDevice::setColorWrite(bool) { unsupported("setColorWrite"); }
void WebGPUDevice::setBlend(bool) { unsupported("setBlend"); }
void WebGPUDevice::setBlendFunc(BlendFactor, BlendFactor) {
    unsupported("setBlendFunc");
}

void WebGPUDevice::setStencilTest(bool) { unsupported("setStencilTest"); }
void WebGPUDevice::setStencilFunc(StencilFunc, int, uint32_t) {
    unsupported("setStencilFunc");
}

void WebGPUDevice::setStencilOp(StencilOp, StencilOp, StencilOp) {
    unsupported("setStencilOp");
}

void WebGPUDevice::setStencilWriteMask(uint32_t) {
    unsupported("setStencilWriteMask");
}

void WebGPUDevice::setPolygonMode(PolygonMode) {
    unsupported("setPolygonMode");
}

void WebGPUDevice::setLineWidth(float) { unsupported("setLineWidth"); }
void WebGPUDevice::setCullFace(bool) { unsupported("setCullFace"); }
void WebGPUDevice::setCullFaceMode(CullFaceMode) {
    unsupported("setCullFaceMode");
}

void WebGPUDevice::setClearColor(float, float, float, float) {
    unsupported("setClearColor");
}

void WebGPUDevice::bindUniformBuffer(Buffer*, int) {
    unsupported("bindUniformBuffer");
}

std::unique_ptr<Texture> WebGPUDevice::createTexture(const std::string, bool,
                                                     float, float, float) {
    unsupported("file texture upload");
}

} // namespace KE::Backend
#endif
