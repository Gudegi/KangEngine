#include "webgpu_device.hpp"

#ifndef KANGENGINE_USE_WEBGPU

#include <stdexcept>

namespace KE {
namespace Backend {

struct WebGPUDevice::Impl {};
WebGPUDevice::WebGPUDevice() = default;

namespace {

[[noreturn]] void throwBackendUnavailable(const char* functionName) {
    throw std::runtime_error(std::string("WebGPUDevice::") + functionName +
                             " requires a build with USE_WEBGPU=ON and Dawn");
}

} // namespace

WebGPUDevice::~WebGPUDevice() = default;

void WebGPUDevice::initialize() {
    throw std::runtime_error(
        "WebGPU requires a build with USE_WEBGPU=ON and Dawn");
}

void WebGPUDevice::initialize(GLFWwindow*) { initialize(); }
void WebGPUDevice::shutdown() {}
bool WebGPUDevice::supportsCompute() const { return false; }
bool WebGPUDevice::supportsImageReadback() const { return false; }
std::unique_ptr<ImageReadback> WebGPUDevice::createImageReadback() {
    throwBackendUnavailable("createImageReadback");
}
void WebGPUDevice::setValidationEnabled(bool enabled) {
    _validationEnabled = enabled;
}
TextureView* WebGPUDevice::currentSurfaceView() const { return nullptr; }
TextureView* WebGPUDevice::acquireSurfaceView() {
    throwBackendUnavailable("acquireSurfaceView");
}
std::unique_ptr<RenderTarget>
WebGPUDevice::createPresentationTarget(LoadOp, ClearColor) {
    throwBackendUnavailable("createPresentationTarget");
}
std::string WebGPUDevice::adapterName() const { return {}; }
std::unique_ptr<ComputePipeline>
WebGPUDevice::createComputePipeline(const ComputePipelineDesc&) {
    throwBackendUnavailable("createComputePipeline");
}
std::vector<uint8_t> WebGPUDevice::readBuffer(Buffer*, size_t, size_t) {
    throwBackendUnavailable("readBuffer");
}

void WebGPUDevice::beginFrame() { throwBackendUnavailable("beginFrame"); }

void WebGPUDevice::endFrame() { throwBackendUnavailable("endFrame"); }

void WebGPUDevice::abortFrame() noexcept {}

bool WebGPUDevice::setVSync(bool) { throwBackendUnavailable("setVSync"); }

void WebGPUDevice::clear(float, float, float, float) {
    throwBackendUnavailable("clear");
}

void WebGPUDevice::setViewport(int, int, int, int) {
    throwBackendUnavailable("setViewport");
}

void WebGPUDevice::drawIndexed(size_t) {
    throwBackendUnavailable("drawIndexed");
}

void WebGPUDevice::drawLines(size_t) { throwBackendUnavailable("drawLines"); }

void WebGPUDevice::drawPoints(size_t) { throwBackendUnavailable("drawPoints"); }

void WebGPUDevice::drawIndexedInstanced(size_t, size_t) {
    throwBackendUnavailable("drawIndexedInstanced");
}

void WebGPUDevice::checkError() {}

std::unique_ptr<Texture>
WebGPUDevice::createCubemapTexture(const std::string&) {
    throwBackendUnavailable("createCubemapTexture");
}
std::unique_ptr<Texture>
WebGPUDevice::createCubemapTexture(const std::vector<std::string>&) {
    throwBackendUnavailable("createCubemapTexture");
}

void WebGPUDevice::setDepthTest(bool) {
    throwBackendUnavailable("setDepthTest");
}

void WebGPUDevice::setDepthWrite(bool) {
    throwBackendUnavailable("setDepthWrite");
}

void WebGPUDevice::setColorWrite(bool) {
    throwBackendUnavailable("setColorWrite");
}

void WebGPUDevice::setBlend(bool) { throwBackendUnavailable("setBlend"); }

void WebGPUDevice::setBlendFunc(BlendFactor, BlendFactor) {
    throwBackendUnavailable("setBlendFunc");
}

void WebGPUDevice::setStencilTest(bool) {
    throwBackendUnavailable("setStencilTest");
}

void WebGPUDevice::setStencilFunc(StencilFunc, int, uint32_t) {
    throwBackendUnavailable("setStencilFunc");
}

void WebGPUDevice::setStencilOp(StencilOp, StencilOp, StencilOp) {
    throwBackendUnavailable("setStencilOp");
}

void WebGPUDevice::setStencilWriteMask(uint32_t) {
    throwBackendUnavailable("setStencilWriteMask");
}

void WebGPUDevice::setPolygonMode(PolygonMode) {
    throwBackendUnavailable("setPolygonMode");
}

void WebGPUDevice::setLineWidth(float) {
    throwBackendUnavailable("setLineWidth");
}

void WebGPUDevice::setCullFace(bool) { throwBackendUnavailable("setCullFace"); }

void WebGPUDevice::setCullFaceMode(CullFaceMode) {
    throwBackendUnavailable("setCullFaceMode");
}

void WebGPUDevice::setClearColor(float, float, float, float) {
    throwBackendUnavailable("setClearColor");
}

std::unique_ptr<Buffer> WebGPUDevice::createBuffer(const BufferDesc&,
                                                   const void*) {
    throwBackendUnavailable("createBuffer(BufferDesc)");
}

void WebGPUDevice::bindUniformBuffer(Buffer*, int) {
    throwBackendUnavailable("bindUniformBuffer");
}

void WebGPUDevice::uploadTextureRows(Texture*, const TextureDesc&, int, int) {
    throwBackendUnavailable("uploadTextureRows");
}

std::unique_ptr<Texture> WebGPUDevice::createTexture(const TextureDesc&) {
    throwBackendUnavailable("createTexture");
}

std::unique_ptr<Texture> WebGPUDevice::createTexture(const TextureDesc&,
                                                     const SamplerDesc&) {
    throwBackendUnavailable("createTexture");
}

std::unique_ptr<Texture>
WebGPUDevice::createTexture(const TextureResourceDesc&,
                            const TextureInitialData*) {
    throwBackendUnavailable("createTexture(TextureResourceDesc)");
}

std::unique_ptr<TextureView>
WebGPUDevice::createTextureView(Texture*, const TextureViewDesc&) {
    throwBackendUnavailable("createTextureView");
}

std::unique_ptr<Sampler> WebGPUDevice::createSampler(const SamplerDesc&) {
    throwBackendUnavailable("createSampler");
}

std::unique_ptr<RenderTarget>
WebGPUDevice::createRenderTarget(const RenderPassDesc&) {
    throwBackendUnavailable("createRenderTarget");
}

std::unique_ptr<GraphicsPipeline>
WebGPUDevice::createGraphicsPipeline(const GraphicsPipelineDesc&) {
    throwBackendUnavailable("createGraphicsPipeline");
}

std::unique_ptr<BindGroupLayout>
WebGPUDevice::createBindGroupLayout(const BindGroupLayoutDesc&) {
    throwBackendUnavailable("createBindGroupLayout");
}
std::unique_ptr<PipelineLayout>
WebGPUDevice::createPipelineLayout(const PipelineLayoutDesc&) {
    throwBackendUnavailable("createPipelineLayout");
}
std::unique_ptr<BindGroup> WebGPUDevice::createBindGroup(const BindGroupDesc&) {
    throwBackendUnavailable("createBindGroup");
}
TextureReadback WebGPUDevice::readTexture(TextureView*) {
    throwBackendUnavailable("readTexture");
}
std::unique_ptr<PixelReadback>
WebGPUDevice::requestPixelReadback(TextureView*) {
    throwBackendUnavailable("requestPixelReadback");
}

std::unique_ptr<CommandEncoder> WebGPUDevice::createCommandEncoder() {
    throwBackendUnavailable("createCommandEncoder");
}

void WebGPUDevice::submit(CommandBuffer&) { throwBackendUnavailable("submit"); }

std::unique_ptr<Texture> WebGPUDevice::createTexture(const std::string, bool) {
    throwBackendUnavailable("createTexture");
}

std::unique_ptr<Texture> WebGPUDevice::createTexture(const std::string, bool,
                                                     const SamplerDesc&, bool) {
    throwBackendUnavailable("createTexture");
}

std::unique_ptr<Texture> WebGPUDevice::createTexture(const std::string, bool,
                                                     float, float, float) {
    throwBackendUnavailable("createTexture");
}

std::unique_ptr<Framebuffer>
WebGPUDevice::createFramebuffer(const FramebufferDesc&) {
    throwBackendUnavailable("createFramebuffer");
}

} // namespace Backend
} // namespace KE
#endif
