#include "engine/core/window/window.hpp"
#include "engine/graphics/backend/graphics_factory.hpp"
#include "utils/asset_path.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace KE;
using namespace KE::Backend;

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

const char* computeShader = R"(
@group(0) @binding(0) var<storage, read_write> offsets: array<vec4f>;
@group(0) @binding(1) var<uniform> motion: vec4f;
@compute @workgroup_size(2)
fn main(@builtin(global_invocation_id) id: vec3u) {
    offsets[id.x] = vec4f(f32(id.x) - 0.5, motion.x, 0.25, 0.0);
}
)";

const char* vertexShader = R"(
@vertex fn main(@location(0) position: vec2f, @location(1) offset: vec4f)
    -> @builtin(position) vec4f {
    return vec4f(position + offset.xy, offset.z, 1.0);
}
)";

const char* fragmentShader = R"(
@group(0) @binding(0) var color: texture_2d<f32>;
@group(0) @binding(1) var colorSampler: sampler;
@fragment fn main() -> @location(0) vec4f {
    return textureSample(color, colorSampler, vec2f(0.5));
}
)";

const char* occludedFragmentShader = R"(
@fragment fn main() -> @location(0) vec4f {
    return vec4f(1.0, 0.0, 0.0, 1.0);
}
)";

std::unique_ptr<GraphicsPipeline>
makePipeline(GraphicsDevice& device, PipelineLayout* layout,
             TextureFormat format, bool depth,
             const char* fragment = fragmentShader) {
    GraphicsPipelineDesc desc;
    desc.pipelineLayout = layout;
    desc.shader.stages = {{vertexShader, ShaderType::Vertex},
                          {fragment, ShaderType::Fragment}};
    desc.vertexBuffers = {{2 * sizeof(float),
                           VertexStepMode::Vertex,
                           {{VertexFormat::Float32x2, 0, 0}}},
                          {4 * sizeof(float),
                           VertexStepMode::Instance,
                           {{VertexFormat::Float32x4, 0, 1}}}};
    desc.colorTargets = {{format}};
    desc.primitive.cullMode = CullMode::None;
    if (depth)
        desc.depthStencil = DepthStencilState{};
    return device.createGraphicsPipeline(desc);
}

void checkDeviceLifetime() {
    WebGPUDevice device;
    device.setValidationEnabled(true);
    device.initialize();
    require(device.isValidationEnabled(),
            "validation setting was lost at init");
    const std::array<uint32_t, 4> data{1, 2, 3, 4};
    const BufferDesc desc{
        sizeof(data), BufferUsage::CopySrc | BufferUsage::CopyDst, "lifetime"};
    auto oldBuffer = device.createBuffer(desc, data.data());
    device.shutdown();
    device.initialize();
    require(device.isValidationEnabled(),
            "validation setting was lost at reinitialization");
    bool rejected = false;
    try {
        device.readBuffer(oldBuffer.get(), sizeof(data));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected,
            "new device accepted a resource from the previous device");
    oldBuffer.reset();

    auto buffer = device.createBuffer(desc, data.data());
    auto bytes = device.readBuffer(buffer.get(), sizeof(data));
    require(std::memcmp(bytes.data(), data.data(), sizeof(data)) == 0,
            "reinitialized device readback mismatch");
    // Release the facade with work pending, then release its last resource.
    buffer->setData(data.data(), sizeof(data));
    device.shutdown();
    buffer.reset();
}

void checkImageSamplers(GraphicsDevice& device) {
    const std::array<uint8_t, 4> pixel{51, 204, 102, 255};
    const TextureDesc image{1, 1, 4, pixel.data(), "sampler_contract"};
    auto texture = device.createTexture(image, SamplerDesc{});
    require(texture->getWidth() == 1, "default image sampler was rejected");
    for (int setting = 0; setting < 4; ++setting) {
        SamplerDesc sampler;
        if (setting == 0)
            sampler.wrapU = TextureWrap::ClampToEdge;
        else if (setting == 1)
            sampler.wrapV = TextureWrap::MirroredRepeat;
        else if (setting == 2)
            sampler.minFilter = TextureFilter::Nearest;
        else
            sampler.magFilter = TextureFilter::Nearest;
        for (bool file : {false, true}) {
            bool rejected = false;
            try {
                if (file)
                    device.createTexture(
                        getAssetPath("textures/awesomeface.png"), false,
                        sampler);
                else
                    device.createTexture(image, sampler);
            } catch (const std::invalid_argument& error) {
                rejected =
                    std::string(error.what()).find("bind it explicitly") !=
                    std::string::npos;
            }
            require(rejected, "image upload silently ignored a custom sampler");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool extended = argc > 1 && std::string(argv[1]) == "--extended";
        Window window;
        // Vulkan presentation after resize needs a mapped X11 window.
        window.init(256, 256, false, BackendType::WebGPU);
        require(glfwGetWindowAttrib(window.getGlfwWindow(), GLFW_CLIENT_API) ==
                    GLFW_NO_API,
                "smoke accidentally created an OpenGL context");
        auto base = GraphicsFactory::createDevice(BackendType::WebGPU);
        auto& webgpu = dynamic_cast<WebGPUDevice&>(*base);
        webgpu.initialize(window.getGlfwWindow());
        GraphicsDevice& device = *base;
        require(device.supportsCompute(), "Dawn compute unavailable");
        require(!device.isValidationEnabled(), "extra validation defaulted on");
        checkImageSamplers(device);
        device.setVSync(false);
        std::cout << "WebGPU adapter: " << webgpu.adapterName() << '\n';

        auto profile = device.profileContext();
        profile->beginFrame(1, 0, BackendType::WebGPU);
        const std::array<float, 6> vertices{-0.2f, -0.2f, 0.2f,
                                            -0.2f, 0.0f,  0.2f};
        const std::array<uint32_t, 3> ids{0, 1, 2};
        auto vertexBuffer = device.createBuffer(
            {sizeof(vertices), BufferUsage::Vertex, "triangle"},
            vertices.data());
        auto indexBuffer = device.createBuffer(
            {sizeof(ids), BufferUsage::Index, "indices"}, ids.data());
        auto offsets = device.createBuffer(
            {8 * sizeof(float),
             BufferUsage::Storage | BufferUsage::Vertex | BufferUsage::CopySrc,
             "compute_instances"});
        auto motion = device.createBuffer(
            {4 * sizeof(float), BufferUsage::Uniform | BufferUsage::CopyDst,
             "motion"});
        BindGroupLayoutDesc computeBindings;
        computeBindings.entries = {
            {0, BindingType::StorageBuffer, ShaderStageVisibility::Compute},
            {1, BindingType::UniformBuffer, ShaderStageVisibility::Compute}};
        auto computeGroupLayout = device.createBindGroupLayout(computeBindings);
        auto computeLayout = device.createPipelineLayout(
            {{computeGroupLayout.get()}, "compute_layout"});
        BindGroupDesc computeGroupDesc;
        computeGroupDesc.layout = computeGroupLayout.get();
        computeGroupDesc.entries = {{0, offsets.get()}, {1, motion.get()}};
        auto computeGroup = device.createBindGroup(computeGroupDesc);
        bool invalidShaderRejected = false;
        try {
            device.createComputePipeline(
                {{"invalid WGSL", ShaderType::Compute}, computeLayout.get()});
        } catch (const std::runtime_error&) {
            invalidShaderRejected = true;
        }
        require(invalidShaderRejected,
                "shader validation error was not reported");
        auto compute =
            device.createComputePipeline({{computeShader, ShaderType::Compute},
                                          computeLayout.get(),
                                          "update_offsets"});

        const std::array<uint8_t, 4> color{51, 204, 102, 255};
        TextureResourceDesc colorDesc;
        colorDesc.extent = {1, 1, 1};
        colorDesc.format = TextureFormat::RGBA8Unorm;
        colorDesc.usage = TextureUsage::TextureBinding | TextureUsage::CopyDst;
        TextureInitialData colorData{color.data(), color.size()};
        auto colorTexture = device.createTexture(colorDesc, &colorData);
        auto colorView = device.createTextureView(colorTexture.get());
        SamplerDesc samplerDesc;
        samplerDesc.minFilter = TextureFilter::Nearest;
        samplerDesc.magFilter = TextureFilter::Nearest;
        auto sampler = device.createSampler(samplerDesc);
        BindGroupLayoutDesc materialBindings;
        materialBindings.entries = {
            {0, BindingType::SampledTexture, ShaderStageVisibility::Fragment},
            {1, BindingType::Sampler, ShaderStageVisibility::Fragment}};
        auto materialGroupLayout =
            device.createBindGroupLayout(materialBindings);
        auto renderLayout = device.createPipelineLayout(
            {{materialGroupLayout.get()}, "render_layout"});
        BindGroupDesc materialDesc;
        materialDesc.layout = materialGroupLayout.get();
        materialDesc.entries = {{0, nullptr, 0, 0, colorView.get()},
                                {1, nullptr, 0, 0, nullptr, sampler.get()}};
        auto material = device.createBindGroup(materialDesc);

        TextureResourceDesc targetDesc;
        targetDesc.extent = {64, 64, 1};
        targetDesc.format = TextureFormat::RGBA8Unorm;
        targetDesc.usage =
            TextureUsage::RenderAttachment | TextureUsage::CopySrc;
        auto colorTarget = device.createTexture(targetDesc);
        auto targetView = device.createTextureView(colorTarget.get());
        auto depthDesc = targetDesc;
        depthDesc.format = TextureFormat::Depth32Float;
        depthDesc.usage = TextureUsage::RenderAttachment;
        auto depthTarget = device.createTexture(depthDesc);
        auto depthView = device.createTextureView(depthTarget.get());
        RenderPassDesc passDesc;
        passDesc.colorAttachments = {{targetView.get(),
                                      nullptr,
                                      LoadOp::Clear,
                                      StoreOp::Store,
                                      {0, 0, 0, 1}}};
        passDesc.depthStencilAttachment = DepthStencilAttachmentDesc{
            depthView.get(), LoadOp::Clear, StoreOp::Store};
        auto target = device.createRenderTarget(passDesc);
        auto pipeline =
            makePipeline(device, renderLayout.get(), targetDesc.format, true);
        auto occludedPipeline =
            makePipeline(device, renderLayout.get(), targetDesc.format, true,
                         occludedFragmentShader);
        auto remappedDesc = pipeline->getDesc();
        remappedDesc.vertexBuffers = {
            remappedDesc.vertexBuffers[1], {}, remappedDesc.vertexBuffers[0]};
        auto remappedPipeline = device.createGraphicsPipeline(remappedDesc);
        const auto allocation = profile->endFrame();
        require(allocation->counters.bufferAllocations == 4 &&
                    allocation->counters.bufferAllocatedBytes ==
                        vertexBuffer->getSize() + indexBuffer->getSize() +
                            offsets->getSize() + motion->getSize(),
                "buffer allocations were not profiled");
        require(allocation->counters.bufferUploadBytes ==
                        sizeof(vertices) + sizeof(ids) &&
                    allocation->counters.textureUploadBytes == sizeof(color),
                "initial resource uploads were not profiled");
        require(!allocation->metadata.at("gpu").empty() &&
                    !allocation->metadata.at("native_backend").empty() &&
                    !allocation->metadata.at("present_mode").empty(),
                "adapter metadata was lost when setting VSync");
        std::unique_ptr<GraphicsPipeline> screenPipeline;
        uint32_t presented = 0;
        uint32_t resizedFrames = 0;

        auto draw = [&](CommandEncoder& encoder, RenderTarget* output,
                        GraphicsPipeline* shader,
                        GraphicsPipeline* occluded = nullptr) {
            auto pass = encoder.beginRenderPass(
                output, device.profilePass("render/test"));
            pass->setBindGroup(0, material.get());
            if (shader == remappedPipeline.get()) {
                pass->setVertexBuffer(0, offsets.get());
                pass->setVertexBuffer(2, vertexBuffer.get());
            } else {
                pass->setVertexBuffer(0, vertexBuffer.get());
                pass->setVertexBuffer(1, offsets.get());
            }
            // Bindings may precede the pipeline and survive slot remapping.
            pass->setPipeline(shader);
            pass->setIndexBuffer(indexBuffer.get(), IndexFormat::Uint32);
            pass->drawIndexed(3, 2);
            if (occluded) {
                // Equal-depth red fragments must fail the Less depth test.
                pass->setPipeline(occluded);
                pass->setVertexBuffer(0, vertexBuffer.get());
                pass->setVertexBuffer(1, offsets.get());
                pass->drawIndexed(3, 2);
            }
            pass->end();
        };
        // Diagnostic copies occur after draw, never between compute and draw.
        const int frames = extended ? 120 : 4;
        for (int frame = 0; frame < frames; ++frame) {
            device.setValidationEnabled(frame % 2 == 0);
            require(device.isValidationEnabled() == (frame % 2 == 0),
                    "validation state does not match the requested setting");
            profile->beginFrame(2, frame, BackendType::WebGPU);
            glfwPollEvents();
            if (frame == 2) {
                glfwSetWindowSize(window.getGlfwWindow(), 320, 240);
                // X11 resize requests complete asynchronously.
                const double deadline = glfwGetTime() + 2.0;
                for (;;) {
                    glfwPollEvents();
                    int width, height;
                    glfwGetWindowSize(window.getGlfwWindow(), &width, &height);
                    if (width == 320 && height == 240)
                        break;
                    require(glfwGetTime() < deadline,
                            "window resize timed out");
                    glfwWaitEventsTimeout(0.01);
                }
            }
            const float y = frame % 2 ? 0.25f : -0.25f;
            const std::array<float, 4> parameters{y, 0, 0, 0};
            motion->setData(parameters.data(), sizeof(parameters));
            // A resized surface may temporarily have no drawable.
            const double acquireDeadline = glfwGetTime() + 2.0;
            for (;;) {
                webgpu.beginFrame();
                require(!webgpu.currentSurfaceView(),
                        "surface was acquired before screen rendering");
                if (webgpu.acquireSurfaceView())
                    break;
                webgpu.endFrame();
                require(glfwGetTime() < acquireDeadline,
                        "surface did not recover after resize");
                glfwWaitEventsTimeout(0.01);
            }
            if (frame == 0) {
                auto abandoned = device.createCommandEncoder();
                draw(*abandoned, target.get(), pipeline.get());
                auto unused = abandoned->finish();
            }
            auto encoder = device.createCommandEncoder();
            auto update = encoder->beginComputePass();
            if (frame == 0) {
                bool rejected = false;
                try {
                    encoder->finish();
                } catch (const std::logic_error&) {
                    rejected = true;
                }
                require(rejected,
                        "encoder finished with an active compute pass");
            }
            update->setPipeline(compute.get());
            update->setBindGroup(0, computeGroup.get());
            update->dispatch(1);
            update->end();
            draw(*encoder, target.get(),
                 frame % 2 ? remappedPipeline.get() : pipeline.get(),
                 occludedPipeline.get());
            std::unique_ptr<RenderTarget> screenTarget;
            if (auto* screen = webgpu.currentSurfaceView()) {
                int width, height;
                glfwGetFramebufferSize(window.getGlfwWindow(), &width, &height);
                require(screen->getTexture()->getWidth() == width &&
                            screen->getTexture()->getHeight() == height,
                        "surface size differs from the framebuffer");
                if (frame >= 2)
                    ++resizedFrames;
                if (!screenPipeline)
                    screenPipeline =
                        makePipeline(device, renderLayout.get(),
                                     screen->getDesc().format, false);
                RenderPassDesc screenDesc;
                screenDesc.colorAttachments = {{screen,
                                                nullptr,
                                                LoadOp::Clear,
                                                StoreOp::Store,
                                                {0.02f, 0.02f, 0.02f, 1}}};
                screenTarget = device.createRenderTarget(screenDesc);
                draw(*encoder, screenTarget.get(), screenPipeline.get());
                ++presented;
            }
            auto commands = encoder->finish();
            device.submit(*commands);
            if (frame == 0) {
                bool rejected = false;
                try {
                    device.submit(*commands);
                } catch (const std::logic_error&) {
                    rejected = true;
                }
                require(rejected, "command buffer was resubmitted");
            }
            webgpu.endFrame();
            const auto snapshot = profile->endFrame();
            const uint64_t draws = screenTarget ? 3 : 2;
            require(
                snapshot->counters.drawCalls == draws &&
                    snapshot->counters.indexedDrawCalls == draws &&
                    snapshot->counters.instances == draws * 2 &&
                    snapshot->counters.triangles == draws * 2,
                "draw counters included abandoned or duplicate submissions");
            require(snapshot->counters.bufferUploadBytes == sizeof(parameters),
                    "mutable buffer upload was not profiled");
            for (const char* path :
                 {"upload/buffer", "command_record", "submit"})
                require(std::any_of(snapshot->samples.begin(),
                                    snapshot->samples.end(),
                                    [&](const ProfileSample& sample) {
                                        return sample.path == path &&
                                               sample.available();
                                    }),
                        "CPU profiling scope was not recorded");
            require(std::any_of(snapshot->samples.begin(),
                                snapshot->samples.end(),
                                [](const ProfileSample& sample) {
                                    return sample.path == "render/test" &&
                                           sample.status ==
                                               ProfileSampleStatus::Unsupported;
                                }),
                    "unsupported GPU timing was not reported");
            if (frame < 4) {
                auto bytes =
                    device.readBuffer(offsets.get(), 8 * sizeof(float));
                std::array<float, 8> values;
                std::memcpy(values.data(), bytes.data(), bytes.size());
                require(std::abs(values[0] + 0.5f) < 1e-6f &&
                            std::abs(values[4] - 0.5f) < 1e-6f &&
                            std::abs(values[1] - y) < 1e-6f &&
                            std::abs(values[5] - y) < 1e-6f,
                        "compute output mismatch");
                auto image = device.readTexture(targetView.get());
                const uint32_t row = static_cast<uint32_t>((1 - y) * 32);
                for (uint32_t x : {16u, 48u}) {
                    const size_t pixel = (row * 64 + x) * 4;
                    require(std::abs(image.values[pixel + 1] - 0.8f) < 0.01f,
                            "draw did not consume updated compute buffer");
                    const size_t oldPixel = ((64 - row) * 64 + x) * 4;
                    require(image.values[oldPixel + 1] < 0.01f,
                            "old instance location was not cleared");
                }
            }
        }
        require(presented > 0, "native surface never presented");
        require(resizedFrames > 0,
                "native surface did not present after resize");
        device.checkError();
        checkDeviceLifetime();
        std::cout << "PASS: compute -> indexed instancing, sampled texture, "
                     "depth test/write, readback, validation, device lifetime, "
                     "surface and resize ("
                  << presented << " frames)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
