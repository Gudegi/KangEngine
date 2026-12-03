// Compare CPU deformation/upload with compute -> vertex-buffer rendering.
#include "engine/core/window/window.hpp"
#include "engine/graphics/backend/graphics_factory.hpp"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace KE;
using namespace KE::Backend;

namespace {
using Clock = std::chrono::steady_clock;
constexpr int Width = 960;
constexpr int Height = 540;
constexpr int BatchFrames = 30;

struct Vertex {
    glm::vec4 position;
    glm::vec4 normal;
};
static_assert(sizeof(Vertex) == 32);

const char* ComputeShader = R"(
struct Vertex { position: vec4f, normal: vec4f }
@group(0) @binding(0) var<storage, read_write> vertices: array<Vertex>;
@group(0) @binding(1) var<uniform> wave: vec4f;

// Update positions and analytic normals in the same buffer used by the draw.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let side = u32(wave.y);
    if (id.x >= side * side) { return; }
    let x = 4.0 * f32(id.x % side) / f32(side - 1u) - 2.0;
    let z = 4.0 * f32(id.x / side) / f32(side - 1u) - 2.0;
    let a = 3.0 * x + wave.x;
    let b = 4.0 * z - 0.7 * wave.x;
    let y = 0.18 * sin(a) + 0.12 * cos(b);
    vertices[id.x].position = vec4f(x, y, z, 1.0);
    vertices[id.x].normal = vec4f(normalize(vec3f(-0.54 * cos(a), 1.0, 0.48 * sin(b))), 0.0);
}
)";

const char* RenderShader = R"(
@group(0) @binding(0) var<uniform> viewProjection: mat4x4f;
struct Output {
    @builtin(position) position: vec4f,
    @location(0) normal: vec3f,
    @location(1) height: f32,
}
@vertex fn vertexMain(@location(0) position: vec4f, @location(1) normal: vec4f) -> Output {
    var output: Output;
    output.position = viewProjection * position;
    output.normal = normal.xyz;
    output.height = position.y;
    return output;
}
@fragment fn fragmentMain(input: Output) -> @location(0) vec4f {
    let diffuse = max(dot(normalize(input.normal), normalize(vec3f(-0.4, 1.0, 0.6))), 0.0);
    let color = mix(vec3f(0.02, 0.15, 0.3), vec3f(0.15, 0.7, 0.75), clamp(input.height + 0.5, 0.0, 1.0));
    return vec4f(color * (0.2 + 0.8 * diffuse), 1.0);
}
)";

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start)
        .count();
}

class Wave {
  public:
    Wave(GraphicsDevice& device, uint32_t side, TextureFormat format)
        : device(device), side(side), cpuVertices(size_t(side) * side) {
        vertices = device.createBuffer(
            {cpuVertices.size() * sizeof(Vertex),
             BufferUsage::Storage | BufferUsage::Vertex | BufferUsage::CopyDst |
                 BufferUsage::CopySrc,
             "wave_vertices"});
        std::vector<uint32_t> ids;
        ids.reserve(size_t(side - 1) * (side - 1) * 6);
        for (uint32_t z = 0; z + 1 < side; ++z) {
            for (uint32_t x = 0; x + 1 < side; ++x) {
                const uint32_t i = z * side + x;
                ids.insert(ids.end(),
                           {i, i + side, i + 1, i + 1, i + side, i + side + 1});
            }
        }
        indexCount = static_cast<uint32_t>(ids.size());
        indices = device.createBuffer(
            {ids.size() * sizeof(uint32_t), BufferUsage::Index, "wave_indices"},
            ids.data());
        motion = device.createBuffer(
            {sizeof(glm::vec4),
             BufferUsage::Uniform | BufferUsage::CopyDst | BufferUsage::CopySrc,
             "wave_time"});
        camera = device.createBuffer(
            {sizeof(glm::mat4), BufferUsage::Uniform | BufferUsage::CopyDst,
             "wave_camera"});

        BindGroupLayoutDesc computeBindings;
        computeBindings.entries = {
            {0, BindingType::StorageBuffer, ShaderStageVisibility::Compute},
            {1, BindingType::UniformBuffer, ShaderStageVisibility::Compute}};
        computeGroupLayout = device.createBindGroupLayout(computeBindings);
        computeLayout = device.createPipelineLayout(
            {{computeGroupLayout.get()}, "wave_compute"});
        BindGroupDesc computeGroupDesc;
        computeGroupDesc.layout = computeGroupLayout.get();
        computeGroupDesc.entries = {{0, vertices.get()}, {1, motion.get()}};
        computeGroup = device.createBindGroup(computeGroupDesc);
        compute =
            device.createComputePipeline({{ComputeShader, ShaderType::Compute},
                                          computeLayout.get(),
                                          "wave_deform"});

        BindGroupLayoutDesc renderBindings;
        renderBindings.entries = {
            {0, BindingType::UniformBuffer, ShaderStageVisibility::Vertex}};
        renderGroupLayout = device.createBindGroupLayout(renderBindings);
        renderLayout = device.createPipelineLayout(
            {{renderGroupLayout.get()}, "wave_render"});
        BindGroupDesc renderGroupDesc;
        renderGroupDesc.layout = renderGroupLayout.get();
        renderGroupDesc.entries = {{0, camera.get()}};
        renderGroup = device.createBindGroup(renderGroupDesc);
        GraphicsPipelineDesc pipeline;
        pipeline.pipelineLayout = renderLayout.get();
        pipeline.shader.stages = {
            {RenderShader, ShaderType::Vertex, "vertexMain"},
            {RenderShader, ShaderType::Fragment, "fragmentMain"}};
        pipeline.vertexBuffers = {{sizeof(Vertex),
                                   VertexStepMode::Vertex,
                                   {{VertexFormat::Float32x4, 0, 0},
                                    {VertexFormat::Float32x4, 16, 1}}}};
        pipeline.colorTargets = {{format}};
        pipeline.primitive.cullMode = CullMode::None;
        pipeline.depthStencil = DepthStencilState{};
        render = device.createGraphicsPipeline(pipeline);
    }

    void resize(int width, int height) {
        if (depth && depth->getWidth() == width && depth->getHeight() == height)
            return;
        depthView.reset();
        TextureResourceDesc desc;
        desc.extent = {static_cast<uint32_t>(width),
                       static_cast<uint32_t>(height), 1};
        desc.format = TextureFormat::Depth32Float;
        desc.usage = TextureUsage::RenderAttachment;
        depth = device.createTexture(desc);
        depthView = device.createTextureView(depth.get());
        const auto matrix =
            glm::perspectiveRH_ZO(glm::radians(45.0f), float(width) / height,
                                  0.1f, 50.0f) *
            glm::lookAtRH(glm::vec3(3, 3, 4), glm::vec3(0), glm::vec3(0, 1, 0));
        camera->setData(&matrix, sizeof(matrix));
    }

    std::unique_ptr<RenderTarget> makeTarget(TextureView* color) {
        RenderPassDesc desc;
        desc.colorAttachments = {{color,
                                  nullptr,
                                  LoadOp::Clear,
                                  StoreOp::Store,
                                  {0.025f, 0.035f, 0.055f, 1}}};
        desc.depthStencilAttachment = DepthStencilAttachmentDesc{
            depthView.get(), LoadOp::Clear, StoreOp::Store};
        return device.createRenderTarget(desc);
    }

    void deformCPU(float time) {
        for (uint32_t z = 0; z < side; ++z) {
            for (uint32_t x = 0; x < side; ++x) {
                const float px = 4.0f * x / (side - 1) - 2.0f;
                const float pz = 4.0f * z / (side - 1) - 2.0f;
                const float a = 3.0f * px + time;
                const float b = 4.0f * pz - 0.7f * time;
                auto& vertex = cpuVertices[size_t(z) * side + x];
                vertex.position = {
                    px, 0.18f * std::sin(a) + 0.12f * std::cos(b), pz, 1};
                vertex.normal =
                    glm::vec4(glm::normalize(glm::vec3(-0.54f * std::cos(a), 1,
                                                       0.48f * std::sin(b))),
                              0);
            }
        }
    }

    void frame(bool cpu, float time, RenderTarget* target) {
        const glm::vec4 parameters(time, float(side), 0, 0);
        motion->setData(&parameters, sizeof(parameters));
        if (cpu) {
            deformCPU(time);
            vertices->setData(cpuVertices.data(), vertices->getSize());
        }
        auto encoder = device.createCommandEncoder();
        if (!cpu) {
            auto pass = encoder->beginComputePass();
            pass->setPipeline(compute.get());
            pass->setBindGroup(0, computeGroup.get());
            pass->dispatch((side * side + 63) / 64);
            pass->end();
        }
        auto pass = encoder->beginRenderPass(target);
        pass->setPipeline(render.get());
        pass->setBindGroup(0, renderGroup.get());
        pass->setVertexBuffer(0, vertices.get());
        pass->setIndexBuffer(indices.get(), IndexFormat::Uint32);
        pass->drawIndexed(indexCount);
        pass->end();
        auto commands = encoder->finish();
        device.submit(*commands);
    }

    void drain() {
        // Drain only between batches; include this cost in completed wall time.
        device.readBuffer(motion.get(), sizeof(glm::vec4));
    }

    void verify(RenderTarget* target, TextureView* color) {
        for (float time : {0.0f, 0.7f, 2.3f}) {
            frame(true, time, target);
            const auto cpuImage = device.readTexture(color);
            frame(false, time, target);
            const auto bytes =
                device.readBuffer(vertices.get(), vertices->getSize());
            std::vector<Vertex> gpu(cpuVertices.size());
            std::memcpy(gpu.data(), bytes.data(), bytes.size());
            float error = 0;
            for (size_t i = 0; i < gpu.size(); ++i) {
                for (int c = 0; c < 4; ++c) {
                    if (!std::isfinite(gpu[i].position[c]) ||
                        !std::isfinite(gpu[i].normal[c]))
                        throw std::runtime_error("Non-finite compute output");
                    error = std::max({error,
                                      std::abs(gpu[i].position[c] -
                                               cpuVertices[i].position[c]),
                                      std::abs(gpu[i].normal[c] -
                                               cpuVertices[i].normal[c])});
                }
            }
            const auto gpuImage = device.readTexture(color);
            double imageError = 0;
            size_t surfacePixels = 0;
            for (size_t i = 0; i < gpuImage.values.size(); ++i)
                imageError += std::abs(gpuImage.values[i] - cpuImage.values[i]);
            for (size_t i = 1; i < gpuImage.values.size(); i += 4)
                surfacePixels += gpuImage.values[i] > 0.1f;
            imageError /= gpuImage.values.size();
            if (error > 2e-5f || imageError > 1e-3 ||
                surfacePixels < size_t(Width * Height / 100))
                throw std::runtime_error("CPU/compute deformation mismatch");
            std::cout << "verify," << side << ',' << time << ',' << error << ','
                      << imageError << '\n';
        }
    }

    size_t uploadBytes(bool cpu) const {
        return sizeof(glm::vec4) + (cpu ? vertices->getSize() : 0);
    }

  private:
    GraphicsDevice& device;
    uint32_t side;
    uint32_t indexCount = 0;
    std::vector<Vertex> cpuVertices;
    std::unique_ptr<Buffer> vertices, indices, motion, camera;
    std::unique_ptr<BindGroupLayout> computeGroupLayout, renderGroupLayout;
    std::unique_ptr<PipelineLayout> computeLayout, renderLayout;
    std::unique_ptr<BindGroup> computeGroup, renderGroup;
    std::unique_ptr<ComputePipeline> compute;
    std::unique_ptr<GraphicsPipeline> render;
    std::unique_ptr<Texture> depth;
    std::unique_ptr<TextureView> depthView;
};

void benchmark(GraphicsDevice& device) {
    TextureResourceDesc desc;
    desc.extent = {Width, Height, 1};
    desc.format = TextureFormat::RGBA8Unorm;
    desc.usage = TextureUsage::RenderAttachment | TextureUsage::CopySrc;
    auto image = device.createTexture(desc);
    auto view = device.createTextureView(image.get());
    std::cout
        << "verify,side,time,max_vertex_error,mean_pixel_error\n"
           "measure,side,round,path,submit_ms,completed_ms,upload_bytes\n";
    for (uint32_t side : {128u, 256u, 512u}) {
        Wave wave(device, side, desc.format);
        wave.resize(Width, Height);
        auto target = wave.makeTarget(view.get());
        wave.verify(target.get(), view.get());
        for (bool cpu : {true, false}) {
            for (int i = 0; i < 20; ++i)
                wave.frame(cpu, i / 60.0f, target.get());
            wave.drain();
        }
        // Alternate order to reduce clock/temperature bias. No per-frame
        // readback.
        for (int round = 0; round < 6; ++round) {
            for (int path = 0; path < 2; ++path) {
                const bool cpu = (round + path) % 2 == 0;
                double submit = 0;
                const auto started = Clock::now();
                for (int batch = 0; batch < 3; ++batch) {
                    const auto submitStart = Clock::now();
                    for (int i = 0; i < BatchFrames; ++i)
                        wave.frame(cpu, (batch * BatchFrames + i) / 60.0f,
                                   target.get());
                    submit += milliseconds(submitStart);
                    wave.drain();
                }
                const double completed = milliseconds(started);
                std::cout << "measure," << side << ',' << round << ','
                          << (cpu ? "cpu" : "compute") << ','
                          << submit / (3 * BatchFrames) << ','
                          << completed / (3 * BatchFrames) << ','
                          << wave.uploadBytes(cpu) << '\n';
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        bool measure = false;
        bool cpu = false;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--benchmark")
                measure = true;
            else if (argument == "--cpu")
                cpu = true;
            else
                throw std::invalid_argument(
                    "Usage: webgpu_wave [--cpu | --benchmark]");
        }
        Window window;
        if (!measure)
            window.init(Width, Height, false, BackendType::WebGPU);
        WebGPUDevice device;
        device.initialize(measure ? nullptr : window.getGlfwWindow());
        std::cout << "Adapter: " << device.adapterName() << '\n';
        std::cout << std::fixed << std::setprecision(6);
        if (measure) {
            benchmark(device);
        } else {
            device.setVSync(true);
            glfwSetWindowTitle(window.getGlfwWindow(),
                               cpu ? "Wave: CPU deformation + upload"
                                   : "Wave: WebGPU compute");
            std::unique_ptr<Wave> wave;
            const auto started = Clock::now();
            while (!glfwWindowShouldClose(window.getGlfwWindow())) {
                glfwPollEvents();
                if (glfwGetKey(window.getGlfwWindow(), GLFW_KEY_ESCAPE) ==
                    GLFW_PRESS)
                    break;
                device.beginFrame();
                if (auto* color = device.acquireSurfaceView()) {
                    if (!wave)
                        wave = std::make_unique<Wave>(device, 256,
                                                      color->getDesc().format);
                    wave->resize(color->getTexture()->getWidth(),
                                 color->getTexture()->getHeight());
                    auto target = wave->makeTarget(color);
                    wave->frame(cpu, float(milliseconds(started) / 1000.0),
                                target.get());
                }
                device.endFrame();
            }
        }
        device.checkError();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
