///
/// Rendering and graphics-backend Python bindings
///

#include "../src/kangEngine.hpp"
#include "py_array_view.hpp"
#include "py_render_image.hpp"
#include "utils/asset_path.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_extension.hpp"
#include "engine/scene/render/render_scene_data.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace {
// Copy glyph fields explicitly; GLM alignment is not part of the Python
// contract.
py::array_t<float> glyphArray(const std::vector<KE::GlyphInstance>& glyphs) {
    py::array_t<float> result(
        {static_cast<py::ssize_t>(glyphs.size()), py::ssize_t(15)});
    auto out = result.mutable_unchecked<2>();
    for (size_t i = 0; i < glyphs.size(); ++i) {
        const auto& glyph = glyphs[i];
        for (int j = 0; j < 3; ++j)
            out(i, j) = glyph.origin[j];
        for (int j = 0; j < 2; ++j) {
            out(i, 3 + j) = glyph.offset[j];
            out(i, 5 + j) = glyph.size[j];
        }
        for (int j = 0; j < 4; ++j) {
            out(i, 7 + j) = glyph.uvRect[j];
            out(i, 11 + j) = glyph.color[j];
        }
    }
    return result;
}
} // namespace

void bind_render(py::module& m) {
    using namespace KE;

    py::enum_<Backend::BackendType>(m, "BackendType")
        .value("OPENGL", Backend::BackendType::OpenGL)
        .value("VULKAN", Backend::BackendType::Vulkan)
        .value("WEBGPU", Backend::BackendType::WebGPU);

    py::enum_<Backend::ShaderType>(m, "ShaderType")
        .value("VERTEX", Backend::ShaderType::Vertex)
        .value("FRAGMENT", Backend::ShaderType::Fragment)
        .value("GEOMETRY", Backend::ShaderType::Geometry)
        .value("COMPUTE", Backend::ShaderType::Compute);

    py::enum_<TransformSource>(m, "TransformSource")
        .value("SCENE_GRAPH", TransformSource::SceneGraph)
        .value("EXTERNAL_BUFFER", TransformSource::ExternalBuffer);

    py::enum_<ExternalBufferFormat>(m, "ExternalBufferFormat")
        .value("MAT4", ExternalBufferFormat::Mat4)
        .value("POSITION_ROTATION", ExternalBufferFormat::PositionRotation)
        .value("POSITION_ROTATION_SCALE",
               ExternalBufferFormat::PositionRotationScale)
        .value("CUSTOM", ExternalBufferFormat::Custom);

    py::enum_<ExternalSyncPolicy>(m, "ExternalSyncPolicy")
        .value("NONE", ExternalSyncPolicy::None)
        .value("VERSIONED", ExternalSyncPolicy::Versioned)
        .value("FENCE", ExternalSyncPolicy::Fence)
        .value("EVENT", ExternalSyncPolicy::Event);

    py::class_<ExternalBufferDesc>(
        m, "ExternalBufferDesc",
        "Descriptor for renderer buffers whose storage is owned externally.")
        .def(py::init([](const Sim::GpuArrayView& view,
                         ExternalBufferFormat format, int count,
                         int stride_bytes, ExternalSyncPolicy sync_policy) {
                 ExternalBufferDesc config;
                 config.view = view;
                 config.format = format;
                 config.count = count;
                 config.strideBytes = stride_bytes;
                 config.syncPolicy = sync_policy;
                 return config;
             }),
             py::kw_only(),
             py::arg_v("view", Sim::GpuArrayView{}, "GpuArrayView()"),
             py::arg_v("format", ExternalBufferDesc{}.format,
                       "ExternalBufferFormat.MAT4"),
             py::arg("count") = ExternalBufferDesc{}.count,
             py::arg("stride_bytes") = ExternalBufferDesc{}.strideBytes,
             py::arg_v("sync_policy", ExternalBufferDesc{}.syncPolicy,
                       "ExternalSyncPolicy.NONE"),
             "Create an external buffer descriptor from keyword arguments.")
        .def_readwrite("view", &ExternalBufferDesc::view,
                       "External array metadata and ownership view.")
        .def_readwrite("format", &ExternalBufferDesc::format,
                       "Element layout used to decode the external buffer.")
        .def_readwrite("count", &ExternalBufferDesc::count,
                       "Element count; zero derives it from the view shape.")
        .def_readwrite(
            "stride_bytes", &ExternalBufferDesc::strideBytes,
            "Element stride in bytes; zero derives it from the view.")
        .def_readwrite("sync_policy", &ExternalBufferDesc::syncPolicy,
                       "Synchronization policy for external producer updates.")
        .def("__repr__", [](const ExternalBufferDesc& config) {
            return py::str(
                       "ExternalBufferDesc(view={!r}, format={}, count={!r}, "
                       "stride_bytes={!r}, sync_policy={})")
                .attr("format")(config.view, config.format, config.count,
                                config.strideBytes, config.syncPolicy);
        });

    py::class_<Backend::Texture>(
        m, "Texture", "GPU texture object created by a GraphicsDevice.")
        .def("bind", &Backend::Texture::bind, py::arg("slot") = 0,
             "Bind this texture to a texture unit.")
        .def("unbind", &Backend::Texture::unbind,
             "Unbind this texture from the active context.")
        .def("get_width", &Backend::Texture::getWidth,
             "Return the texture width in pixels.")
        .def("get_height", &Backend::Texture::getHeight,
             "Return the texture height in pixels.")
        .def_property_readonly("width", &Backend::Texture::getWidth,
                               "Texture width in pixels.")
        .def_property_readonly("height", &Backend::Texture::getHeight,
                               "Texture height in pixels.");

    py::enum_<Backend::TextureWrap>(
        m, "TextureWrap", "Backend-neutral texture coordinate wrapping mode.")
        .value("REPEAT", Backend::TextureWrap::Repeat)
        .value("CLAMP_TO_EDGE", Backend::TextureWrap::ClampToEdge)
        .value("MIRRORED_REPEAT", Backend::TextureWrap::MirroredRepeat);

    py::enum_<Backend::TextureFilter>(
        m, "TextureFilter", "Backend-neutral texture sampling filter.")
        .value("NEAREST", Backend::TextureFilter::Nearest)
        .value("LINEAR", Backend::TextureFilter::Linear)
        .value("LINEAR_MIPMAP_LINEAR",
               Backend::TextureFilter::LinearMipmapLinear);

    py::class_<Backend::SamplerDesc>(
        m, "SamplerDesc", "Texture sampler settings independent of GL/WebGPU.")
        .def(py::init([](Backend::TextureWrap wrap_u,
                         Backend::TextureWrap wrap_v,
                         Backend::TextureFilter min_filter,
                         Backend::TextureFilter mag_filter) {
                 Backend::SamplerDesc config;
                 config.wrapU = wrap_u;
                 config.wrapV = wrap_v;
                 config.minFilter = min_filter;
                 config.magFilter = mag_filter;
                 return config;
             }),
             py::kw_only(),
             py::arg_v("wrap_u", Backend::SamplerDesc{}.wrapU,
                       "TextureWrap.Repeat"),
             py::arg_v("wrap_v", Backend::SamplerDesc{}.wrapV,
                       "TextureWrap.Repeat"),
             py::arg_v("min_filter", Backend::SamplerDesc{}.minFilter,
                       "TextureFilter.LinearMipmapLinear"),
             py::arg_v("mag_filter", Backend::SamplerDesc{}.magFilter,
                       "TextureFilter.Linear"),
             "Create texture sampler settings from keyword arguments.")
        .def_readwrite("wrap_u", &Backend::SamplerDesc::wrapU,
                       "Texture coordinate wrapping mode on the U axis.")
        .def_readwrite("wrap_v", &Backend::SamplerDesc::wrapV,
                       "Texture coordinate wrapping mode on the V axis.")
        .def_readwrite("min_filter", &Backend::SamplerDesc::minFilter,
                       "Texture minification filter.")
        .def_readwrite("mag_filter", &Backend::SamplerDesc::magFilter,
                       "Texture magnification filter.")
        .def("__repr__", [](const Backend::SamplerDesc& config) {
            return py::str("SamplerDesc(wrap_u={}, wrap_v={}, "
                           "min_filter={}, mag_filter={})")
                .attr("format")(config.wrapU, config.wrapV, config.minFilter,
                                config.magFilter);
        });

    py::enum_<Backend::BufferUsage>(m, "BufferUsage", py::arithmetic())
        .value("NONE", Backend::BufferUsage::None)
        .value("VERTEX", Backend::BufferUsage::Vertex)
        .value("INDEX", Backend::BufferUsage::Index)
        .value("UNIFORM", Backend::BufferUsage::Uniform)
        .value("COPY_SRC", Backend::BufferUsage::CopySrc)
        .value("COPY_DST", Backend::BufferUsage::CopyDst)
        .def("__or__",
             [](Backend::BufferUsage lhs, Backend::BufferUsage rhs) {
                 return lhs | rhs;
             },
             py::is_operator());
    py::enum_<Backend::VertexFormat>(m, "VertexFormat")
        .value("FLOAT32", Backend::VertexFormat::Float32)
        .value("FLOAT32_X2", Backend::VertexFormat::Float32x2)
        .value("FLOAT32_X3", Backend::VertexFormat::Float32x3)
        .value("FLOAT32_X4", Backend::VertexFormat::Float32x4)
        .value("SINT32_X4", Backend::VertexFormat::Sint32x4)
        .value("UNORM8_X4", Backend::VertexFormat::Unorm8x4);
    py::enum_<Backend::VertexStepMode>(m, "VertexStepMode")
        .value("VERTEX", Backend::VertexStepMode::Vertex)
        .value("INSTANCE", Backend::VertexStepMode::Instance);
    py::enum_<Backend::PrimitiveTopology>(m, "PrimitiveTopology")
        .value("POINT_LIST", Backend::PrimitiveTopology::PointList)
        .value("LINE_LIST", Backend::PrimitiveTopology::LineList)
        .value("LINE_STRIP", Backend::PrimitiveTopology::LineStrip)
        .value("TRIANGLE_LIST", Backend::PrimitiveTopology::TriangleList)
        .value("TRIANGLE_STRIP", Backend::PrimitiveTopology::TriangleStrip);
    py::enum_<Backend::CullMode>(m, "CullMode")
        .value("NONE", Backend::CullMode::None)
        .value("FRONT", Backend::CullMode::Front)
        .value("BACK", Backend::CullMode::Back);
    py::enum_<Backend::CompareFunction>(m, "CompareFunction")
        .value("NEVER", Backend::CompareFunction::Never)
        .value("LESS", Backend::CompareFunction::Less)
        .value("LESS_EQUAL", Backend::CompareFunction::LessEqual)
        .value("GREATER", Backend::CompareFunction::Greater)
        .value("GREATER_EQUAL", Backend::CompareFunction::GreaterEqual)
        .value("EQUAL", Backend::CompareFunction::Equal)
        .value("NOT_EQUAL", Backend::CompareFunction::NotEqual)
        .value("ALWAYS", Backend::CompareFunction::Always);
    py::enum_<Backend::IndexFormat>(m, "IndexFormat")
        .value("UINT16", Backend::IndexFormat::Uint16)
        .value("UINT32", Backend::IndexFormat::Uint32);
    py::enum_<SceneHookBlendMode>(m, "SceneHookBlendMode")
        .value("OPAQUE", SceneHookBlendMode::Opaque)
        .value("ALPHA", SceneHookBlendMode::Alpha)
        .value("ADDITIVE", SceneHookBlendMode::Additive);
    py::enum_<RenderHookPhase>(m, "RenderHookPhase")
        .value("AFTER_OPAQUE", RenderHookPhase::AfterOpaque)
        .value("AFTER_TRANSPARENT", RenderHookPhase::AfterTransparent);

    py::enum_<RenderViewMode>(m, "RenderViewMode")
        .value("RGB", RenderViewMode::RGB)
        .value("DEPTH", RenderViewMode::Depth)
        .value("NORMALS", RenderViewMode::Normals)
        .value("OBJECT_IDS", RenderViewMode::ObjectIds);

    py::enum_<ToneMapMode>(m, "ToneMapMode")
        .value("OFF", ToneMapMode::None)
        .value("REINHARD", ToneMapMode::Reinhard)
        .value("EXPONENTIAL", ToneMapMode::Exponential)
        .value("ACES_NARKOWICZ", ToneMapMode::AcesNarkowicz)
        .value("ACES_FITTED", ToneMapMode::AcesFitted);

    py::enum_<TextureRole>(
        m, "TextureRole",
        "Renderer texture binding roles used by material shaders.")
        .value("BASE_COLOR", TextureRole::BaseColor)
        .value("DIFFUSE", TextureRole::Diffuse)
        .value("NORMAL", TextureRole::Normal)
        .value("METALLIC_ROUGHNESS", TextureRole::MetallicRoughness)
        .value("AMBIENT_OCCLUSION", TextureRole::AmbientOcclusion)
        .value("EMISSIVE", TextureRole::Emissive)
        .value("METALLIC", TextureRole::Metallic)
        .value("ROUGHNESS", TextureRole::Roughness)
        .value("OCCLUSION_ROUGHNESS_METALLIC",
               TextureRole::OcclusionRoughnessMetallic);

    py::enum_<AlphaMode>(
        m, "AlphaMode",
        "How a renderable handles fragment alpha in scene and depth passes.")
        .value("OPAQUE", AlphaMode::Opaque)
        .value("MASK", AlphaMode::Mask)
        .value("BLEND", AlphaMode::Blend);

    py::enum_<TextAlignment>(m, "TextAlignment")
        .value("LEFT", TextAlignment::Left)
        .value("CENTER", TextAlignment::Center)
        .value("RIGHT", TextAlignment::Right);

    py::enum_<TextDepthMode>(m, "TextDepthMode")
        .value("DEPTH_TESTED", TextDepthMode::DepthTested)
        .value("OVERLAY", TextDepthMode::Overlay);

    py::enum_<ScreenAnchor>(m, "ScreenAnchor")
        .value("TOP_LEFT", ScreenAnchor::TopLeft)
        .value("TOP_CENTER", ScreenAnchor::TopCenter)
        .value("TOP_RIGHT", ScreenAnchor::TopRight)
        .value("CENTER_LEFT", ScreenAnchor::CenterLeft)
        .value("CENTER", ScreenAnchor::Center)
        .value("CENTER_RIGHT", ScreenAnchor::CenterRight)
        .value("BOTTOM_LEFT", ScreenAnchor::BottomLeft)
        .value("BOTTOM_CENTER", ScreenAnchor::BottomCenter)
        .value("BOTTOM_RIGHT", ScreenAnchor::BottomRight);

    // Internal text sources and CPU layout for external render adapters.
    py::class_<WorldTextDesc>(m, "_WorldTextDesc")
        .def_readwrite("text", &WorldTextDesc::text)
        .def_readwrite("hidden", &WorldTextDesc::hidden)
        .def_readonly("pixel_size", &WorldTextDesc::pixelSize)
        .def_readonly("alignment", &WorldTextDesc::alignment)
        .def_property_readonly(
            "color",
            [](const WorldTextDesc& desc) { return vec4Values(desc.color); })
        .def_property(
            "position",
            [](const WorldTextDesc& desc) { return vec3Values(desc.position); },
            [](WorldTextDesc& desc, std::array<float, 3> value) {
                desc.position = {value[0], value[1], value[2]};
            })
        .def_readonly("depth_mode", &WorldTextDesc::depthMode);
    py::class_<ScreenTextDesc>(m, "_ScreenTextDesc")
        .def_readwrite("text", &ScreenTextDesc::text)
        .def_readwrite("hidden", &ScreenTextDesc::hidden)
        .def_readonly("pixel_size", &ScreenTextDesc::pixelSize)
        .def_readonly("alignment", &ScreenTextDesc::alignment)
        .def_property_readonly(
            "color",
            [](const ScreenTextDesc& desc) { return vec4Values(desc.color); })
        .def_property(
            "position",
            [](const ScreenTextDesc& desc) {
                return std::array<float, 2>{desc.position.x, desc.position.y};
            },
            [](ScreenTextDesc& desc, std::array<float, 2> value) {
                desc.position = {value[0], value[1]};
            })
        .def_readonly("anchor", &ScreenTextDesc::anchor);
    py::class_<FontAtlasData>(m, "_FontAtlasData")
        .def(py::init([]() {
            return FontAtlasData::loadAscii(
                KE::getAssetPath("fonts/godoFont/GodoM.ttf"));
        }))
        .def_property_readonly(
            "pixels",
            [](const FontAtlasData& atlas) {
                py::array_t<uint8_t> pixels({atlas.height(), atlas.width()});
                std::memcpy(pixels.mutable_data(), atlas.pixels().data(),
                            atlas.pixels().size());
                return pixels;
            })
        .def("world",
             [](const FontAtlasData& atlas, const WorldTextDesc& desc) {
                 std::vector<GlyphInstance> glyphs;
                 atlas.appendWorldText(desc, glyphs);
                 return glyphArray(glyphs);
             })
        .def("screen", [](const FontAtlasData& atlas,
                          const ScreenTextDesc& desc, int width, int height) {
            std::vector<GlyphInstance> glyphs;
            atlas.appendScreenText(desc, width, height, glyphs);
            return glyphArray(glyphs);
        });

    py::class_<Backend::ShaderStage>(m, "ShaderStage")
        .def(py::init<>())
        .def(py::init<std::string, Backend::ShaderType, std::string>(),
             py::arg("source"), py::arg("stage"),
             py::arg("entry_point") = "main")
        .def_readwrite("source", &Backend::ShaderStage::source)
        .def_readwrite("stage", &Backend::ShaderStage::type)
        .def_readwrite("entry_point", &Backend::ShaderStage::entryPoint);
    py::class_<Backend::ShaderDesc>(m, "ShaderDesc")
        .def(py::init<>())
        .def_readwrite("stages", &Backend::ShaderDesc::stages)
        .def_readwrite("name", &Backend::ShaderDesc::name);
    py::class_<Backend::VertexAttributeDesc>(m, "VertexAttributeDesc")
        .def(py::init<>())
        .def(py::init<Backend::VertexFormat, uint64_t, uint32_t>(),
             py::arg("format"), py::arg("offset"),
             py::arg("shader_location"))
        .def_readwrite("format", &Backend::VertexAttributeDesc::format)
        .def_readwrite("offset", &Backend::VertexAttributeDesc::offset)
        .def_readwrite("shader_location",
                       &Backend::VertexAttributeDesc::shaderLocation);
    py::class_<Backend::VertexBufferLayout>(m, "VertexBufferLayout")
        .def(py::init<>())
        .def_readwrite("array_stride", &Backend::VertexBufferLayout::arrayStride)
        .def_readwrite("step_mode", &Backend::VertexBufferLayout::stepMode)
        .def_readwrite("attributes", &Backend::VertexBufferLayout::attributes);
    py::class_<SceneHookPipelineDesc>(m, "SceneHookPipelineDesc")
        .def(py::init<>())
        .def_readwrite("shader", &SceneHookPipelineDesc::shader)
        .def_readwrite("vertex_buffers", &SceneHookPipelineDesc::vertexBuffers)
        .def_readwrite("topology", &SceneHookPipelineDesc::topology)
        .def_readwrite("cull_mode", &SceneHookPipelineDesc::cullMode)
        .def_readwrite("blend", &SceneHookPipelineDesc::blend)
        .def_readwrite("depth_test", &SceneHookPipelineDesc::depthTest)
        .def_readwrite("depth_write", &SceneHookPipelineDesc::depthWrite)
        .def_readwrite("use_scene_frame_bindings",
                       &SceneHookPipelineDesc::useSceneFrameBindings)
        .def_readwrite("depth_compare", &SceneHookPipelineDesc::depthCompare)
        .def_readwrite("label", &SceneHookPipelineDesc::label);

    py::class_<Backend::Buffer>(m, "Buffer")
        .def_property_readonly("size", &Backend::Buffer::getSize)
        .def_property_readonly("usage", &Backend::Buffer::getUsage)
        .def("set_data",
             [](Backend::Buffer& buffer, py::buffer data, size_t offset) {
                 const py::buffer_info info = data.request();
                 const size_t size =
                     static_cast<size_t>(info.size) * info.itemsize;
                 if (offset + size > buffer.getSize())
                     throw py::value_error("buffer upload exceeds allocation");
                 buffer.setData(info.ptr, size, offset);
             },
             py::arg("data"), py::arg("offset") = 0);
    py::class_<Backend::GraphicsPipeline>(m, "GraphicsPipeline");
    py::class_<Backend::RenderPassEncoder>(m, "RenderPassEncoder")
        .def("set_viewport", &Backend::RenderPassEncoder::setViewport,
             py::arg("x"), py::arg("y"), py::arg("width"),
             py::arg("height"), py::arg("min_depth") = 0.0f,
             py::arg("max_depth") = 1.0f)
        .def("set_pipeline", &Backend::RenderPassEncoder::setPipeline,
             py::arg("pipeline"))
        .def("set_vertex_buffer", &Backend::RenderPassEncoder::setVertexBuffer,
             py::arg("slot"), py::arg("buffer"), py::arg("offset") = 0)
        .def("set_index_buffer", &Backend::RenderPassEncoder::setIndexBuffer,
             py::arg("buffer"), py::arg("format"), py::arg("offset") = 0)
        .def("draw", &Backend::RenderPassEncoder::draw,
             py::arg("vertex_count"), py::arg("instance_count") = 1,
             py::arg("first_vertex") = 0, py::arg("first_instance") = 0)
        .def("draw_indexed", &Backend::RenderPassEncoder::drawIndexed,
             py::arg("index_count"), py::arg("instance_count") = 1,
             py::arg("first_index") = 0, py::arg("base_vertex") = 0,
             py::arg("first_instance") = 0);
    py::class_<RenderHookContext>(m, "RenderHookContext")
        .def("bind_scene_globals", [](RenderHookContext& context) {
            if (!context.frameBindings)
                throw std::runtime_error("Scene frame bindings are unavailable");
            context.pass.setBindGroup(0, context.frameBindings);
        }, "Bind scene camera and lighting data after setting the pipeline.")
        .def_property_readonly(
            "pass_encoder", [](RenderHookContext& context) {
                return &context.pass;
            }, py::return_value_policy::reference)
        .def_readonly("width", &RenderHookContext::width)
        .def_readonly("height", &RenderHookContext::height);

    // Backend::GraphicsDevice
    py::class_<Backend::GraphicsDevice,
               std::shared_ptr<Backend::GraphicsDevice>>(
        m, "GraphicsDevice",
        "Factory for backend graphics resources such as textures and buffers.")
        .def(
            "create_texture",
            [](Backend::GraphicsDevice& device, const std::string& path,
               bool flip, const Backend::SamplerDesc& sampler, bool srgb) {
                return device.createTexture(path, flip, sampler, srgb);
            },
            py::arg("path"), py::arg("flip") = false,
            py::arg("sampler") = Backend::SamplerDesc(),
            py::kw_only(), py::arg("srgb") = false,
            py::return_value_policy::take_ownership,
            "Load a texture from an image file.")
        .def(
            "create_buffer",
            [](Backend::GraphicsDevice& device, py::buffer data,
               Backend::BufferUsage usage, const std::string& label) {
                const py::buffer_info info = data.request();
                Backend::BufferDesc desc;
                desc.size = static_cast<size_t>(info.size) * info.itemsize;
                desc.usage = usage;
                desc.label = label;
                return device.createBuffer(desc, info.ptr);
            },
            py::arg("data"), py::arg("usage"), py::arg("label") = "",
            "Create a GPU buffer initialized from a contiguous Python buffer.");

    py::class_<Backend::ProfilerCapabilities>(m, "ProfilerCapabilities")
        .def_readonly("cpu_scopes", &Backend::ProfilerCapabilities::cpuScopes)
        .def_readonly("gpu_timestamps",
                      &Backend::ProfilerCapabilities::gpuTimestamps)
        .def_readonly("pass_timestamps",
                      &Backend::ProfilerCapabilities::passTimestamps)
        .def_readonly("external_timestamps",
                      &Backend::ProfilerCapabilities::externalTimestamps)
        .def_readonly("command_timestamps",
                      &Backend::ProfilerCapabilities::commandTimestamps)
        .def_readonly("in_pass_timestamps",
                      &Backend::ProfilerCapabilities::inPassTimestamps)
        .def_readonly("debug_groups",
                      &Backend::ProfilerCapabilities::debugGroups)
        .def_readonly("timestamp_capacity",
                      &Backend::ProfilerCapabilities::timestampCapacity);
    py::enum_<Backend::ProfileTimingDomain>(m, "ProfileTimingDomain")
        .value("CPU", Backend::ProfileTimingDomain::Cpu)
        .value("GPU", Backend::ProfileTimingDomain::Gpu);
    py::enum_<Backend::ProfileSampleStatus>(m, "ProfileSampleStatus")
        .value("PENDING", Backend::ProfileSampleStatus::Pending)
        .value("READY", Backend::ProfileSampleStatus::Ready)
        .value("UNSUPPORTED", Backend::ProfileSampleStatus::Unsupported)
        .value("CAPACITY_EXCEEDED",
               Backend::ProfileSampleStatus::CapacityExceeded)
        .value("DROPPED", Backend::ProfileSampleStatus::Dropped)
        .value("INVALID", Backend::ProfileSampleStatus::Invalid)
        .value("DEVICE_LOST", Backend::ProfileSampleStatus::DeviceLost);
    py::class_<Backend::ProfileSample>(m, "ProfileSample")
        .def_readonly("sample_id", &Backend::ProfileSample::sampleId)
        .def_readonly("parent_sample_id",
                      &Backend::ProfileSample::parentSampleId)
        .def_readonly("path", &Backend::ProfileSample::path)
        .def_readonly("domain", &Backend::ProfileSample::domain)
        .def_readonly("duration_ms", &Backend::ProfileSample::durationMs)
        .def_readonly("status", &Backend::ProfileSample::status)
        .def_property_readonly("available", &Backend::ProfileSample::available);
    py::class_<Backend::RenderCounters>(m, "RenderCounters")
        .def_readonly("draw_calls", &Backend::RenderCounters::drawCalls)
        .def_readonly("indexed_draw_calls",
                      &Backend::RenderCounters::indexedDrawCalls)
        .def_readonly("instances", &Backend::RenderCounters::instances)
        .def_readonly("triangles", &Backend::RenderCounters::triangles)
        .def_readonly("buffer_upload_bytes",
                      &Backend::RenderCounters::bufferUploadBytes)
        .def_readonly("texture_upload_bytes",
                      &Backend::RenderCounters::textureUploadBytes)
        .def_readonly("external_buffer_bytes",
                      &Backend::RenderCounters::externalBufferBytes)
        .def_readonly("buffer_allocations",
                      &Backend::RenderCounters::bufferAllocations)
        .def_readonly("buffer_allocated_bytes",
                      &Backend::RenderCounters::bufferAllocatedBytes);
    py::class_<Backend::FrameProfile>(m, "FrameProfile")
        .def_readonly("capture_id", &Backend::FrameProfile::captureId)
        .def_readonly("frame_index", &Backend::FrameProfile::frameIndex)
        .def_readonly("revision", &Backend::FrameProfile::revision)
        .def_readonly("finalized", &Backend::FrameProfile::finalized)
        .def_readonly("backend", &Backend::FrameProfile::backend,
                      "RHI backend, or None for an externally managed renderer.")
        .def_readonly("gpu_latency_frames",
                      &Backend::FrameProfile::gpuLatencyFrames)
        .def_readonly("dropped_samples", &Backend::FrameProfile::droppedSamples)
        .def_property_readonly(
            "counters",
            [](const Backend::FrameProfile& f) { return f.counters; })
        .def_property_readonly(
            "metadata",
            [](const Backend::FrameProfile& f) { return f.metadata; })
        .def_property_readonly("samples", [](const Backend::FrameProfile& f) {
            py::tuple samples(f.samples.size());
            for (size_t i = 0; i < f.samples.size(); ++i)
                samples[i] = py::cast(f.samples[i]);
            return samples;
        });

    py::class_<Backend::ScopeProfileSummary>(m, "ScopeProfileSummary")
        .def_readonly("path", &Backend::ScopeProfileSummary::path)
        .def_readonly("domain", &Backend::ScopeProfileSummary::domain)
        .def_readonly("sample_count",
                      &Backend::ScopeProfileSummary::sampleCount)
        .def_readonly("ready_frames",
                      &Backend::ScopeProfileSummary::readyFrames)
        .def_readonly("pending_frames",
                      &Backend::ScopeProfileSummary::pendingFrames)
        .def_readonly("unavailable_frames",
                      &Backend::ScopeProfileSummary::unavailableFrames)
        .def_readonly("mean_ms", &Backend::ScopeProfileSummary::meanMs)
        .def_readonly("median_ms", &Backend::ScopeProfileSummary::medianMs)
        .def_readonly("p95_ms", &Backend::ScopeProfileSummary::p95Ms)
        .def_readonly("max_ms", &Backend::ScopeProfileSummary::maxMs);
    py::class_<Backend::ProfileSummary>(m, "ProfileSummary")
        .def_readonly("capture_id", &Backend::ProfileSummary::captureId)
        .def_readonly("frame_count", &Backend::ProfileSummary::frameCount)
        .def_readonly("first_frame_index",
                      &Backend::ProfileSummary::firstFrameIndex)
        .def_readonly("last_frame_index",
                      &Backend::ProfileSummary::lastFrameIndex)
        .def_property_readonly(
            "scopes", [](const Backend::ProfileSummary& summary) {
                py::tuple scopes(summary.scopes.size());
                for (size_t i = 0; i < summary.scopes.size(); ++i)
                    scopes[i] = py::cast(summary.scopes[i]);
                return scopes;
            });

    py::class_<Renderer>(
        m, "Renderer",
        "Renderer facade for updating renderable resources and draw settings.")
        .def_property(
            "gpu_frustum_culling",
            [](const Renderer& renderer) {
                return renderer.native().rasterizer().gpuFrustumCulling();
            },
            [](Renderer& renderer, std::optional<bool> enabled) {
                renderer.native().rasterizer().setGpuFrustumCulling(enabled);
            },
            "Use compute for external instances. None selects GPU-owned poses only.")
        .def_property_readonly(
            "capabilities",
            [](const Renderer& renderer) {
                const auto caps = renderer.capabilities();
                py::dict result;
                result["screen_presentation"] = caps.screenPresentation;
                result["selection_outline"] = caps.selectionOutline;
                result["wireframe"] = caps.wireframe;
                result["static_scene"] = caps.staticScene;
                result["scene_batches"] = caps.sceneBatches;
                result["cpu_instance_transforms_input"] =
                    caps.cpuInstanceTransformsInput;
                result["skinning"] = caps.skinning;
                result["texture_pixels_input"] = caps.texturePixelsInput;
                result["screen_picking"] = caps.screenPicking;
                result["cuda_image_output"] = caps.cudaImageOutput;
                result["async_image_readback"] = caps.asyncImageReadback;
                result["multi_view_rgb"] = caps.multiViewRgb;
                result["multi_view_rgba"] = caps.multiViewRgba;
                result["view_surfaces"] = caps.viewSurfaces;
                result["view_cuda"] = caps.viewCuda;
                result["view_environments"] = caps.viewEnvironments;
                result["view_shadows"] = caps.viewShadows;
                result["view_tiles"] = caps.viewTiles;
                result["native_extensions"] = renderer.rasterizer() != nullptr;
                return result;
            },
            "Return supported frame features and availability of Native extensions.")
        .def("request_image", &Renderer::requestImage,
             py::arg("flip_y") = true,
             py::call_guard<py::gil_scoped_release>(),
             "Request RGB8 capture of the completed scene frame. Returns a "
             "request ID, or None when all three slots are occupied. Use on "
             "the App thread; flip_y=True returns top-down rows.")
        .def("poll_image", [](Renderer& renderer) -> py::object {
            std::optional<RenderImageCapture> capture;
            {
                py::gil_scoped_release release;
                capture = renderer.pollImage();
            }
            return captureArray(std::move(capture));
        }, "Return (request_id, RGB uint8 [H, W, 3]) or None without waiting. "
           "Use on the App thread. The array survives later captures and close; "
           "polling does not render or advance simulation.")
        .def("set_exposure", &Renderer::setExposure, py::arg("exposure"),
             "Set a linear brightness multiplier before tone mapping; "
             "1 is unchanged.")
        .def("supports_view_mode", &Renderer::supportsViewMode, py::arg("mode"))
        .def("set_view_mode", &Renderer::setViewMode, py::arg("mode"),
             py::kw_only(), py::arg("depth_max") = 10.0f,
             "Select an output; depth_max is camera-forward depth in scene units.")
        .def_property_readonly("view_mode", [](const Renderer& renderer) {
            return renderer.viewSettings().mode;
        })
        .def(
            "_sync_scene",
            [](Renderer& renderer, py::dict frame) {
                auto& snapshot =
                    frame["_snapshot"].cast<Scene::RenderSceneFrame&>();
                const auto objects = frame["objects"].cast<py::list>();
                // Use the same resolved file paths as the Python adapters.
                for (size_t i = 0; i < snapshot.objects.size(); ++i) {
                    const auto textures =
                        objects[i]["textures"].cast<py::dict>();
                    for (auto& [slot, resource] :
                         snapshot.objects[i].textures) {
                        const auto path =
                            textures[py::str(slot)]["path"].cast<std::string>();
                        if (path == resource.second->path)
                            continue;
                        auto source =
                            std::make_shared<Scene::TextureSourceResource>(
                                *resource.second);
                        source->path = path;
                        resource.second = std::move(source);
                    }
                }
                renderer.syncScene(snapshot);
            },
            py::arg("frame"))
        .def(
            "_scene_instance_id",
            [](const Renderer& renderer, Scene::Prim& prim) {
                RayPickResult selection;
                return renderer.buildPrimSelection(prim, selection)
                           ? selection.sceneInstanceId
                           : uint64_t(0);
            },
            py::arg("prim"))
        .def("set_profiler_enabled", &Renderer::setProfilerEnabled,
             py::arg("enabled"),
             "Enable CPU/GPU pass profiling at the next frame boundary. "
             "Disabled by "
             "default.")
        .def_property_readonly("profiler_enabled", &Renderer::profilerEnabled)
        .def_property_readonly("profiler_capabilities",
                               &Renderer::profilerCapabilities)
        .def(
            "latest_frame_profile",
            [](const Renderer& renderer)
                -> std::optional<Backend::FrameProfile> {
                const auto frame = renderer.latestFrameProfile();
                if (!frame)
                    return std::nullopt;
                return *frame;
            },
            "Return an immutable snapshot of the latest captured frame, or "
            "None.")
        .def(
            "frame_profile_history",
            [](const Renderer& renderer) {
                const auto history = renderer.frameProfileHistory();
                py::tuple frames(history.size());
                for (size_t i = 0; i < history.size(); ++i)
                    frames[i] = py::cast(*history[i]);
                return frames;
            },
            "Return up to 240 immutable frame snapshots, oldest first.")
        .def("export_profile_json", &Renderer::exportProfileJson,
             py::arg("path"), py::kw_only(), py::arg("max_frames") = 240,
             "Write up to max_frames raw snapshots and latest-capture summary "
             "without GPU waits.")
        .def("profile_summary", &Renderer::profileSummary, py::kw_only(),
             py::arg("max_frames") = 240,
             "Summarize the latest capture using complete per-frame scope "
             "sums; max_frames is 1..240.")
        .def(
            "device", [](Renderer& self) { return self.device(); },
            py::return_value_policy::reference,
            "Return the graphics device owned by this renderer.")
        .def("create_scene_hook_pipeline", &Renderer::createSceneHookPipeline,
             py::arg("desc"), py::return_value_policy::take_ownership,
             "Create a custom graphics pipeline compatible with the scene "
             "render targets.")
        .def(
            "add_render_hook",
            [](Renderer& self, RenderHookPhase phase, py::function callback) {
                return self.addRenderHook(
                    phase, [callback = std::move(callback)](
                               RenderHookContext& context) {
                        py::gil_scoped_acquire acquire;
                        callback(&context);
                    });
            },
            py::arg("phase"), py::arg("callback"),
            "Run a Python command-recording callback at a scene render phase. "
            "Keep all referenced pipelines and buffers alive until removal.")
        .def("remove_render_hook", &Renderer::removeRenderHook,
             py::arg("handle"), "Remove a previously registered render hook.")
        .def("set_point_lights", &Renderer::setPointLights, py::arg("lights"),
             "Store point lights for renderers/shaders that support them.")
        .def("point_lights", &Renderer::pointLights,
             py::return_value_policy::reference_internal,
             "Return stored point lights.")
        .def("set_spot_lights", &Renderer::setSpotLights, py::arg("lights"),
             "Store spot lights for renderers/shaders that support them.")
        .def("spot_lights", &Renderer::spotLights,
             py::return_value_policy::reference_internal,
             "Return stored spot lights.")
        .def("sync_scene_lights", [](Renderer& renderer, Scene::SceneBackend* scene) {
            renderer.syncSceneLights(scene);
        }, py::arg("scene"),
             "Sync renderer lights from /lights scene prims. Intended for "
             "diagnostics and tests.")
        .def(
            "update_renderable_transforms",
            [](Renderer& self, uint32_t handle, const FloatArray& transforms,
               py::object colors) {
                auto transformVec = mat4Array(transforms, "transforms");
                std::vector<glm::vec4> colorVec;
                const std::vector<glm::vec4>* colorPtr = nullptr;
                if (!colors.is_none()) {
                    auto colorArray = colors.cast<FloatArray>();
                    colorVec = vec4Array(colorArray, "colors");
                    if (colorVec.size() != 1 &&
                        colorVec.size() != transformVec.size()) {
                        throw py::value_error(
                            "colors must have length 1 or match transforms");
                    }
                    if (colorVec.size() == 1 && transformVec.size() > 1)
                        colorVec.resize(transformVec.size(), colorVec[0]);
                    colorPtr = &colorVec;
                }
                self.updateRenderableTransforms(handle, transformVec, colorPtr);
            },
            py::arg("handle"), py::arg("transforms"),
            py::arg("colors") = py::none(),
            "Replace instance transforms, optionally with per-instance colors.")
        .def(
            "set_renderable_colors",
            [](Renderer& self, uint32_t handle, const FloatArray& colors) {
                self.setRenderableColors(handle, vec4Array(colors, "colors"));
            },
            py::arg("handle"), py::arg("colors"),
            "Set per-instance colors for a renderable.")
        .def("set_renderable_external_buffer",
             &Renderer::setRenderableExternalBuffer, py::arg("handle"),
             py::arg("descriptor"),
             "Attach an external CPU/GPU transform buffer to a renderable.")
        .def("_can_map_cuda_transforms",
             [](const Renderer& renderer, int deviceId, const std::vector<int>& counts) {
                 const auto* device = renderer.device();
                 if (!device || counts.empty())
                     return false;
                 std::vector<size_t> sizes;
                 sizes.reserve(counts.size());
                 for (int count : counts) {
                     if (count <= 0)
                         return false;
                     sizes.push_back(size_t(count) * sizeof(glm::mat4));
                 }
                 return device->canMapCudaBuffers(deviceId, sizes);
             },
             py::arg("device_id"), py::arg("counts"))
        .def("map_renderable_cuda_transform_buffers",
             &Renderer::mapRenderableCudaTransformBuffers, py::arg("handles"),
             py::arg("count"), py::arg("device_id"),
             py::arg("stream_handle") = 0,
             "Map unique handles for CUDA writes. OpenGL maps vertex buffers directly. "
             "WebGPU copies through a shared Vulkan texture on unmap. "
             "Pass one instance count or one per handle. "
             "Each view has shape (count, 4, 4). Use its address only until unmap.")
        .def("unmap_renderable_cuda_transform_buffers",
             &Renderer::unmapRenderableCudaTransformBuffers, py::arg("handles"),
             py::arg("device_id"), py::arg("stream_handle") = 0,
             "After issuing writes on the mapping stream, unmap with the same handles, "
             "device and stream before drawing.")
        .def("set_renderable_double_sided", &Renderer::setRenderableDoubleSided,
             py::arg("handle"), py::arg("enabled") = true,
             "Enable or disable double-sided rendering for a renderable.")
        .def("set_renderable_casts_shadow", &Renderer::setRenderableCastsShadow,
             py::arg("handle"), py::arg("enabled") = true,
             "Enable or disable shadow casting for a renderable.")
        .def("set_renderable_alpha_mode", &Renderer::setRenderableAlphaMode,
             py::arg("handle"), py::arg("mode"), py::arg("cutoff") = 0.5f,
             "Select opaque, alpha-mask, or alpha-blend rendering.")
        .def(
            "set_renderable_texture",
            [](Renderer& self, uint32_t handle, Backend::Texture* texture,
               TextureRole role) {
                self.setRenderableTexture(handle, texture, role);
            },
            py::arg("handle"), py::arg("texture"), py::arg("role"),
            "Attach a texture to a renderable using a material texture role.")
        .def(
            "set_renderable_texture",
            [](Renderer& self, uint32_t handle, Backend::Texture* texture,
               int slot) { self.setRenderableTexture(handle, texture, slot); },
            py::arg("handle"), py::arg("texture"), py::arg("slot") = 0,
            "Attach a texture to a renderable using a raw texture slot.")
        .def(
            "update_renderable_geometry",
            [](Renderer& self, uint32_t handle, const FloatArray& positions,
               py::object normals) {
                auto positionVec = vec3Array(positions, "positions");
                std::vector<glm::vec3> normalVec;
                if (!normals.is_none()) {
                    auto normalArray = normals.cast<FloatArray>();
                    normalVec = vec3Array(normalArray, "normals");
                    if (normalVec.size() != positionVec.size()) {
                        throw py::value_error(
                            "normals must match positions length");
                    }
                }
                self.updateRenderableGeometry(handle, positionVec, normalVec);
            },
            py::arg("handle"), py::arg("positions"),
            py::arg("normals") = py::none(),
            "Update dynamic vertex positions and optional normals.")
        .def(
            "update_renderable_skinning_matrices",
            [](Renderer& self, uint32_t handle, const FloatArray& matrices) {
                self.updateRenderableSkinningMatrices(
                    handle, mat4RowMajorArray(matrices, "bone_matrices"));
            },
            py::arg("handle"), py::arg("bone_matrices"),
            "Update bone matrices for a skinned renderable.");
}
