#include "engine/core/app/app.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/render/render_scene_data.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace KE;
namespace {
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
double difference(const RenderImage& a, const RenderImage& b) {
    require(a.width == b.width && a.height == b.height,
            "capture extent mismatch");
    double sum = 0;
    for (size_t i = 0; i < a.pixels.size(); ++i)
        sum += std::abs(int(a.pixels[i]) - int(b.pixels[i]));
    return sum / a.pixels.size();
}
void checkBatchShadows(App& app, Backend::BackendType backend) {
    auto& renderer = app.getRenderer();
    auto* rasterizer = app.getRasterizer();
    auto profile = app.getGraphicsDevice()->profileContext();

    std::vector<Scene::RenderCameraSource> cameras(2);
    for (auto& source : cameras)
        source.world[3].z = 4;
    std::vector<uint8_t> rgb(cameras.size() * 64 * 48 * 3);
    auto capture = [&](bool shadows) {
        profile->beginFrame(1, 1, backend);
        renderer.renderViews(nullptr, {cameras, 64, 48, UpAxis::Y, rgb.data(),
                                       rgb.size(), {}, shadows});
        return profile->endFrame()->counters;
    };

    // With shadow distance zero only the forward draws remain.
    const auto noShadow = capture(true);
    rasterizer->setShadowDistance(20);
    for (bool csm : {false, true}) {
        rasterizer->setUseCsm(csm);
        const auto on = capture(true);
        const auto off = capture(false);
        const size_t passes = csm ? rasterizer->getCascadeCount() : 1;
        require(off.indexedDrawCalls == noShadow.indexedDrawCalls &&
                    on.indexedDrawCalls == off.indexedDrawCalls + cameras.size() * passes,
                "batch shadow override did not skip all shadow draws");
        require(off.bufferAllocations == 0 &&
                    rasterizer->getShadowDistance() == 20 && rasterizer->getUseCsm() == csm,
                "batch shadow override allocated buffers or changed viewport settings");
        require(capture(true).indexedDrawCalls == on.indexedDrawCalls,
                "shadows did not resume after a shadowless batch");
    }
    // Raw attachments share a single geometry pass, even with CSM enabled.
    const size_t count = cameras.size() * 64 * 48;
    std::vector<float> depth(count), normals(3 * count);
    std::vector<int32_t> ids(count);
    auto surfaces = [&](bool all) {
        CameraSurfaces outputs{depth.data(), all ? normals.data() : nullptr,
                               all ? ids.data() : nullptr, count};
        profile->beginFrame(1, 1, backend);
        renderer.renderViews(nullptr, {cameras, 64, 48, UpAxis::Y, nullptr, 0,
                                       {}, true, false, outputs});
        return profile->endFrame()->counters;
    };
    const auto depthOnly = surfaces(false);
    surfaces(true);
    const auto again = surfaces(false);
    const auto combined = surfaces(true);
    require(combined.indexedDrawCalls == cameras.size() &&
                combined.drawCalls == depthOnly.drawCalls &&
                combined.indexedDrawCalls == depthOnly.indexedDrawCalls,
            "sensor-only batch drew shadows, color or repeated geometry");
    require(again.bufferAllocations == 0 && combined.bufferAllocations == 0,
            "switching camera outputs allocated buffers after warmup");
    rasterizer->setUseCsm(false);

    // One mesh, two cameras. Each enabled pass must draw the mesh once.
    auto tiled = [&](bool shadows) {
        CameraSurfaces outputs{depth.data(), normals.data(), ids.data(), count};
        profile->beginFrame(1, 1, backend);
        renderer.renderViews(nullptr, {cameras, 64, 48, UpAxis::Y, rgb.data(),
                                       rgb.size(), {}, shadows, false, outputs, {}, true});
        return profile->endFrame()->counters;
    };
    tiled(true);
    const auto lit = tiled(true);
    const auto unlit = tiled(false);
    require(lit.indexedDrawCalls == 3 && unlit.indexedDrawCalls == 2 &&
                lit.drawCalls == 4 && unlit.drawCalls == 3,
            "camera tiles repeated geometry, shadows or tone mapping");
    require(lit.bufferAllocations == 0 && unlit.bufferAllocations == 0,
            "camera tiles allocated draw buffers after warmup");
    rasterizer->setUseCsm(true);
    require(tiled(true).indexedDrawCalls == 2 + rasterizer->getCascadeCount(),
            "tiled cascades repeated shadow casters per camera");
    rasterizer->setUseCsm(false);
    require(capture(true).indexedDrawCalls == 2 * cameras.size(),
            "tile instancing leaked into single camera rendering");
    rasterizer->setShadowDistance(0);

    // Check geometry batching independently of the CUDA unpack path.
    const auto first = cameras.front();
    for (size_t views : {4, 64, 65, 256, 1024}) {
        cameras.resize(views, first);
        rgb.resize(views * 64 * 48 * 3);
        auto grid = [&](bool processed) {
            profile->beginFrame(1, 1, backend);
            renderer.renderViews(nullptr, {cameras, 64, 48, UpAxis::Y, rgb.data(), rgb.size(),
                                           {}, false, false, {}, {}, true, processed, processed});
            return profile->endFrame()->counters;
        };
        const size_t groups = (views + 63) / 64;
        for (bool processed : {true, false}) {
            grid(processed);
            const auto frame = grid(processed);
            require(frame.indexedDrawCalls == groups &&
                        frame.drawCalls == groups * (processed ? 2 : 1),
                    "camera grid repeated geometry or ran an unwanted post pass");
            require(frame.bufferAllocations == 0, "camera grid failed to reuse draw buffers");
        }
    }
}

std::vector<RenderImage> render(Backend::BackendType backend) {
    App app;
    app.initialize(192, 128, true, UpAxis::Y, backend,
                   Scene::BackendType::Native, true);
    auto& renderer = app.getRenderer();
    auto& camera = app.getCamera();
    camera.setCameraPos({0, 0, 4});
    camera.setTargetPos({0, 0, 0});
    renderer.settings().gamma = 1;
    renderer.settings().toneMapMode = ToneMapMode::None;
    renderer.settings().bloom.enabled = false;
    renderer.settings().background.backgroundColor = {0, 0, 0, 1};
    app.getRasterizer()->setShadowDistance(0);
    auto mesh =
        std::make_shared<Scene::MeshData>(Scene::Prim::createCubeData(.8f));
    auto id = app.getSceneResourceManager().registerMesh("cube", mesh);
    auto* prim = app.getScene()->definePrim("/cube", Scene::PrimType::Mesh);
    prim->setMeshData(mesh);
    prim->getMeshComponent()->setResourceHandle(id);
    prim->setLocalTranslation({-.5f, .35f, 0});
    prim->setDisplayColorAlpha({.1f, .8f, .2f, 1});
    auto* material = app.rememberMaterial(
        std::make_unique<ColorMaterial>(ColorStyle::Unlit));
    app.addRenderable(material, prim);
    const auto capture = [&] {
        app.processEvents();
        app.drawFrame();
        app.checkError();
        return renderer.readImage(true);
    };
    const auto baseline = capture();
    checkBatchShadows(app, backend);
    std::vector<RenderImage> images;
    for (const auto extent :
         {glm::ivec2(96, 64), glm::ivec2(81, 53), glm::ivec2(96, 64)}) {
        camera.updateProjMatrix(extent.x, extent.y);
        auto* texture = renderer.renderCameraPreview(
            camera.getViewMatrix(), camera.getProjMatrix(), extent.x, extent.y);
        require(texture && texture->getWidth() == extent.x,
                "camera preview missing");
        const auto preview = renderer.readCameraPreview(true);
        require(preview.width == extent.x && preview.height == extent.y,
                "preview readback size mismatch");
        images.push_back(preview);
        auto target = app.getGraphicsDevice()->createFramebuffer(
            {extent.x, extent.y, false, false, 0});
        renderer.renderSceneToFramebuffer(camera, target.get(), extent.x,
                                          extent.y, true);
        RenderImage offscreen{extent.x, extent.y,
                              target->readColorPixels(true)};
        require(difference(preview, offscreen) < .1,
                "RGBA8 offscreen conversion changed colors/orientation");
        // A viewport read between copies must not replace the first image.
        const auto& pixels = offscreen.pixels;
        std::vector<uint8_t> views(2 * pixels.size());
        target->readColorPixelsInto(views.data(), views.size(), true, false, 0, 2);
        require(difference(baseline, renderer.readImage(true)) == 0,
                "offscreen capture affected the viewport");
        target->readColorPixelsInto(views.data(), views.size(), true, false, 1, 2);
        for (size_t offset : {size_t(0), pixels.size()})
            require(std::equal(pixels.begin(), pixels.end(), views.begin() + offset),
                    "viewport read overwrote a pending offscreen capture");
        images.push_back(std::move(offscreen));
    }
    camera.updateProjMatrix(192, 128);
    require(difference(baseline, capture()) == 0,
            "preview changed the main view");

    SceneHookPipelineDesc desc;
    desc.depthTest = false;
    desc.useSceneFrameBindings = true;
    desc.shader.name = "offscreen_hook";
    if (backend == Backend::BackendType::WebGPU) {
        const std::string source = R"(
struct Camera { view: mat4x4f, projection: mat4x4f };
@group(0) @binding(0) var<uniform> camera: Camera;
@vertex fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    let positions=array<vec3f,3>(vec3f(.3,-.6,0),vec3f(1,-.6,0),vec3f(.65,.2,0));
    var p=camera.projection*camera.view*vec4f(positions[id],1);
    p.z=(p.z+p.w)*.5;
    return p;
}
@fragment fn fs() -> @location(0) vec4f { return vec4f(1,.1,.8,1); }
)";
        desc.shader.stages = {{source, Backend::ShaderType::Vertex, "vs"},
                              {source, Backend::ShaderType::Fragment, "fs"}};
    } else {
        desc.shader.stages = {{R"(#version 410 core
layout(std140) uniform ke_g0_b0 { mat4 view; mat4 projection; };
void main() {
    vec3 positions[3]=vec3[](vec3(.3,-.6,0),vec3(1,-.6,0),vec3(.65,.2,0));
    gl_Position=projection*view*vec4(positions[gl_VertexID],1);
})",
                               Backend::ShaderType::Vertex, "main"},
                              {R"(#version 410 core
layout(location=0) out vec4 color;
void main() { color=vec4(1,.1,.8,1); })",
                               Backend::ShaderType::Fragment, "main"}};
    }
    auto pipeline = renderer.createSceneHookPipeline(desc);
    const auto drawHook = [&](RenderHookContext& context) {
        context.pass.setPipeline(pipeline.get());
        context.pass.setBindGroup(0, context.frameBindings);
        context.pass.draw(3);
    };
    const auto hook = renderer.addRenderHook(RenderHookPhase::AfterTransparent,
                                             drawHook);
    const auto hooked = capture();
    require(difference(baseline, hooked) > 1, "WGSL scene hook did not render");
    images.push_back(hooked);
    renderer.renderCameraPreview(camera.getViewMatrix(), camera.getProjMatrix(),
                                 192, 128);
    require(difference(hooked, renderer.readCameraPreview(true)) < .1,
            "hook is missing from camera preview");
    require(renderer.removeRenderHook(hook), "hook removal failed");
    require(difference(baseline, capture()) == 0, "removed hook still renders");

    // Only the hooks registered at draw time should affect the resolved image.
    const auto view = camera.getViewMatrix();
    const auto projection = camera.getProjMatrix();
    const auto beginFrame = [&] {
        renderer.syncFrame(app.getScene(), view, projection);
        renderer.prepareFrame(camera, UpAxis::Y);
        renderer.beginFrame();
    };
    for (bool drawBeforeHook : {false, true}) {
        beginFrame();
        if (drawBeforeHook)
            renderer.renderScene(view, projection, false);
        int calls = 0;
        const auto lateHook = renderer.addRenderHook(
            RenderHookPhase::AfterOpaque, [&](RenderHookContext& context) {
                ++calls;
                drawHook(context);
            });
        renderer.renderScene(view, projection, false);
        require(renderer.removeRenderHook(lateHook), "late hook removal failed");
        renderer.endFrame({}, false);
        require(calls == 1, "hook added after beginFrame did not run exactly once");
        require(difference(hooked, renderer.readImage(true)) == 0,
                "removing a hook before endFrame lost the hook draw");
    }

    // A frame without a scene draw must still replace the previous image.
    renderer.settings().background.backgroundColor = {1, 1, 1, 1};
    beginFrame();
    renderer.settings().background.backgroundColor = {0, 0, 0, 1};
    renderer.endFrame({}, false);
    const auto cleared = renderer.readImage(true);
    require(cleared.hasPackedPixels() &&
                std::all_of(cleared.pixels.begin(), cleared.pixels.end(),
                            [](uint8_t value) { return value >= 254; }),
            "clear-only frame did not resolve the new background");

    pipeline.reset();
    app.close();
    return images;
}
} // namespace
int main() {
    try {
        const auto gl = render(Backend::BackendType::OpenGL);
        const auto gpu = render(Backend::BackendType::WebGPU);
        for (size_t i = 0; i < gl.size(); ++i)
            require(difference(gl[i], gpu[i]) < 1,
                    "WebGPU offscreen output differs from OpenGL");
        std::cout << "PASS: preview resize, HDR/RGBA8 conversion, orientation, "
                     "scene-frame hooks and main-view restoration\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
