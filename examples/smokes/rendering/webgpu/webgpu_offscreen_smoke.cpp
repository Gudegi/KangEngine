#include "engine/core/app/app.hpp"
#include "engine/scene/component/mesh_component.hpp"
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
    const auto hook = renderer.addRenderHook(
        RenderHookPhase::AfterTransparent, [&](RenderHookContext& context) {
            context.pass.setPipeline(pipeline.get());
            context.pass.setBindGroup(0, context.frameBindings);
            context.pass.draw(3);
        });
    const auto hooked = capture();
    require(difference(baseline, hooked) > 1, "WGSL scene hook did not render");
    images.push_back(hooked);
    renderer.renderCameraPreview(camera.getViewMatrix(), camera.getProjMatrix(),
                                 192, 128);
    require(difference(hooked, renderer.readCameraPreview(true)) < .1,
            "hook is missing from camera preview");
    require(renderer.removeRenderHook(hook), "hook removal failed");
    require(difference(baseline, capture()) == 0, "removed hook still renders");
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
