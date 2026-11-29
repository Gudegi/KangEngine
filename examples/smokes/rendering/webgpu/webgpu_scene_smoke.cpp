#include "engine/core/app/app.hpp"
#include "engine/graphics/material/material.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/native/prim.hpp"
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

Scene::Prim* addMesh(App& app, const char* path, Scene::MeshData mesh,
                     Material* material) {
    auto source = std::make_shared<Scene::MeshData>(std::move(mesh));
    const auto id = app.getSceneResourceManager().registerMesh(path, source);
    auto* prim = app.getScene()->definePrim(path, Scene::PrimType::Mesh);
    prim->setMeshData(source);
    prim->getMeshComponent()->setResourceHandle(id);
    app.addRenderable(material, prim);
    return prim;
}

RenderImage capture(App& app) {
    app.processEvents();
    app.drawFrame();
    app.checkError();
    return app.getRenderer().readImage(true);
}

size_t changed(const RenderImage& a, const RenderImage& b, int threshold = 10) {
    require(a.pixels.size() == b.pixels.size(), "capture dimensions changed");
    size_t count = 0;
    for (size_t i = 0; i < a.pixels.size(); i += 3) {
        int difference = 0;
        for (int c = 0; c < 3; ++c)
            difference = std::max(difference, std::abs(int(a.pixels[i + c]) -
                                                       int(b.pixels[i + c])));
        count += difference > threshold;
    }
    return count;
}

void configure(App& app, Backend::BackendType backend) {
    app.initialize(192, 192, true, UpAxis::Y, backend,
                   Scene::BackendType::Native, true);
    auto& settings = app.getRenderer().settings();
    settings.gamma = 1;
    settings.toneMapMode = ToneMapMode::None;
    settings.bloom.enabled = false;
    settings.background.backgroundColor = {0, 0, 0, 1};
}

std::vector<RenderImage> groundAndShadows(Backend::BackendType backend,
                                          bool skinned) {
    App app;
    configure(app, backend);
    app.getCamera().setCameraPos({4, 5, 6});
    app.getCamera().setTargetPos({0, 0, 0});
    DirectionalLight light;
    light.direction = {-0.6f, -1, -0.4f};
    light.intensity = 1.5f;
    light.ambient = {.1f, .1f, .1f};
    app.getScene()
        ->getPrimAtPath("/lights/default_directional")
        ->setDirectionalLight(light);
    auto* ground = app.rememberMaterial(
        std::make_unique<ColorMaterial>(ColorStyle::Checkerboard));
    addMesh(app, "/ground", Scene::Prim::createPlaneData(8), ground);
    auto* material = app.rememberMaterial(std::make_unique<PBRMaterial>());
    Scene::Prim* cube;
    if (skinned) {
        Scene::SkinnedMeshData skin;
        skin.mesh = Scene::Prim::createCubeData(1);
        skin.boneIndices.assign(skin.mesh.vertices.size(), {0, -1, -1, -1});
        skin.boneWeights.assign(skin.mesh.vertices.size(), {1, 0, 0, 0});
        auto source = std::make_shared<Scene::MeshData>(skin.mesh);
        auto id =
            app.getSceneResourceManager().registerMesh("skin_cube", source);
        cube = app.getScene()->definePrim("/cube", Scene::PrimType::Mesh);
        cube->setMeshData(source);
        cube->getMeshComponent()->setResourceHandle(id);
        const auto handle = app.addSkinnedRenderable(material, cube, skin);
        glm::mat4 pose(1);
        pose[3] = {.3f, .15f, .1f, 1};
        app.updateRenderableSkinningMatrices(handle, {pose});
    } else {
        cube = addMesh(app, "/cube", Scene::Prim::createCubeData(1), material);
    }
    cube->setLocalTranslation({0, 0.8f, 0});
    auto* raster = app.getRasterizer();
    raster->setShadowPcfSamples(4);
    raster->setCascadeCount(4);
    std::vector<RenderImage> images;
    for (const auto model :
         {GroundShadingModel::Phong, GroundShadingModel::Pbr}) {
        app.getRenderer().settings().background.groundShadingModel = model;
        raster->setShadowDistance(0);
        const auto unshadowed = capture(app);
        images.push_back(unshadowed);
        for (bool csm : {false, true}) {
            raster->setUseCsm(csm);
            raster->setShadowDistance(20);
            auto shadowed = capture(app);
            size_t darker = 0;
            for (size_t i = 0; i < unshadowed.pixels.size(); i += 3)
                darker +=
                    int(unshadowed.pixels[i]) - int(shadowed.pixels[i]) > 15;
            std::cout << "Shadow " << int(model) << "/" << csm << ": " << darker
                      << " darker pixels\n";
            require(darker > 20, "caster did not shadow the ground");
            images.push_back(std::move(shadowed));
        }
    }
    // A fully cut-out caster must disappear from both color and depth passes.
    cube->getRenderComponent()->setAlphaMode(AlphaMode::Mask, 0.5f);
    cube->setDisplayColorAlpha({1, 1, 1, .25f});
    const auto masked = capture(app);
    cube->setVisible(false);
    require(changed(capture(app), masked, 1) == 0,
            "alpha-masked caster still casts a solid shadow");
    images.push_back(masked);
    app.close();
    return images;
}

std::vector<RenderImage> debugDraw(Backend::BackendType backend) {
    App app;
    configure(app, backend);
    app.getCamera().setCameraPos({0, 0, 4});
    app.getCamera().setTargetPos({0, 0, 0});
    auto* material = app.rememberMaterial(
        std::make_unique<ColorMaterial>(ColorStyle::Unlit));
    auto* plane = addMesh(app, "/occluder",
                          Scene::Prim::createPlaneData(8, UpAxis::Z), material);
    plane->setDisplayColorAlpha({.1f, .1f, .1f, 1});
    auto baseline = capture(app);
    auto& debug = app.getRenderer().debugDraw();
    for (bool points : {false, true}) {
        const auto author = [&](float size, bool overlay) {
            if (points)
                debug.logPoints("/debug", {{0, 0, -1}}, {{0, 1, 0, 1}}, size,
                                false, overlay);
            else
                debug.logLines("/debug", {{-.5f, 0, -1}}, {{.5f, 0, -1}},
                               {{1, 0, 0, 1}}, size, false, overlay);
        };
        author(8, false);
        require(changed(capture(app), baseline, 0) == 0,
                "debug depth test did not hide geometry");
        author(8, true);
        auto visible = capture(app);
        const auto wide = changed(visible, baseline);
        require(wide > 30, "overlay debug geometry is missing");
        debug.setVisible("/debug", false);
        require(changed(capture(app), baseline, 0) == 0,
                "hidden debug geometry is visible");
        debug.setVisible("/debug", true);
        require(changed(capture(app), visible, 0) == 0,
                "debug visibility restore changed geometry");
        author(2, true);
        const auto narrow = changed(capture(app), baseline);
        require(wide > narrow * 2, "debug pixel size was ignored");
        debug.remove("/debug");
        require(changed(capture(app), baseline, 0) == 0,
                "removed debug geometry is visible");
    }
    // Reject points behind the eye and clip a line crossing the near plane.
    debug.logPoints("/behind", {{0, 0, 5}}, {{0, 1, 0, 1}}, 20);
    require(changed(capture(app), baseline, 0) == 0,
            "point behind camera is visible");
    debug.removeAll();
    debug.logLines("/near", {{0, 0, 5}}, {{.5f, 0, 1}}, {{1, 0, 0, 1}}, 3,
                   false, true);
    const auto clipped = changed(capture(app), baseline);
    require(clipped > 0 &&
                clipped < size_t(baseline.width * baseline.height) / 4,
            "near-plane line clipping produced invalid coverage");
    debug.removeAll();
    auto& text = app.getRenderer().textDraw();
    WorldTextDesc world;
    world.text = "Depth";
    world.position = {0, 0, -1};
    text.setWorldText("/label", world);
    require(changed(capture(app), baseline, 0) == 0,
            "text depth test did not hide glyphs");
    world.depthMode = TextDepthMode::Overlay;
    text.setWorldText("/label", world);
    std::vector<RenderImage> textImages{capture(app)};
    require(changed(textImages.back(), baseline) > 20,
            "world overlay text is missing");
    text.setWorldHidden("/label", true);
    require(changed(capture(app), baseline, 0) == 0,
            "hidden world text is visible");
    text.clearWorldText();
    ScreenTextDesc screen;
    screen.text = "WebGPU";
    screen.position = {12, 12};
    screen.pixelSize = 24;
    text.setScreenText("/label", screen);
    textImages.push_back(capture(app));
    require(changed(textImages.back(), baseline) > 30,
            "screen text is missing");
    text.clearScreenText();
    require(changed(capture(app), baseline, 0) == 0, "cleared text is visible");
    app.close();
    return textImages;
}
} // namespace

int main() {
    try {
        for (bool skinned : {false, true}) {
            auto gl = groundAndShadows(Backend::BackendType::OpenGL, skinned);
            auto gpu = groundAndShadows(Backend::BackendType::WebGPU, skinned);
            for (size_t i = 0; i < gl.size(); ++i) {
                require(gl[i].pixels.size() == gpu[i].pixels.size(),
                        "ground capture dimensions differ");
                double error = 0;
                for (size_t c = 0; c < gl[i].pixels.size(); ++c)
                    error +=
                        std::abs(int(gl[i].pixels[c]) - int(gpu[i].pixels[c]));
                error /= gl[i].pixels.size();
                std::cout << "Ground case " << i << ": mean RGB error " << error
                          << "/255\n";
                // PCF rotation and polygon offset can differ at shadow
                // boundaries.
                require(error < 3,
                        "WebGPU ground/shadow image differs from OpenGL");
            }
        }
        const auto glText = debugDraw(Backend::BackendType::OpenGL);
        const auto gpuText = debugDraw(Backend::BackendType::WebGPU);
        for (size_t i = 0; i < glText.size(); ++i) {
            require(changed(glText[i], gpuText[i], 5) < 10,
                    "WebGPU text orientation/coverage differs from OpenGL");
        }
        std::cout << "PASS: Phong/PBR ground, single/CSM shadows and "
                     "debug/text depth/size/lifetime\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
