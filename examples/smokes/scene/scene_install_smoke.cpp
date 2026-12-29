// Exercise native rollback when a staged mesh cannot be registered.
#include "engine/core/app/app.hpp"
#include "engine/scene/io/scene_document.hpp"

#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
constexpr auto scene = R"(version: 1
upAxis: Y
metersPerUnit: 1
resources:
  meshes:
    First: {type: Cube, size: 1}
    Second: {type: Cube, size: 2}
  materials:
    Paint: {type: PBR}
scene:
  A: {type: Mesh, mesh: First, material: Paint}
  B: {type: Mesh, mesh: Second, material: Paint}
)";
} // namespace

int main(int argc, char** argv) try {
    using namespace KE;
    const bool webgpu = argc > 1 && std::string_view(argv[1]) == "--webgpu";
    const auto backend =
        webgpu ? Backend::BackendType::WebGPU : Backend::BackendType::OpenGL;
    App app;
    app.initialize(96, 96, true, UpAxis::Y, backend, Scene::BackendType::Native,
                   true);
    auto initial = App::prepareScene(scene, {});
    app.installScene(initial);
    auto* selected = app.getScene()->getPrimAtPath("/A");
    app.selectPrim(selected);
    const auto before = app.captureScene({});

    // Bypass file validation to force a renderer failure after decoding.
    auto failed = App::prepareScene(scene, {});
    auto* mesh = failed.document->scene.getPrimAtPath("/B");
    mesh->getMeshData()->indices.clear();
    try {
        app.installScene(failed);
        throw std::logic_error("Registered a mesh without indices");
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()) != "Cannot register /B")
            throw;
    }

    const auto& system = app.getSceneRenderSystem();
    if (failed.document || app.getSelection().prim != selected ||
        app.getScene()->getPrimAtPath("/A") != selected ||
        system.registrationCount() != 2 ||
        !system.isRegistered(*selected->getRenderComponent()) ||
        app.captureScene({}) != before)
        throw std::runtime_error("Failed installation changed the live scene");
    app.drawFrame();

    auto next = App::prepareScene(scene, {});
    app.installScene(next);
    if (app.hasSelection() || system.registrationCount() != 2)
        throw std::runtime_error("Replacement retained old scene state");
    app.drawFrame();
    app.close();
    std::cout << "PASS: native scene installation rollback\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
