// Exercise the native import lifecycle with independent frame-driven requests.
#include "asset/asset_manager.hpp"
#include "asset/mesh_loader.hpp"
#include "bridge/skin_visual_bridge.hpp"
#include "engine/core/app/app.hpp"
#include "engine/core/tasks/background_tasks.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>

namespace {
using namespace KE;
namespace fs = std::filesystem;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Fixture {
    // Match the canonical material paths even when /var aliases /private/var.
    fs::path dir =
        fs::canonical(fs::temp_directory_path()) /
        ("ke_import_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));

    Fixture() {
        require(fs::create_directory(dir), "Cannot create import fixture");
        std::ofstream(dir / "test.stl")
            << "solid tri\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\n"
               "vertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid tri\n";
        std::ofstream(dir / "test.ply")
            << "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\n"
               "property float y\nproperty float z\nelement face 1\n"
               "property list uchar int vertex_indices\nend_header\n"
               "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
        std::ofstream(dir / "test.ppm", std::ios::binary)
            << "P6\n1 1\n255\nRGB";
        std::ofstream(dir / "test.mtl")
            << "newmtl paint\nmap_Kd test.ppm\nmap_Pm test.ppm\n"
               "map_Pr test.ppm\nmap_Ke test.ppm\nmap_AO test.ppm\n"
               "norm test.ppm\nmap_d test.ppm\n";
        std::ofstream(dir / "test.obj")
            << "mtllib test.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
               "vt 0 0\nvt 1 0\nvt 0 1\nusemtl paint\nf 1/1 2/2 3/3\n";
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};
} // namespace

int main(int argc, char** argv) try {
    Fixture data;
    App app;
    const bool webgpu = argc > 1 && std::string_view(argv[1]) == "--webgpu";
    const auto backend =
        webgpu ? Backend::BackendType::WebGPU : Backend::BackendType::OpenGL;
    app.initialize(96, 96, true, UpAxis::Y, backend, Scene::BackendType::Native,
                   true);
    BackgroundTasks tasks;
    const auto initial = app.getSceneRenderSystem().registrationCount();
    Asset::SceneImport a(app, tasks, "/stl", (data.dir / "test.stl").string());
    Asset::SceneImport b(app, tasks, "/ply", (data.dir / "test.ply").string());
    Asset::SceneImport c(app, tasks, "/obj", (data.dir / "test.obj").string());
    for (int i = 0; i < 300; ++i) {
        const bool first = a.advance();
        const bool second = b.advance();
        const bool third = c.advance();
        app.drawFrame();
        if (first && second && third)
            break;
    }
    for (auto* job : {&a, &b, &c})
        require(job->status() == TaskStatus::Succeeded &&
                    job->progress().completed == 1,
                "Import failed");
    require(app.getSceneRenderSystem().registrationCount() == initial + 3,
            "Unexpected registration count");

    auto* prim = app.getScene()->getPrimAtPath("/obj/mesh_0");
    require(prim != nullptr, "Missing OBJ prim");
    auto* material = dynamic_cast<PBRMaterial*>(prim->getMaterial());
    const auto file = (data.dir / "test.ppm").string();
    auto* color = app.loadTexture(file, true, true);
    auto* linear = app.loadTexture(file, true, false);
    require(material && color && linear && color != linear &&
                material->baseColorTexture == color &&
                material->emissiveTexture == color &&
                material->normalTexture == linear &&
                material->metallicTexture == linear &&
                material->roughnessTexture == linear &&
                material->aoTexture == linear &&
                material->opacityTexture == linear,
            "PBR slot or color space mismatch");

    auto& assets = app.assets();
    auto texture =
        app.loadTextureAsync(file, false, true, TaskPriority::Interactive);
    auto failed = assets.loadTextureAsync((data.dir / "missing.png").string());
    auto stopped = app.loadTextureAsync(file);
    stopped->cancel();
    Backend::Texture* deliveredTexture = nullptr;
    std::string error;
    texture->onReady([&](auto* value) { deliveredTexture = value; });
    failed->onError([&](const auto& message) { error = message; });
    for (int i = 0; i < 300 && (!texture->done() || !failed->done()); ++i)
        app.drawFrame();
    require(deliveredTexture && texture->result() == deliveredTexture &&
                deliveredTexture == app.loadTexture(file, false, true) &&
                deliveredTexture != color && !texture->error(),
            "Standalone texture cache or callback mismatch");
    require(!error.empty() && failed->error() == error && !stopped->result() &&
                !stopped->error(),
            "Texture error and cancellation mismatch");
    bool notified = false;
    auto job = assets.loadAsync("/model", (data.dir / "test.obj").string());
    job->onReady([&](Scene::Prim* ready) {
        require(ready == app.getScene()->getPrimAtPath("/model"),
                "Managed result not published");
        notified = true;
        assets.loadAsync("/nested", (data.dir / "test.stl").string());
    });
    for (int i = 0; i < 300; ++i) {
        app.drawFrame();
        if (auto* root = app.getScene()->getPrimAtPath("/nested");
            root && root->isActiveInHierarchy())
            break;
    }
    require(notified && job->done() &&
                app.getScene()->getPrimAtPath("/nested/mesh_0"),
            "Automatic asset delivery failed");

    const auto obj = (data.dir / "test.obj").string();
    auto* root = assets.load("/direct", obj);
    require(root->getChildren().size() == job->result()->getChildren().size(),
            "Static import result mismatch");
    auto direct =
        assets.addObj("/directObj", obj, TransformSource::SceneGraph, true);
    auto pendingObj =
        assets.addObjAsync("/asyncObj", obj, TransformSource::SceneGraph, true);
    std::shared_ptr<Asset::ObjImportView> delivered;
    pendingObj->onReady([&](auto result) { delivered = result; });
    for (int i = 0; i < 300 && !pendingObj->done(); ++i)
        app.drawFrame();
    require(delivered && delivered == pendingObj->result() &&
                delivered->root == app.getScene()->getPrimAtPath("/asyncObj") &&
                delivered->info->subsets.size() ==
                    direct->info->subsets.size() &&
                delivered->views.at(0)->getName() ==
                    direct->views.at(0)->getName() &&
                delivered->views.at(0)->getName() == "paint",
            "OBJ subset result mismatch");
    tinyobj::ObjReaderConfig config;
    config.mtl_search_path = data.dir.string();
    auto request = Asset::loadObjWithMaterialsAsync(tasks, obj, config);
    request->wait();
    require(request->result()->materials.size() ==
                Asset::loadObjWithMaterials(obj, config).materials.size(),
            "OBJ configuration mismatch");

    const int motion = webgpu ? 2 : 1;
    if (argc > motion) {
        Asset::FBXCharacterSource source{
            argv[motion], argc > motion + 1 ? argv[motion + 1] : ""};
        auto original = assets.loadCharacter("/Original", source);
        const auto count = original->meshes().size();
        require(count && original->remove(),
                "Synchronous character import failed");
        auto actor = assets.loadCharacterAsync("/Actor", source);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!actor->done() && std::chrono::steady_clock::now() < deadline)
            app.drawFrame();
        auto skin = actor->result();
        require(skin && skin->meshes().size() == count, "Missing skin");
        actor->onReady([&](auto delivered) {
            require(skin == delivered, "Character callback mismatch");
        });
        skin->applyTime(0.5f);
        app.drawFrame();
        require(skin->remove(), "Cannot remove actor");
        std::cout << "PASS native FBX character playback\n";
    }
    auto pending =
        assets.loadAsync("/Pending", (data.dir / "test.ply").string());
    app.close();
    require(pending->done() && !pending->result(),
            "App close left pending work");
    std::cout
        << "PASS concurrent native STL, PLY, OBJ and App-managed imports\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
