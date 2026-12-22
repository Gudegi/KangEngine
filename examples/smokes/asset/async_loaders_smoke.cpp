// Verify cross-type scheduling and parser cancellation without a scene.
#include "asset/loader_readers.hpp"
#include "asset/heightmap_loader.hpp"
#include "asset/fbx_loader.hpp"
#include "asset/mesh_loader.hpp"
#include "asset/usd_loader.hpp"
#include "engine/core/tasks/background_tasks.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace KE;
namespace fs = std::filesystem;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Points {
    fs::path path =
        fs::temp_directory_path() /
        ("ke_async_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".ply");
    ~Points() {
        std::error_code error;
        fs::remove(path, error);
    }
    void write(bool invalidTail) const {
        std::ofstream out(path);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << "ply\nformat ascii 1.0\nelement vertex 513\n"
               "property float x\nproperty float y\nproperty float "
               "z\nend_header\n";
        for (int i = 0; i < 512; ++i)
            out << i << " 2 3\n";
        out << (invalidTail ? "bad tail\n" : "512 2 3\n");
    }
};

void checkParserStop(const Points& points) {
    points.write(true);
    bool cancel = false;
    Asset::detail::LoadControl control{
        [&] { return cancel; },
        [&](const char* stage, size_t count, size_t) {
            if (std::string_view(stage) == "vertices" && count == 256)
                cancel = true;
        }};
    // A reader which only discards the result will reach the invalid tail.
    try {
        Asset::detail::readPly(points.path.string(), false, control);
    } catch (const Asset::detail::LoadCancelled&) {
        require(cancel, "parser cancelled before requested");
        return;
    }
    throw std::runtime_error("PLY cancellation checkpoint missed");
}

void checkHeightmapStop(const fs::path& path) {
    std::ofstream(path, std::ios::binary) << "P5\n2 513\n255\n"
                                          << std::string(1026, 'a');
    for (std::string_view target : {"sampling", "vertices", "triangles"}) {
        bool cancel = false;
        Asset::detail::LoadControl control{
            [&] { return cancel; },
            [&](const char* stage, size_t count, size_t) {
                if (stage == target && count == 256)
                    cancel = true;
            }};
        try {
            Asset::detail::readHeightMapTerrain(path.string(), {}, control);
        } catch (const Asset::detail::LoadCancelled&) {
            require(cancel, "heightmap cancelled before requested");
            continue;
        }
        throw std::runtime_error("Heightmap cancellation checkpoint missed");
    }
}

void checkSession(const Points& points) {
    points.write(false);
    BackgroundTasks tasks(1);
    auto producer = tasks.submit([](TaskContext& ctx) {
        ctx.reportProgress("building", 1, 1);
        return std::string("ready");
    });
    auto mesh = Asset::loadPlyAsync(
        tasks, points.path.string(), false,
        {TaskPriority::Interactive, {producer->dependency()}});
    const TaskHandle& handle = *mesh;
    auto child = tasks.submit([](TaskContext&) { return 42; },
                              {TaskPriority::Normal, {handle.dependency()}});
    child->wait();
    require(handle.status() == TaskStatus::Succeeded &&
                producer->result() == "ready" && child->result() == 42,
            "cross-type dependency failed");
    tasks.close();
    auto result = mesh->result();
    require(result && result->vertices.size() == 513 &&
                result->vertices.back().x == 512,
            "lost mesh at shutdown");

    BackgroundTasks retry;
    auto bad = Asset::loadObjAsync(retry, points.path.string() + ".missing");
    auto skipped = Asset::loadStlAsync(
        retry, "missing.stl", {TaskPriority::Normal, {bad->dependency()}});
    skipped->wait();
    require(bad->status() == TaskStatus::Failed &&
                skipped->status() == TaskStatus::Cancelled &&
                !skipped->result(),
            "failure was not propagated");
    auto again = Asset::loadPlyAsync(retry, points.path.string());
    again->wait();
    require(again->result().has_value(), "retry failed");
}
void checkImportFailure(const Points& points) {
    BackgroundTasks tasks(1);
    auto scene =
        Asset::USDLoader::parseAsync(tasks, points.path.string() + ".usda");
    auto character = Asset::FBXLoader::parseAsync(
        tasks, "missing.fbx", -1, -1.0f, std::nullopt, UpAxis::Y,
        {TaskPriority::Interactive, {scene->dependency()}});
    character->wait();
    require(scene->status() == TaskStatus::Failed &&
                character->status() == TaskStatus::Cancelled &&
                !character->result(),
            "USD failure did not cancel the dependent character import");
    try {
        scene->result();
    } catch (const std::runtime_error& error) {
        require(std::string_view(error.what()).find("USD") !=
                    std::string_view::npos,
                "lost USD error context");
        return;
    }
    throw std::runtime_error("missing USD did not fail");
}
} // namespace

int main() try {
    Points points;
    checkParserStop(points);
    checkHeightmapStop(points.path);
    checkSession(points);
    checkImportFailure(points);
    std::cout << "Async asset loaders smoke passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
