#pragma once

#include "app.hpp"
#include "engine/core/tasks/background_tasks.hpp"
#include "engine/core/tasks/mesh_upload_budget.hpp"
#include "engine/core/tasks/texture_batch.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_system.hpp"

#include <algorithm>
#include <deque>
#include <map>

namespace KE {

// Build an isolated set of GPU resources while the previous scene still draws.
struct App::SceneUpload {
    // Four frames for a 4K RGBA map, with the next two decodes in flight.
    static constexpr size_t BytesPerFrame = 16 * 1024 * 1024;
    static constexpr size_t MaxPendingMeshes = 4;
    App& app;
    BackgroundTasks& tasks;
    TextureBatch batch;
    std::vector<std::unique_ptr<Backend::Texture>> textures;
    Scene::RenderSceneFrame frame;
    Rasterizer::Uploads meshes;

    struct Mesh {
        Rasterizer::UploadKey key;
        std::shared_ptr<const Scene::MeshData> source;
        std::unique_ptr<BackgroundTask<MeshInstancer::Attributes>> task;
    };
    std::deque<Mesh> pending;
    size_t total = 0;
    std::optional<uint64_t> lastFrame;
    TaskProgress progress;
    bool imagesReady = false;

    bool ready() const { return imagesReady && pending.empty(); }

    SceneUpload(App& app, BackgroundTasks& tasks, Scene::SceneDocument& doc)
        : app(app), tasks(tasks), batch(app, tasks, BytesPerFrame),
          frame(Scene::RenderSceneDataCollector{}.collect(doc.scene,
                                                          doc.resources)) {
        NativeRenderSystem::validateLights(frame.lighting);

        // Match Renderer::addSceneRenderable sharing, including per-skin poses.
        std::multimap<Rasterizer::UploadKey, SceneBatchState> seen;
        for (const auto& object : frame.objects) {
            auto* material = doc.resources.material(object.materialResource);
            auto mesh = object.mesh.mesh;
            const auto skin = doc.editor.skins.find(object.path);
            const auto* source = skin == doc.editor.skins.end()
                                     ? nullptr
                                     : skin->second.source.get();
            Rasterizer::UploadKey key{mesh.get(), material, source};
            if (source) {
                mesh = std::shared_ptr<const Scene::MeshData>(
                    skin->second.source, &source->mesh);
            } else {
                const SceneBatchState state{
                    object.doubleSided, object.castsShadow, object.alphaMode,
                    object.alphaCutoff};
                const auto [first, last] = seen.equal_range(key);
                if (std::any_of(first, last, [&](const auto& entry) {
                        return entry.second == state;
                    }))
                    continue;
                seen.emplace(key, state);
            }
            pending.push_back({key, std::move(mesh), {}});
        }
        total = pending.size();
    }

    void schedule() {
        // Bound temporary tangent arrays independently of the scene's size.
        for (size_t i = 0; i < std::min(MaxPendingMeshes, pending.size());
             ++i) {
            auto& item = pending[i];
            if (item.task)
                continue;
            item.task = tasks.trySubmit([mesh = item.source](TaskContext&) {
                return MeshInstancer::prepareAttributes(*mesh);
            });
            if (!item.task)
                break;
        }
    }

    TaskProgress advance(Scene::SceneDocument& doc) {
        if (lastFrame == app.getFrameIndex())
            return progress;
        lastFrame = app.getFrameIndex();
        if (!imagesReady)
            imagesReady = batch.advanceScene(doc, textures);

        MeshUploadBudget budget;
        schedule();
        while (budget.available() && !pending.empty()) {
            auto& item = pending.front();
            if (!item.task || !item.task->done())
                break;
            const auto start = MeshUploadBudget::Clock::now();
            auto attributes = item.task->result();
            if (!attributes)
                throw std::runtime_error("Scene mesh preparation cancelled");

            const auto& [mesh, material, skin] = item.key;
            auto* device = app.getRenderer().device();
            MeshInstancer instance;
            if (skin)
                instance.init(device, *skin, TransformSource::SceneGraph,
                              material, &*attributes);
            else
                instance.init(device, *mesh, TransformSource::SceneGraph,
                              material, &*attributes);
            meshes.emplace(item.key, std::move(instance));
            pending.pop_front();
            schedule();
            budget.consume(start);
        }

        progress = imagesReady ? TaskProgress{"Preparing meshes",
                                              total - pending.size(), total}
                               : batch.progress();
        return progress;
    }
};

} // namespace KE
