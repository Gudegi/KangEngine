#include "asset/asset_manager.hpp"
#include "asset/mesh_loader.hpp"
#include "bridge/skin_visual_bridge.hpp"
#include "engine/core/app/app.hpp"
#include "task_bindings.hpp"
#include <pybind11/functional.h>
#include <pybind11/stl/filesystem.h>

namespace py = pybind11;
using namespace KE;
using Asset::SceneImport;

namespace {
// App.start() and draw_frame() release the GIL. Only cache access and
// callback delivery need Python on the owner thread.
class PythonTextureCache : public SceneImport::TextureCache {
  public:
    explicit PythonTextureCache(py::handle app, bool immediate = false)
        : owner(app), immediate(immediate) {}
    Backend::Texture* find(const TextureBatch::Key& key) override {
        py::gil_scoped_acquire gil;
        if (immediate) {
            const auto& [path, flip, srgb] = key;
            return owner
                .attr("load_texture")(path, py::arg("flip") = flip,
                                      py::arg("srgb") = srgb)
                .cast<Backend::Texture*>();
        }
        return owner.attr("_cached_texture")(key).cast<Backend::Texture*>();
    }

    void publish(TextureBatch::Textures files) override {
        py::gil_scoped_acquire gil;
        py::list ready;
        for (auto& [key, texture] : files)
            ready.append(py::make_tuple(key, std::move(texture)));
        py::module_::import("kangengine.tasks")
            .attr("_publish_textures")(owner, ready);
    }

  private:
    py::handle owner;
    bool immediate;
};

std::shared_ptr<Asset::AssetJob> submit(py::handle owner, std::string path,
                                        SceneImport::Source source,
                                        std::optional<float> scale,
                                        std::optional<TaskPriority> priority) {
    auto& manager = owner.cast<App&>().assets();
    auto cache = std::make_unique<PythonTextureCache>(owner, !priority);
    if (priority)
        return manager.enqueue(std::move(path), std::move(source), scale,
                               *priority, std::move(cache));
    return manager.loadNow(std::move(path), std::move(source), scale,
                           std::move(cache));
}

class PythonImport : public PythonTextureCache {
  public:
    PythonImport(py::handle app, BackgroundTasks& tasks, std::string path,
                 SceneImport::Source source, std::optional<float> scale,
                 TaskPriority priority, const py::sequence& after)
        : PythonTextureCache(app),
          request(app.cast<App&>(), tasks, std::move(path), std::move(source),
                  scale, Bindings::taskOptions(priority, after)) {}
    SceneImport request;
};
} // namespace

void bind_scene_import(py::module_& m) {
    auto asset = m.attr("asset").cast<py::module_>();
    using Asset::AssetJob;
    py::class_<AssetJob, std::shared_ptr<AssetJob>>(asset, "_AssetJob")
        .def("status", &AssetJob::status)
        .def("error", &AssetJob::error)
        .def("on_error", &AssetJob::onError)
        .def("texture_result", &AssetJob::textureResult,
             py::return_value_policy::reference)
        .def("done", &AssetJob::done)
        .def("progress",
             [](const AssetJob& job) {
                 const auto p = job.progress();
                 return py::make_tuple(p.stage, p.completed, p.total);
             })
        .def("cancel", &AssetJob::cancel)
        .def("result", &AssetJob::result,
             py::return_value_policy::reference_internal)
        .def("take_character", &AssetJob::takeCharacter, py::keep_alive<0, 1>())
        .def("obj_parts",
             [](AssetJob& job) {
                 auto result = job.objResult();
                 py::list children;
                 for (auto* child : result->views)
                     children.append(
                         py::cast(child, py::return_value_policy::reference));
                 return py::make_tuple(result->info, children);
             })
        .def("on_ready", [](AssetJob& job, std::function<void()> notify) {
            job.whenReady(
                [notify = std::move(notify)](AssetJob&) { notify(); });
        });
    asset.def(
        "_load_texture_async",
        [](py::handle owner, std::string path, bool flip, bool srgb,
           TaskPriority priority) {
            return owner.cast<App&>().assets().enqueueTexture(
                {std::move(path), flip, srgb}, priority,
                std::make_unique<PythonTextureCache>(owner));
        },
        py::keep_alive<0, 1>());
    asset.def(
        "_load_scene",
        [](py::handle owner, std::string path,
           const std::filesystem::path& source, std::optional<float> scale,
           std::optional<TaskPriority> priority) {
            return submit(owner, std::move(path), source.string(), scale,
                          priority);
        },
        py::keep_alive<0, 1>());
    asset.def(
        "_add_obj",
        [](py::handle owner, std::string path, const std::filesystem::path& obj,
           std::optional<TransformSource> transform, bool both,
           std::optional<TaskPriority> priority) {
            return submit(owner, std::move(path),
                          Asset::ObjSource{
                              obj.string(),
                              transform.value_or(TransformSource::SceneGraph),
                              both},
                          {}, priority);
        },
        py::keep_alive<0, 1>());
    asset.def(
        "_load_character",
        [](py::handle owner, std::string path,
           const std::filesystem::path& file,
           const std::optional<std::filesystem::path>& bind, int clipIndex,
           float fps, std::optional<float> scale,
           std::optional<TaskPriority> priority) {
            return submit(owner, std::move(path),
                          Asset::FBXCharacterSource{file.string(),
                                                    bind ? bind->string() : "",
                                                    clipIndex, fps},
                          scale, priority);
        },
        py::keep_alive<0, 1>());
    asset.def("_asset_frame_usage", [](App& app) {
        auto& assets = app.assets();
        return py::make_tuple(assets.uploadedBytes(),
                              assets.registeredMeshes());
    });
    py::class_<PythonImport>(asset, "SceneImport",
                             "Import meshes or an animated FBX character under "
                             "a new scene path over multiple frames.")
        .def(py::init([](py::handle app, BackgroundTasks& tasks,
                         std::string path, const std::filesystem::path& source,
                         std::optional<float> scale, TaskPriority priority,
                         const py::sequence& after) {
                 return std::make_unique<PythonImport>(
                     app, tasks, std::move(path), source.string(), scale,
                     priority, after);
             }),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::arg("app"),
             py::arg("tasks"), py::arg("path"), py::arg("source"),
             py::kw_only(), py::arg("scale") = py::none(),
             py::arg("priority") = TaskPriority::Normal,
             py::arg("after") = py::tuple())
        .def_static(
            "from_fbx_character",
            [](py::handle app, BackgroundTasks& tasks, std::string path,
               const std::filesystem::path& fbxPath,
               const std::optional<std::filesystem::path>& bind, int clipIndex,
               float fps, std::optional<float> scale, TaskPriority priority,
               const py::sequence& after) {
                Asset::FBXCharacterSource source{fbxPath.string(),
                                                 bind ? bind->string() : "",
                                                 clipIndex, fps};
                return std::make_unique<PythonImport>(
                    app, tasks, std::move(path), std::move(source), scale,
                    priority, after);
            },
            py::keep_alive<0, 1>(), py::keep_alive<0, 2>(), py::arg("app"),
            py::arg("tasks"), py::arg("path"), py::arg("fbx_path"),
            py::kw_only(), py::arg("bind_fbx_path") = py::none(),
            py::arg("clip_index") = -1, py::arg("fps") = -1.f,
            py::arg("scale") = py::none(),
            py::arg("priority") = TaskPriority::Normal,
            py::arg("after") = py::tuple(),
            "Import an animated FBX with an optional separate bind file.")
        .def(
            "take_character",
            [](PythonImport& self) { return self.request.takeCharacter(); },
            py::keep_alive<0, 1>(),
            "Take the SkinVisual once after a successful character import.")
        .def(
            "advance",
            [](PythonImport& self) { return self.request.advance(&self); },
            "Advance on the App thread. Return True on completion or "
            "cancellation. Raise on failure.")
        .def(
            "cancel", [](PythonImport& self) { self.request.cancel(); },
            "Discard an unfinished import, including any staged meshes.")
        .def(
            "status",
            [](const PythonImport& self) { return self.request.status(); },
            "Return the overall import status.")
        .def(
            "progress",
            [](const PythonImport& self) {
                auto p = self.request.progress();
                return py::make_tuple(p.stage, p.completed, p.total);
            },
            "Return the current stage, completed units and total units.");
}
