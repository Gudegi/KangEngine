#include "engine/core/app/app.hpp"
#include "engine/core/tasks/background_tasks.hpp"
#include "engine/core/tasks/texture_batch.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <filesystem>

namespace py = pybind11;
using namespace KE;

void bind_texture_batch(py::module_& m) {
    auto tasks = m.attr("tasks").cast<py::module_>();
    py::class_<TextureBatch>(tasks, "_TextureBatch")
        .def(py::init<App&, BackgroundTasks&, size_t, TaskPriority>(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def("add", &TextureBatch::add)
        .def("cancel", &TextureBatch::cancel)
        .def("progress",
             [](const TextureBatch& batch) {
                 auto p = batch.progress();
                 return py::make_tuple(p.stage, p.completed, p.total);
             })
        .def("advance", [](TextureBatch& batch) -> py::object {
            TextureBatch::Textures ready;
            if (!batch.advanceTo(ready))
                return py::none();
            py::list files;
            for (auto& [key, texture] : ready)
                files.append(py::make_tuple(key, std::move(texture)));
            return files;
        });
    tasks.def("_register_texture_file",
              [](App& app, Backend::Texture& texture, const std::string& path,
                 bool flip, bool srgb) {
                  const auto uri = path + "#flip=" + std::to_string(flip) +
                                   "&srgb=" + std::to_string(srgb);
                  return app.getSceneResourceManager().registerTexture(
                      std::filesystem::path(path).filename().string(), &texture,
                      uri, Scene::TextureSourceResource{path, srgb, flip, {}});
              });
}
