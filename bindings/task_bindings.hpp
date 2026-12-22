#pragma once
#include "engine/core/tasks/background_tasks.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>

namespace KE::Bindings {

inline TaskOptions taskOptions(TaskPriority priority,
                               const pybind11::sequence& after) {
    TaskOptions options{priority, {}};
    for (const auto input : after) {
        if (!pybind11::isinstance<TaskHandle>(input))
            throw pybind11::type_error("Expected a task handle in after");
        options.after.push_back(input.cast<const TaskHandle&>().dependency());
    }
    return options;
}

template <class T>
void bindTaskResult(pybind11::module_& module, const char* name,
                    const char* doc) {
    using Task = BackgroundTask<T>;
    pybind11::class_<Task, TaskHandle>(module, name, doc)
        .def(
            "on_ready",
            [](Task& task, std::function<void(pybind11::object)> callback) {
                task.onReady([callback = std::move(callback)](const T& value) {
                    pybind11::gil_scoped_acquire gil;
                    callback(pybind11::cast(
                        value, pybind11::return_value_policy::copy));
                });
            },
            pybind11::arg("callback"),
            "Observe a copy when the owner checks for completion.")
        .def("result", &Task::result,
             "Take the result once, return None on cancellation or raise.");
}

} // namespace KE::Bindings
