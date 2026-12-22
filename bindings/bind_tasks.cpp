#include "engine/core/tasks/background_tasks.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace KE;

void bind_tasks(py::module& m) {
    auto tasks = m.def_submodule("tasks", "Session-scoped native CPU tasks.");
    py::enum_<TaskPriority>(tasks, "TaskPriority",
                            "Scheduling preference among ready tasks.")
        .value("PREFETCH", TaskPriority::Prefetch)
        .value("NORMAL", TaskPriority::Normal)
        .value("INTERACTIVE", TaskPriority::Interactive);
    py::enum_<TaskStatus>(tasks, "TaskStatus",
                          "Execution status, independent of result delivery.")
        .value("QUEUED", TaskStatus::Queued)
        .value("RUNNING", TaskStatus::Running)
        .value("SUCCEEDED", TaskStatus::Succeeded)
        .value("FAILED", TaskStatus::Failed)
        .value("CANCELLED", TaskStatus::Cancelled);

    // Implicit destruction also drains workers, including OpenUSD plugins.
    py::class_<BackgroundTasks>(tasks, "BackgroundTasks",
                                py::release_gil_before_calling_cpp_dtor(),
                                "A shared oneTBB session for native CPU work.")
        .def(py::init<int>(), py::kw_only(), py::arg("workers") = 2)
        .def("close", &BackgroundTasks::close,
             py::call_guard<py::gil_scoped_release>(),
             "Cancel unfinished requests and drain this session.")
        .def(
            "__enter__",
            [](BackgroundTasks& tasks) -> BackgroundTasks& { return tasks; },
            py::return_value_policy::reference_internal)
        .def("__exit__",
             [](BackgroundTasks& tasks, py::object, py::object, py::object) {
                 py::gil_scoped_release release;
                 tasks.close();
             });

    py::class_<TaskHandle>(tasks, "TaskHandle",
                           "Common operations on a native request.")
        .def("status", &TaskHandle::status, "Return the CPU execution status.")
        .def("error", &TaskHandle::error,
             "Return the failure message without consuming the result.")
        .def("on_error", &TaskHandle::onError, py::arg("callback"),
             "Report a failure when the owner checks for completion.")
        .def("done", &TaskHandle::done,
             "Return whether execution has finished.")
        .def("wait", &TaskHandle::wait,
             py::call_guard<py::gil_scoped_release>(),
             "Block until completion without consuming the result.")
        .def("cancel", &TaskHandle::cancel,
             "Request cooperative cancellation or discard an undelivered "
             "result.")
        .def("cancellation_requested", &TaskHandle::cancellationRequested)
        .def(
            "progress",
            [](const TaskHandle& task) {
                auto p = task.progress();
                return py::make_tuple(p.stage, p.completed, p.total);
            },
            "Return stage, completed units and total units. Zero total means "
            "unknown.");
}
