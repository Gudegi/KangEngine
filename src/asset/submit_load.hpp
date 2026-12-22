#pragma once

#include "asset/load_control.hpp"
#include "engine/core/tasks/background_tasks.hpp"

namespace KE::Asset::detail {

// Capture path and format options by value. Only CPU data crosses this
// boundary.
template <class Read>
auto submitLoad(BackgroundTasks& tasks, TaskOptions options, Read read) {
    return tasks.submit(
        [read = std::move(read)](TaskContext& task) {
            const LoadControl control{
                [&task] { return task.cancellationRequested(); },
                [&task](const char* stage, size_t done, size_t total) {
                    task.reportProgress(stage, done, total);
                }};
            control.check();
            return read(control);
        },
        std::move(options));
}

} // namespace KE::Asset::detail
