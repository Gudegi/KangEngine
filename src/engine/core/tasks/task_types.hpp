#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace KE {
class BackgroundTasks;
template <class T> class BackgroundTask;

namespace detail {
class BackgroundJob;
class TaskQueue;
} // namespace detail

class TaskContext;

enum class TaskStatus { Queued, Running, Succeeded, Failed, Cancelled };
enum class TaskPriority { Prefetch, Normal, Interactive };

// A predecessor's completion survives result delivery without retaining the
// result itself. Only tasks already submitted in this session can be inputs.
class TaskDependency {
    friend class TaskHandle;
    friend class detail::TaskQueue;
    explicit TaskDependency(std::shared_ptr<TaskContext> context)
        : _context(std::move(context)) {}
    std::shared_ptr<TaskContext> _context;
};

struct TaskOptions {
    TaskPriority priority = TaskPriority::Normal;
    std::vector<TaskDependency> after;
};

struct TaskProgress {
    std::string stage = "queued";
    size_t completed = 0;
    // Zero means the amount of work is unknown.
    size_t total = 0;
};

} // namespace KE
