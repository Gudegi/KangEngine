#include "background_tasks.hpp"

#include <oneapi/tbb/flow_graph.h>
#include <oneapi/tbb/task_arena.h>

#include <algorithm>
#include <array>
#include <list>

namespace KE::detail {

namespace flow = oneapi::tbb::flow;

// Keep a fixed graph for the session. Each message reserves one ready job at
// its priority, never an individual job that could be cancelled while waiting.
class TaskQueue : public std::enable_shared_from_this<TaskQueue> {
    using Signal = flow::continue_msg;
    using Dispatch = flow::function_node<Signal, Signal>;
    static constexpr size_t levels = 3;
    static constexpr size_t maxWaiting = 8;

    struct Entry {
        BackgroundJob job;
        TaskOptions options;
        enum class State { Waiting, Ready, Running };
        State state = State::Waiting;
    };
    using Jobs = std::list<Entry>;

  public:
    explicit TaskQueue(int workers) : _arena(workers, 0) {
        if (workers < 1 || workers > static_cast<int>(maxWaiting))
            throw std::invalid_argument("Expected 1 to 8 background workers");

        // The graph attaches to the current arena at construction. Reserving
        // no caller slot lets even a one-worker session run asynchronously.
        _arena.execute([&] { _graph = std::make_unique<flow::graph>(); });
        for (size_t i = 0; i < levels; ++i) {
            // oneTBB reserves priority zero for unprioritized nodes.
            _dispatch[i] = std::make_unique<Dispatch>(
                *_graph, flow::unlimited,
                [this, i](Signal) {
                    runOne(i);
                    return Signal{};
                },
                static_cast<flow::node_priority_t>(i + 1));
        }
    }

    bool tryEnqueue(BackgroundJob job, TaskOptions options) {
        if (static_cast<size_t>(options.priority) >= levels)
            throw std::invalid_argument("Invalid task priority");
        for (const auto& input : options.after) {
            if (!input._context || input._context->_queue.lock().get() != this)
                throw std::invalid_argument(
                    "Task dependency belongs to another session");
        }

        Jobs retired;
        std::lock_guard lock(_mutex);
        if (_closed)
            throw std::runtime_error("Background task queue is closed");
        const auto waiting =
            std::count_if(_jobs.begin(), _jobs.end(), [](const Entry& e) {
                return e.state != Entry::State::Running;
            });
        if (waiting >= static_cast<int>(maxWaiting))
            return false;
        job._context->_queue = weak_from_this();
        _jobs.push_back({std::move(job), std::move(options)});
        schedule(retired);
        return true;
    }

    void cancelled() {
        Jobs retired;
        std::lock_guard lock(_mutex);
        schedule(retired);
    }

    void close() {
        std::call_once(_shutdown, [&] {
            Jobs retired;
            {
                std::lock_guard lock(_mutex);
                _closed = true;
                for (auto& entry : _jobs)
                    entry.job.cancelPending();
                schedule(retired);
            }
            _graph->wait_for_all();
        });
    }

  private:
    // Inputs always precede consumers in this bounded list. A single pass
    // propagates a failure through all descendants without blocking a worker.
    void schedule(Jobs& retired) {
        std::array<size_t, levels> ready{};
        for (auto it = _jobs.begin(); it != _jobs.end();) {
            auto entry = it++;
            if (entry->state == Entry::State::Running)
                continue;

            bool blocked = false;
            for (const auto& input : entry->options.after) {
                const auto state = input._context->_state.load();
                if (state == TaskStatus::Failed ||
                    state == TaskStatus::Cancelled) {
                    entry->job.cancelPending();
                    break;
                }
                blocked |= state != TaskStatus::Succeeded;
            }
            if (entry->job._context->cancellationRequested()) {
                // Captures can own expensive buffers. Release outside the lock.
                retired.splice(retired.end(), _jobs, entry);
            } else if (!blocked) {
                entry->state = Entry::State::Ready;
                ++ready[static_cast<size_t>(entry->options.priority)];
            }
        }

        // Reuse outstanding signals after cancellation. Repeated cancellation
        // while all workers are busy must not grow the graph's internal queue.
        for (size_t i = levels; i-- > 0;) {
            while (_signals[i] < ready[i]) {
                _dispatch[i]->try_put(Signal{});
                ++_signals[i];
            }
        }
    }

    void runOne(size_t priority) {
        Jobs::iterator job;
        {
            std::lock_guard lock(_mutex);
            --_signals[priority];
            job = std::find_if(_jobs.begin(), _jobs.end(), [&](const Entry& e) {
                return e.state == Entry::State::Ready &&
                       static_cast<size_t>(e.options.priority) == priority;
            });
            if (job == _jobs.end())
                return;
            job->state = Entry::State::Running;
        }

        job->job.execute();

        Jobs retired;
        std::lock_guard lock(_mutex);
        retired.splice(retired.end(), _jobs, job);
        schedule(retired);
    }

    oneapi::tbb::task_arena _arena;
    std::unique_ptr<flow::graph> _graph;
    std::array<std::unique_ptr<Dispatch>, levels> _dispatch;
    std::array<size_t, levels> _signals{};
    std::mutex _mutex;
    Jobs _jobs;
    std::once_flag _shutdown;
    bool _closed = false;
};

void BackgroundJob::execute() {
    auto run = std::move(_run);
    if (_context->begin())
        _context->finish(run(*_context));
}

} // namespace KE::detail

namespace KE {

bool TaskHandle::done() const {
    if (!_context->done())
        return false;
    dispatch();
    return true;
}

std::optional<std::string> TaskHandle::error() const {
    if (status() == TaskStatus::Failed)
        return _context->_error;
    return std::nullopt;
}

void TaskHandle::onError(std::function<void(const std::string&)> callback) {
    _failed = std::move(callback);
    dispatch();
}

void TaskHandle::dispatch() const {
    if ((!_ready && !_failed) || !_context->done())
        return;
    auto ready = std::exchange(_ready, {});
    auto failed = std::exchange(_failed, {});
    if (cancellationRequested())
        return;
    if (ready && status() == TaskStatus::Succeeded)
        ready();
    else if (failed && status() == TaskStatus::Failed) {
        const auto message = _context->_error;
        failed(message);
    }
}

void TaskContext::reportProgress(const char* stage, size_t completed,
                                 size_t total) {
    std::lock_guard lock(_mutex);
    _progress = {stage, completed, total};
}

TaskProgress TaskContext::progress() const {
    std::lock_guard lock(_mutex);
    return _progress;
}

bool TaskContext::done() const {
    const auto state = _state.load();
    return state != TaskStatus::Queued && state != TaskStatus::Running;
}

void TaskContext::wait() {
    std::unique_lock lock(_mutex);
    _finished.wait(lock, [this] { return done(); });
}

void TaskContext::cancel(bool includeCompleted) {
    {
        std::lock_guard lock(_mutex);
        // Late cancellation discards delivery but never rewrites a published
        // outcome that a dependent may already have used.
        if (!includeCompleted && done())
            return;
        _cancelled.store(true, std::memory_order_relaxed);
        if (_state != TaskStatus::Queued)
            return;
        _state = TaskStatus::Cancelled;
    }
    _finished.notify_all();
    // Internal cancellation already runs in the queue's scheduling pass.
    if (includeCompleted) {
        if (auto queue = _queue.lock())
            queue->cancelled();
    }
}

bool TaskContext::begin() {
    std::lock_guard lock(_mutex);
    if (cancellationRequested())
        return false;
    _state = TaskStatus::Running;
    _progress.stage = "running";
    return true;
}

void TaskContext::finish(bool succeeded) {
    std::lock_guard lock(_mutex);
    _state = cancellationRequested() ? TaskStatus::Cancelled
             : succeeded             ? TaskStatus::Succeeded
                                     : TaskStatus::Failed;
    _finished.notify_all();
}

BackgroundTasks::BackgroundTasks(int workers)
    : _queue(std::make_shared<detail::TaskQueue>(workers)) {}

BackgroundTasks::~BackgroundTasks() { close(); }

bool BackgroundTasks::tryEnqueue(detail::BackgroundJob job,
                                 TaskOptions options) {
    return _queue->tryEnqueue(std::move(job), std::move(options));
}

void BackgroundTasks::close() { _queue->close(); }

} // namespace KE
