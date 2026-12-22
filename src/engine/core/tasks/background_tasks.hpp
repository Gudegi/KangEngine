#pragma once

#include "task_types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace KE {

// The worker borrows this context only for the duration of its function.
class TaskContext {
  public:
    bool cancellationRequested() const {
        return _cancelled.load(std::memory_order_relaxed);
    }
    void reportProgress(const char* stage, size_t completed, size_t total);

  private:
    friend class detail::BackgroundJob;
    friend class detail::TaskQueue;
    friend class TaskHandle;

    bool begin();
    void finish(bool succeeded);
    void cancel(bool includeCompleted = true);
    bool done() const;
    void wait();
    TaskProgress progress() const;

    mutable std::mutex _mutex;
    std::condition_variable _finished;
    TaskProgress _progress;
    // Written before publishing Failed, never consumed by result().
    std::string _error;
    std::atomic<bool> _cancelled{false};
    std::atomic<TaskStatus> _state{TaskStatus::Queued};
    std::weak_ptr<detail::TaskQueue> _queue;
};

// A single owner consumes the result on its own thread. Dropping the handle
// requests cancellation without joining or waiting for a worker.
class TaskHandle {
  public:
    virtual ~TaskHandle() { cancel(); }
    TaskHandle(const TaskHandle&) = delete;
    TaskHandle& operator=(const TaskHandle&) = delete;

    // Published execution status survives delivery and late cancellation.
    TaskStatus status() const { return _context->_state.load(); }
    void cancel() {
        if (!_consumed)
            _context->cancel();
    }
    bool cancellationRequested() const {
        return _context->cancellationRequested();
    }
    bool done() const;
    std::optional<std::string> error() const;
    void onError(std::function<void(const std::string&)> callback);
    // Blocking delivery barrier for headless callers. Workers use after
    // instead.
    void wait() const {
        _context->wait();
        dispatch();
    }
    TaskDependency dependency() const { return TaskDependency(_context); }
    TaskProgress progress() const { return _context->progress(); }

  private:
    template <class T> friend class BackgroundTask;
    explicit TaskHandle(std::shared_ptr<TaskContext> context)
        : _context(std::move(context)) {}
    std::shared_ptr<TaskContext> _context;
    bool _consumed = false;
    void dispatch() const;
    mutable std::function<void()> _ready;
    mutable std::function<void(const std::string&)> _failed;
};

template <class T> class BackgroundTask final : public TaskHandle {
  public:
    // Callbacks live only on the handle. The worker never calls user code
    // during delivery or owns the observer's captures.
    void onReady(std::function<void(const T&)> callback) {
        if (_consumed)
            throw std::logic_error("Background result already consumed");
        _ready = [this, callback = std::move(callback)] {
            if (!_observed)
                _observed = std::make_shared<T>(_result.get());
            auto keepAlive = _observed;
            callback(*keepAlive);
        };
        dispatch();
    }

    // Only cancellation yields nullopt. A failed job rethrows once here.
    std::optional<T> result() {
        if (!done())
            throw std::logic_error("Background task is still pending");
        if (_consumed)
            throw std::logic_error("Background result already consumed");

        _consumed = true;
        auto result = std::move(_result);
        if (cancellationRequested())
            return std::nullopt;
        if (_observed)
            return std::move(*_observed);
        return result.get();
    }

  private:
    friend class detail::BackgroundJob;
    BackgroundTask(std::shared_ptr<TaskContext> context, std::future<T> result)
        : TaskHandle(std::move(context)), _result(std::move(result)) {}

    std::future<T> _result;
    std::shared_ptr<T> _observed;
};

namespace detail {

// Erase the callable type while keeping the typed result on the owner side.
class BackgroundJob {
    friend class TaskQueue;

  public:
    BackgroundJob(BackgroundJob&&) = default;

    template <class Work> static auto prepare(Work work) {
        using T = std::invoke_result_t<Work&, TaskContext&>;
        struct Payload {
            Work work;
            std::promise<T> promise;
        };
        auto payload = std::make_shared<Payload>(Payload{std::move(work), {}});
        BackgroundJob job;
        auto task = std::unique_ptr<BackgroundTask<T>>(
            new BackgroundTask<T>(job._context, payload->promise.get_future()));
        job._run = [payload](TaskContext& context) {
            try {
                payload->promise.set_value(payload->work(context));
                return true;
            } catch (...) {
                auto failure = std::current_exception();
                try {
                    std::rethrow_exception(failure);
                } catch (const std::exception& error) {
                    context._error = error.what();
                } catch (...) {
                    context._error = "Unknown background task failure";
                }
                payload->promise.set_exception(failure);
                return false;
            }
        };
        return std::make_pair(std::move(job), std::move(task));
    }

    void execute();
    void cancelPending() { _context->cancel(false); }

  private:
    BackgroundJob() = default;
    std::shared_ptr<TaskContext> _context = std::make_shared<TaskContext>();
    std::function<bool(TaskContext&)> _run;
};

} // namespace detail

// Submit CPU work with owned inputs. Express prerequisites through after.
// Workers must never wait on the owner or another job in this session.
class BackgroundTasks {
  public:
    explicit BackgroundTasks(int workers = 2);
    ~BackgroundTasks();
    BackgroundTasks(const BackgroundTasks&) = delete;
    BackgroundTasks& operator=(const BackgroundTasks&) = delete;

    // A frame-driven producer can defer work when the waiting queue is full.
    template <class Work> auto trySubmit(Work work, TaskOptions options = {}) {
        auto submission = detail::BackgroundJob::prepare(std::move(work));
        if (!tryEnqueue(std::move(submission.first), std::move(options)))
            return decltype(submission.second){};
        return std::move(submission.second);
    }

    template <class Work> auto submit(Work work, TaskOptions options = {}) {
        auto task = trySubmit(std::move(work), std::move(options));
        if (!task)
            throw std::runtime_error("Background task queue is full");
        return task;
    }

    // Stop accepting requests, cancel unfinished work and drain this session.
    void close();

  private:
    bool tryEnqueue(detail::BackgroundJob job, TaskOptions options);
    std::shared_ptr<detail::TaskQueue> _queue;
};

} // namespace KE
