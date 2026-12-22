// Keep a worker busy behind a gate to test scheduling without timing guesses.
#include "engine/core/tasks/background_tasks.hpp"

#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

namespace {

using namespace KE;
using namespace std::chrono_literals;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <class F> void expectError(F call, const char* message) {
    try {
        call();
    } catch (const std::exception& error) {
        require(std::string(error.what()).find(message) != std::string::npos,
                "unexpected failure");
        return;
    }
    throw std::runtime_error("operation did not fail");
}

template <class T> void waitFor(const BackgroundTask<T>& task) {
    const auto limit = std::chrono::steady_clock::now() + 5s;
    while (!task.done()) {
        require(std::chrono::steady_clock::now() < limit, "worker timed out");
        std::this_thread::yield();
    }
}

auto holdWorker(BackgroundTasks& tasks) {
    std::promise<void> started;
    auto ready = started.get_future();
    auto task = tasks.submit([started = std::move(started)](
                                 TaskContext& context) mutable {
        context.reportProgress("waiting", 1, 2);
        started.set_value();
        const auto limit = std::chrono::steady_clock::now() + 5s;
        while (!context.cancellationRequested()) {
            require(std::chrono::steady_clock::now() < limit, "not cancelled");
            std::this_thread::yield();
        }
        return 0;
    });
    require(ready.wait_for(5s) == std::future_status::ready,
            "worker not started");
    return task;
}

void checkQueue() {
    BackgroundTasks tasks(1);
    auto first = holdWorker(tasks);
    expectError([&] { first->result(); }, "pending");
    const auto progress = first->progress();
    require(progress.stage == "waiting" && progress.completed == 1 &&
                progress.total == 2,
            "progress mismatch");

    auto next = [counter = std::make_shared<int>(0)](TaskContext&) {
        return ++*counter;
    };
    std::vector<std::unique_ptr<BackgroundTask<int>>> queued;
    for (int i = 0; i < 8; ++i)
        queued.push_back(tasks.submit(next));
    expectError([&] { tasks.submit(next); }, "full");
    require(!tasks.trySubmit(next), "full queue should defer a frame producer");

    queued[0]->cancel();
    require(queued[0]->done() && !queued[0]->result(), "queued cancellation");
    queued[1].reset();
    auto last = tasks.submit(next);
    first->cancel();
    waitFor(*last);
    require(!first->result(), "running cancellation");
    for (int i = 2; i < 8; ++i)
        require(queued[i]->result() == i - 1, "FIFO order or skipped job");
    require(last->result() == 7, "cancelled work ran");
    expectError([&] { last->result(); }, "consumed");

    auto failed = tasks.submit([](TaskContext&) -> int {
        throw std::runtime_error("worker failure");
    });
    auto recovered =
        tasks.submit([](TaskContext&) { return std::make_unique<int>(42); });
    const auto caller = std::this_thread::get_id();
    int value = 0;
    std::string message;
    failed->onError([&](const std::string& text) {
        require(std::this_thread::get_id() == caller,
                "worker delivered failure");
        message = text;
    });
    recovered->onReady([&](const auto& result) {
        require(std::this_thread::get_id() == caller,
                "worker delivered result");
        value = *result;
    });
    failed->wait();
    waitFor(*recovered);
    require(failed->error() == message && message == "worker failure" &&
                !recovered->error() && value == 42,
            "Missing CPU completion notification");
    expectError([&] { failed->result(); }, "worker failure");
    expectError([&] { failed->result(); }, "consumed");
    tasks.close();
    tasks.close();
    require(**recovered->result() == 42, "lost completed result on close");
    expectError([&] { tasks.submit(next); }, "closed");
}

void checkPriorityAndDependencies() {
    const auto owner = std::this_thread::get_id();
    std::vector<int> order;
    BackgroundTasks tasks(1);
    auto held = holdWorker(tasks);
    auto record = [&](int id) {
        return [&, id](TaskContext&) {
            require(std::this_thread::get_id() != owner, "ran on owner");
            order.push_back(id);
            return id;
        };
    };

    auto low = tasks.submit(record(3), {TaskPriority::Prefetch, {}});
    auto normal = tasks.submit(record(2));
    auto user = tasks.submit(record(1), {TaskPriority::Interactive, {}});
    auto join = tasks.submit(
        record(4),
        {TaskPriority::Interactive,
         {normal->dependency(), low->dependency(), user->dependency()}});
    held->cancel();
    waitFor(*join);
    require(!held->result() && join->result() == 4, "join failed");
    require(order == std::vector<int>({1, 2, 3, 4}), "priority order");

    // Delivery is independent of the outcome observed by existing or new edges.
    user->cancel();
    auto late =
        tasks.submit(record(5), {TaskPriority::Normal,
                                 {join->dependency(), user->dependency()}});
    waitFor(*late);
    require(!user->result() && late->result() == 5, "late dependency");

    BackgroundTasks other;
    expectError(
        [&] {
            other.submit(record(6),
                         {TaskPriority::Normal, {late->dependency()}});
        },
        "another session");
}

void checkBlockedBranches() {
    BackgroundTasks tasks(2);
    auto active = holdWorker(tasks);
    auto second = holdWorker(tasks);
    auto forbidden = [](TaskContext&) -> int {
        throw std::runtime_error("blocked job ran");
    };
    auto queued = tasks.submit(forbidden);
    auto join =
        tasks.submit(forbidden, {TaskPriority::Interactive,
                                 {active->dependency(), queued->dependency()}});
    auto child =
        tasks.submit(forbidden, {TaskPriority::Normal, {join->dependency()}});
    queued->cancel();
    require(!join->result() && !child->result(), "queued cancellation");

    // Repeated replacements cannot consume all eight pending slots.
    for (int i = 0; i < 1000; ++i)
        tasks.submit(forbidden)->cancel();
    auto failed = tasks.submit(
        [](TaskContext&) -> int { throw std::runtime_error("source failed"); });
    auto blocked =
        tasks.submit(forbidden, {TaskPriority::Interactive,
                                 {failed->dependency(), active->dependency()}});
    auto independent = tasks.submit([](TaskContext&) { return 42; });
    second->cancel();
    waitFor(*blocked);
    waitFor(*independent);
    expectError([&] { failed->result(); }, "source failed");
    require(!blocked->result() && independent->result() == 42,
            "failure affected unrelated work");

    auto dependent = tasks.submit(
        forbidden, {TaskPriority::Interactive, {active->dependency()}});
    active->cancel();
    waitFor(*dependent);
    require(!dependent->result(), "running cancellation");
}

void checkShutdown() {
    std::unique_ptr<BackgroundTask<int>> active, waiting;
    struct Exit {};
    try {
        BackgroundTasks tasks(1);
        active = holdWorker(tasks);
        waiting = tasks.submit([](TaskContext&) { return 1; });
        throw Exit{};
    } catch (const Exit&) {
    }
    require(!active->result() && !waiting->result(), "shutdown missed a job");
}

} // namespace

int main() try {
    checkQueue();
    checkPriorityAndDependencies();
    checkBlockedBranches();
    checkShutdown();
    std::cout << "Background tasks smoke passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
