// Compare latency for one user request competing with three speculative loads.
#include "asset/bvh_loader.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace KE;
using Clock = std::chrono::steady_clock;
using MotionTask = BackgroundTask<Animation::SkeletonMotion>;
using namespace std::chrono_literals;

int takeFrames(MotionTask& task) {
    const auto deadline = Clock::now() + 30s;
    while (!task.done()) {
        if (Clock::now() >= deadline)
            throw std::runtime_error("BVH load timed out");
        std::this_thread::sleep_for(50us);
    }
    return task.result().value().numFrames();
}

struct Scenario {
    BackgroundTasks tasks;
    bool prioritize;
    std::vector<double> user, total;

    Scenario(int workers, bool prioritize)
        : tasks(workers), prioritize(prioritize) {}

    void measure(const std::string& path, size_t round) {
        const auto start = Clock::now();
        auto elapsed = [&] {
            return std::chrono::duration<double, std::milli>(Clock::now() -
                                                             start)
                .count();
        };

        // Rotate the foreground slot. Earlier loads may already be running.
        const size_t userSlot = round % 4;
        std::vector<std::unique_ptr<MotionTask>> requests;
        for (size_t i = 0; i < 4; ++i) {
            TaskOptions options;
            if (prioritize)
                options.priority = i == userSlot ? TaskPriority::Interactive
                                                 : TaskPriority::Prefetch;
            requests.push_back(Asset::BVHLoader::loadMotionAsync(
                tasks, path, 1.f, false, options));
        }

        const int frames = takeFrames(*requests[userSlot]);
        const double userMs = elapsed();
        for (size_t i = 0; i < requests.size(); ++i) {
            if (i != userSlot && takeFrames(*requests[i]) != frames)
                throw std::runtime_error("BVH frame counts differ");
        }
        if (round > 0) {
            total.push_back(elapsed());
            user.push_back(userMs);
        }
    }
};

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2)
        throw std::invalid_argument("Usage: bvh_load_benchmark file.bvh");

    Scenario cases[] = {{1, false}, {1, true}, {2, false}, {2, true}};
    // Exclude one warm-up batch. Each condition sees every request position.
    for (size_t round = 0; round <= 20; ++round)
        for (size_t i = 0; i < 4; ++i)
            cases[(round + i) % 4].measure(argv[1], round);

    std::cout << "workers priority user_p50_ms user_p95_ms total_p50_ms "
                 "total_p95_ms\n";
    for (size_t i = 0; i < 4; ++i) {
        auto& scenario = cases[i];
        std::cout << 1 + i / 2 << " "
                  << (scenario.prioritize ? "user" : "equal");
        for (auto* times : {&scenario.user, &scenario.total}) {
            std::sort(times->begin(), times->end());
            std::cout << " " << ((*times)[9] + (*times)[10]) / 2 << " "
                      << (*times)[18];
        }
        std::cout << "\n";
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
