// Exercise the BVH loader without a window or external assets.
#include "asset/bvh_loader.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using KE::BackgroundTasks;
using KE::Asset::BVHLoader;
namespace fs = std::filesystem;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Fixture {
    fs::path path =
        fs::temp_directory_path() /
        ("ke_motion_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".bvh");

    ~Fixture() {
        std::error_code error;
        fs::remove(path, error);
    }

    void write(const char* lastFrame, int frames = 2) const {
        std::ofstream file(path);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file << R"(HIERARCHY
ROOT base {
    OFFSET 0 0 0
    CHANNELS 4 Xposition Yposition Zposition Zrotation
    JOINT wrist {
        OFFSET 0 2 0
        CHANNELS 1 Xrotation
        End Site { OFFSET 0 1 0}
    }
}
MOTION
Frames: )" << frames
             << "\nFrame Time: 2.5e-2\n";
        file << "+1.5 -2e0 .25 0 -90\n";
        for (int frame = 1; frame < frames - 1; ++frame)
            file << "0 0 0 0 0\n";
        file << lastFrame;
    }
};

void checkParserCancellation(const Fixture& fixture) {
    // The bad tail must never be parsed. Suppressing delivery in poll() alone
    // would still let the parser reach it and throw.
    constexpr int frames = 512;
    fixture.write("invalid", frames);
    int checks = 0;
    auto motion = BVHLoader::loadMotionCancellable(
        fixture.path.string(), 1.0f, [&] { return ++checks >= frames / 2; });
    require(!motion, "cancelled parser returned partial data");

    // Continue past the channel data and cancel during quaternion conversion.
    fixture.write("0 0 0 0 0", frames);
    checks = 0;
    motion = BVHLoader::loadMotionCancellable(fixture.path.string(), 1.0f, [&] {
        return ++checks >= frames * 3 / 2;
    });
    require(!motion, "motion conversion ignored cancellation");
}

void waitUntilReady(
    const KE::BackgroundTask<KE::Animation::SkeletonMotion>& task) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!task.done()) {
        require(std::chrono::steady_clock::now() < deadline,
                "BVH load timed out");
        std::this_thread::yield();
    }
}

void checkSuccess(BackgroundTasks& tasks, const Fixture& fixture) {
    const auto expected = BVHLoader::loadMotion(fixture.path.string(), 2.0f);
    auto task = BVHLoader::loadMotionAsync(tasks, fixture.path.string(), 2.0f);
    waitUntilReady(*task);
    const auto motion = task->result();
    require(motion.has_value(), "expected one result");
    auto progress = task->progress();
    require(progress.stage == "converting" && progress.completed == 2 &&
                progress.total == 2,
            "missing frame progress");
    require(motion->fps() == 40.0f && motion->numFrames() == 2 &&
                motion->numJoints() == 2,
            "wrong BVH dimensions");
    require(motion->skeletonTree().nodeNames() ==
                    expected.skeletonTree().nodeNames() &&
                motion->skeletonTree().parentIndex(1) == 0 &&
                motion->skeletonTree().localTranslation(1).y() == 4.0f,
            "wrong skeleton");
    require(motion->rootTranslationsFlat() == expected.rootTranslationsFlat() &&
                motion->rootTranslation(0) == Eigen::Vector3f(3, -4, 0.5f) &&
                motion->rootTranslation(1) == Eigen::Vector3f(4, 0, -6),
            "wrong root translation");
    for (int frame = 0; frame < motion->numFrames(); ++frame) {
        for (int joint = 0; joint < motion->numJoints(); ++joint) {
            require(motion->localRotation(frame, joint)
                            .angularDistance(
                                expected.localRotation(frame, joint)) < 1e-6f,
                    "wrong joint rotation");
        }
    }
}

void checkError(BackgroundTasks& tasks, const Fixture& fixture,
                const char* lastFrame, const char* diagnostic) {
    fixture.write(lastFrame);
    auto task = BVHLoader::loadMotionAsync(tasks, fixture.path.string());
    waitUntilReady(*task);
    try {
        task->result();
    } catch (const std::runtime_error& error) {
        require(std::string(error.what()).find(diagnostic) != std::string::npos,
                "wrong BVH diagnostic");
        return;
    }
    throw std::runtime_error("invalid BVH accepted");
}

// The platform's std::stof determines whether a subnormal is reported as
// out of range. Preserve both the decimal and exact hexadecimal cases.
void checkUnderflow(BackgroundTasks& tasks, const Fixture& fixture) {
    for (const char* token : {"1e-40", "-1e-45", "0x1p-149", "1e-36"}) {
        const std::string frame = std::string(token) + " 0 0 0 0";
        float expected;
        try {
            expected = std::stof(token);
        } catch (const std::out_of_range&) {
            checkError(tasks, fixture, frame.c_str(),
                       "expected float for motion channel");
            continue;
        }

        fixture.write(frame.c_str());
        auto task = BVHLoader::loadMotionAsync(tasks, fixture.path.string());
        waitUntilReady(*task);
        const auto motion = task->result();
        require(motion && motion->rootTranslation(1).x() == expected,
                "BVH underflow behavior changed");
    }
}

void run() {
    Fixture fixture;
    checkParserCancellation(fixture);
    const char* valid = "2.0 0 -3 45 9E+1";
    fixture.write(valid);
    BackgroundTasks tasks;
    checkSuccess(tasks, fixture);

    for (bool cancelAfterReady : {false, true}) {
        auto task = BVHLoader::loadMotionAsync(tasks, fixture.path.string());
        if (cancelAfterReady)
            waitUntilReady(*task);
        task->cancel();
        waitUntilReady(*task);
        require(!task->result(), "cancelled result delivered");
    }

    checkError(tasks, fixture, "2 0 -3 45 90oops",
               "expected float for motion channel");
    checkError(tasks, fixture, "2 0 -3 45", "missing channel data at frame 1");
    checkError(tasks, fixture, "2 0 -3 45 1e999",
               "expected float for motion channel");
    checkUnderflow(tasks, fixture);

    // Cancel after the worker has published a parse error but before delivery.
    fixture.write("2 0 -3 45 invalid");
    auto task = BVHLoader::loadMotionAsync(tasks, fixture.path.string());
    waitUntilReady(*task);
    task->cancel();
    require(!task->result(), "cancelled error delivered");

    fixture.write(valid);
    checkSuccess(tasks, fixture);
}

} // namespace

int main() {
    try {
        run();
        std::cout << "BVH background load smoke passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
