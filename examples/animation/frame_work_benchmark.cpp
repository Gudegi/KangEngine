// Measure synchronous CPU work between input and scene submission.
#include "animation/full_body_ik.hpp"
#include "asset/bvh_loader.hpp"
#include "geometry/bounds.hpp"

#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>

namespace {
using namespace KE;
using namespace KE::Animation;
using Clock = std::chrono::steady_clock;
namespace tbb = oneapi::tbb;

template <class F> void measure(const char* name, int count, F run) {
    std::vector<double> times;
    for (int i = 0; i <= 100; ++i) {
        auto start = Clock::now();
        run(i);
        times.push_back(
            std::chrono::duration<double, std::micro>(Clock::now() - start)
                .count());
    }
    std::sort(times.begin() + 1, times.end());
    std::cout << name << ' ' << count << ' ' << times.front() << ' '
              << (times[50] + times[51]) * 0.5 << ' ' << times[95] << ' '
              << times.back() << '\n';
}

void edit(const SkeletonMotion& clip, int count) {
    const auto& tree = clip.skeletonTree();
    const int wrist = tree.index("left_wrist");
    if (clip.numFrames() < count)
        throw std::invalid_argument(
            "Expected SMPL BVH with left_wrist and at least 32 frames");
    std::vector<IKJointControl> controls;
    for (int j = tree.parentIndex(wrist); j >= 0; j = tree.parentIndex(j))
        controls.push_back({j,
                            {Eigen::Vector3f::UnitX(), Eigen::Vector3f::UnitY(),
                             Eigen::Vector3f::UnitZ()}});
    std::reverse(controls.begin(), controls.end());
    const auto& roots = clip.rootTranslationsFlat();
    const auto& rotations = clip.localRotationsWxyzFlat();
    SkeletonMotion batch(
        clip.skeletonTreePtr(), clip.fps(), "wrist",
        {roots.begin(), roots.begin() + count * 3},
        {rotations.begin(), rotations.begin() + count * clip.numJoints() * 4});
    std::vector<float> targets;
    for (int f = 0; f < count; ++f) {
        auto point = batch.frame(f).computeGlobalPositions()[wrist];
        targets.insert(targets.end(),
                       {point.x() + 0.04f, point.y() + 0.02f, point.z()});
    }
    FullBodyIKConfig config;
    config.maxIterations = 60;
    config.poseDamping = 0.0001;
    config.lockRootTranslation = true;
    const std::vector<IKEffector> effectors{{wrist}};
    auto solve = [&] {
        return solveFullBodyIKBatch(batch, targets, effectors, controls,
                                    config);
    };
    config.maxThreads = 1;
    auto reference = solve();
    measure("ik_serial", count, [&](int) { solve(); });
    config.maxThreads = 4;
    measure("ik_batch", count, [&](int) { solve(); });
    config.maxThreads = FullBodyIKConfig{}.maxThreads;
    measure("ik_default", count, [&](int) { solve(); });
    auto result = solve();
    if (reference.motion.rootTranslationsFlat() !=
            result.motion.rootTranslationsFlat() ||
        reference.motion.localRotationsWxyzFlat() !=
            result.motion.localRotationsWxyzFlat() ||
        reference.iterations != result.iterations ||
        reference.bodyPositions != result.bodyPositions ||
        reference.finalErrors != result.finalErrors)
        throw std::runtime_error("IK batch differs from serial solve");
}

void playback(const SkeletonMotion& clip, int count, tbb::task_arena& arena) {
    std::vector<SkeletonState> states(count);
    std::vector<std::vector<Transform>> poses(count);
    auto sample = [&](int frame, int i) {
        clip.sampleInto(frame / 60.0 + 0.013 * i, states[i]);
    };
    auto fk = [&](int i) { states[i].computeGlobalTransformsInto(poses[i]); };
    measure("sample", count, [&](int f) {
        for (int i = 0; i < count; ++i)
            sample(f, i);
    });
    measure("fk", count, [&](int) {
        for (int i = 0; i < count; ++i)
            fk(i);
    });
    measure("play_serial", count, [&](int f) {
        for (int i = 0; i < count; ++i) {
            sample(f, i);
            fk(i);
        }
    });
    const auto expected = poses;
    measure("play_parallel", count, [&](int f) {
        arena.execute([&] {
            tbb::parallel_for(0, count, [&](int i) {
                sample(f, i);
                fk(i);
            });
        });
    });
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < clip.numJoints(); ++j) {
            const auto& a = expected[i][j];
            const auto& b = poses[i][j];
            if (a.translation != b.translation ||
                a.rotation.coeffs() != b.rotation.coeffs())
                throw std::runtime_error(
                    "Parallel FK differs from serial playback");
        }
}

// Keep GPU buffers and Prim access outside the timed CPU loop. Compare the
// renderer's stable gather with parallel tests followed by an ordered gather.
void cull(int count, tbb::task_arena& arena) {
    using namespace Geometry;
    AABB local{glm::vec3(-.01f), glm::vec3(.01f)};
    std::vector<glm::mat4> transforms(count, glm::mat4(1));
    std::vector<glm::vec4> colors(count);
    for (int i = 0; i < count; ++i) {
        transforms[i][3].x = ((i * 137) % 4096 - 2048) / 1024.f;
        colors[i] = glm::vec4(i, 1, 1, 1);
    }
    std::vector<AABB> bounds(count);
    auto update = [&](int i) {
        bounds[i] = transformAABB(local, transforms[i]);
    };
    measure("bounds", count, [&](int) {
        for (int i = 0; i < count; ++i)
            update(i);
    });
    std::vector<glm::mat4> visible;
    std::vector<glm::vec4> tint;
    std::vector<unsigned char> mask(count);
    visible.reserve(count);
    tint.reserve(count);
    auto run = [&](int frame, bool parallel) {
        glm::mat4 vp(1.f);
        vp[3].x = frame * .002f;
        auto camera = Frustum::fromViewProjection(vp);
        visible.clear();
        tint.clear();
        if (parallel) {
            arena.execute([&] {
                tbb::parallel_for(
                    tbb::blocked_range<int>(0, count, 512),
                    [&](const auto& range) {
                        for (int i = range.begin(); i < range.end(); ++i)
                            mask[i] = intersects(camera, bounds[i]);
                    });
            });
        }
        for (int i = 0; i < count; ++i) {
            if (parallel ? !mask[i] : !intersects(camera, bounds[i]))
                continue;
            visible.push_back(transforms[i]);
            tint.push_back(colors[i]);
        }
    };
    measure("cull_serial", count, [&](int f) { run(f, false); });
    auto expected = visible;
    auto expectedTint = tint;
    measure("cull_parallel", count, [&](int f) { run(f, true); });
    if (visible != expected || tint != expectedTint)
        throw std::runtime_error("Visibility or color order changed");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2)
        throw std::invalid_argument("Usage: frame_work_benchmark SMPL.bvh");
    auto motion = KE::Asset::BVHLoader::loadMotion(argv[1]);
    std::cout << "stage count first_us p50_us p95_us max_us\n";
    for (int n : {1, 4, 8, 32})
        edit(motion, n);
    tbb::task_arena arena(4);
    for (int n : {1, 16, 128})
        playback(motion, n, arena);
    for (int n : {256, 4096, 65536})
        cull(n, arena);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
