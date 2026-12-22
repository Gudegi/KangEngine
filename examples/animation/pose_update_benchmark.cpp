// Isolated evaluation of a paused edit, a moving parent and a wrist constraint.
// Scene reads and cache updates stay on the owner thread.
#include "animation/full_body_ik.hpp"
#include "animation/skeleton_math.hpp"
#include "asset/bvh_loader.hpp"
#include "engine/scene/native/prim.hpp"
#include "geometry/bounds.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>

namespace {
using namespace KE;
using namespace KE::Animation;
using namespace KE::Scene;
constexpr int characterCount = 32;

struct Input {
    Prim* owner;
    double time;
    float wristShift = 0;
    // A source always precedes its follower in this fixed scene.
    int follow = -1;
};

struct Pose {
    double time = -1;
    float wristShift = 0;
    int follow = -1;
    std::vector<Transform> joints;
    glm::mat4 parent{1};
    std::vector<glm::mat4> world;
    Geometry::AABB bounds;
    bool visible = false;
    bool worldChanged = false;
};

struct Counts {
    int fk = 0, world = 0;
};

class Evaluation {
    const SkeletonMotion& clip;
    int wrist;
    std::vector<IKJointControl> chain;
    std::vector<Pose> poses;

    void solve(const Input& input, Pose& pose, const glm::mat4& parent) {
        SkeletonState state;
        clip.sampleInto(input.time, state);
        if (input.follow >= 0 || input.wristShift != 0) {
            Eigen::Vector3f goal;
            if (input.follow >= 0) {
                auto target = poses[input.follow].world[wrist][3];
                goal = fromGlm(glm::vec3(glm::inverse(parent) * target));
            } else {
                goal = state.computeGlobalPositions()[wrist];
                goal.x() += input.wristShift;
            }
            FullBodyIKConfig config;
            config.maxIterations = 60;
            config.poseDamping = 0.0001;
            config.lockRootTranslation = true;
            state =
                solveFullBodyIK(state, {goal}, {{wrist}}, chain, config).state;
        }
        state.computeGlobalTransformsInto(pose.joints);
        pose.time = input.time;
        pose.wristShift = input.wristShift;
        pose.follow = input.follow;
    }

  public:
    explicit Evaluation(const SkeletonMotion& motion)
        : clip(motion), wrist(clip.skeletonTree().index("left_wrist")),
          poses(characterCount) {
        const auto& tree = clip.skeletonTree();
        for (int j = tree.parentIndex(wrist); j >= 0; j = tree.parentIndex(j))
            chain.push_back(
                {j,
                 {Eigen::Vector3f::UnitX(), Eigen::Vector3f::UnitY(),
                  Eigen::Vector3f::UnitZ()}});
    }

    Counts update(const std::vector<Input>& inputs,
                  const Geometry::Frustum& camera, bool full) {
        Counts counts;
        for (int i = 0; i < characterCount; ++i) {
            auto& pose = poses[i];
            const auto& input = inputs[i];
            const auto parent = input.owner->computeWorldMatrix();
            const bool moved = pose.parent != parent;
            // A world-space target also depends on the follower's parent.
            const bool targetChanged =
                input.follow >= 0 &&
                (moved || poses[input.follow].worldChanged);
            const bool changed = full || pose.time != input.time ||
                                 pose.wristShift != input.wristShift ||
                                 pose.follow != input.follow || targetChanged;
            if (changed) {
                solve(input, pose, parent);
                ++counts.fk;
            }
            pose.worldChanged = changed || moved;
            if (pose.worldChanged) {
                ++counts.world;
                pose.parent = parent;
                pose.bounds = Geometry::AABB::empty();
                pose.world.resize(pose.joints.size());
                for (size_t j = 0; j < pose.joints.size(); ++j) {
                    pose.world[j] = parent * transformToMat4(pose.joints[j]);
                    pose.bounds.expand(glm::vec3(pose.world[j][3]));
                }
            }
            pose.visible = input.owner->isActiveInHierarchy() &&
                           input.owner->isVisibleInHierarchy() &&
                           Geometry::intersects(camera, pose.bounds);
        }
        return counts;
    }

    void compare(const Evaluation& reference) const {
        for (int i = 0; i < characterCount; ++i) {
            const auto& a = poses[i];
            const auto& b = reference.poses[i];
            if (a.world != b.world || a.visible != b.visible ||
                a.bounds.min != b.bounds.min || a.bounds.max != b.bounds.max)
                throw std::runtime_error(
                    "Stale world transform, bounds or visibility");
            for (size_t j = 0; j < a.joints.size(); ++j) {
                if (a.joints[j].translation != b.joints[j].translation ||
                    a.joints[j].rotation.coeffs() !=
                        b.joints[j].rotation.coeffs())
                    throw std::runtime_error("Stale pose");
            }
        }
    }
};

void run(const SkeletonMotion& motion) {
    Prim root("", PrimType::Root);
    Prim* group = root.addChild("group", PrimType::Xform);
    std::vector<Input> inputs;
    for (int i = 0; i < characterCount; ++i) {
        Prim* owner =
            (i == 0 ? group : &root)
                ->addChild("actor" + std::to_string(i), PrimType::Xform);
        owner->setLocalTranslation({i * .05f, 0, 0});
        inputs.push_back({owner, 0.013 * i});
    }
    Evaluation partial(motion), full(motion);
    auto camera = Geometry::Frustum::fromViewProjection(glm::mat4(1));
    auto check = [&](const char* name, int expectedFK, int expectedWorld) {
        auto counts = partial.update(inputs, camera, false);
        full.update(inputs, camera, true);
        partial.compare(full);
        if (counts.fk != expectedFK || counts.world != expectedWorld)
            throw std::runtime_error(std::string("Unexpected work for ") +
                                     name);
        std::cout << name << " fk=" << counts.fk << " world=" << counts.world
                  << '\n';
    };
    check("initial", characterCount, characterCount);
    inputs[0].wristShift = .03f;
    check("edit", 1, 1);
    glm::mat4 view(1);
    view[3].x = 5.f;
    camera = Geometry::Frustum::fromViewProjection(view);
    check("camera", 0, 0);
    camera = Geometry::Frustum::fromViewProjection(glm::mat4(1));
    group->setLocalTranslation({.04f, 0, 0});
    check("parent", 0, 1);
    inputs[2].follow = 0;
    check("attach", 1, 1);
    inputs[2].owner->setLocalTranslation({.13f, 0, 0});
    check("follower_parent", 1, 1);
    group->setLocalTranslation({.02f, 0, 0});
    check("source_parent", 1, 2);
    inputs[0].wristShift = .02f;
    check("propagate", 2, 2);
    inputs[2].follow = 1;
    check("replace", 1, 1);
    inputs[0].wristShift = .01f;
    check("old_source", 1, 1);
    inputs[1].wristShift = .01f;
    check("new_source", 2, 2);
    inputs[2].follow = -1;
    inputs[1].wristShift = 0;
    check("detach", 2, 2);
    group->setActive(false);
    inputs[1].owner->setVisible(false);
    check("visibility", 0, 0);
    group->setActive(true);
    inputs[1].owner->setVisible(true);
    for (auto& input : inputs)
        input.time += 1. / 60;
    check("playback", characterCount, characterCount);

    // Alternate order to distribute cache warming across both paths.
    using Clock = std::chrono::steady_clock;
    std::vector<double> samples[2];
    for (int i = 0; i < 400; ++i) {
        inputs[0].wristShift = .01f + .0002f * (i % 100);
        for (int j = 0; j < 2; ++j) {
            const int all = (i + j) % 2;
            auto start = Clock::now();
            (all ? full : partial).update(inputs, camera, all);
            samples[all].push_back(
                std::chrono::duration<double, std::micro>(Clock::now() - start)
                    .count());
        }
        partial.compare(full);
    }
    for (int all : {0, 1}) {
        auto& s = samples[all];
        std::sort(s.begin(), s.end());
        std::cout << (all ? "full" : "partial")
                  << " p50_us=" << (s[199] + s[200]) / 2 << " p95_us=" << s[379]
                  << " max_us=" << s.back() << '\n';
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2)
        throw std::invalid_argument("Usage: pose_update_benchmark SMPL.bvh");
    run(KE::Asset::BVHLoader::loadMotion(argv[1]));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
