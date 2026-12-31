#include "common/physics.hpp"
#include "asset/mjcf_loader.hpp"
#include <algorithm>
#include <cmath>

namespace KE::Web {

class DofControl : public PhysicsExample {
  public:
    DofControl() {
        world().addDefaultGround();
        for (const auto& wave : cfg["waves"])
            waves.emplace_back(wave[0].as<double>(), wave[1].as<double>(),
                               wave[2].as<double>());
    }

    void setup(PhysicsActors& actors) override {
        if (!actors.model)
            actors.prepareRobot(Asset::MJCFLoader::load(
                "/g1/g1_29dof.xml", 1, cfg["order"].as<std::string>(),
                Utils::CoordinateSystem::ZUpXForward));
        addGround(actors);
        auto visual = actors.addRobot(world(), true);
        const auto p = vec3(cfg["root"]);
        const auto q = xyzw(cfg["rotation"]);
        actors.robot.resetRoot(physx::PxTransform(
            physx::PxVec3(p.x, p.y, p.z), physx::PxQuat(q.x, q.y, q.z, q.w)));
        if (!cfg["color"].IsNull())
            for (auto* prim : visual.renderPrims())
                prim->setDisplayColorAlpha(rgba(cfg["color"]));
        actors.kp = cfg["kp"].as<float>();
        actors.kd = cfg["kd"].as<float>();
        animate = cfg["animate"].as<bool>();
        if (actors.names != cfg["names"].as<std::vector<std::string>>() ||
            waves.size() != actors.targets.size())
            throw std::invalid_argument("G1 DOF order differs from Python");
        for (size_t i = 0; i < actors.targets.size(); ++i) {
            actors.targets[i] = cfg["targets"][i].as<float>();
            const auto limit = cfg["limits"][i];
            actors.limits[i] = {limit[0].as<float>(), limit[1].as<float>()};
        }
        actors.robot.setDofState(actors.targets,
                                 std::vector<float>(actors.targets.size()));
        actors.robot.setDriveTargets(actors.targets, actors.kp, actors.kd);
    }

    bool setDriveTarget(const std::string& name, float value) override {
        if (!PhysicsRuntime::setDriveTarget(name, value))
            return false;
        animate = false;
        return true;
    }

    void beforeStep(PhysicsActors& actors) override {
        if (!animate || actors.steps % substeps)
            return;
        const double time = (actors.steps + substeps) / stepHz();
        for (size_t i = 0; i < actors.targets.size(); ++i) {
            const auto [lo, hi] = actors.limits[i];
            const auto wave = waves[i];
            const auto value =
                wave.x + wave.y * std::sin(time * driveSpeed + wave.z);
            actors.targets[i] = std::clamp(float(value), lo, hi);
        }
        actors.driveChanged = true;
    }

    bool animate = false;

  private:
    std::vector<glm::dvec3> waves;
    const double driveSpeed = cfg["speed"].as<double>();
};

extern "C" EMSCRIPTEN_KEEPALIVE int viewer_robot_start() {
    return openPhysicsExample<DofControl>();
}

extern "C" EMSCRIPTEN_KEEPALIVE void viewer_animate(int enabled) {
    if (auto* control = dynamic_cast<DofControl*>(activePhysics()))
        control->animate = enabled;
}

} // namespace KE::Web
