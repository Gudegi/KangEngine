// Exercise the same CPU world without a renderer on Native and wasm32.
#include "physics/physics.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>

int main() {
    KE::PhysicsConfig config;
    config.cpuDispatcherThreads = 0;
    config.enableGPU = false;
    for (int run = 0; run < 2; ++run) {
        KE::PhysicsWorld world(config);
        world.addDefaultGround();
        auto* box = world.createDynamicBox(glm::vec3(0.5f), {0, 3, 0});
        float drop = 0, rest = 0, peak = 0;
        for (int i = 0; i < 600; ++i) {
            if (i == 300)
                box->addForce({0, 4, 0}, physx::PxForceMode::eIMPULSE);
            world.step();
            const auto pose = box->getGlobalPose();
            if (!pose.isValid() || !box->getLinearVelocity().isFinite() ||
                !box->getAngularVelocity().isFinite())
                throw std::runtime_error("Non-finite box state");
            if (i == 29)
                drop = pose.p.y;
            if (i == 299)
                rest = pose.p.y;
            if (i >= 300 && pose.p.y > peak)
                peak = pose.p.y;
        }
        const float end = box->getGlobalPose().p.y;
        std::printf(
            "world=%d steps=600 drop=%.5f rest=%.5f peak=%.5f end=%.5f\n", run,
            drop, rest, peak, end);
        if (drop < 1 || drop > 2.5f || std::abs(rest - 0.5f) > 0.02f ||
            peak < 1 || std::abs(end - 0.5f) > 0.02f)
            throw std::runtime_error("Fall, impact or impulse response failed");
    }
    std::puts("PASS: PhysX CPU world recreated");
}
