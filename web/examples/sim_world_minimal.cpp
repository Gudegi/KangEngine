#include "common/physics.hpp"

namespace KE::Web {

class MinimalWorld : public PhysicsExample {
  public:
    MinimalWorld() { world().addDefaultGround(); }

    void setup(PhysicsActors& actors) override {
        auto& common = material(actors, "/common");
        addGround(actors);
        const float radius = vec3(cfg["size"]).x;
        auto* ball =
            mesh(actors, "/ball", Geometry::createSphere(radius, 32, 16),
                 common, rgba(cfg["color"]));
        auto* actor = world().createDynamicSphere(
            radius, vec3(cfg["positions"][0]), xyzw(cfg["rotations"][0]),
            cfg["density"].as<float>());
        actors.boxes.push_back({ball, actor});
        setVelocity(*actor, 0);
    }
};

extern "C" EMSCRIPTEN_KEEPALIVE int viewer_drop_start() {
    return openPhysicsExample<MinimalWorld>();
}

} // namespace KE::Web
