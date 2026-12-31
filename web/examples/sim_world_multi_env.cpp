#include "common/physics.hpp"
#include "asset/rigid_desc.hpp"

namespace KE::Web {
namespace {
Physics::PhysicsMaterialDesc materialFrom(const YAML::Node& node) {
    const auto p = vec3(node);
    return {p.x, p.y, p.z};
}
} // namespace

class MultiEnv : public PhysicsExample {
  public:
    MultiEnv() {
        // The shared static collider survives actor resets.
        world().createStaticBox(vec3(cfg["halfExtents"]), vec3(cfg["position"]),
                                xyzw(cfg["rotation"]), true);
        const size_t count = cfg["positions"].size();
        if (!count || count > 65535)
            throw std::invalid_argument("Invalid gallery body count");
        highGroup.resize(count);
        for (const auto& id : cfg["highGroup"])
            highGroup.at(id.as<size_t>()) = true;
    }

    void setup(PhysicsActors& actors) override {
        elapsed = 0;
        switched = false;
        auto& common = material(actors, "/common");
        const auto r = vec3(cfg["halfExtents"]);
        auto* ramp = mesh(actors, "/terrain/inclined_box",
                          Geometry::createBox(2 * r.x, 2 * r.y, 2 * r.z),
                          common, rgba(cfg["rampColor"]));
        ramp->setLocalTranslation(vec3(cfg["position"]));
        ramp->setLocalRotation(xyzw(cfg["rotation"]));

        const auto size = vec3(cfg["size"]);
        const auto density = cfg["density"].as<float>();
        Asset::RigidDesc desc;
        auto& shape = desc.collisionGeoms.emplace_back();
        shape.type = Asset::CollisionGeomDesc::Type::Box;
        for (int j = 0; j < 3; ++j)
            shape.size[j] = size[j];

        const auto low = materialFrom(cfg["low"]);
        for (size_t i = 0; i < highGroup.size(); ++i) {
            auto* prim =
                mesh(actors, "/boxes/box_" + std::to_string(i),
                     Geometry::createBox(2 * size.x, 2 * size.y, 2 * size.z),
                     common, rgba(cfg["colors"][i]));
            // Group zero is the shared ramp. Each box has its own environment.
            auto* actor = world().createDynamicRigid(
                desc, vec3(cfg["positions"][i]), xyzw(cfg["rotations"][i]),
                density, i + 1);
            actors.boxes.push_back({prim, actor});
            world().setRigidCollisionMaterial(*actor, low);
            setVelocity(*actor, i);
        }
    }

    void afterStep(PhysicsActors& actors) override {
        if (switched || actors.steps % substeps)
            return;
        elapsed += substeps / stepHz();
        if (elapsed >= switchTime) {
            for (size_t i = 0; i < actors.boxes.size(); ++i)
                if (highGroup[i])
                    world().setRigidCollisionMaterial(*actors.boxes[i].actor,
                                                      highMaterial);
            switched = true;
        }
    }

    void publish(const PhysicsActors& actors) const override {
        float speed[2]{};
        unsigned counts[2]{};
        for (size_t i = 0; i < actors.boxes.size(); ++i) {
            const int group = highGroup[i];
            speed[group] += actors.boxes[i].actor->getLinearVelocity().x;
            ++counts[group];
        }
        EM_ASM(
            {
                viewer.physics.low = $0;
                viewer.physics.high = $1;
                viewer.physics.switched = !!$2;
            },
            speed[0] / std::max(1u, counts[0]),
            speed[1] / std::max(1u, counts[1]), switched);
    }

  private:
    std::vector<bool> highGroup;
    const Physics::PhysicsMaterialDesc highMaterial = materialFrom(cfg["high"]);
    const double switchTime = cfg["switchTime"].as<double>();
    double elapsed = 0;
    bool switched = false;
};

extern "C" EMSCRIPTEN_KEEPALIVE int viewer_multi_start() {
    return openPhysicsExample<MultiEnv>();
}

} // namespace KE::Web
