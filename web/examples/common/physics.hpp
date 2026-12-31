#pragma once

#include "gallery.hpp"
#include "physics_runtime.hpp"
#include "physics_actors.hpp"
#include "engine/scene/types/camera.hpp"
#include "geometry/primitive_mesh.hpp"
#include <emscripten.h>

namespace KE::Web {

class PhysicsExample : public PhysicsRuntime {
  protected:
    PhysicsExample()
        : PhysicsRuntime(PhysicsConfig::zUp(), gallery()["hz"].as<double>()) {
        if (!substeps)
            throw std::invalid_argument("Expected positive physics substeps");
    }

    const YAML::Node& cfg = gallery();
    const unsigned substeps = cfg["substeps"].as<unsigned>();

    ColorMaterial& material(PhysicsActors& actors, const std::string& path,
                            ColorStyle style = ColorStyle::Untextured) {
        auto owner = std::make_unique<ColorMaterial>(style);
        auto& result = *owner;
        actors.assets.document->materials.push_back(std::move(owner));
        actors.assets.resources.registerMaterial(path, &result);
        return result;
    }

    Scene::Prim* mesh(PhysicsActors& actors, const std::string& path,
                      Scene::MeshData data, ColorMaterial& material,
                      glm::vec4 color = glm::vec4(1)) {
        auto& assets = actors.assets;
        auto* prim = assets.scene.definePrim(path, Scene::PrimType::Mesh);
        prim->setMeshData(std::make_shared<Scene::MeshData>(std::move(data)));
        assets.bindColor(*prim, material);
        prim->setDisplayColorAlpha(color);
        return prim;
    }

    void addGround(PhysicsActors& actors) {
        auto& ground =
            material(actors, "/checkerboard", ColorStyle::Checkerboard);
        mesh(actors, "/ground",
             Geometry::createPlane(cfg["ground"].as<float>(), UpAxis::Z),
             ground);
    }

    void setVelocity(physx::PxRigidDynamic& actor, size_t i) {
        actor.setLinearVelocity(toPxVec3(vec3(cfg["velocities"][i])));
        actor.setAngularVelocity(toPxVec3(vec3(cfg["angular"][i])));
    }
};

template <typename T> int openPhysicsExample() {
    return openPhysics([](Camera& camera) -> std::unique_ptr<PhysicsRuntime> {
        const auto& cfg = gallery();
        camera.init(vec3(cfg["eye"]), vec3(cfg["target"]), UpAxis::Z);
        return std::make_unique<T>();
    });
}

} // namespace KE::Web
