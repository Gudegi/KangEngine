#pragma once

#include "asset_input.hpp"
#ifdef KANGENGINE_USE_PHYSX
#include "engine/core/app/scene_physics_preview.hpp"
#endif

namespace KE::Web {

// Exists only for standalone authored scenes. Actors, recordings and streamed
// batches retain their own transform and resource ownership.
class SceneEditor {
  public:
    using Pose = Scene::TransformKey;
    using Track = Scene::SceneTimeline::Track;
    using Orbit = Scene::SceneViewport;

    static constexpr int lastFrame = Scene::SceneTimeline::lastFrame;
    static constexpr int fps = Scene::SceneTimeline::fps;
    static constexpr int maxDepth = 16;
    static constexpr size_t maxItems = 200;
    AssetScene assets;
#ifdef KANGENGINE_USE_PHYSX
    Scene::ScenePhysicsPreview physics;
#endif
    bool simulating() const {
#ifdef KANGENGINE_USE_PHYSX
        return physics.active();
#else
        return false;
#endif
    }
    bool dirty = true;

    SceneEditor();
    explicit SceneEditor(std::unique_ptr<Scene::SceneDocument> document);

    std::string save(const Orbit& orbit) const;
    static std::unique_ptr<SceneEditor> load(const uint8_t* data, size_t size,
                                             Orbit& orbit,
                                             const std::string& directory);
    void frameCamera(glm::vec3 target, float scale);
    int frame = 0, endFrame = 240;
    bool playing = false, loop = true;
    float speed = 1;
    bool key(Scene::Prim& prim);
    void eraseKey(Scene::Prim& prim);
    const Track* track(Scene::Prim* prim) const;
    void seek(int index);
    bool tick(double seconds);

    void demo();
    Scene::Prim* find(const std::string& path);
    Scene::Prim* create(const std::string& kind, const glm::vec3& center,
                        const glm::mat4& cameraWorld);
    bool remove(const std::string& path);
    bool move(const std::string& path, const std::string& parent);
    Scene::Prim& edit(Scene::Prim& prim);
    void material(Scene::Prim& prim, const Scene::RenderMaterialData& values);
    void reset();

    static glm::vec4 emission(Scene::Prim& prim);
    static void setEmission(Scene::Prim& prim, glm::vec4 value);
    static glm::vec3 projection(Scene::Prim& prim);

  private:
    struct Original {
        glm::mat4 local;
        bool visible;
        bool doubleSided = false, castsShadow = true;
        glm::vec4 light{};
        glm::vec3 camera{};
    };
    std::map<Scene::Prim*, Original> _original;
    std::map<Scene::Prim*, Track> _tracks;
    double _fraction = 0;
    std::map<PBRMaterial*, Scene::RenderMaterialData> _materials;
    std::map<std::string, std::shared_ptr<Scene::MeshData>> _shapes;
    unsigned _next = 1;
};

} // namespace KE::Web
