#pragma once

// Keep the loaded scene and its non-owning material bindings alive together.
#include "engine/graphics/material/material.hpp"
#include "engine/scene/native/native_scene.hpp"
#include "engine/scene/render/render_light_data.hpp"
#include "engine/scene/scene_resource_manager.hpp"
#include "utils/types.hpp"
#include <glm/gtc/matrix_transform.hpp>
#include <map>
#include <set>

namespace KE::Scene {

#ifdef KANGENGINE_USE_USD
namespace USDSceneIO {
struct LinkedStage;
}
#endif

struct SceneViewport {
    glm::vec3 position, target;
    float scale = 1;
    float verticalFovDegrees = 45;
    float nearPlane = 0.01f * scale;
    float farPlane = 100.f * scale;
};

struct TransformKey {
    glm::vec3 translation, scale;
    glm::quat rotation;

    glm::mat4 matrix() const {
        return glm::translate(glm::mat4(1), translation) *
               glm::mat4_cast(rotation) * glm::scale(glm::mat4(1), scale);
    }
};

struct SceneTimeline {
    using Track = std::map<int, TransformKey>;
    static constexpr int fps = 60;
    static constexpr int lastFrame = 35999;
    int frame = 0, endFrame = 240;
    bool loop = true;
    float speed = 1;
    std::map<std::string, Track> tracks;

    static TransformKey sample(const Track& keys, int frame) {
        const auto next = keys.upper_bound(frame);
        if (next == keys.begin())
            return next->second;
        const auto prev = std::prev(next);
        if (next == keys.end() || prev->first == frame)
            return prev->second;
        const float t =
            float(frame - prev->first) / (next->first - prev->first);
        const auto& a = prev->second;
        const auto& b = next->second;
        return {glm::mix(a.translation, b.translation, t),
                glm::mix(a.scale, b.scale, t),
                glm::slerp(a.rotation, b.rotation, t)};
    }

    static void apply(Prim& prim, const Track& keys, int frame) {
        const auto local = sample(keys, frame).matrix();
        if (prim.computeLocalMatrix() != local)
            prim.setLocalMatrix(local);
    }
};

// Bind transforms are in skeleton space. Rest and animated poses are local.
struct SceneJoint {
    std::string name;
    int parent = -1;
    glm::mat4 bind{1}, rest{1};
    SceneTimeline::Track keys;
};

struct SceneSkeleton {
    std::vector<SceneJoint> joints;
    std::vector<glm::mat4> inverseBind, pose;
};

struct SceneSkin {
    std::string skeleton;
    glm::mat4 geometryBind{1};
    std::shared_ptr<SkinnedMeshData> source;
    std::vector<glm::mat4> palette;

    // Runtime surfaces index a mesh-local palette. Files index the skeleton.
    std::vector<glm::ivec4> remappedIndices;
    const std::vector<glm::ivec4>& jointIndices() const {
        return remappedIndices.empty() ? source->boneIndices : remappedIndices;
    }
};

// Render-only lights have no prim, resource handle or serialization lifetime.
struct ViewportLighting {
    bool automatic = false;
    RenderLightData preview;
};

struct SceneEditorState {
    std::optional<SceneViewport> viewport;
    std::optional<ViewportLighting> lighting;
    std::optional<SceneTimeline> timeline;
    std::set<std::string> skeletonRoots;
    std::map<std::string, SceneSkeleton> skeletons;
    std::map<std::string, SceneSkin> skins;
    // Session-owned visuals are inspectable but never part of an authored file.
    std::string previewRoot;
    bool isPreview(const std::string& path) const {
        const auto n = previewRoot.size();
        return n && path.compare(0, n, previewRoot) == 0 &&
               (path.size() == n || path[n] == '/');
    }
};

struct SceneDocument {
#ifdef KANGENGINE_USE_USD
    // Only linked editor documents retain USD composition after import.
    std::shared_ptr<USDSceneIO::LinkedStage> usd;
#endif
    UpAxis upAxis = UpAxis::Y;
    double metersPerUnit = 1.0;
    SceneEditorState editor;
    std::vector<std::unique_ptr<Material>> materials;
    NativeScene scene;
    SceneResourceManager resources{&scene};
};

} // namespace KE::Scene
