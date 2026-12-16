#pragma once

// Keep the loaded scene and its non-owning material bindings alive together.
#include "engine/graphics/material/material.hpp"
#include "engine/scene/native/native_scene.hpp"
#include "engine/scene/scene_resource_manager.hpp"
#include "utils/types.hpp"
#include <map>

namespace KE::Scene {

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
};

struct SceneTimeline {
    using Track = std::map<int, TransformKey>;
    static constexpr int fps = 60;
    static constexpr int lastFrame = 35999;
    int frame = 0, endFrame = 240;
    bool loop = true;
    float speed = 1;
    std::map<std::string, Track> tracks;
};

struct SceneEditorState {
    std::optional<SceneViewport> viewport;
    std::optional<SceneTimeline> timeline;
};

struct SceneDocument {
    UpAxis upAxis = UpAxis::Y;
    double metersPerUnit = 1.0;
    SceneEditorState editor;
    std::vector<std::unique_ptr<Material>> materials;
    NativeScene scene;
    SceneResourceManager resources{&scene};
};

} // namespace KE::Scene
