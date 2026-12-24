#include "skeletal_visual_bridge.hpp"
#include "animation/skeleton_math.hpp"
#include "engine/core/app/app.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/scene_render_system.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/debug_draw.hpp"
#include "engine/scene/native/prim.hpp"

#include <algorithm>
#include <glm/gtc/matrix_transform.hpp>
#include <vector>

namespace KE {
namespace Bridge {

static std::vector<glm::vec4> repeatedColor(size_t count, glm::vec4 color) {
    return std::vector<glm::vec4>(count, color);
}

static std::vector<glm::mat4>
jointTransforms(const std::vector<glm::vec3>& positions, float radius) {
    std::vector<glm::mat4> transforms;
    transforms.reserve(positions.size());
    const glm::vec3 scale(std::max(radius, 1e-5f));
    for (const glm::vec3& p : positions) {
        transforms.push_back(glm::translate(glm::mat4(1.0f), p) *
                             glm::scale(glm::mat4(1.0f), scale));
    }
    return transforms;
}

SkeletalVisualBridge SkeletalVisualBridge::define(
    App* app, Material* material, const std::string& basePath,
    const Animation::SkeletonState& state, const SkeletalVisualConfig& config) {
    SkeletalVisualBridge bridge;
    bridge._app = app;
    bridge._material = material;
    bridge._basePath = basePath;
    bridge._config = config;
    bridge.applyState(state);
    return bridge;
}

SkeletalVisualBridge SkeletalVisualBridge::define(
    App* app, Material* material, const std::string& basePath,
    const Animation::SkeletonMotion& motion, double time, bool loop,
    const SkeletalVisualConfig& config) {
    return define(app, material, basePath, motion.sample(time, loop), config);
}

void SkeletalVisualBridge::applyState(const Animation::SkeletonState& state) {
    _lastState = state;
    if (!_app || !_material)
        return;

    const float scale = _config.displayScale;
    const auto bones = Animation::boneLines(state);
    const std::vector<glm::vec4> boneColors =
        repeatedColor(bones.starts.size(), _config.boneColor);

    if (_boneHandle == InvalidHandle) {
        _boneHandle = Scene::DebugDraw::logLines(
            _app, _material, _basePath + "/bones", bones.starts, bones.ends,
            boneColors, _config.boneRadius, _config.segments, scale);
        _app->setRenderableCastsShadow(_boneHandle, false);
        if (auto* prim = _app->getScene()->getPrimAtPath(_basePath + "/bones"))
            prim->setVisible(_config.visible);
    } else {
        Scene::DebugDraw::updateLines(_app, _boneHandle, bones.starts,
                                      bones.ends, boneColors, scale);
    }

    if (_config.showJoints || _jointHandle != InvalidHandle) {
        auto joints = Animation::jointPositions(state);
        if (scale != 1.f) {
            for (auto& point : joints)
                point *= scale;
        }
        const std::vector<glm::vec4> jointColors =
            repeatedColor(joints.size(), _config.jointColor);

        if (_jointHandle == InvalidHandle) {
            auto* prim = _app->getScene()->definePrim(
                _basePath + "/joints", Scene::PrimType::Mesh);
            prim->setMeshData(std::make_shared<Scene::MeshData>(
                Scene::Prim::createSphereData(1.0f, 16, 8)));
            auto& system = _app->getSceneRenderSystem();
            auto component = system.addRenderable(
                *prim, _material, TransformSource::ExternalBuffer);
            component->setCastsShadow(false);
            _jointHandle = system.handle(*component);
            prim->setVisible(_config.visible && _config.showJoints);
        }

        if (_jointHandle != InvalidHandle) {
            _app->updateRenderableTransforms(
                _jointHandle, jointTransforms(joints, _config.jointRadius * scale),
                &jointColors);
        }
    }
}

void SkeletalVisualBridge::applyMotion(const Animation::SkeletonMotion& motion,
                                       double time, bool loop) {
    applyState(motion.sample(time, loop));
}

void SkeletalVisualBridge::setVisible(bool visible) {
    if (_config.visible == visible)
        return;
    _config.visible = visible;
    if (!_app)
        return;
    if (auto* prim = _app->getScene()->getPrimAtPath(_basePath + "/bones"))
        prim->setVisible(visible);
    if (auto* prim = _app->getScene()->getPrimAtPath(_basePath + "/joints"))
        prim->setVisible(visible && _config.showJoints);
}

void SkeletalVisualBridge::setShowJoints(bool showJoints) {
    if (_config.showJoints == showJoints)
        return;
    _config.showJoints = showJoints;
    if (showJoints && _jointHandle == InvalidHandle && _lastState)
        applyState(*_lastState);
    if (!_app)
        return;
    if (auto* prim = _app->getScene()->getPrimAtPath(_basePath + "/joints"))
        prim->setVisible(_config.visible && showJoints);
}

void SkeletalVisualBridge::setPickable(bool pickable) {
    setBonePickable(pickable);
    setJointPickable(pickable);
}

void SkeletalVisualBridge::setBonePickable(bool pickable) {
    if (!_app)
        return;
    Scene::Prim* prim = _app->getScene()->getPrimAtPath(_basePath + "/bones");
    if (!prim)
        return;
    auto selection = prim->getSelectionComponent();
    if (!selection)
        selection = prim->addSelectionComponent();
    selection->setPickable(pickable);
}

void SkeletalVisualBridge::setJointPickable(bool pickable) {
    if (!_app)
        return;
    Scene::Prim* prim = _app->getScene()->getPrimAtPath(_basePath + "/joints");
    if (!prim)
        return;
    auto selection = prim->getSelectionComponent();
    if (!selection)
        selection = prim->addSelectionComponent();
    selection->setPickable(pickable);
}

bool SkeletalVisualBridge::remove() {
    if (!_app || _basePath.empty())
        return false;
    const bool removed = _app->removePrim(_basePath);
    _boneHandle = InvalidHandle;
    _jointHandle = InvalidHandle;
    _lastState.reset();
    _app = nullptr;
    return removed;
}

} // namespace Bridge
} // namespace KE
