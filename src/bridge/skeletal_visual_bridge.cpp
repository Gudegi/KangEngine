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

static RenderableHandle createBatch(App& app, Material* material,
                                    const std::string& path, Scene::MeshData mesh,
                                    bool visible) {
    auto* prim = app.getScene()->definePrim(path, Scene::PrimType::Mesh);
    prim->setMeshData(std::make_shared<Scene::MeshData>(std::move(mesh)));
    auto& system = app.getSceneRenderSystem();
    auto component = system.addRenderable(*prim, material, TransformSource::ExternalBuffer);
    if (!component)
        return InvalidHandle;
    component->setCastsShadow(false);
    prim->setVisible(visible);
    return system.handle(*component);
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
    if (!_app || !_material)
        return;

    // Share one FK pass between bone instances and joint markers.
    state.computeGlobalTransformsInto(_global);
    const auto& tree = state.skeletonTree();
    const float scale = _config.displayScale;
    const auto basis = glm::scale(glm::mat4(1.f), glm::vec3(scale));
    _transforms.clear();
    _transforms.reserve(_global.size());
    for (int i = 0; i < tree.numJoints(); ++i) {
        const int parent = tree.parentIndex(i);
        if (parent < 0)
            continue;
        glm::mat4 transform;
        if (Scene::DebugDraw::makeLineTransform(
                Animation::toGlm(_global[parent].translation),
                Animation::toGlm(_global[i].translation), transform))
            _transforms.push_back(scale == 1.f ? transform : basis * transform);
    }

    if (_boneHandle == InvalidHandle && !_transforms.empty()) {
        auto mesh = Scene::Prim::createCapsuleData(
            std::max(_config.boneRadius, 1e-5f), 1.f, UpAxis::Y, _config.segments);
        _boneHandle = createBatch(*_app, _material, _basePath + "/bones",
                                  std::move(mesh), _config.visible);
    }
    upload(_boneHandle, _boneColors, _config.boneColor);
    if (_config.showJoints || _jointHandle != InvalidHandle)
        updateJoints();
}

void SkeletalVisualBridge::updateJoints() {
    if (_jointHandle == InvalidHandle) {
        _jointHandle = createBatch(*_app, _material, _basePath + "/joints",
                                   Scene::Prim::createSphereData(1.f, 16, 8),
                                   _config.visible && _config.showJoints);
    }

    const float scale = _config.displayScale;
    const float radius = std::max(_config.jointRadius * scale, 1e-5f);
    const auto sphere = glm::scale(glm::mat4(1.f), glm::vec3(radius));
    _transforms.clear();
    for (const auto& joint : _global) {
        auto& transform = _transforms.emplace_back(sphere);
        transform[3] = glm::vec4(Animation::toGlm(joint.translation) * scale, 1.f);
    }
    upload(_jointHandle, _jointColors, _config.jointColor);
}

void SkeletalVisualBridge::upload(RenderableHandle handle,
                                  std::vector<glm::vec4>& colors, glm::vec4 color) {
    if (handle == InvalidHandle)
        return;
    // Zero-length bones are skipped, so the instance count can change.
    const bool resized = colors.size() != _transforms.size();
    if (resized) {
        color.a *= _previewOpacity;
        colors.assign(_transforms.size(), color);
    }
    _app->updateRenderableTransforms(handle, _transforms, resized ? &colors : nullptr);
}

void SkeletalVisualBridge::applyMotion(const Animation::SkeletonMotion& motion,
                                       double time, bool loop) {
    if (_sample.skeletonTreePtr() != motion.skeletonTreePtr())
        _sample = {};
    motion.sampleInto(time, _sample, loop);
    applyState(_sample);
}

void SkeletalVisualBridge::setPreviewOpacity(float opacity) {
    if (_previewOpacity == opacity)
        return;
    _previewOpacity = opacity;
    const auto recolor = [&](RenderableHandle handle, std::vector<glm::vec4>& colors,
                             glm::vec4 color) {
        if (handle == InvalidHandle || colors.empty())
            return;
        color.a *= opacity;
        std::fill(colors.begin(), colors.end(), color);
        _app->setRenderableColors(handle, colors);
    };
    recolor(_boneHandle, _boneColors, _config.boneColor);
    recolor(_jointHandle, _jointColors, _config.jointColor);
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
    if (!_app)
        return;
    if (showJoints && _jointHandle == InvalidHandle && !_global.empty())
        updateJoints();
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
    _sample = {};
    _global.clear();
    _transforms.clear();
    _boneColors.clear();
    _jointColors.clear();
    _app = nullptr;
    return removed;
}

} // namespace Bridge
} // namespace KE
