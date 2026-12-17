#pragma once

#include "engine/scene/native/prim.hpp"

namespace KE {

// Authored bodies only. Runtime inspectors own their own visibility and data.
class SceneColliders {
  public:
    bool showStatic = false;
    bool showDynamic = false;
    bool showSelected = false;

    const std::vector<Scene::Prim*>& bodies(Scene::Prim& root) {
        // Poses and static/dynamic edits do not change membership.
        if (_version != root.structureVersion() ||
            _root.lock() != root.getTransformComponent()) {
            _bodies.clear();
            collect(root);
            _root = root.getTransformComponent();
            _version = root.structureVersion();
        }
        return _bodies;
    }

  private:
    void collect(Scene::Prim& prim) {
        if (prim.hasRigidBodyComponent())
            _bodies.push_back(&prim);
        prim.forEachChild([this](Scene::Prim& child) { collect(child); });
    }

    std::weak_ptr<Scene::TransformComponent> _root;
    uint64_t _version = 0;
    std::vector<Scene::Prim*> _bodies;
};

} // namespace KE
