///
/// SkeletalVisualBridge — SkeletonState to renderer-backed line/point
/// visualizer.
///
/// Unlike ArticulationVisualBridge, this does not author a body hierarchy for
/// simulation. It owns lightweight render handles for visualizing BVH/FBX
/// skeleton motion.
///

#ifndef _SKELETAL_VISUAL_BRIDGE_HPP_
#define _SKELETAL_VISUAL_BRIDGE_HPP_

#include "animation/skeleton_motion.hpp"
#include "animation/skeleton_state.hpp"
#include "engine/graphics/material/colors.hpp"
#include "engine/graphics/renderer/rasterizer.hpp"
#include <glm/vec4.hpp>
#include <optional>
#include <string>

namespace KE {

class Material;

class App;

namespace Bridge {

inline glm::vec4 skeletonVisualColor(ColorType type, float alpha = 1.0f) {
    const Color& color = ColorLibrary::get(type);
    return glm::vec4(color.r, color.g, color.b, alpha);
}

struct SkeletalVisualConfig {
    glm::vec4 boneColor = skeletonVisualColor(ColorType::PASTEL_SKY);
    glm::vec4 jointColor = skeletonVisualColor(ColorType::PASTEL_CORAL);
    float boneRadius = 0.006f;
    float jointRadius = 0.025f;
    int segments = 8;
    bool visible = true;
    bool showJoints = true;
    // ExternalBuffer poses bypass the preview parent and its unit conversion.
    float displayScale = 1.0f;
};

class SkeletalVisualBridge {
  public:
    SkeletalVisualBridge() = default;

    static SkeletalVisualBridge define(App* app, Material* material,
                                       const std::string& basePath,
                                       const Animation::SkeletonState& state,
                                       const SkeletalVisualConfig& config = {});

    static SkeletalVisualBridge define(App* app, Material* material,
                                       const std::string& basePath,
                                       const Animation::SkeletonMotion& motion,
                                       double time, bool loop = true,
                                       const SkeletalVisualConfig& config = {});

    void applyState(const Animation::SkeletonState& state);
    void applyMotion(const Animation::SkeletonMotion& motion, double time,
                     bool loop = true);
    void setVisible(bool visible);
    void setShowJoints(bool showJoints);
    void setPickable(bool pickable);
    void setBonePickable(bool pickable);
    void setJointPickable(bool pickable);
    bool remove();
    const SkeletalVisualConfig& config() const { return _config; }

    RenderableHandle boneHandle() const { return _boneHandle; }
    RenderableHandle jointHandle() const { return _jointHandle; }

  private:
    App* _app = nullptr;                // non-owning
    Material* _material = nullptr;      // non-owning
    std::string _basePath;
    SkeletalVisualConfig _config;
    std::optional<Animation::SkeletonState> _lastState;
    RenderableHandle _boneHandle = InvalidHandle;
    RenderableHandle _jointHandle = InvalidHandle;
};

} // namespace Bridge
} // namespace KE

#endif
