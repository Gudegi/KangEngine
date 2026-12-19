#pragma once

// Bake local motion keys and mesh palettes for scene playback and export.
#include "engine/scene/io/scene_document.hpp"

namespace KE {
namespace Animation {
class SkeletonMotion;
}
namespace Bridge {
struct SkeletalVisualConfig;

Scene::SceneSkeleton bakeSkeleton(const Animation::SkeletonMotion& motion,
                                  int endFrame, bool loop);

void bindMotionSkin(Scene::SceneSkeleton& skeleton, Scene::SceneSkin& skin,
                    std::vector<bool>& bound);

Scene::SkinnedMeshData skeletonMarkers(const Scene::SceneSkeleton& skeleton,
                                       const SkeletalVisualConfig& config,
                                       bool joints);
} // namespace Bridge
} // namespace KE
