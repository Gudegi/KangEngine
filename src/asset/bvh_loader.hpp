#ifndef _BVH_LOADER_HPP_
#define _BVH_LOADER_HPP_

#include "animation/skeleton_motion.hpp"
#include "animation/skeleton_tree.hpp"
#include "asset/import_diagnostics.hpp"
#include "engine/core/tasks/background_tasks.hpp"

#include <functional>
#include <optional>
#include <string>

namespace KE {
namespace Asset {

struct BVHImportResult {
    Animation::SkeletonMotion motion;
    ImportDiagnostics diagnostics;
    int frameCount = 0;
    float frameTime = 0.0f;
    float frameRate = 0.0f;
};

class BVHLoader {
  public:
    BVHLoader() = delete;

    static std::unique_ptr<BackgroundTask<Animation::SkeletonTree>>
    loadSkeletonAsync(BackgroundTasks& tasks, std::string bvhPath,
                      float scale = 1.0f, bool hasArmatureJoint = false,
                      TaskOptions options = {});

    static std::unique_ptr<BackgroundTask<BVHImportResult>>
    parseAsync(BackgroundTasks& tasks, std::string bvhPath, float scale = 1.0f,
               bool hasArmatureJoint = false, TaskOptions options = {});

    static Animation::SkeletonTree loadSkeleton(const std::string& bvhPath,
                                                float scale = 1.0f,
                                                bool hasArmatureJoint = false);

    static Animation::SkeletonMotion loadMotion(const std::string& bvhPath,
                                                float scale = 1.0f,
                                                bool hasArmatureJoint = false);

    static std::unique_ptr<BackgroundTask<Animation::SkeletonMotion>>
    loadMotionAsync(BackgroundTasks& tasks, std::string bvhPath,
                    float scale = 1.0f, bool hasArmatureJoint = false,
                    TaskOptions options = {});

    // Runs on the calling thread. Cancellation returns no partial motion.
    static std::optional<Animation::SkeletonMotion>
    loadMotionCancellable(const std::string& bvhPath, float scale,
                          const std::function<bool()>& shouldCancel,
                          bool hasArmatureJoint = false);

    static BVHImportResult parse(const std::string& bvhPath,
                                 float scale = 1.0f,
                                 bool hasArmatureJoint = false);
};

} // namespace Asset
} // namespace KE

#endif
