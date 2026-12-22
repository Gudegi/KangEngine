#pragma once

#include "engine/core/tasks/task_types.hpp"
#include "engine/core/tasks/texture_batch.hpp"
#include "engine/graphics/renderer/renderer_types.hpp"
#include <chrono>
#include <optional>
#include <variant>

namespace KE {
class App;
namespace Bridge {
class SkinVisualBridge;
}

namespace Asset {

struct ObjMeshInfo;
struct ObjSource {
    std::string objPath;
    TransformSource transformSource = TransformSource::SceneGraph;
    bool doubleSided = false;
};

struct ObjImportView {
    Scene::Prim* root = nullptr;
    // Subset order follows info->subsets, independent of scene sorting.
    std::vector<Scene::Prim*> views;
    std::shared_ptr<ObjMeshInfo> info;
};

struct FBXCharacterSource {
    std::string fbxPath;
    // Empty selects the same file for motion and skin.
    std::string bindFbxPath;
    int clipIndex = -1;
    float fps = -1.f;
};

// Import geometry into a new subtree. Drive and destroy on the App
// thread. The App and task session must outlive the request.
class SceneImport {
  public:
    using Source = std::variant<std::string, FBXCharacterSource, ObjSource>;
    SceneImport(App& app, BackgroundTasks& tasks, std::string path,
                Source source, std::optional<float> scale = {},
                TaskOptions options = {});
    ~SceneImport();
    SceneImport(const SceneImport&) = delete;
    SceneImport& operator=(const SceneImport&) = delete;

    // Bindings retain their own App texture objects. The native default uses
    // App::loadTexture. Both paths share the same decoder and upload budget.
    struct TextureCache {
        virtual ~TextureCache() = default;
        virtual Backend::Texture* find(const TextureBatch::Key& key) = 0;
        virtual void publish(TextureBatch::Textures files) = 0;
    };

    // Advance once per frame. True means terminal. Errors throw on delivery.
    bool advance(TextureCache* cache = nullptr);
    void cancel();
    TaskStatus status() const;
    TaskProgress progress() const;
    // Transfer the playback controller once after a character import succeeds.
    std::unique_ptr<Bridge::SkinVisualBridge> takeCharacter();
    std::shared_ptr<ObjImportView> objResult() const;

  private:
    friend class AssetManager;
    // Manual requests get their own budget. The App passes one across all
    // managed requests and rotates the first consumer each frame.
    struct FrameBudget {
        static constexpr size_t MaxMeshes = 12;
        size_t bytes = TextureBatch::DefaultBytesPerFrame;
        size_t meshes = MaxMeshes;
        std::chrono::steady_clock::duration registration =
            std::chrono::milliseconds(3);
    };
    struct Deferred {};
    SceneImport(Deferred, App& app, BackgroundTasks& tasks, std::string path,
                Source source, std::optional<float> scale, TaskOptions options);
    bool advance(TextureCache* cache, FrameBudget& budget);
    void completeNow(TextureCache* cache);
    struct State;
    std::unique_ptr<State> _state;
};
} // namespace Asset
} // namespace KE
