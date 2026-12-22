#pragma once

#include "asset/scene_import.hpp"
#include <functional>
#include <type_traits>

namespace KE {
namespace Scene {
class Prim;
}
namespace Asset {

// An App-owned import. Handles remain queryable after cancellation or close.
class AssetJob {
  public:
    ~AssetJob();
    TaskStatus status() const;
    TaskProgress progress() const;
    bool done() const;
    std::optional<std::string> error() const;
    void onError(std::function<void(const std::string&)> callback);
    Backend::Texture* textureResult() const;
    void whenReady(std::function<void(AssetJob&)> callback);
    void cancel();
    // Delivery never waits for a frame. Throws on failure or pending work.
    Scene::Prim* result() const;
    std::unique_ptr<Bridge::SkinVisualBridge> takeCharacter();
    void onReady(std::function<void(Scene::Prim*)> callback);
    std::shared_ptr<ObjImportView> objResult() const;
    std::shared_ptr<Bridge::SkinVisualBridge> characterResult();

  private:
    friend class AssetManager;
    bool succeeded() const;
    struct State;
    explicit AssetJob(std::unique_ptr<State> state);
    std::unique_ptr<State> _state;
};

// A format-specific handle delivers the same value as its synchronous call.
template <class T> class AssetJobFor {
  public:
    // File textures are borrowed from the App. Views own their result.
    using Result =
        std::conditional_t<std::is_pointer_v<T>, T, std::shared_ptr<T>>;
    using Read = Result (*)(AssetJob&);
    AssetJobFor(std::shared_ptr<AssetJob> job, Read read)
        : _job(std::move(job)), _read(read) {}
    TaskStatus status() const { return _job->status(); }
    TaskProgress progress() const { return _job->progress(); }
    bool done() const { return _job->done(); }
    void cancel() { _job->cancel(); }
    std::optional<std::string> error() const { return _job->error(); }
    void onError(std::function<void(const std::string&)> callback) {
        _job->onError(std::move(callback));
    }
    Result result() const { return _read(*_job); }
    void onReady(std::function<void(Result)> callback) {
        _job->whenReady([read = _read, callback = std::move(callback)](
                            AssetJob& job) { callback(read(job)); });
    }

  private:
    std::shared_ptr<AssetJob> _job;
    Read _read;
};

// One manager per App, serviced by both start() and drawFrame().
class AssetManager {
  public:
    ~AssetManager();
    AssetManager(const AssetManager&) = delete;
    AssetManager& operator=(const AssetManager&) = delete;
    std::shared_ptr<AssetJob>
    loadAsync(std::string path, std::string source,
              std::optional<float> scale = {},
              TaskPriority priority = TaskPriority::Normal);
    Scene::Prim* load(std::string path, std::string source,
                      std::optional<float> scale = {});
    std::shared_ptr<ObjImportView>
    addObj(std::string path, std::string objPath,
           TransformSource transformSource = TransformSource::SceneGraph,
           bool doubleSided = false);
    std::shared_ptr<AssetJobFor<ObjImportView>>
    addObjAsync(std::string path, std::string objPath,
                TransformSource transformSource = TransformSource::SceneGraph,
                bool doubleSided = false,
                TaskPriority priority = TaskPriority::Normal);
    std::shared_ptr<Bridge::SkinVisualBridge>
    loadCharacter(std::string path, FBXCharacterSource source,
                  std::optional<float> scale = {});
    std::shared_ptr<AssetJobFor<Bridge::SkinVisualBridge>>
    loadCharacterAsync(std::string path, FBXCharacterSource source,
                       std::optional<float> scale = {},
                       TaskPriority priority = TaskPriority::Normal);
    std::shared_ptr<AssetJobFor<Backend::Texture*>>
    loadTextureAsync(const std::string& path, bool flip = true,
                     bool srgb = false,
                     TaskPriority priority = TaskPriority::Normal);

    // Used by bindings that own a separate App texture cache.
    std::shared_ptr<AssetJob>
    enqueueTexture(TextureBatch::Key key, TaskPriority priority,
                   std::unique_ptr<SceneImport::TextureCache> cache);
    std::shared_ptr<AssetJob>
    enqueue(std::string path, SceneImport::Source source,
            std::optional<float> scale, TaskPriority priority,
            std::unique_ptr<SceneImport::TextureCache> cache = {});
    std::shared_ptr<AssetJob>
    loadNow(std::string path, SceneImport::Source source,
            std::optional<float> scale,
            std::unique_ptr<SceneImport::TextureCache> cache = {});

    // Aggregate frame counters exclude independently driven SceneImports.
    size_t uploadedBytes() const;
    size_t registeredMeshes() const;

  private:
    friend class KE::App;
    friend class AssetJob;
    explicit AssetManager(App& app);
    void update();
    std::shared_ptr<AssetJob> schedule(std::shared_ptr<AssetJob> job);
    std::shared_ptr<AssetJob>
    prepare(std::string path, SceneImport::Source source,
            std::optional<float> scale, TaskPriority priority,
            std::unique_ptr<SceneImport::TextureCache> cache);
    struct State;
    std::shared_ptr<State> _state;
};
} // namespace Asset
} // namespace KE
