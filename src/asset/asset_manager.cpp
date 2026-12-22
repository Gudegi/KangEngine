#include "asset/asset_manager.hpp"

#include "bridge/skin_visual_bridge.hpp"
#include "engine/core/app/app.hpp"
#include "engine/core/tasks/background_tasks.hpp"
#include "engine/scene/component/transform_component.hpp"

#include <algorithm>
#include <deque>
#include <filesystem>
#include <thread>

namespace KE::Asset {

struct AssetManager::State {
    App& app;
    BackgroundTasks tasks;
    std::deque<std::shared_ptr<AssetJob>> pending, active;
    SceneImport::FrameBudget budget;
    std::optional<uint64_t> lastFrame;
    explicit State(App& owner) : app(owner) {}
};

struct AssetJob::State {
    std::weak_ptr<AssetManager::State> manager;
    std::string path;
    TaskPriority priority;
    bool animated = false;
    bool isObj = false;
    std::unique_ptr<SceneImport> request;
    std::unique_ptr<SceneImport::TextureCache> cache;
    std::weak_ptr<Scene::TransformComponent> root;
    std::unique_ptr<Bridge::SkinVisualBridge> character;
    std::shared_ptr<Bridge::SkinVisualBridge> sharedCharacter;
    std::shared_ptr<ObjImportView> obj;
    std::vector<std::weak_ptr<Scene::TransformComponent>> subsets;
    std::function<void(AssetJob&)> ready;
    const std::thread::id owner = std::this_thread::get_id();
    TaskStatus status = TaskStatus::Queued;
    TaskProgress progress;
    std::string error;
    std::function<void(const std::string&)> failed;
    std::weak_ptr<Scene::SceneBackend> scene;
    std::unique_ptr<TextureBatch> batch;
    TextureBatch::Key key;
    Backend::Texture* image = nullptr;

    bool upload(size_t& bytes) {
        auto& app = manager.lock()->app;
        if (scene.lock().get() != app.getScene())
            throw std::runtime_error("Scene changed during texture load");
        const auto& [file, flip, srgb] = key;
        if (status == TaskStatus::Queued) {
            status = TaskStatus::Running;
            if (!cache || !cache->find(key))
                batch->add(file, flip, srgb);
        }
        TextureBatch::Textures ready;
        const bool complete =
            cache ? batch->advanceTo(ready, &bytes) : batch->advance(&bytes);
        if (!complete)
            return false;
        if (!ready.empty())
            cache->publish(std::move(ready));
        image = cache ? cache->find(key) : app.loadTexture(file, flip, srgb);
        if (!image)
            throw std::runtime_error("Missing uploaded texture: " + file);
        return true;
    }

    void checkThread() const {
        if (owner != std::this_thread::get_id())
            throw std::runtime_error("AssetJob requires the App thread");
    }

    void finish(TaskStatus terminal) {
        if (terminal == TaskStatus::Succeeded && request) {
            root = manager.lock()
                       ->app.getScene()
                       ->getPrimAtPath(path)
                       ->getTransformComponent();
            if (animated)
                character = request->takeCharacter();
            if (isObj) {
                obj = request->objResult();
                for (auto* child : obj->views)
                    subsets.push_back(child->getTransformComponent());
            }
        }
        progress = batch ? batch->progress() : request->progress();
        if (terminal == TaskStatus::Failed)
            progress.stage = "failed";
        batch.reset();
        status = terminal;
        request.reset();
        cache.reset();
        if (terminal != TaskStatus::Succeeded)
            ready = {};
        if (terminal != TaskStatus::Failed)
            failed = {};
    }
};

AssetJob::AssetJob(std::unique_ptr<State> state) : _state(std::move(state)) {}
AssetJob::~AssetJob() = default;

TaskStatus AssetJob::status() const {
    _state->checkThread();
    return _state->request ? _state->request->status() : _state->status;
}

TaskProgress AssetJob::progress() const {
    _state->checkThread();
    if (_state->batch)
        return _state->batch->progress();
    return _state->request ? _state->request->progress() : _state->progress;
}

bool AssetJob::done() const {
    _state->checkThread();
    return !_state->request && !_state->batch;
}

void AssetJob::cancel() {
    if (done())
        return;
    if (_state->batch)
        _state->batch->cancel();
    else
        _state->request->cancel();
    _state->finish(TaskStatus::Cancelled);
}

std::optional<std::string> AssetJob::error() const {
    if (status() == TaskStatus::Failed)
        return _state->error;
    return std::nullopt;
}

void AssetJob::onError(std::function<void(const std::string&)> callback) {
    if (!done())
        _state->failed = std::move(callback);
    else if (auto message = error(); message && callback)
        callback(*message);
}

bool AssetJob::succeeded() const {
    if (!done())
        throw std::runtime_error("Asset is still loading");
    if (_state->status == TaskStatus::Failed)
        throw std::runtime_error(_state->error);
    return _state->status == TaskStatus::Succeeded;
}

Backend::Texture* AssetJob::textureResult() const {
    if (!succeeded())
        return nullptr;
    auto manager = _state->manager.lock();
    if (!manager || !_state->image ||
        _state->scene.lock().get() != manager->app.getScene())
        throw std::runtime_error("Imported texture is detached");
    return _state->image;
}

Scene::Prim* AssetJob::result() const {
    if (!succeeded())
        return nullptr;
    // Python views may keep a replaced scene alive, including its transforms.
    const auto manager = _state->manager.lock();
    const auto id = _state->root.lock();
    if (!manager || !id || !id->owner() ||
        manager->app.getScene()->getPrimAtPath(_state->path) != id->owner())
        throw std::runtime_error("Imported asset is detached: " + _state->path);
    // Python caches the view after first delivery, but still checks result().
    for (const auto& weak : _state->subsets) {
        const auto child = weak.lock();
        if (!child || !child->owner() ||
            child->owner()->getParent() != id->owner())
            throw std::runtime_error("Imported OBJ subset is detached");
    }
    return id->owner();
}

std::unique_ptr<Bridge::SkinVisualBridge> AssetJob::takeCharacter() {
    if (!result() || !_state->character)
        throw std::runtime_error("No completed character available");
    return std::move(_state->character);
}

std::shared_ptr<ObjImportView> AssetJob::objResult() const {
    if (!result())
        return {};
    if (!_state->obj)
        throw std::runtime_error("Not an OBJ view request");
    return _state->obj;
}

std::shared_ptr<Bridge::SkinVisualBridge> AssetJob::characterResult() {
    if (!result())
        return {};
    if (!_state->sharedCharacter)
        _state->sharedCharacter = takeCharacter();
    return _state->sharedCharacter;
}

void AssetJob::onReady(std::function<void(Scene::Prim*)> callback) {
    whenReady([callback = std::move(callback)](AssetJob& job) {
        callback(job.result());
    });
}

void AssetJob::whenReady(std::function<void(AssetJob&)> callback) {
    if (!done())
        _state->ready = std::move(callback);
    else if (_state->status == TaskStatus::Succeeded && callback)
        callback(*this);
}

AssetManager::AssetManager(App& app) : _state(std::make_shared<State>(app)) {}

AssetManager::~AssetManager() {
    // A retained handle must never keep a live request past App::close().
    for (auto& job : _state->pending)
        job->cancel();
    for (auto& job : _state->active)
        job->cancel();
}

std::shared_ptr<AssetJob>
AssetManager::prepare(std::string path, SceneImport::Source source,
                      std::optional<float> scale, TaskPriority priority,
                      std::unique_ptr<SceneImport::TextureCache> cache) {
    auto& s = *_state;
    s.app.requireOwnerThread();
    const auto reserved = [&](const auto& job) {
        return !job->done() && job->_state->path == path;
    };
    if (std::any_of(s.pending.begin(), s.pending.end(), reserved) ||
        std::any_of(s.active.begin(), s.active.end(), reserved))
        throw std::invalid_argument("Asset already loading at " + path);

    const bool isObj = std::holds_alternative<ObjSource>(source);
    const bool animated = std::holds_alternative<FBXCharacterSource>(source);
    auto request = std::unique_ptr<SceneImport>(
        new SceneImport(SceneImport::Deferred{}, s.app, s.tasks, path,
                        std::move(source), scale, TaskOptions{priority, {}}));
    auto state = std::unique_ptr<AssetJob::State>(
        new AssetJob::State{_state, std::move(path), priority, animated, isObj,
                            std::move(request), std::move(cache)});
    return std::shared_ptr<AssetJob>(new AssetJob(std::move(state)));
}

std::shared_ptr<AssetJob>
AssetManager::loadNow(std::string path, SceneImport::Source source,
                      std::optional<float> scale,
                      std::unique_ptr<SceneImport::TextureCache> cache) {
    auto job = prepare(std::move(path), std::move(source), scale,
                       TaskPriority::Normal, std::move(cache));
    auto& state = *job->_state;
    state.request->completeNow(state.cache.get());
    state.finish(TaskStatus::Succeeded);
    return job;
}

Scene::Prim* AssetManager::load(std::string path, std::string source,
                                std::optional<float> scale) {
    return loadNow(std::move(path), std::move(source), scale)->result();
}

std::shared_ptr<AssetJob> AssetManager::loadAsync(std::string path,
                                                  std::string source,
                                                  std::optional<float> scale,
                                                  TaskPriority priority) {
    return enqueue(std::move(path), std::move(source), scale, priority);
}

std::shared_ptr<ObjImportView>
AssetManager::addObj(std::string path, std::string objPath,
                     TransformSource transformSource, bool doubleSided) {
    return loadNow(std::move(path),
                   ObjSource{std::move(objPath), transformSource, doubleSided},
                   {})
        ->objResult();
}

std::shared_ptr<AssetJobFor<ObjImportView>>
AssetManager::addObjAsync(std::string path, std::string objPath,
                          TransformSource transformSource, bool doubleSided,
                          TaskPriority priority) {
    auto job =
        enqueue(std::move(path),
                ObjSource{std::move(objPath), transformSource, doubleSided}, {},
                priority);
    return std::make_shared<AssetJobFor<ObjImportView>>(
        std::move(job), [](AssetJob& j) { return j.objResult(); });
}

std::shared_ptr<Bridge::SkinVisualBridge>
AssetManager::loadCharacter(std::string path, FBXCharacterSource source,
                            std::optional<float> scale) {
    return loadNow(std::move(path), std::move(source), scale)
        ->characterResult();
}

std::shared_ptr<AssetJobFor<Bridge::SkinVisualBridge>>
AssetManager::loadCharacterAsync(std::string path, FBXCharacterSource source,
                                 std::optional<float> scale,
                                 TaskPriority priority) {
    auto job = enqueue(std::move(path), std::move(source), scale, priority);
    return std::make_shared<AssetJobFor<Bridge::SkinVisualBridge>>(
        std::move(job), [](AssetJob& j) { return j.characterResult(); });
}

std::shared_ptr<AssetJob>
AssetManager::enqueue(std::string path, SceneImport::Source source,
                      std::optional<float> scale, TaskPriority priority,
                      std::unique_ptr<SceneImport::TextureCache> cache) {
    return schedule(prepare(std::move(path), std::move(source), scale, priority,
                            std::move(cache)));
}

std::shared_ptr<AssetJobFor<Backend::Texture*>>
AssetManager::loadTextureAsync(const std::string& path, bool flip, bool srgb,
                               TaskPriority priority) {
    auto file = std::filesystem::absolute(path).lexically_normal().string();
    auto job = enqueueTexture({file, flip, srgb}, priority, {});
    return std::make_shared<AssetJobFor<Backend::Texture*>>(
        std::move(job), [](AssetJob& j) { return j.textureResult(); });
}

std::shared_ptr<AssetJob>
AssetManager::enqueueTexture(TextureBatch::Key key, TaskPriority priority,
                             std::unique_ptr<SceneImport::TextureCache> cache) {
    auto& s = *_state;
    s.app.requireOwnerThread();
    auto state = std::make_unique<AssetJob::State>();
    state->manager = _state;
    state->scene = s.app._scene;
    state->priority = priority;
    state->batch = std::make_unique<TextureBatch>(
        s.app, s.tasks, TextureBatch::DefaultBytesPerFrame, priority);
    state->cache = std::move(cache);
    state->key = std::move(key);
    return schedule(std::shared_ptr<AssetJob>(new AssetJob(std::move(state))));
}

std::shared_ptr<AssetJob>
AssetManager::schedule(std::shared_ptr<AssetJob> job) {
    auto& s = *_state;
    const auto priority = job->_state->priority;
    auto pos = std::find_if(
        s.pending.begin(), s.pending.end(),
        [=](const auto& other) { return other->_state->priority < priority; });
    s.pending.insert(pos, job);
    return job;
}

void AssetManager::update() {
    auto& s = *_state;
    const auto frame = s.app.getFrameIndex();
    if (s.lastFrame == frame)
        return;
    s.lastFrame = frame;
    s.budget = {};

    // Each live request can hold two decoded images. Bound memory and keep
    // the session's waiting queue available for those decode jobs.
    constexpr size_t MaxActive = 3;
    auto& active = s.active;
    active.erase(std::remove_if(active.begin(), active.end(),
                                [](const auto& job) { return job->done(); }),
                 active.end());
    if (!active.empty())
        std::rotate(active.begin(), active.begin() + 1, active.end());
    while (active.size() < MaxActive && !s.pending.empty()) {
        if (!s.pending.front()->done())
            active.push_back(std::move(s.pending.front()));
        s.pending.pop_front();
    }

    // Callbacks may submit or cancel jobs. Only pending changes on submission.
    for (const auto& job : active) {
        if (job->done())
            continue;
        auto& state = *job->_state;
        try {
            if (state.batch) {
                if (!state.upload(s.budget.bytes))
                    continue;
                state.finish(TaskStatus::Succeeded);
            } else {
                if (!state.request->advance(state.cache.get(), s.budget))
                    continue;
                state.finish(state.request->status());
            }
        } catch (const std::exception& error) {
            state.error = error.what();
            state.finish(TaskStatus::Failed);
        }
        // User exceptions propagate from the frame, outside import rollback.
        if (auto failed = std::exchange(state.failed, {}))
            failed(state.error);
        if (auto ready = std::exchange(state.ready, {}))
            ready(*job);
    }
}

size_t AssetManager::uploadedBytes() const {
    return TextureBatch::DefaultBytesPerFrame - _state->budget.bytes;
}

size_t AssetManager::registeredMeshes() const {
    return SceneImport::FrameBudget::MaxMeshes - _state->budget.meshes;
}

} // namespace KE::Asset
