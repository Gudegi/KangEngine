#pragma once

#include "task_types.hpp"
#include <map>
#include <tuple>

namespace KE {
class App;
namespace Scene {
struct SceneDocument;
}
namespace Backend {
class Texture;
}

// The App owner drives this batch once per frame. App and tasks outlive it.
class TextureBatch {
  public:
    using Key = std::tuple<std::string, bool, bool>; // path, flip, srgb
    using Textures = std::map<Key, std::unique_ptr<Backend::Texture>>;
    static constexpr size_t DefaultBytesPerFrame = 8 * 1024 * 1024;
    explicit TextureBatch(App& app, BackgroundTasks& tasks,
                          size_t bytesPerFrame = DefaultBytesPerFrame,
                          TaskPriority priority = TaskPriority::Normal);
    ~TextureBatch();
    TextureBatch(const TextureBatch&) = delete;
    TextureBatch& operator=(const TextureBatch&) = delete;

    void add(const std::string& path, bool flip = true, bool srgb = false);
    // True when all requests are available through App::loadTexture.
    bool advance(size_t* remainingBytes = nullptr);
    void cancel();
    TaskProgress progress() const;

    // Python owns its textures through App._remember_scene_texture.
    bool advanceTo(Textures& destination, size_t* remainingBytes = nullptr);

    // A replacement scene owns its textures independently of the live cache.
    bool advanceScene(Scene::SceneDocument& scene,
                      std::vector<std::unique_ptr<Backend::Texture>>& textures);

  private:
    bool advanceFrame(size_t* remainingBytes);
    struct State;
    std::unique_ptr<State> _state;
};
} // namespace KE
