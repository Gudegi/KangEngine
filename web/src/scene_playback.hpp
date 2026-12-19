#pragma once

#include "scene_input.hpp"
#include "animation/skeleton_motion.hpp"

namespace KE::Web {

// Recorded scene updates use the same decoder as live streaming.
class ScenePlayback {
  public:
    ScenePlayback(SceneInput& scene, Renderer& renderer, RenderBackend& backend)
        : _scene(scene), _renderer(renderer), _backend(backend) {}
    void load(const uint8_t* data, size_t size);
    void loadMotion(Animation::SkeletonMotion motion);
    void clear();
    void seek(size_t frame);
    void tick(double delta);
    bool loaded() const { return count() != 0; }
    bool isFbx() const { return _motion.skeletonTreePtr() != nullptr; }
    size_t frame() const { return _frame; }
    size_t count() const {
        return isFbx() ? size_t(_motion.numFrames()) : _frames.size();
    }
    float fps() const { return _fps; }
    bool playing = false;
    bool loop = true;
    float speed = 1;

  private:
    struct Frame {
        size_t offset, size, key;
    };
    SceneInput& _scene;
    Renderer& _renderer;
    RenderBackend& _backend;
    std::vector<uint8_t> _data;
    std::vector<Frame> _frames;
    Animation::SkeletonMotion _motion;
    std::vector<Animation::Transform> _transforms;
    std::vector<glm::mat4> _globals;
    size_t _frame = 0;
    float _fps = 60;
    double _time = 0;
};

} // namespace KE::Web
