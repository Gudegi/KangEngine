#pragma once

#include "scene_input.hpp"
#include "engine/scene/types/camera.hpp"

namespace KE::Web {

struct Viewport {
    SceneInput& scene;
    Renderer& renderer;
    RenderBackend& backend;
    Camera& camera;
};

// The viewer owns one local session and drives it on the render thread.
struct ViewerContent {
    explicit ViewerContent(Viewport view) : view(view) {}
    virtual ~ViewerContent() = default;
    virtual void advance(double delta) {}
    virtual void control(int action, int frame) {}

    Viewport view;
};

using ContentFactory = std::unique_ptr<ViewerContent> (*)(Viewport,
                                                          const uint8_t*,
                                                          size_t);
int openContent(ContentFactory create, const uint8_t* data, size_t size);
ViewerContent* activeContent();

template <typename T> int openContent(const uint8_t* data, size_t size) {
    return openContent(
        [](Viewport view, const uint8_t* bytes,
           size_t length) -> std::unique_ptr<ViewerContent> {
            return std::make_unique<T>(view, bytes, length);
        },
        data, size);
}

} // namespace KE::Web
