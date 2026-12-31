#pragma once

#include "gallery.hpp"
#include "viewer_content.hpp"
#include "engine/scene/io/scene_archive.hpp"
#include "engine/scene/render/render_scene_data_collector.hpp"
#include <emscripten.h>

namespace KE::Web {

class ArchiveScene : public ViewerContent {
  public:
    ArchiveScene(Viewport view, const uint8_t* data, size_t size)
        : ViewerContent(view),
          document(Scene::SceneArchive::read(
              std::string_view(reinterpret_cast<const char*>(data), size))) {
        const auto& orbit = document->editor.viewport.value();
        view.camera.init(orbit.position, orbit.target, document->upAxis);
        view.camera.setFoV(orbit.verticalFovDegrees);
        view.camera.setNearPlane(orbit.nearPlane);
        view.camera.setFarPlane(orbit.farPlane);
        view.scene.loadNativeBatches(view.renderer, view.backend, frame());
    }

  protected:
    Scene::RenderSceneFrame frame() {
        return collector.collect(document->scene, document->resources);
    }

    std::unique_ptr<Scene::SceneDocument> document;
    Scene::RenderSceneDataCollector collector;
};

} // namespace KE::Web
