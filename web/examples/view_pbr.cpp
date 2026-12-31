#include "common/scene.hpp"

namespace KE::Web {

class PbrScene : public ArchiveScene {
  public:
    PbrScene(Viewport view, const uint8_t* data, size_t size)
        : ArchiveScene(view, data, size) {
        const auto& cfg = gallery();
        auto& settings = view.renderer.settings();
        settings.toneMapExposure = cfg["exposure"].as<float>();
        const auto bloom = cfg["bloom"];
        localLights = cfg["lightPaths"].as<std::vector<std::string>>();
        settings.toneMapMode = ToneMapMode(cfg["toneMap"].as<int>());
        settings.bloom = {
            bloom["enabled"].as<bool>(), bloom["threshold"].as<float>(),
            bloom["intensity"].as<float>(), bloom["iterations"].as<int>(),
            bloom["downsample"].as<int>()};
    }

    void setLights(bool enabled) {
        for (const auto& path : localLights)
            if (auto* light = document->scene.getPrimAtPath(path))
                light->setVisible(enabled);
        view.backend.syncLights(frame().lighting);
    }

  private:
    std::vector<std::string> localLights;
};

extern "C" EMSCRIPTEN_KEEPALIVE int viewer_materials_start(const uint8_t* data,
                                                           size_t size) {
    return openContent<PbrScene>(data, size);
}

extern "C" EMSCRIPTEN_KEEPALIVE void viewer_local_lights(int enabled) {
    if (auto* scene = dynamic_cast<PbrScene*>(activeContent()))
        scene->setLights(enabled);
}

} // namespace KE::Web
