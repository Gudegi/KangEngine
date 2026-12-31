#include "common/scene.hpp"

namespace KE::Web {

class PbrStudio : public ArchiveScene {
  public:
    PbrStudio(Viewport view, const uint8_t* data, size_t size)
        : ArchiveScene(view, data, size) {
        const auto& cfg = gallery();
        setExposure(cfg["aces"].as<bool>(), cfg["exposure"].as<float>());
    }

    void setExposure(bool aces, float exposure) {
        auto& settings = view.renderer.settings();
        settings.toneMapMode =
            aces ? ToneMapMode::AcesNarkowicz : ToneMapMode::None;
        settings.toneMapExposure = exposure;
    }
};

extern "C" EMSCRIPTEN_KEEPALIVE int viewer_lighting_start(const uint8_t* data,
                                                          size_t size) {
    return openContent<PbrStudio>(data, size);
}

extern "C" EMSCRIPTEN_KEEPALIVE void viewer_studio(int aces, float exposure) {
    if (auto* scene = dynamic_cast<PbrStudio*>(activeContent()))
        scene->setExposure(aces, exposure);
}

} // namespace KE::Web
