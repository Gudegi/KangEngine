#pragma once

#include <imgui.h>

namespace KE {

// Shared camera framing and capture options. The host owns the render target
// and decides how to deliver a screenshot.
class CameraViewControls {
  public:
    bool draw(bool pending = false);
    float aspect() const;
    ImVec2 captureSize(ImVec2 panelSize) const;
    void fit(ImVec2& imageMin, ImVec2& imageSize, float aspectOverride = 0) const;

  private:
    int _aspectPreset = 0;
    float _customAspect = 16.0f / 9.0f;
    int _capturePreset = 1;
    int _customCaptureWidth = 1920;
    int _customCaptureHeight = 1080;
};

} // namespace KE
