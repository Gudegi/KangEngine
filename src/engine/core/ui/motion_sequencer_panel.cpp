#include "motion_sequencer_panel.hpp"
#include "panel_layout.hpp"
#include "animation/frame_time.hpp"
#include "engine/graphics/material/colors.hpp"
#include "imgui.h"
#include "imgui_internal.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <utility>

namespace KE {

using Animation::playbackTime;
using Animation::snapFrame;

class MotionSequencerPanel::MotionSequence : public UI::SequenceInterface {
  public:
    explicit MotionSequence(MotionSequencerPanel& panel) : _panel(panel) {}

    int GetFrameMin() const override { return 0; }
    int GetFrameMax() const override { return _panel._numFrames - 1; }
    int GetItemCount() const override {
        return static_cast<int>(_panel._keyTracks.empty()
                                    ? _panel._tracks.size()
                                    : _panel._keyTracks.size());
    }
    const UI::KeyTrack* GetKeyTrack(int index) const override {
        return _panel._keyTracks.empty() ? nullptr : &_panel._keyTracks.at(index);
    }
    const char* GetItemLabel(int index) const override {
        if (const auto* track = GetKeyTrack(index))
            return track->label.c_str();
        return _panel._tracks.at(index).name.c_str();
    }
    int GetItemCurrentFrame(int index) const override {
        if (_panel._tracks.size() <= 1)
            return -1;
        // Loop in seconds before projecting onto the timeline grid. Rounding
        // the period to whole display frames would accumulate drift each lap.
        const auto& track = _panel._tracks.at(index);
        return static_cast<int>(Animation::playbackFrame(
            _panel._time, _panel._fps, track.end + 1, _panel._loop,
            std::pair{0.0, track.period}));
    }
    const char* GetCollapseFmt() const override { return "%d Frames"; }

    void Get(int index, int** start, int** end, int* type,
             unsigned int* color) override {
        const size_t item = static_cast<size_t>(index);
        auto& track = _panel._tracks.at(item);
        if (start)
            *start = &track.start;
        if (end)
            *end = &track.end;
        if (type)
            *type = 0;
        if (color) {
            constexpr ColorType colors[] = {
                ColorType::PASTEL_SKY,    ColorType::PASTEL_GREEN,
                ColorType::PASTEL_CORAL,  ColorType::PASTEL_PURPLE,
                ColorType::PASTEL_YELLOW,
            };
            const Color& pg = ColorLibrary::get(
                colors[item % (sizeof(colors) / sizeof(colors[0]))]);
            *color =
                ImGui::ColorConvertFloat4ToU32(ImVec4(pg.r, pg.g, pg.b, pg.a));
        }
    }

  private:
    MotionSequencerPanel& _panel;
};

MotionSequencerPanel::MotionSequencerPanel() : Panel("Motion Sequencer") {}

MotionSequencerPanel::~MotionSequencerPanel() {}

void MotionSequencerPanel::setMotion(std::string motionName, int numFrames,
                                     double fps) {
    setMotions({std::move(motionName)}, {numFrames}, {fps});
}

void MotionSequencerPanel::setMotions(std::vector<std::string> motionNames,
                                      std::vector<int> numFrames,
                                      std::vector<double> fps) {
    if (motionNames.empty() || motionNames.size() != numFrames.size() ||
        motionNames.size() != fps.size())
        throw std::invalid_argument(
            "setMotions requires equally sized, non-empty track arrays");

    const double grid = std::max(1e-6, *std::max_element(fps.begin(), fps.end()));
    std::vector<MotionTrack> tracks;
    tracks.reserve(numFrames.size());
    int length = 1;
    for (size_t i = 0; i < numFrames.size(); ++i) {
        const int frames = std::max(1, numFrames[i]);
        const double rate = std::max(1e-6, fps[i]);
        const double span = snapFrame(frames * (grid / rate));
        if (!std::isfinite(span) || span > std::numeric_limits<int>::max())
            throw std::invalid_argument("Motion exceeds the timeline frame limit");
        const int samples = static_cast<int>(std::ceil(span));
        tracks.push_back({std::move(motionNames[i]), 0, samples - 1, frames / rate});
        length = std::max(length, samples);
    }

    static std::atomic<uint64_t> nextMotionId{1};
    _motionId = nextMotionId.fetch_add(1, std::memory_order_relaxed);
    _tracks = std::move(tracks);
    _keyTracks.clear();
    _numFrames = length;
    _fps = grid;
    _time = 0.0;
    _firstFrame = 0;
    _selectedTrack = -1;
    clearLoopRange();
}

void MotionSequencerPanel::setMotionName(std::string name) {
    if (_tracks.size() == 1)
        _tracks.front().name = std::move(name);
}

void MotionSequencerPanel::clearMotions() {
    setPlaying(false);
    _motionId = 0;
    _tracks.clear();
    _keyTracks.clear();
    _numFrames = 1;
    _fps = 30.0;
    _time = 0.0;
    _firstFrame = 0;
    _selectedTrack = -1;
    clearLoopRange();
}

int MotionSequencerPanel::frameAtTime(double time, double fps, int count, bool loop) {
    if (count < 1 || !std::isfinite(fps) || fps <= 0 || !std::isfinite(time))
        throw std::invalid_argument("Expected finite time and a positive frame count and FPS");
    return static_cast<int>(Animation::playbackFrame(time, fps, count, loop));
}

void MotionSequencerPanel::setCurrentTime(double time) {
    _time = playbackTime(time, _fps, _numFrames, _loop,
                         _playing ? loopRangeTimes() : std::nullopt);
}

bool MotionSequencerPanel::advance(
    double dt, std::optional<std::pair<double, double>> bounds) {
    if (!_playing)
        return false;
    const double previous = _time;
    _time = playbackTime(_time + std::max(0.0, dt) * _timeScale, _fps,
                         _numFrames, _loop, bounds ? bounds : loopRangeTimes());
    if (!_loop && _time >= duration())
        setPlaying(false);
    return _time != previous;
}

int MotionSequencerPanel::sourceFrame(int count, double fps) const {
    return count == _numFrames && fps == _fps
               ? currentFrame()
               : frameAtTime(_time, fps, count, _loop);
}

void MotionSequencerPanel::seekSourceFrame(int frame, int count, double fps) {
    if (count < 1 || !std::isfinite(fps) || fps <= 0.0)
        throw std::invalid_argument("Expected a positive frame count and FPS");
    _time = std::clamp(frame, 0, count - 1) / fps;
}

void MotionSequencerPanel::setPlaying(bool playing) {
    if (_playing == playing)
        return;
    _playing = playing;
    emitPlayingChanged();
}

void MotionSequencerPanel::setCurrentFrame(int frame) {
    setPlaying(false);
    seekSourceFrame(frame, _numFrames, _fps);
    if (_onFrameChanged)
        _onFrameChanged(currentFrame());
}

void MotionSequencerPanel::setTimeScale(float timeScale) {
    _timeScale = std::max(0.0f, timeScale);
}

void MotionSequencerPanel::setLoopRange(int startFrame, int endFrame) {
    if (startFrame < 0 || endFrame < startFrame || endFrame >= _numFrames)
        throw std::invalid_argument(
            "Loop range must satisfy 0 <= start <= end < frame count");
    _loopRange = std::make_pair(startFrame, endFrame);
}

std::optional<std::pair<double, double>>
MotionSequencerPanel::loopRangeTimes() const {
    if (!_loopRange)
        return std::nullopt;
    return std::make_pair(static_cast<double>(_loopRange->first) / _fps,
                         static_cast<double>(_loopRange->second + 1) / _fps);
}

void MotionSequencerPanel::setOverlayWidthRatio(float ratio) {
    _overlayWidthRatio = std::clamp(ratio, 0.1f, 1.0f);
}

void MotionSequencerPanel::setView(int firstFrame, bool expanded,
                                    int selectedTrack, bool fitToContent) {
    _firstFrame = std::clamp(firstFrame, 0, _numFrames - 1);
    _expanded = expanded;
    _selectedTrack = selectedTrack;
    _fitToContent = fitToContent;
}

void MotionSequencerPanel::setLegendWidth(float width) {
    _legendWidth = std::clamp(width, 96.0f, 420.0f);
}

void MotionSequencerPanel::setFrameChangedCallback(
    FrameChangedCallback callback) {
    _onFrameChanged = std::move(callback);
}

void MotionSequencerPanel::setPlayingChangedCallback(
    PlayingChangedCallback callback) {
    _onPlayingChanged = std::move(callback);
}

void MotionSequencerPanel::handlePlaybackShortcuts() {
    processPlaybackShortcuts(false, !_playbackManaged);
}

void MotionSequencerPanel::processPlaybackShortcuts(bool accelerate,
                                                   bool togglePlayback) {
    if (!GImGui || !GImGui->WithinFrameScope)
        return;
    const int frame = ImGui::GetFrameCount();
    if (frame == _lastPlaybackShortcutFrame)
        return;
    _lastPlaybackShortcutFrame = frame;
    if (_tracks.empty()) {
        _shortcuts = {};
        return;
    }
    bool toggle = false;
    auto seek = _shortcuts.read(currentFrame(), _numFrames - 1, accelerate,
                                togglePlayback ? &toggle : nullptr);
    if (toggle)
        setPlaying(!isPlaying());
    if (seek)
        setCurrentFrame(*seek);
}

float MotionSequencerPanel::updateRowHeight() {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    _uiScale.update(static_cast<int>(viewport->WorkSize.x * viewport->DpiScale),
                    static_cast<int>(viewport->WorkSize.y * viewport->DpiScale),
                    static_cast<int>(viewport->WorkSize.x),
                    static_cast<int>(viewport->WorkSize.y), viewport->DpiScale);
    const auto logicalPx = [this](float value) {
        return _uiScale.logicalPx(value);
    };
    return std::ceil(std::max(logicalPx(20.0f),
                              ImGui::GetTextLineHeight() + logicalPx(8.0f)));
}

void MotionSequencerPanel::buildPanel() {
    const float rowHeight = updateRowHeight();
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    const auto logicalPx = [this](float value) {
        return _uiScale.logicalPx(value);
    };
    const float panelPaddingY = logicalPx(10.0f);
    const float itemSpacingY = logicalPx(6.0f);
    const float sequencerMinHeight =
        rowHeight * (static_cast<float>(_tracks.size()) + 1.0f) +
        logicalPx(8.0f);
    const float expandedMinHeight = panelPaddingY * 2.0f +
                                    ImGui::GetFrameHeight() * 3.0f +
                                    sequencerMinHeight + itemSpacingY * 3.0f;
    const float expandedMaxHeight =
        std::max(logicalPx(190.0f), expandedMinHeight);
    const float expandedHeight = std::clamp(
        viewport->WorkSize.y * 0.20f, expandedMinHeight, expandedMaxHeight);
    const float foldedContentHeight =
        ImGui::GetFrameHeight() + panelPaddingY * 2.0f;
    const float foldedHeight = std::max(logicalPx(42.0f), foldedContentHeight);
    const float panelHeight = _folded ? foldedHeight : expandedHeight;
    float availableLeft = viewport->WorkPos.x;
    float availableRight = viewport->WorkPos.x + viewport->WorkSize.x;
    ImGuiWindow* existingWindow = ImGui::FindWindowByName(name().c_str());
    const bool panelIsDocked = existingWindow && existingWindow->DockIsActive;
    bool foundRightDock = false;
    if (!panelIsDocked) {
        constexpr const char* rightPanelNames[] = {
            PanelLayout::PANEL_SCENE, PanelLayout::PANEL_RENDERER_DEBUG,
            PanelLayout::PANEL_PERFORMANCE, PanelLayout::PANEL_INSPECTOR};
        const float rightHalfStart =
            viewport->WorkPos.x + viewport->WorkSize.x * 0.5f;
        for (const char* panelName : rightPanelNames) {
            ImGuiWindow* panel = ImGui::FindWindowByName(panelName);
            if (!panel || !panel->DockIsActive || panel->Pos.x < rightHalfStart)
                continue;
            availableRight = std::min(availableRight, panel->Pos.x);
            foundRightDock = true;
        }
    }
    const float availableWidth = std::max(1.0f, availableRight - availableLeft);
    const float minPanelWidth =
        logicalPx(96.0f) +
        std::max(logicalPx(240.0f), availableWidth * 0.35f);
    const float preferredPanelWidth =
        availableWidth * (_overlay ? _overlayWidthRatio : 1.0f);
    const float panelWidth = std::min(
        availableWidth, std::max(preferredPanelWidth, minPanelWidth));
    const float panelX =
        availableLeft + (availableWidth - panelWidth) * 0.5f;
    const ImGuiCond placementCond =
        (_overlay || foundRightDock) ? ImGuiCond_Always
                                     : ImGuiCond_FirstUseEver;
    ImGui::SetNextWindowPos(
        ImVec2(panelX,
               viewport->WorkPos.y + viewport->WorkSize.y - panelHeight),
        placementCond);
    ImGui::SetNextWindowSize(ImVec2(panelWidth, panelHeight), placementCond);

    ImGuiWindowFlags windowFlags =
        ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoScrollbar;
    if (_overlay)
        windowFlags |= ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                       ImGuiWindowFlags_NoSavedSettings;
    if (_transparent)
        windowFlags |= ImGuiWindowFlags_NoBackground;

    if (!_transparent)
        ImGui::SetNextWindowBgAlpha(_overlay ? 0.74f : 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, logicalPx(8.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, _overlay ? 0.0f : 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,
                        ImVec2(logicalPx(14.0f), panelPaddingY));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                        ImVec2(logicalPx(8.0f), itemSpacingY));
    ImGui::Begin(name().c_str(), nullptr, windowFlags);
    drawTimeline(rowHeight);
    ImGui::End();
    ImGui::PopStyleVar(4);
}

std::pair<std::string, bool> MotionSequencerPanel::buildTimeline() {
    if (!GImGui || !GImGui->WithinFrameScope)
        return {};
    ImGui::PushID(this);
    auto result = drawTimeline(updateRowHeight());
    ImGui::PopID();
    return result;
}

std::pair<std::string, bool> MotionSequencerPanel::drawTimeline(float rowHeight) {
    const auto logicalPx = [this](float value) {
        return _uiScale.logicalPx(value);
    };
    const ImGuiStyle& style = ImGui::GetStyle();
    // Preserve built-in arrow acceleration and leave Space to the application.
    processPlaybackShortcuts(true, false);

    const double d = duration();
    const double displayTime = std::min(_time, d);
    const auto buttonWidth = [&style](const char* label) {
        return ImGui::CalcTextSize(label).x + style.FramePadding.x * 2.0f;
    };
    const auto buttonMinWidth = [&](const char* label, float minWidth) {
        return std::max(logicalPx(minWidth), buttonWidth(label));
    };
    const auto checkboxWidth = [&style](const char* label) {
        return ImGui::GetFrameHeight() + style.ItemInnerSpacing.x +
               ImGui::CalcTextSize(label).x;
    };
    const char* foldLabel = _folded ? "Show" : "Hide";
    if (ImGui::Button(foldLabel,
                      ImVec2(buttonMinWidth(foldLabel, 52.0f), 0.0f)))
        _folded = !_folded;
    ImGui::SameLine();
    ImGui::Text("%g fps", _fps);
    ImGui::SameLine();
    const float frameInputWidth = ImGui::CalcTextSize("000000").x +
                                  style.FramePadding.x * 2.0f;
    const float statusWidth = ImGui::CalcTextSize("Frame").x + frameInputWidth +
        ImGui::CalcTextSize("/000000  0000.000s / 0000.000s").x +
        style.ItemSpacing.x * 2.0f;
    const float statusStartX = ImGui::GetCursorPosX();
    const float playButtonWidth =
        std::max(buttonMinWidth("Play", 58.0f), buttonMinWidth("Pause", 58.0f));
    const float speedSliderWidth =
        std::max(logicalPx(75.0f), ImGui::CalcTextSize("4.00").x +
                                       ImGui::GetFrameHeight() +
                                       style.FramePadding.x * 4.0f);
    constexpr int inlineControlCount = 7;
    const float inlineControlsWidth =
        playButtonWidth + buttonWidth("Reset") + checkboxWidth("Loop") +
        checkboxWidth("Fit clip") + buttonWidth("Range") +
        buttonWidth("Presets") + speedSliderWidth +
        style.ItemInnerSpacing.x + ImGui::CalcTextSize("Speed").x +
        style.ItemSpacing.x * static_cast<float>(inlineControlCount - 1);
    const bool inlineControls =
        ImGui::GetContentRegionAvail().x >=
        statusWidth + style.ItemSpacing.x + inlineControlsWidth;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Frame");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(frameInputWidth);
    int inputFrame = currentFrame();
    ImGui::BeginDisabled(_tracks.empty());
    if (ImGui::InputInt("##current_frame", &inputFrame, 0, 0,
                        ImGuiInputTextFlags_EnterReturnsTrue))
        setCurrentFrame(inputFrame);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Text("/%d  %.3fs / %.3fs", std::max(_numFrames - 1, 0), displayTime, d);

    if (_folded)
        return {};

    if (inlineControls) {
        ImGui::SameLine();
        ImGui::SetCursorPosX(statusStartX + statusWidth + style.ItemSpacing.x);
    }
    const auto action = UI::playbackButtons(_playing, _loop, playButtonWidth, false);
    if (action == UI::PlaybackAction::Toggle)
        setPlaying(!_playing);
    else if (action == UI::PlaybackAction::Reset)
        setCurrentFrame(0);
    ImGui::SameLine();
    const bool fitToContentChanged =
        ImGui::Checkbox("Fit clip", &_fitToContent);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(speedSliderWidth);
    ImGui::SliderFloat("Speed", &_timeScale, 0.0f, 4.0f, "%.2fx");
    ImGui::SameLine();
    if (ImGui::Button("Presets"))
        ImGui::OpenPopup("Playback speed");
    if (ImGui::BeginPopup("Playback speed")) {
        for (float rate : {0.3f, 0.5f, 1.0f, 1.5f, 2.0f}) {
            char label[16];
            std::snprintf(label, sizeof(label), "%gx", rate);
            if (ImGui::Selectable(label, _timeScale == rate))
                _timeScale = rate;
        }
        ImGui::EndPopup();
    }

    ImGui::SameLine();
    ImGui::BeginDisabled(!_loop || _tracks.empty());
    if (ImGui::Button("Range"))
        ImGui::OpenPopup("Playback range");
    if (ImGui::BeginPopup("Playback range")) {
        bool useRange = _loopRange.has_value();
        if (ImGui::Checkbox("Loop range", &useRange)) {
            if (useRange)
                setLoopRange(0, _numFrames - 1);
            else
                clearLoopRange();
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(!useRange);
        auto [startFrame, endFrame] =
            _loopRange.value_or(std::make_pair(0, _numFrames - 1));
        ImGui::SetNextItemWidth(frameInputWidth);
        if (ImGui::InputInt("Start", &startFrame, 0, 0,
                            ImGuiInputTextFlags_EnterReturnsTrue))
            setLoopRange(std::clamp(startFrame, 0, endFrame), endFrame);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(frameInputWidth);
        if (ImGui::InputInt("End", &endFrame, 0, 0,
                            ImGuiInputTextFlags_EnterReturnsTrue))
            setLoopRange(_loopRange->first,
                         std::clamp(endFrame, _loopRange->first, _numFrames - 1));
        ImGui::EndDisabled();
        ImGui::EndPopup();
    }
    ImGui::EndDisabled();

    int frame = currentFrame();
    MotionSequence sequence(*this);
    UI::SequencerConfig config;
    config.fitToContent = _fitToContent;
    config.requestFitToContent = fitToContentChanged && _fitToContent;
    config.requestRestoreView = fitToContentChanged && !_fitToContent;
    config.minFramePixelWidth = logicalPx(config.minFramePixelWidth);
    config.maxFramePixelWidth = logicalPx(config.maxFramePixelWidth);
    float legendWidth = logicalPx(_legendWidth);
    config.legendWidth = static_cast<int>(legendWidth);
    config.legendWidthValue = &legendWidth;
    config.minLegendWidth = logicalPx(96.0f);
    float motionNameLegendWidth = 0.0f;
    for (int i = 0; i < sequence.GetItemCount(); ++i) {
        motionNameLegendWidth =
            std::max(motionNameLegendWidth,
                     ImGui::CalcTextSize(sequence.GetItemLabel(i)).x + logicalPx(24.0f));
    }
    config.maxLegendWidth = std::max(logicalPx(420.0f), motionNameLegendWidth);
    config.legendResizeHandleWidth = logicalPx(10.0f);
    config.itemHeight = static_cast<int>(rowHeight);
    config.scrollBarHeight = logicalPx(config.scrollBarHeight);
    config.childBottomPadding = logicalPx(config.childBottomPadding);
    config.minTickSpacing = logicalPx(config.minTickSpacing);
    config.cursorWidth = logicalPx(config.cursorWidth);
    config.minHandleWidth = logicalPx(config.minHandleWidth);
    config.minScrollBarWidth = logicalPx(config.minScrollBarWidth);
    config.rectRounding = logicalPx(config.rectRounding);
    const bool changed =
        UI::sequencer(&sequence, &frame, &_expanded, &_selectedTrack,
                      &_firstFrame, UI::SequencerChangeFrame, config);
    _legendWidth = legendWidth / std::max(_uiScale.value(), 1e-6f);
    if (changed)
        setCurrentFrame(frame);

    if (_showProgressBar) {
        const float progress = d > 1e-6f ? displayTime / d : 0.0f;
        char overlay[32];
        std::snprintf(overlay, sizeof(overlay), "%.1f%%", progress * 100.0f);
        ImGui::ProgressBar(progress, ImVec2(-1.0f, 0.0f), overlay);
    }
    if (sequence.activeKeyTrack < 0)
        return {};
    return {sequence.GetItemLabel(sequence.activeKeyTrack), sequence.keyTrackPressed};
}

double MotionSequencerPanel::duration() const {
    return Animation::lastSampleTime(_numFrames, _fps);
}

int MotionSequencerPanel::currentFrame() const {
    return frameAtTime(_time, _fps, _numFrames, false);
}

void MotionSequencerPanel::emitPlayingChanged() {
    if (_onPlayingChanged)
        _onPlayingChanged(_playing);
}

} // namespace KE
