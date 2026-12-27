#include "motion_sequencer_panel.hpp"
#include "panel_layout.hpp"
#include "animation/frame_time.hpp"
#include "editor_widgets.hpp"
#include <IconsFontAwesome7.h>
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

static const ImGuiID playbackFocus = ImHashStr("##motionPlaybackFocus");

bool MotionSequencerPanel::hasPlaybackFocus() {
    const auto* window = GImGui->NavWindow;
    return window && window->StateStorage.GetInt(playbackFocus, -1) == ImGui::GetFrameCount();
}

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
        if (!track.period)
            return -1;
        return static_cast<int>(Animation::playbackFrame(
            _panel._time, _panel._fps, track.end + 1, _panel._loop,
            std::pair{0.0, *track.period}));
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
            const auto& theme = editorTheme();
            *color = theme.brand ? ImGui::GetColorU32(theme.motionColor(track.colorIdx))
                                 : theme.trackColor(track.colorIdx);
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
        tracks.push_back({std::move(motionNames[i]), 0, samples - 1, frames / rate, i});
        length = std::max(length, samples);
    }

    static std::atomic<uint64_t> nextMotionId{1};
    _motionId = nextMotionId.fetch_add(1, std::memory_order_relaxed);
    _tracks = std::move(tracks);
    _contacts.clear();
    setKeyTracks({});
    _editRange.reset();
    _requestedFocus.reset();
    _numFrames = length;
    _fps = grid;
    _lastCursor = -1;
    _viewerTime.reset();
    _viewerView.reset();
    _visibleFrames = 0;
    _time = 0.0;
    _firstFrame = 0;
    _selectedTrack = -1;
    clearLoopRange();
}

void MotionSequencerPanel::replaceMotionTracks(std::vector<std::string> names,
                                               std::vector<int> frames,
                                               std::vector<double> rates,
                                               double hiddenDuration) {
    // Viewer tracks share a clock. Changing the fastest clip changes the grid.
    const double time = _viewerTime.value_or(_time);
    const auto range = _viewerRange ? _viewerRange : loopRangeTimes();
    const auto view = _viewerView.value_or(std::pair{_firstFrame / _fps, _visibleFrames / _fps});
    setMotions(std::move(names), std::move(frames), std::move(rates));

    const auto boundary = [this](double seconds) {
        return static_cast<int>(std::min(std::round(seconds * _fps), double(_numFrames)));
    };
    _firstFrame = std::min(boundary(view.first), _numFrames - 1);
    _visibleFrames = static_cast<float>(std::min(view.second * _fps, double(_numFrames)));
    if (range && range->first < _numFrames / _fps) {
        const int start = std::min(boundary(range->first), _numFrames - 1);
        setLoopRange(start, std::max(start, boundary(range->second) - 1));
    }
    setCurrentTime(time);
    _lastCursor = currentFrame();

    // Only a loaded, hidden track can bring back a clipped part of the timeline.
    if (hiddenDuration <= 0.0)
        return;
    const double end = std::max(hiddenDuration, _numFrames / _fps);
    if (_time != time && time < end)
        _viewerTime = time;
    if (range && range->first < end)
        _viewerRange = std::pair{range->first, std::min(range->second, end)};
    if (!_fitToContent && view.first < end && (view.first > 0 || view.second > 0))
        _viewerView = std::pair{view.first, std::min(view.second, end)};
}

void MotionSequencerPanel::setResultTrack(std::string name,
                                           std::optional<std::pair<int, int>> frames,
                                           size_t color) {
    // Keep playback, zoom and the user's loop intact when a solve finishes or is invalidated.
    if (_tracks.size() > 1 && _tracks[1].period)
        throw std::logic_error("A result track needs a single source motion");
    if (!frames) {
        if (_tracks.size() == 2) {
            _tracks.pop_back();
            if (_selectedTrack == 1)
                _selectedTrack = -1;
        }
        return;
    }
    const auto [start, end] = *frames;
    if (_tracks.empty() || start < 0 || start > end || end >= _numFrames)
        throw std::invalid_argument("Result range must lie within the source motion");
    _tracks.resize(2);
    _tracks[1] = {std::move(name), start, end, std::nullopt, color};
}

void MotionSequencerPanel::setMotionName(std::string name) {
    if (_tracks.size() == 1)
        _tracks.front().name = std::move(name);
}

void MotionSequencerPanel::clearMotions() {
    setPlaying(false);
    _motionId = 0;
    _tracks.clear();
    _contacts.clear();
    setKeyTracks({});
    _editRange.reset();
    _requestedFocus.reset();
    _numFrames = 1;
    _fps = 30.0;
    _viewerTime.reset();
    _viewerView.reset();
    _visibleFrames = 0;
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
    _viewerTime.reset();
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
    if (_time != previous)
        _viewerTime.reset();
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
    _viewerTime.reset();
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
    _viewerRange.reset();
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
    _viewerView.reset();
    _firstFrame = std::clamp(firstFrame, 0, _numFrames - 1);
    _expanded = expanded;
    _selectedTrack = selectedTrack;
    _fitToContent = fitToContent;
}

void UI::TimelineCurve::fit(int first, int last) {
    const auto limits = [first, last](const CurveSeries& line) {
        const auto [lo, hi] = std::minmax_element(line.samples.begin() + first, line.samples.begin() + last + 1);
        return std::make_pair(*lo, *hi);
    };
    const auto scale = [](CurveSeries& line, float lo, float hi) {
        const float center = (lo + hi) * 0.5f;
        const float radius = std::max(line.minSpan, hi - lo) * 0.6f;
        line.low = center - radius;
        line.high = center + radius;
    };
    auto [lo, hi] = limits(*this);
    for (auto& line : overlays) {
        const auto [bottom, top] = limits(line);
        // Keep a reference on the active scale so absolute offsets stay visible.
        if (independent(line)) {
            scale(line, bottom, top);
        } else {
            lo = std::min(lo, bottom);
            hi = std::max(hi, top);
        }
    }
    scale(*this, lo, hi);
}

void MotionSequencerPanel::fitVisibleValues(UI::TimelineCurve& curve) const {
    if (_fitToContent || _visibleFrames <= 0) {
        curve.fit(0, _numFrames - 1);
        return;
    }
    const int first = std::clamp(_firstFrame, 0, _numFrames - 1);
    const int count = static_cast<int>(std::min(std::ceil(double(_visibleFrames)), double(_numFrames - first)));
    curve.fit(first, first + count - 1);
}

static void checkSamples(const std::vector<float>& samples, int frames) {
    if (samples.size() != size_t(frames) ||
        !std::all_of(samples.begin(), samples.end(), [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("Expected one finite curve sample per frame");
}

void MotionSequencerPanel::setCurve(UI::TimelineCurve curve, CurveBounds bounds) {
    const auto check = [this](const UI::CurveSeries& line) {
        checkSamples(line.samples, _numFrames);
        if (line.axis < -1 || line.axis > 2 || !std::isfinite(line.minSpan) || line.minSpan <= 0)
            throw std::invalid_argument("Expected axis -1..2 and a positive curve span");
    };
    if (_keyTracks.size() != 1 && _keyTracks.size() != 1 + curve.overlays.size())
        throw std::invalid_argument("Curve tracks must match the active curve and its overlays");
    check(curve);
    if (!curve.tangents.empty() && curve.tangents.size() != _keyTracks.front().intervals.size())
        throw std::invalid_argument("Expected one tangent pair per marker");
    for (const auto& pair : curve.tangents)
        for (const auto slope : pair)
            if (slope && !std::isfinite(*slope))
                throw std::invalid_argument("Expected finite tangent slopes");
    for (size_t i = 0; i < _keyTracks.size(); ++i) {
        const auto& track = _keyTracks[i];
        if (i && (track.label != curve.overlays[i - 1].label ||
                  (curve.overlays[i - 1].reference && !track.intervals.empty())))
            throw std::invalid_argument("Invalid editable curve overlay");
        int previous = -1;
        for (const auto& key : track.intervals) {
            if (key[0] != key[1] || key[0] <= previous || key[0] >= _numFrames)
                throw std::invalid_argument("Curve markers must be increasing single frames inside the clip");
            previous = key[0];
        }
    }
    for (const auto& line : curve.overlays) {
        check(line);
        for (int frame : line.markers)
            if (frame < 0 || frame >= _numFrames)
                throw std::invalid_argument("Overlay marker outside the clip");
    }
    fitVisibleValues(curve);
    if (bounds) {
        if (!std::isfinite(bounds->first) || !std::isfinite(bounds->second) ||
            bounds->first >= bounds->second)
            throw std::invalid_argument("Expected increasing finite curve bounds");
        std::tie(curve.low, curve.high) = *bounds;
    }
    // Track captions stay fixed while the curve is scrubbed or resized.
    const auto& track = _keyTracks.front();
    if (curve.axis >= 0)
        curve.shortTitle = EditorTheme::axisLabels[2 * curve.axis];
    if (!curve.unit.empty())
        curve.shortTitle += " (" + curve.unit + ")";
    curve.title = track.label + " " + curve.shortTitle;
    if (curve.normalized)
        curve.title += "   /   Normalized";
    if (track.locked) {
        curve.title = "Locked   " + curve.title;
        curve.shortTitle = "Locked   " + curve.shortTitle;
    }
    _curve = std::move(curve);
}

void MotionSequencerPanel::setCurvePreview(std::vector<float> samples, int overlay) {
    if (!_curve)
        throw std::invalid_argument("No active curve");
    checkSamples(samples, _numFrames);
    auto& line = overlay < 0 ? static_cast<UI::CurveSeries&>(*_curve) : _curve->overlays.at(overlay);
    line.preview = std::move(samples);
}

void MotionSequencerPanel::setKeySelection(const std::vector<std::pair<int, int>>& keys) {
    _selection.reset();
    for (auto& track : _keyTracks)
        track.selected.clear();
    for (auto [row, index] : keys) {
        auto& track = _keyTracks.at(row);
        if (track.selected.empty())
            track.selected.resize(track.intervals.size());
        track.selected.at(index) = true;
        const auto [start, end] = track.intervals[index];
        if (!_selection)
            _selection.emplace(start, end);
        else {
            _selection->first = std::min(_selection->first, start);
            _selection->second = std::max(_selection->second, end);
        }
    }
}

void MotionSequencerPanel::setLegendWidth(float width) {
    _autoMotionLegend = false;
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
    if (!GImGui || !GImGui->WithinFrameScope || (GImGui->CurrentItemFlags & ImGuiItemFlags_Disabled))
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

float MotionSequencerPanel::logicalPx(float value) const {
    return _uiScale.logicalPx(value) * panelScale();
}

float MotionSequencerPanel::trackHeight() const {
    return std::ceil(std::max(logicalPx(20.0f),
                              ImGui::GetTextLineHeight() + logicalPx(8.0f)));
}

void MotionSequencerPanel::buildPanel() {
    const float rowHeight = trackHeight();
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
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
            PanelLayout::PANEL_PERFORMANCE, PanelLayout::PANEL_INSPECTOR,
            PanelLayout::SCENE_CAPTION, PanelLayout::PERFORMANCE_CAPTION};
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

std::pair<std::string, bool> MotionSequencerPanel::buildTimeline(int* motionTrack) {
    if (!GImGui || !GImGui->WithinFrameScope)
        return {};
    ImGui::PushID(this);
    auto result = drawTimeline(trackHeight(), motionTrack);
    ImGui::PopID();
    return result;
}

void MotionSequencerPanel::frameRange(int first, int last) {
    if (first < 0 || last < first || last >= _numFrames)
        throw std::invalid_argument("Focus range outside the timeline");
    _requestedFocus = std::make_pair(first, last);
}

std::pair<std::string, bool> MotionSequencerPanel::drawTimeline(float rowHeight, int* motionTrack) {
    _contactRow = -1;
    _keyInput = {};
    const ImGuiStyle& style = ImGui::GetStyle();
    // App owns Space, including when a timeline child has keyboard focus.
    if (_playbackManaged && ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows) &&
        !(GImGui->CurrentItemFlags & ImGuiItemFlags_Disabled))
        GImGui->NavWindow->StateStorage.SetInt(playbackFocus, ImGui::GetFrameCount());
    processPlaybackShortcuts(true, false);

    const double d = duration();
    const double displayTime = std::min(_time, d);
    using EditorWidgets::buttonWidth;
    using EditorWidgets::checkboxWidth;
    using EditorWidgets::sameLineIfFits;
    using EditorWidgets::toolbarDivider;
    const auto buttonMinWidth = [&](const char* label, float minWidth) {
        return std::max(logicalPx(minWidth), buttonWidth(label));
    };
    const char* foldLabel = _folded ? "Show" : "Hide";
    const bool brand = editorTheme().brand;
    char rate[48];
    if (brand) {
        std::snprintf(rate, sizeof(rate), "%s  %.5g fps##fold",
                      _folded ? ICON_FA_ANGLE_RIGHT : ICON_FA_ANGLE_DOWN, _fps);
        foldLabel = rate;
    }
    const auto* node = ImGui::GetCurrentWindow()->RootWindow->DockNode;
    if (brand && node && node->IsHiddenTabBar() && ImGui::GetContentRegionAvail().x > 48 * ImGui::GetFontSize()) {
        const auto* arrow = _folded ? ICON_FA_ANGLE_RIGHT : ICON_FA_ANGLE_DOWN;
        std::snprintf(rate, sizeof(rate), "%s  Timeline     %.5g fps##fold", arrow, _fps);
    }
    if (EditorWidgets::button(foldLabel, "quiet", buttonMinWidth(foldLabel, 52.0f)))
        _folded = !_folded;
    ImGui::SetItemTooltip("Show or hide timeline tracks and playback controls");
    toolbarDivider();
    const float frameInputWidth = ImGui::CalcTextSize("000000").x +
                                  style.FramePadding.x * 2.0f;
    const float frameWidth = ImGui::CalcTextSize("Frame").x + style.ItemSpacing.x + frameInputWidth;
    sameLineIfFits(frameWidth);
    // Reserve enough digits for the end of the clip so Play stays put while scrubbing.
    const int lastFrame = std::max(_numFrames - 1, 0);
    char time[96];
    std::snprintf(time, sizeof(time), "/ %d    %.3f / %.3f s    %.5g fps", lastFrame, d, d, _fps);
    const float statusWidth = frameWidth + style.ItemSpacing.x +
        std::max(ImGui::CalcTextSize(time).x, ImGui::CalcTextSize("/ 000    00.000 / 00.000 s    00 fps").x);
    const float statusStartX = ImGui::GetCursorPosX();
    const float playButtonWidth =
        std::max(buttonMinWidth("Play", 58.0f), buttonMinWidth("Pause", 58.0f));
    const float speedSliderWidth =
        std::max(logicalPx(75.0f), ImGui::CalcTextSize("4.00").x +
                                       ImGui::GetFrameHeight() +
                                       style.FramePadding.x * 4.0f);
    // Reserve the right edge for framing. Starting a loop must not move the selection buttons.
    const float gap = style.ItemSpacing.x;
    float groupWidth = checkboxWidth("Fit clip");
    if (_editRange)
        groupWidth += gap + buttonWidth("Frame Range");
    if (_curve)
        groupWidth += gap + buttonWidth("Fit Values");
    if (!_keyTracks.empty())
        groupWidth += 2 * gap + buttonWidth("Frame Selected") + buttonWidth("Play Selected");
    const float transportWidth = playButtonWidth + buttonWidth("Reset") + checkboxWidth("Loop") + 2 * gap;
    const float speedWidth = speedSliderWidth + style.ItemInnerSpacing.x + ImGui::CalcTextSize("Speed").x;
    const float rangeWidth = buttonWidth("Range") + (_keyTracks.empty() ? 0.f : gap + buttonWidth("Full Clip"));
    // A toolbar divider occupies one spacing unit with one gap on each side.
    const float divider = 3 * gap;
    const float available = ImGui::GetContentRegionAvail().x;
    const float fixed = transportWidth + 2 * divider + rangeWidth + gap + groupWidth;
    const bool compact = brand || available < statusWidth + gap + fixed + speedWidth + gap + buttonWidth("Presets");
    const float readout = compact ? frameWidth + gap + ImGui::CalcTextSize("/ 000000").x : statusWidth;
    const bool inlineControls = available >= readout + gap + transportWidth;
    const float side = ImGui::GetFrameHeight();
    if (brand && !_folded) {
        const float player = 5 * (side + gap) + frameInputWidth + ImGui::CalcTextSize("/ 0000").x;
        const float centered = (ImGui::GetWindowWidth() - player) * .5f;
        if (centered > statusStartX && available >= centered - statusStartX + player + 9 * side)
            ImGui::SetCursorPosX(centered);
        ImGui::BeginDisabled(_tracks.empty());
        if (EditorWidgets::iconButton(ICON_FA_BACKWARD_STEP, "First frame (Home)", side))
            setCurrentFrame(0);
        ImGui::SameLine();
        if (EditorWidgets::iconButton(ICON_FA_CARET_LEFT, "Previous frame (Left)", side))
            setCurrentFrame(std::max(0, currentFrame() - 1));
        ImGui::SameLine();
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {0, style.FramePadding.y});
        if (EditorWidgets::button(_playing ? ICON_FA_PAUSE : ICON_FA_PLAY, "primary", side,
                                  _playing ? "Pause (Space)" : "Play (Space)"))
            setPlaying(!_playing);
        ImGui::PopStyleVar();
        ImGui::SameLine();
        if (EditorWidgets::iconButton(ICON_FA_CARET_RIGHT, "Next frame (Right)", side))
            setCurrentFrame(std::min(lastFrame, currentFrame() + 1));
        ImGui::SameLine();
        if (EditorWidgets::iconButton(ICON_FA_FORWARD_STEP, "Last frame (End)", side))
            setCurrentFrame(lastFrame);
        ImGui::EndDisabled();
        sameLineIfFits(frameInputWidth + ImGui::CalcTextSize("/ 0000").x + gap);
    } else {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Frame");
        ImGui::SameLine();
    }
    ImGui::SetNextItemWidth(frameInputWidth);
    int inputFrame = currentFrame();
    ImGui::BeginDisabled(_tracks.empty());
    if (ImGui::InputInt("##current_frame", &inputFrame, 0, 0,
                        ImGuiInputTextFlags_EnterReturnsTrue))
        setCurrentFrame(inputFrame);
    EditorWidgets::itemTooltip("Current frame");
    ImGui::EndDisabled();
    if (compact && !_folded)
        std::snprintf(time, sizeof(time), "/ %d", lastFrame);
    else
        std::snprintf(time, sizeof(time), "/ %d    %.3f / %.3f s    %.5g fps", lastFrame, displayTime, d, _fps);
    sameLineIfFits(ImGui::CalcTextSize(time).x);
    ImGui::TextDisabled("%s", time);
    ImGui::SetItemTooltip("%.3f s / %.3f s    %.5g fps", displayTime, d, _fps);

    if (_folded)
        return {};

    if (brand) {
        const float controls = side + buttonWidth("0.00x") + buttonWidth("Range") +
                               buttonWidth("Focus") + 3 * gap;
        EditorWidgets::alignEnd(controls);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {0, style.FramePadding.y});
        if (EditorWidgets::button(ICON_FA_REPEAT, _loop ? "selected" : "quiet", side, "Loop playback"))
            setLoop(!_loop);
        ImGui::PopStyleVar();
    } else {
        if (inlineControls)
            ImGui::SameLine(statusStartX + readout + gap);
        const auto action = UI::playbackButtons(_playing, _loop, playButtonWidth, false);
        if (action == UI::PlaybackAction::Toggle)
            setPlaying(!_playing);
        else if (action == UI::PlaybackAction::Reset)
            setCurrentFrame(0);
        toolbarDivider();
    }
    const auto speedSlider = [&] {
        ImGui::SetNextItemWidth(speedSliderWidth);
        ImGui::SliderFloat("Speed", &_timeScale, 0.0f, 4.0f, "%.2fx");
    };
    char speed[32];
    std::snprintf(speed, sizeof(speed), "%.2fx###speed", _timeScale);
    if (!compact) {
        sameLineIfFits(speedWidth);
        speedSlider();
    }
    const char* presets = compact ? speed : "Presets";
    sameLineIfFits(buttonWidth(presets));
    if (brand ? EditorWidgets::button(presets, "quiet") : ImGui::Button(presets))
        ImGui::OpenPopup("Playback speed");
    ImGui::SetItemTooltip("Playback speed and presets");
    if (ImGui::BeginPopup("Playback speed")) {
        if (compact)
            speedSlider();
        for (float rate : {0.3f, 0.5f, 1.0f, 1.5f, 2.0f}) {
            char label[16];
            std::snprintf(label, sizeof(label), "%gx", rate);
            if (ImGui::Selectable(label, _timeScale == rate))
                _timeScale = rate;
        }
        ImGui::EndPopup();
    }

    if (!brand)
        toolbarDivider();
    sameLineIfFits(buttonWidth("Range"));
    ImGui::BeginDisabled(!_loop || _tracks.empty());
    const char* rangeTip = !_loop ? "Enable Loop to set the playback range" :
                           _tracks.empty() ? "Load a motion to set the playback range" :
                           "Playback range (Shift+drag the ruler)";
    if (EditorWidgets::button("Range", _loopRange ? "selected" : brand ? "quiet" : "neutral", 0, rangeTip))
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
        if (brand && _loopRange && EditorWidgets::button("Full Clip", "quiet", -1)) {
            clearLoopRange();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    ImGui::EndDisabled();
    if (!brand && !_keyTracks.empty() && _loopRange) {
        sameLineIfFits(buttonWidth("Full Clip"));
        if (EditorWidgets::button("Full Clip", "quiet"))
            clearLoopRange();
        ImGui::SetItemTooltip("Clear the playback range without changing the edit range");
    }

    int frame = currentFrame();
    MotionSequence sequence(*this);
    UI::SequencerConfig config;
    bool fitToContentChanged = false;
    if (brand) {
        sameLineIfFits(buttonWidth("Focus"));
        if (EditorWidgets::button("Focus", "quiet", 0, "Fit clip, range, values or selected keys"))
            ImGui::OpenPopup("Timeline focus");
    } else {
        EditorWidgets::alignEnd(groupWidth);
    }
    if (!brand || ImGui::BeginPopup("Timeline focus")) {
        // Menu items size the popup to the longest label and return focus to the tracks.
        const auto action = [brand](const char* label) {
            return brand ? ImGui::MenuItem(label) : EditorWidgets::button(label, "quiet");
        };
        if (_editRange) {
            if (action("Frame Range"))
                _requestedFocus = _editRange;
            ImGui::SetItemTooltip("Zoom to the edit range without changing playback");
            if (!brand) sameLineIfFits(checkboxWidth("Fit clip"));
        }
        fitToContentChanged = brand ? ImGui::MenuItem("Fit clip", nullptr, &_fitToContent)
                                    : EditorWidgets::checkbox("Fit clip", &_fitToContent);
        ImGui::SetItemTooltip("Fit all frames. Use the wheel to zoom around the pointer.");
        if (_curve) {
            if (!brand) sameLineIfFits(buttonWidth("Fit Values"));
            if (action("Fit Values") || (fitToContentChanged && _fitToContent))
                fitVisibleValues(*_curve);
            ImGui::SetItemTooltip("Fit the vertical range to the visible frames");
        }
        if (!_keyTracks.empty()) {
            if (!brand) sameLineIfFits(buttonWidth("Frame Selected"));
            ImGui::BeginDisabled(!_selection);
            if (action("Frame Selected"))
                _requestedFocus = _selection;
            ImGui::SetItemTooltip("Zoom to the selected keys");
            if (!brand) sameLineIfFits(buttonWidth("Play Selected"));
            if (brand ? ImGui::MenuItem("Play Selected") : ImGui::Button("Play Selected")) {
                auto [first, last] = *_selection;
                // A single pose needs some lead-in and follow-through to judge timing.
                if (first == last) {
                    constexpr double contextSeconds = 0.25;
                    const int padding = int(std::clamp(std::round(_fps * contextSeconds), 1.0, double(_numFrames)));
                    first -= std::min(first, padding);
                    last += std::min(_numFrames - 1 - last, padding);
                }
                setLoopRange(first, last);
                setLoop(true);
                setCurrentFrame(first);
                setPlaying(true);
            }
            ImGui::SetItemTooltip("Loop the selected keys or play around a single key");
            ImGui::EndDisabled();
        }
        if (brand)
            ImGui::EndPopup();
    }
    if (_requestedFocus) {
        config.frameSelection = _requestedFocus;
        _fitToContent = false;
        if (_curve)
            _curve->fit(_requestedFocus->first, _requestedFocus->second);
        _requestedFocus.reset();
    }
    if (!_dragStatus.empty())
        config.dragStatus = _dragStatus.c_str();
    config.fitToggle = &_fitToContent;
    config.motionTrack = motionTrack;
    // Reprojecting a paused playhead onto another track grid is not a seek.
    config.cursorMoved = _lastCursor >= 0 && _lastCursor != frame;
    _lastCursor = frame;
    config.visibleFrames = &_visibleFrames;
    config.editRange = _editRange;
    config.contacts = &_contacts;
    if (_loop)
        config.loopRange = _loopRange;
    config.keyDelta = _keyDelta;
    config.curve = _curve ? &*_curve : nullptr;
    config.valueDelta = _valueDelta;
    config.conflict = _keyConflict;
    config.fitToContent = _fitToContent;
    config.requestFitToContent = fitToContentChanged && _fitToContent;
    config.requestRestoreView = fitToContentChanged && !_fitToContent;
    config.minFramePixelWidth = logicalPx(config.minFramePixelWidth);
    config.maxFramePixelWidth = logicalPx(config.maxFramePixelWidth);
    // Match the default tools column on wide motion timelines. Leave at
    // least three quarters for playback on smaller docks until a manual resize.
    config.minLegendWidth = logicalPx(96.0f);
    const bool motionRows = brand && !_tracks.empty() && _keyTracks.empty() && _contacts.empty();
    const bool autoLegend = _autoMotionLegend && motionRows;
    const auto canvas = ImGui::GetContentRegionAvail();
    float legendWidth = autoLegend
        ? std::clamp(canvas.x * .25f, config.minLegendWidth,
                     logicalPx(BrandStyle::toolWidth - BrandStyle::padding))
        : logicalPx(_legendWidth);
    const float requestedWidth = legendWidth;
    config.legendWidth = static_cast<int>(legendWidth);
    config.legendWidthValue = &legendWidth;
    float motionNameLegendWidth = 0.0f;
    for (int i = 0; i < sequence.GetItemCount(); ++i) {
        motionNameLegendWidth =
            std::max(motionNameLegendWidth,
                     ImGui::CalcTextSize(sequence.GetItemLabel(i)).x + logicalPx(24.0f));
    }
    config.maxLegendWidth = std::max(logicalPx(420.0f), motionNameLegendWidth);
    config.legendResizeHandleWidth = logicalPx(10.0f);
    config.scrollBarHeight = logicalPx(config.scrollBarHeight);
    config.childBottomPadding = logicalPx(config.childBottomPadding);
    // Size rows after the transport has wrapped in narrow or floating docks.
    if (brand && _editRange && !_keyTracks.empty() && !_curve && _contacts.empty()) {
        const float space = canvas.y - config.childBottomPadding - 2 * style.FramePadding.y;
        const float rows = 1.f + std::min<size_t>(3, _keyTracks.size());
        rowHeight = std::max(rowHeight, std::min(space / rows, logicalPx(BrandStyle::treeHeight)));
    } else if (motionRows && motionTrack) {
        const float space = canvas.y - style.ItemSpacing.y - 2 * style.FramePadding.y - config.childBottomPadding;
        const float rows = 1.f + std::min<size_t>(3, _tracks.size());
        rowHeight = std::max(rowHeight, std::min(space / rows, logicalPx(BrandStyle::detailRowHeight)));
    } else if (motionRows && canvas.y >= logicalPx(150.f) - ImGui::GetFrameHeightWithSpacing()) {
        rowHeight = std::ceil(logicalPx(BrandStyle::controlHeight));
    }
    config.itemHeight = static_cast<int>(rowHeight);
    config.minTickSpacing = brand ? 8 * ImGui::GetFontSize() : logicalPx(config.minTickSpacing);
    config.cursorWidth = logicalPx(config.cursorWidth);
    config.minHandleWidth = logicalPx(config.minHandleWidth);
    config.minScrollBarWidth = logicalPx(config.minScrollBarWidth);
    config.rectRounding = logicalPx(config.rectRounding);
    const bool changed =
        UI::sequencer(&sequence, &frame, &_expanded, &_selectedTrack,
                      &_firstFrame, UI::SequencerChangeFrame, config);
    if (fitToContentChanged || config.frameSelection || sequence.viewEdited)
        _viewerView.reset();
    if (autoLegend && legendWidth != requestedWidth)
        _autoMotionLegend = false;
    _legendWidth = legendWidth / logicalPx(1.0f);
    if (sequence.requestedFocus)
        frameRange(sequence.requestedFocus->first, sequence.requestedFocus->second);
    if (sequence.requestedLoop) {
        _loop = true;
        setLoopRange(sequence.requestedLoop->first, sequence.requestedLoop->second);
    }
    if (changed)
        setCurrentFrame(frame);

    if (_showProgressBar) {
        const float progress = d > 1e-6f ? displayTime / d : 0.0f;
        char overlay[32];
        std::snprintf(overlay, sizeof(overlay), "%.1f%%", progress * 100.0f);
        ImGui::ProgressBar(progress, ImVec2(-1.0f, 0.0f), overlay);
    }
    _keyInput = std::move(sequence.keyInput);
    _contactRow = sequence.contactRow;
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
