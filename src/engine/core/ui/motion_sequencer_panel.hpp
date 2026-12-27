#ifndef _MOTION_SEQUENCER_PANEL_HPP_
#define _MOTION_SEQUENCER_PANEL_HPP_

#include "panel.hpp"
#include "sequencer_widget.hpp"
#include "ui_scale.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace KE {

class MotionSequencerPanel : public Panel {
  public:
    using FrameChangedCallback = std::function<void(int)>;
    using PlayingChangedCallback = std::function<void(bool)>;

    MotionSequencerPanel();
    ~MotionSequencerPanel();

    void setMotion(std::string motionName, int numFrames, double fps);
    void setMotions(std::vector<std::string> motionNames,
                    std::vector<int> numFrames, std::vector<double> fps);
    void replaceMotionTracks(std::vector<std::string> names,
                             std::vector<int> frames, std::vector<double> rates,
                             double hiddenDuration);
    void clearMotions();
    void setMotionName(std::string name);
    void setMotionColorIndex(size_t track, size_t color) { _tracks.at(track).colorIdx = color; }
    void setResultTrack(std::string name, std::optional<std::pair<int, int>> frames, size_t color);
    // Identifies a track set even when a replacement has the same name and frame grid.
    uint64_t motionId() const { return _motionId; }
    void setCurrentTime(double time);
    // Advance once per update, including when no timeline UI is drawn.
    bool advance(double dt, std::optional<std::pair<double, double>> bounds = {});
    // A source clip may have a different frame grid from the timeline.
    int sourceFrame(int count, double fps) const;
    void seekSourceFrame(int frame, int count, double fps);
    // Pause and seek to a clamped, zero-based frame, notifying listeners.
    void setCurrentFrame(int frame);
    double currentTime() const { return _time; }
    double duration() const;
    // All editor clocks use seconds and half-open frame intervals.
    static int frameAtTime(double time, double fps, int count, bool loop);
    // All tracks use the panel's shared frame grid, including mixed-rate clips.
    std::pair<int, double> frameSpec() const { return {_numFrames, _fps}; }
    void setPlaying(bool playing);
    bool isPlaying() const { return _playing; }
    void setLoop(bool loop) { _loop = loop; }
    bool loop() const { return _loop; }
    // Inclusive zero-based frames; applies only while playing with Loop enabled.
    void setLoopRange(int startFrame, int endFrame);
    void clearLoopRange() {
        _loopRange.reset();
        _viewerRange.reset();
    }
    std::optional<std::pair<int, int>> loopRange() const { return _loopRange; }
    // Exclusive end time includes the full duration of the last frame.
    std::optional<std::pair<double, double>> loopRangeTimes() const;
    void setTimeScale(float timeScale);
    float timeScale() const { return _timeScale; }
    void setTransparent(bool transparent) { _transparent = transparent; }
    bool transparent() const { return _transparent; }
    void setOverlay(bool overlay) { _overlay = overlay; }
    bool overlay() const { return _overlay; }
    void setOverlayWidthRatio(float ratio);
    float overlayWidthRatio() const { return _overlayWidthRatio; }
    void setLegendWidth(float width);
    float legendWidth() const { return _legendWidth; }
    void setUiScale(float scale) { _uiScale.setUserScale(scale); }
    float uiScale() const { return _uiScale.value(); }
    void setFolded(bool folded) { _folded = folded; }
    bool folded() const { return _folded; }
    void setShowProgressBar(bool show) { _showProgressBar = show; }
    bool showProgressBar() const { return _showProgressBar; }
    void setFrameChangedCallback(FrameChangedCallback callback);
    void setPlayingChangedCallback(PlayingChangedCallback callback);
    void setPlaybackManaged(bool managed) { _playbackManaged = managed; }
    void buildPanel() override;
    auto view() const {
        return std::make_tuple(_firstFrame, _expanded, _selectedTrack, _fitToContent);
    }
    void setView(int firstFrame, bool expanded, int selectedTrack, bool fitToContent);
    void setContactRows(UI::ContactRows rows) { _contacts = std::move(rows); }
    int contactRow() const { return _contactRow; }
    void setKeyTracks(std::vector<UI::KeyTrack> tracks) {
        _keyTracks = std::move(tracks);
        _selection.reset();
        _curve.reset();
        setKeyPreview(0, false, 0, {});
    }
    using CurveBounds = std::optional<std::pair<float, float>>;
    void setCurve(UI::TimelineCurve curve, CurveBounds bounds);
    CurveBounds curveBounds() const {
        if (!_curve)
            return std::nullopt;
        return std::make_pair(_curve->low, _curve->high);
    }
    void setCurvePreview(std::vector<float> samples, int overlay);
    void setKeySelection(const std::vector<std::pair<int, int>>& keys);
    void frameRange(int first, int last);
    void setEditRange(std::optional<std::pair<int, int>> range) {
        if (range && (range->first < 0 || range->first > range->second ||
                      range->second >= _numFrames))
            throw std::invalid_argument("Edit range outside the timeline");
        _editRange = range;
    }
    void setKeyPreview(int delta, bool conflict, float valueDelta, std::string status) {
        _keyDelta = delta;
        _valueDelta = valueDelta;
        _keyConflict = conflict;
        _dragStatus = std::move(status);
        if (_curve && (conflict || (!delta && !valueDelta))) {
            _curve->preview.clear();
            for (auto& line : _curve->overlays)
                line.preview.clear();
        }
    }
    const UI::KeyInput& keyInput() const { return _keyInput; }
    // Draw inside the caller's window and return the active track and press edge.
    std::pair<std::string, bool> buildTimeline(int* motionTrack = nullptr);
    // For custom timeline UIs, call once after ImGui::NewFrame().
    void handlePlaybackShortcuts();
    static bool hasPlaybackFocus();
    int currentFrame() const;

  private:
    class MotionSequence;

    float logicalPx(float value) const;
    float trackHeight() const;
    void fitVisibleValues(UI::TimelineCurve& curve) const;
    std::pair<std::string, bool> drawTimeline(float rowHeight, int* motionTrack = nullptr);
    void processPlaybackShortcuts(bool accelerate, bool togglePlayback);
    void emitPlayingChanged();

    uint64_t _motionId = 0;
    struct MotionTrack {
        std::string name;
        int start;
        int end;
        // A solved excerpt shares its source clock and has no independent loop.
        std::optional<double> period;
        size_t colorIdx = 0;
    };
    std::vector<MotionTrack> _tracks{{"Motion", 0, 0, 1.0 / 30.0}};
    UI::ContactRows _contacts;
    int _contactRow = -1;
    std::vector<UI::KeyTrack> _keyTracks;
    std::optional<std::pair<int, int>> _editRange;
    std::optional<std::pair<int, int>> _requestedFocus;
    std::optional<std::pair<int, int>> _selection;
    int _keyDelta = 0;
    bool _keyConflict = false;
    std::string _dragStatus;
    UI::KeyInput _keyInput;
    std::optional<UI::TimelineCurve> _curve;
    float _valueDelta = 0;
    int _numFrames = 1;
    double _fps = 30.0;
    double _time = 0.0;
    bool _playing = true;
    bool _playbackManaged = false;
    bool _loop = true;
    std::optional<std::pair<int, int>> _loopRange;
    // A shorter or slower visible clip can temporarily clip or round the timeline.
    // Each explicit seek, range edit or pan replaces only its own saved seconds.
    std::optional<double> _viewerTime;
    std::optional<std::pair<double, double>> _viewerRange;
    std::optional<std::pair<double, double>> _viewerView;
    int _lastCursor = -1;
    bool _fitToContent = true;
    float _visibleFrames = 0;
    bool _expanded = true;
    bool _transparent = false;
    bool _overlay = true;
    bool _folded = false;
    bool _showProgressBar = false;
    float _overlayWidthRatio = 0.70f;
    float _legendWidth = 200.0f;
    bool _autoMotionLegend = true;
    float _timeScale = 1.0f;
    UI::TimelineShortcuts _shortcuts;
    int _lastPlaybackShortcutFrame = -1;
    int _firstFrame = 0;
    int _selectedTrack = -1;
    UIScale _uiScale;
    FrameChangedCallback _onFrameChanged;
    PlayingChangedCallback _onPlayingChanged;
};

} // namespace KE

#endif // _MOTION_SEQUENCER_PANEL_HPP_
