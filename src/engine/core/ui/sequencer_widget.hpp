#ifndef _SEQUENCER_WIDGET_HPP_
#define _SEQUENCER_WIDGET_HPP_

// This code is modificated from :
// https://github.com/CedricGuillemet/ImGuizmo
// v1.92.5 WIP

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

struct ImDrawList;
struct ImRect;

namespace KE {
namespace UI {

enum class PlaybackAction { None, Toggle, Step, Reset };

PlaybackAction playbackButtons(bool playing, bool& loop, float playWidth,
                               bool showStep);

struct TimelineShortcuts {
    float leftHold = 0.0f, rightHold = 0.0f;
    std::optional<int> read(int current, int last, bool accelerate,
                            bool* toggle = nullptr);
};

enum SequencerOptions {
    SequencerEditNone = 0,
    SequencerEditStartEnd = 1 << 1,
    SequencerChangeFrame = 1 << 3,
    SequencerAdd = 1 << 4,
    SequencerDel = 1 << 5,
    SequencerCopyPaste = 1 << 6,
    SequencerEditAll = SequencerEditStartEnd | SequencerChangeFrame,
};

// One evaluated scalar per frame. Sparse keys remain in the associated track.
struct CurveSeries {
    std::vector<float> samples;
    std::string unit;
    int axis = -1;
    float low = 0, high = 0;
    float minSpan = 1;
    std::vector<float> preview;
    const auto& values() const { return preview.empty() ? samples : preview; }
};

struct CurveOverlay : CurveSeries {
    std::string label;
    std::vector<int> markers;
    bool reference = false;
};

struct TimelineCurve : CurveSeries {
    std::string title, shortTitle;
    std::vector<CurveOverlay> overlays;
    // Incoming and outgoing slopes in units per frame, parallel to the key track.
    std::vector<std::array<std::optional<float>, 2>> tangents;
    bool linkedTangents = false;
    bool normalized = false;
    int legendOffset = 0;
    bool independent(const CurveOverlay& line) const {
        return (normalized && !line.reference) || line.unit != unit;
    }
    void fit(int first, int last);
};

struct KeyInput {
    bool context = false;
    int hitStart = -1;
    int overlay = -1;
    int tangentSide = -1;
    float slope = 0;
    float valueDelta = 0;
    std::optional<std::vector<std::pair<std::string, int>>> box;
};

// Read-only contact intervals use the panel's inclusive frame grid.
using ContactRows = std::vector<std::pair<std::string, std::vector<std::array<int, 2>>>>;

struct SequencerConfig {
    // Only the motion viewer owns a selection independent of key editing.
    int* motionTrack = nullptr;
    const ContactRows* contacts = nullptr;
    // Share the time span across different window widths and ImGui ID scopes.
    float* visibleFrames = nullptr;
    // Interactive motion panels can leave fit mode on cursor-centered zoom.
    bool* fitToggle = nullptr;
    bool cursorMoved = false;
    std::optional<std::pair<int, int>> editRange, loopRange;
    std::optional<std::pair<int, int>> frameSelection;
    const char* dragStatus = nullptr;
    int keyDelta = 0;
    TimelineCurve* curve = nullptr;
    float valueDelta = 0;
    bool conflict = false;
    // Fit the full frame range into the available timeline width.
    bool fitToContent = false;
    // Refit once immediately, for example when a UI toggle is enabled.
    bool requestFitToContent = false;
    // Restore the timeline view saved before fit-to-content was enabled.
    bool requestRestoreView = false;
    // Show the bottom bar for panning and zooming the visible frame range.
    bool showScrollBar = false;
    // Smallest allowed pixels-per-frame scale.
    float minFramePixelWidth = 0.1f;
    // Largest allowed pixels-per-frame scale.
    float maxFramePixelWidth = 50.0f;
    // Smoothing factor for animated zoom changes.
    float framePixelLerp = 0.33f;
    // Width reserved for track labels on the left.
    int legendWidth = 200;
    // Optional live legend width value updated by dragging the splitter.
    float* legendWidthValue = nullptr;
    // Smallest draggable legend width.
    float minLegendWidth = 80.0f;
    // Largest draggable legend width.
    float maxLegendWidth = 420.0f;
    // Hit area around the legend/timeline splitter.
    float legendResizeHandleWidth = 10.0f;
    // Height of one track row and the frame header.
    int itemHeight = 20;
    // Height of the optional bottom panning/zoom bar.
    float scrollBarHeight = 14.0f;
    // Padding below the track content area.
    float childBottomPadding = 8.0f;
    // Minimum pixel spacing between major frame ticks.
    float minTickSpacing = 150.0f;
    // Width of the current-frame cursor line.
    float cursorWidth = 8.0f;
    // Minimum width of draggable clip handles.
    float minHandleWidth = 10.0f;
    // Minimum width of the scrollbar thumb.
    float minScrollBarWidth = 44.0f;
    // Corner radius for major timeline rectangles.
    float rectRounding = 7.0f;
};

struct FrameTrack {
    float x, y, height;
    double frameWidth;
    int firstFrame = 0;

    float xAt(double frame) const;
    double frameAt(float pixel) const;
    void drawInterval(ImDrawList* draw, int start, int end, unsigned int color,
                      float rounding = 0.f, float keyRadius = 0.f) const;
};

struct KeyTrack {
    std::string label;
    // An explicit data color overrides the current theme.
    std::optional<unsigned int> color;
    // Inclusive frame bounds. A single frame represents a key.
    std::vector<std::array<int, 2>> intervals;
    std::vector<bool> selected;
    bool locked = false;
};

struct SequenceInterface {
    int contactRow = -1;
    bool focused = false;
    int activeKeyTrack = -1;
    bool keyTrackPressed = false;
    KeyInput keyInput;
    std::optional<std::pair<int, int>> requestedLoop;
    std::optional<std::pair<int, int>> requestedFocus;
    bool viewEdited = false;

    virtual int GetFrameMin() const = 0;
    virtual int GetFrameMax() const = 0;
    virtual int GetItemCount() const = 0;

    virtual void BeginEdit(int index) {}
    virtual void EndEdit() {}
    virtual int GetItemTypeCount() const { return 0; }
    virtual const char* GetItemTypeName(int typeIndex) const { return ""; }
    virtual const char* GetItemLabel(int index) const { return ""; }
    virtual const KeyTrack* GetKeyTrack(int index) const { return nullptr; }
    // Optional cursor for one track, expressed in the shared frame space.
    // A negative value disables the per-track cursor.
    virtual int GetItemCurrentFrame(int index) const { return -1; }
    virtual const char* GetCollapseFmt() const {
        return "%d Frames / %d entries";
    }

    virtual void Get(int index, int** start, int** end, int* type,
                     unsigned int* color) = 0;
    virtual void Add(int type) {}
    virtual void Del(int index) {}
    virtual void Duplicate(int index) {}

    virtual void Copy() {}
    virtual void Paste() {}

    virtual size_t GetCustomHeight(int index) { return 0; }
    virtual void DoubleClick(int index) {}
    virtual void CustomDraw(int index, ImDrawList* drawList, const ImRect& rect,
                            const ImRect& legendRect,
                            const ImRect& clippingRect,
                            const ImRect& legendClippingRect) {}
    virtual void CustomDrawCompact(int index, ImDrawList* drawList,
                                   const ImRect& rect,
                                   const ImRect& clippingRect) {}

    virtual ~SequenceInterface() = default;
};

bool sequencer(SequenceInterface* sequence, int* currentFrame, bool* expanded,
               int* selectedEntry, int* firstFrame, int sequenceOptions,
               const SequencerConfig& config = {});
} // namespace UI
} // namespace KE

#endif // _SEQUENCER_WIDGET_HPP_
