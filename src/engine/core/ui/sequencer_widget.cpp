// This code is modificated from :
// https://github.com/CedricGuillemet/ImGuizmo
// v1.92.5 WIP
#include "sequencer_widget.hpp"
#include "timeline_curve.hpp"
#include "editor_widgets.hpp"
#include "imgui.h"
#include "imgui_internal.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace KE::UI {
#ifndef IMGUI_DEFINE_MATH_OPERATORS
static ImVec2 operator+(const ImVec2& a, const ImVec2& b) {
    return ImVec2(a.x + b.x, a.y + b.y);
}
#endif

PlaybackAction playbackButtons(bool playing, bool& loop, float playWidth,
                               bool showStep) {
    auto action = PlaybackAction::None;
    if (EditorWidgets::button(playing ? "Pause" : "Play", "primary", playWidth))
        action = PlaybackAction::Toggle;
    if (showStep) {
        EditorWidgets::sameLineIfFits(EditorWidgets::buttonWidth("Step"));
        if (ImGui::Button("Step"))
            action = PlaybackAction::Step;
    }
    EditorWidgets::sameLineIfFits(EditorWidgets::buttonWidth("Reset"));
    if (EditorWidgets::button("Reset", "quiet", 0, "Return to the first frame"))
        action = PlaybackAction::Reset;
    EditorWidgets::sameLineIfFits(EditorWidgets::checkboxWidth("Loop"));
    EditorWidgets::checkbox("Loop", &loop);
    return action;
}

std::optional<int> TimelineShortcuts::read(int current, int last,
                                           bool accelerate, bool* toggle) {
    if (toggle)
        *toggle = false;
    const ImGuiIO& io = ImGui::GetIO();
    if (io.WantTextInput || ImGui::IsAnyItemActive() || io.KeyCtrl ||
        io.KeyAlt || io.KeySuper ||
        ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId |
                                        ImGuiPopupFlags_AnyPopupLevel)) {
        leftHold = rightHold = 0.0f;
        return {};
    }
    if (toggle)
        *toggle = ImGui::IsKeyPressed(ImGuiKey_Space, false);
    if (ImGui::IsKeyPressed(ImGuiKey_Home, false))
        return 0;
    if (ImGui::IsKeyPressed(ImGuiKey_End, false))
        return last;
    leftHold =
        ImGui::IsKeyDown(ImGuiKey_LeftArrow) ? leftHold + io.DeltaTime : 0.0f;
    rightHold =
        ImGui::IsKeyDown(ImGuiKey_RightArrow) ? rightHold + io.DeltaTime : 0.0f;

    constexpr float accelerateAfterSeconds = 5.0f;
    constexpr int acceleratedStep = 30;
    const auto step = [accelerate](float held) {
        return accelerate && held >= accelerateAfterSeconds ? acceleratedStep : 1;
    };
    const int leftPresses = ImGui::GetKeyPressedAmount(
        ImGuiKey_LeftArrow, io.KeyRepeatDelay, io.KeyRepeatRate);
    const int rightPresses = ImGui::GetKeyPressedAmount(
        ImGuiKey_RightArrow, io.KeyRepeatDelay, io.KeyRepeatRate);
    const int stepOffset = rightPresses * step(rightHold) - leftPresses * step(leftHold);
    if (stepOffset == 0)
        return {};
    return ImClamp(current + stepOffset, 0, last);
}

static void drawLegendLabel(ImDrawList* draw, ImVec2 pos, float width,
                            ImU32 color, const char* text) {
    if (!text || width <= 0)
        return;
    const float right = pos.x + width;
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::RenderTextEllipsis(draw, pos, {right, pos.y + ImGui::GetFontSize()},
                              right, right, text, text + std::strlen(text), nullptr);
    ImGui::PopStyleColor();
}

static bool SequencerAddDelButton(ImDrawList* draw_list, ImVec2 pos,
                                  bool add = true) {
    ImGuiIO& io = ImGui::GetIO();
    ImRect btnRect(pos, ImVec2(pos.x + 16, pos.y + 16));
    bool overBtn = btnRect.Contains(io.MousePos);
    bool containedClick = overBtn && btnRect.Contains(io.MouseClickedPos[0]);
    bool clickedBtn = containedClick && io.MouseReleased[0];
    const auto btnColor = ImGui::GetColorU32(overBtn ? ImGuiCol_CheckMark : ImGuiCol_TextDisabled);
    if (containedClick && io.MouseDownDuration[0] > 0)
        btnRect.Expand(2.0f);

    float midy = pos.y + 16 / 2 - 0.5f;
    float midx = pos.x + 16 / 2 - 0.5f;
    draw_list->AddRect(btnRect.Min, btnRect.Max, btnColor, 4);
    draw_list->AddLine(ImVec2(btnRect.Min.x + 3, midy),
                       ImVec2(btnRect.Max.x - 3, midy), btnColor, 2);
    if (add)
        draw_list->AddLine(ImVec2(midx, btnRect.Min.y + 3),
                           ImVec2(midx, btnRect.Max.y - 3), btnColor, 2);
    return clickedBtn;
}

// Keep subpixel keys visible and pick the closest marker under the press.
float FrameTrack::xAt(double frame) const {
    return x + float((frame - firstFrame) * frameWidth);
}

double FrameTrack::frameAt(float pixel) const {
    return firstFrame + std::floor((pixel - x) / frameWidth);
}

void FrameTrack::drawInterval(ImDrawList* draw, int start, int end,
                              unsigned int color, float rounding,
                              float keyRadius) const {
    if (end < start)
        return;
    const bool key = start == end && keyRadius > 0.f;
    const float left = key ? xAt(start + 0.5) - keyRadius : xAt(start);
    const float right = key ? xAt(start + 0.5) + keyRadius : xAt(end + 1.0);
    const ImRect rect(left, y + 2.f, right, y + height - 2.f);
    if (!rect.Overlaps(ImRect(draw->GetClipRectMin(), draw->GetClipRectMax())))
        return;
    if (key) {
        const auto center = rect.GetCenter();
        draw->AddQuadFilled({center.x, rect.Min.y}, {rect.Max.x, center.y},
                            {center.x, rect.Max.y}, {rect.Min.x, center.y}, color);
    } else {
        draw->AddRectFilled(rect.Min, rect.Max, color, rounding);
    }
}

static const std::array<int, 2>* drawKeyTrack(
    const KeyTrack& track, int index, ImDrawList* draw, const FrameTrack& row,
    ImVec2 press, bool hovered, float rulerTop, const CurvePlot* plot,
    const SequencerConfig& config, CurveHit picked) {
    const auto& theme = editorTheme();
    const auto color = track.locked ? ImGui::GetColorU32(ImGuiCol_TextDisabled)
                       : plot ? (index ? plot->overlayColor(index - 1) : plot->color())
                              : track.color.value_or(theme.trackColor(index));
    const auto outline = ImGui::GetColorU32(ImGuiCol_Text);
    const auto preview = ImGui::GetColorU32(config.conflict ? theme.danger : theme.primary);
    const float radius = keyRadius(config.itemHeight);
    const float middle = row.y + row.height * 0.5f;
    const int frame = static_cast<int>(row.frameAt(press.x));
    float closest = radius + panelScale();
    const auto* hit = picked.track == index ? picked.key : nullptr;
    auto marker = [&](int source, int endFrame, ImU32 fill, float padding, bool ghost = false) {
        const double offset = ghost ? config.keyDelta : 0;
        const double start = source + offset, end = endFrame + offset;
        if (row.xAt(end + 1) + radius < draw->GetClipRectMin().x ||
            row.xAt(start) - radius > draw->GetClipRectMax().x)
            return;
        const float r = radius + padding;
        const float x = row.xAt(start + 0.5);
        const float y = plot ? plot->keyY(index, source, ghost ? config.valueDelta : 0) : middle;
        if (start != end) {
            const float left = row.xAt(start);
            const float right = ImMax(left + panelScale(), row.xAt(end + 1));
            draw->AddRectFilled({left - padding, y - r}, {right + padding, y + r},
                                fill, ImGui::GetStyle().FrameRounding);
        } else if (plot ? index != 0 : index % 2) {
            draw->AddCircleFilled({x, y}, r, fill);
        } else {
            draw->AddQuadFilled({x, y - r}, {x + r, y}, {x, y + r}, {x - r, y}, fill);
        }
    };
    size_t firstIdx = 0;
    size_t endIdx = track.intervals.size();
    if (plot) {
        const float padding = radius + 2 * panelScale();
        firstIdx = CurvePlot::firstKey(track, row.frameAt(draw->GetClipRectMin().x - padding)) - track.intervals.begin();
        endIdx = CurvePlot::firstKey(track, row.frameAt(draw->GetClipRectMax().x + padding) + 1) - track.intervals.begin();
    }
    for (size_t i = firstIdx; i < endIdx; ++i) {
        const auto [start, end] = track.intervals[i];
        const bool selected = !track.selected.empty() && track.selected[i];
        if (!plot && start == end) {
            const float distance = ImAbs(press.x - row.xAt(start + 0.5));
            if (distance < closest) {
                closest = distance;
                hit = &track.intervals[i];
            }
        } else if (!plot && !hit && frame >= start && frame <= end) {
            hit = &track.intervals[i];
        }
        if (selected && plot && !plot->curve.preview.empty() && (config.keyDelta || config.valueDelta))
            continue;
        if (selected)
            marker(start, end, outline, 2 * panelScale());
        marker(start, end, color, 0);
    }
    if (hovered && plot && !hit && frame >= 0 && frame < int(plot->curve.samples.size())) {
        const int other = plot->highlighted;
        const float y = other < 0 ? plot->yAt(frame) : plot->overlayY(plot->curve.overlays[other], frame);
        draw->AddCircle({row.xAt(frame + 0.5), y}, radius, outline, 0, panelScale());
        if (other >= 0) {
            const auto& line = plot->curve.overlays[other];
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::SetTooltip("%s    /    Frame %d    /    %.4f %s", line.label.c_str(),
                              frame, line.values()[frame], line.unit.c_str());
        } else {
            ImGui::SetTooltip("Frame %d    /    %.4f %s", frame, plot->curve.samples[frame],
                              plot->curve.unit.c_str());
        }
    } else if (hovered && hit) {
        const auto [first, last] = *hit;
        if (!track.locked) {
            ImGui::SetMouseCursor(plot ? ImGuiMouseCursor_ResizeAll : ImGuiMouseCursor_ResizeEW);
            marker(first, last, ImGui::GetColorU32(theme.selected), 3 * panelScale());
            marker(first, last, color, panelScale());
        }
        // Keep the other lanes visible when keys are close together.
        if (!plot)
            ImGui::SetNextWindowPos({press.x, rulerTop}, ImGuiCond_Always, {0.5f, 1.0f});
        if (plot)
            ImGui::SetTooltip("%s    /    Frame %d    /    %.3f %s", track.label.c_str(), first,
                              plot->series(index).samples[first], plot->series(index).unit.c_str());
        else if (first == last)
            ImGui::SetTooltip("%s    /    Frame %d", track.label.c_str(), first);
        else
            ImGui::SetTooltip("%s    /    Frames %d - %d", track.label.c_str(), first, last);
    }
    // Draw destinations last, including when a stationary key occupies the same frame.
    if (config.keyDelta || config.valueDelta) {
        for (size_t i = 0; i < track.selected.size(); ++i) {
            if (!track.selected[i])
                continue;
            const auto [start, end] = track.intervals[i];
            marker(start, end, preview, panelScale(), true);
        }
    }
    return track.locked ? nullptr : hit;
}

static void selectBox(SequenceInterface& sequence, ImDrawList* draw, const FrameTrack& row,
                      const CurvePlot* plot, float itemHeight, ImVec2 start, ImVec2 end) {
    const ImRect rect(ImMin(start, end), ImMax(start, end));
    auto& keys = sequence.keyInput.box.emplace();
    for (int i = 0; i < sequence.GetItemCount(); ++i) {
        const auto& track = *sequence.GetKeyTrack(i);
        if (track.locked)
            continue;
        for (const auto& [first, last] : track.intervals) {
            const float y = plot ? plot->keyY(i, first) : row.y + (i + 0.5f) * itemHeight;
            if (y >= rect.Min.y && y <= rect.Max.y && row.xAt(first + 0.5) <= rect.Max.x &&
                row.xAt(last + 0.5) >= rect.Min.x)
                keys.emplace_back(track.label, first);
        }
    }
    auto fill = editorTheme().selected;
    draw->AddRect(rect.Min, rect.Max, ImGui::GetColorU32(fill));
    fill.w *= 0.18f;
    draw->AddRectFilled(rect.Min, rect.Max, ImGui::GetColorU32(fill));
    ImGui::SetNextWindowPos({rect.GetCenter().x, row.y - itemHeight},
                            ImGuiCond_Always, {0.5f, 1.0f});
    ImGui::SetTooltip("%zu in box", keys.size());
}

static void drawRange(ImDrawList* draw, const FrameTrack& row,
                      std::pair<int, int> range, ImU32 color, bool loop) {
    const float left = row.xAt(range.first);
    const float right = row.xAt(range.second + 1.0);
    const float thickness = 2 * panelScale();
    const float y = loop ? row.y + row.height : row.y;
    const float tip = y + (loop ? -1 : 1) * thickness * 3;
    draw->AddLine({left, y}, {right, y}, color, thickness);
    draw->AddLine({left, y}, {left, tip}, color, thickness);
    draw->AddLine({right, y}, {right, tip}, color, thickness);
}

bool sequencer(SequenceInterface* sequence, int* currentFrame, bool* expanded,
               int* selectedEntry, int* firstFrame, int sequenceOptions,
               const SequencerConfig& config) {
    bool ret = false;
    sequence->contactRow = -1;
    sequence->activeKeyTrack = -1;
    sequence->viewEdited = false;
    sequence->keyTrackPressed = false;
    sequence->requestedLoop.reset();
    sequence->requestedFocus.reset();
    sequence->keyInput = {};
    ImGuiIO& io = ImGui::GetIO();
    int cx = (int)(io.MousePos.x);
    int cy = (int)(io.MousePos.y);
    int legendWidth = ImMax(config.legendWidth, 0);
    const float rectRounding = ImMax(config.rectRounding, 0.0f);

    int delEntry = -1;
    int dupEntry = -1;
    const int itemHeight = ImMax(config.itemHeight, 1);

    bool popupOpened = false;
    int sequenceCount = sequence->GetItemCount();
    if (!sequenceCount)
        return false;
    ImGui::BeginGroup();

    // Use the caller's ID scope. Sequences can be rebuilt on every frame.
    ImGuiStorage* storage = ImGui::GetStateStorage();
    const ImGuiID widthId = ImGui::GetID("##frameWidth");
    const ImGuiID targetId = ImGui::GetID("##targetWidth");
    float framePixelWidth = storage->GetFloat(widthId, 10.f);
    float framePixelWidthTarget = storage->GetFloat(targetId, 10.f);
    const ImGuiID entryId = ImGui::GetID("##movingEntry");
    const ImGuiID posId = ImGui::GetID("##movingPos");
    const ImGuiID partId = ImGui::GetID("##movingPart");
    int movingEntry = storage->GetInt(entryId, -1);
    int movingPos = storage->GetInt(posId);
    int movingPart = storage->GetInt(partId);
    if (movingEntry >= sequenceCount || !(sequenceOptions & SequencerEditStartEnd))
        movingEntry = -1;

    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    ImVec2 canvas_pos =
        ImGui::GetCursorScreenPos(); // ImDrawList API uses screen coordinates!
    ImVec2 canvas_size =
        ImGui::GetContentRegionAvail(); // Resize canvas to what's available
    const bool keyTracks = sequence->GetKeyTrack(0) != nullptr;
    const int minimumRows = config.curve ? 1 : keyTracks ? ImMin(3, sequenceCount) : sequenceCount;
    const int contactCount = config.contacts ? int(config.contacts->size()) : 0;
    // Reserve eight rows of actual plot plus the ruler, labels and footer.
    constexpr int curveRows = 8;
    constexpr int chromeRows = 4;
    const bool compactContacts = config.curve && contactCount > 1 &&
        canvas_size.y < (contactCount + curveRows + chromeRows) * itemHeight;
    const float contactStep = compactContacts ? itemHeight * 0.5f : float(itemHeight);
    const float contactHeight = contactCount * contactStep;
    const auto& theme = editorTheme();
    const bool footer = config.fitToggle &&
        (!theme.brand || config.dragStatus || config.editRange || config.loopRange) && canvas_size.y >=
        (minimumRows + 3) * itemHeight + config.childBottomPadding + contactHeight;
    if (footer)
        canvas_size.y -= itemHeight;
    if (keyTracks || contactCount) {
        const float minHeight = (minimumRows + 1) * itemHeight + contactHeight +
            config.childBottomPadding + 2.0f * ImGui::GetStyle().FramePadding.y;
        canvas_size.y = ImMax(canvas_size.y, minHeight);
    }
    bool legendResizeHovered = false;
    bool legendResizeHeld = false;
    if (config.legendWidthValue && canvas_size.x > 1.0f) {
        const float minLegendWidth = ImMax(config.minLegendWidth, 0.0f);
        const float maxLegendWidth =
            ImMax(minLegendWidth, config.maxLegendWidth);
        const float timelineMinWidth = ImMax(80.0f, itemHeight * 2.0f);
        const float clampedMaxLegendWidth =
            ImMin(maxLegendWidth,
                  ImMax(minLegendWidth, canvas_size.x - timelineMinWidth));
        *config.legendWidthValue = ImClamp(
            *config.legendWidthValue, minLegendWidth, clampedMaxLegendWidth);
        legendWidth = static_cast<int>(*config.legendWidthValue);

        const float handleWidth = ImMax(config.legendResizeHandleWidth, 1.0f);
        const float handleX = canvas_pos.x + *config.legendWidthValue;
        const ImRect resizeRect(
            ImVec2(handleX - handleWidth * 0.5f, canvas_pos.y),
            ImVec2(handleX + handleWidth * 0.5f, canvas_pos.y + canvas_size.y));
        const ImVec2 cursorBeforeResize = ImGui::GetCursorScreenPos();
        ImGui::SetCursorScreenPos(resizeRect.Min);
        // The divider spans both the ruler and the scrollable track child.
        ImGui::InvisibleButton("legendResize", resizeRect.GetSize(), ImGuiButtonFlags_FlattenChildren);
        legendResizeHovered = ImGui::IsItemHovered();
        legendResizeHeld = ImGui::IsItemActive();
        ImGui::SetCursorScreenPos(cursorBeforeResize);
        if (legendResizeHovered || legendResizeHeld)
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        if (legendResizeHeld && io.MouseDelta.x != 0.0f) {
            *config.legendWidthValue =
                ImClamp(*config.legendWidthValue + io.MouseDelta.x,
                        minLegendWidth, clampedMaxLegendWidth);
            legendWidth = static_cast<int>(*config.legendWidthValue);
        }
    }

    int controlHeight = (config.curve ? 1 : sequenceCount) * itemHeight;
    for (int i = 0; i < sequenceCount; i++)
        controlHeight += int(sequence->GetCustomHeight(i));
    int frameCount =
        ImMax(sequence->GetFrameMax() - sequence->GetFrameMin(), 1);
    if (firstFrame && (config.requestFitToContent || config.requestRestoreView)) {
        const ImGuiID restoreWidth = ImGui::GetID("##restoreWidth");
        const ImGuiID restoreTarget = ImGui::GetID("##restoreTarget");
        const ImGuiID restoreFirst = ImGui::GetID("##restoreFirst");
        if (config.requestFitToContent) {
            storage->SetFloat(restoreWidth, framePixelWidth);
            storage->SetFloat(restoreTarget, framePixelWidthTarget);
            storage->SetInt(restoreFirst, *firstFrame);
        } else {
            framePixelWidth = storage->GetFloat(restoreWidth, 10.f);
            framePixelWidthTarget = storage->GetFloat(restoreTarget, 10.f);
            *firstFrame = storage->GetInt(restoreFirst, sequence->GetFrameMin());
        }
    }
    const float available = ImMax(1.f, canvas_size.x - legendWidth);
    const int total = sequence->GetFrameMax() - sequence->GetFrameMin() + 1;
    const float fit = ImMax(1e-4f, (available - rectRounding - 1.f) / total);
    const float maxWidth = config.fitToggle ? ImMax(config.maxFramePixelWidth, fit)
                                           : config.maxFramePixelWidth;
    if (config.visibleFrames && *config.visibleFrames > 0 && !config.requestRestoreView)
        framePixelWidthTarget = framePixelWidth = available / *config.visibleFrames;
    if ((config.fitToContent || config.requestFitToContent) && firstFrame) {
        framePixelWidthTarget = framePixelWidth = ImMin(fit, maxWidth);
        *firstFrame = sequence->GetFrameMin();
    } else if (config.frameSelection && firstFrame) {
        const auto [first, last] = *config.frameSelection;
        // Keep some context on either side, including for a single selected key.
        const float width = available / (1.2f * (last - first + 1));
        framePixelWidthTarget = framePixelWidth = ImClamp(width, fit, maxWidth);
        *firstFrame = first - (int(available / framePixelWidth) - (last - first + 1)) / 2;
    }

    const ImGuiID scrollId = ImGui::GetID("##scrollDrag");
    enum ScrollDrag { Idle, Pan, ResizeLeft, ResizeRight };
    int scrollDrag = config.showScrollBar ? storage->GetInt(scrollId) : Idle;
    if (!io.MouseDown[0])
        scrollDrag = Idle;
    const bool movingScrollBar = scrollDrag == Pan;
    struct CustomDraw {
        int index;
        ImRect customRect;
        ImRect legendRect;
        ImRect clippingRect;
        ImRect legendClippingRect;
    };
    ImVector<CustomDraw> customDraws;
    ImVector<CustomDraw> compactCustomDraws;
    const ImRect regionRect(canvas_pos, canvas_pos + canvas_size);
    const float origin = canvas_pos.x + legendWidth;
    const bool interactive = config.fitToggle && firstFrame &&
        !(GImGui->CurrentItemFlags & ImGuiItemFlags_Disabled);
    if (interactive && io.MouseWheel && !io.MouseDown[0] && io.MousePos.x >= origin &&
        regionRect.Contains(io.MousePos) && ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows)) {
        // Keep the frame under the pointer stationary, including on long clips.
        const float pixel = io.MousePos.x - origin;
        const int anchor = *firstFrame + int(pixel / framePixelWidth);
        framePixelWidthTarget = framePixelWidth = ImClamp(
            framePixelWidth * std::pow(1.25f, io.MouseWheel), fit, maxWidth);
        *firstFrame = anchor - int(pixel / framePixelWidth);
        *config.fitToggle = framePixelWidth <= fit;
        sequence->viewEdited = true;
    }
    const float minWidth = config.fitToggle ? fit :
        (config.fitToContent ? 1e-4f : config.minFramePixelWidth);
    framePixelWidthTarget = ImClamp(framePixelWidthTarget, minWidth, maxWidth);
    framePixelWidth = ImLerp(framePixelWidth, framePixelWidthTarget,
                             ImClamp(config.framePixelLerp, 0.0f, 1.0f));
    const int visibleFrameCount = ImMax(1, int(available / framePixelWidth));
    const float barWidthRatio = ImMin(visibleFrameCount / float(frameCount), 1.f);
    const float barWidthInPixels = barWidthRatio * available;
    if (firstFrame && ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows) &&
        io.MouseDown[2] && regionRect.Contains(io.MouseClickedPos[2]) &&
        (interactive || io.KeyAlt)) {
        const ImGuiID panId = ImGui::GetID("##panFirst");
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        if (ImGui::IsMouseClicked(2))
            storage->SetInt(panId, *firstFrame);
        const float dx = io.MousePos.x - io.MouseClickedPos[2].x;
        *firstFrame = storage->GetInt(panId, *firstFrame) - int(dx / framePixelWidth);
        sequence->viewEdited = true;
    }
    frameCount = sequence->GetFrameMax() - sequence->GetFrameMin();
    if (interactive && currentFrame && config.cursorMoved && !*config.fitToggle &&
        (*currentFrame < *firstFrame || *currentFrame >= *firstFrame + visibleFrameCount) &&
        !io.MouseDown[0] && !io.MouseDown[2] && !io.MouseWheel) {
        *firstFrame = *currentFrame - visibleFrameCount / 2;
        sequence->viewEdited = true;
    }
    if (firstFrame)
        *firstFrame = ImClamp(*firstFrame, sequence->GetFrameMin(),
            sequence->GetFrameMin() + ImMax(0, total - visibleFrameCount));

    const int firstFrameUsed = firstFrame ? *firstFrame : 0;
    const auto ruler = ImGui::GetColorU32(theme.brand ? ImGuiCol_WindowBg : ImGuiCol_Button);
    const auto tick = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    const auto grid = ImGui::GetColorU32(ImGuiCol_Separator, theme.brand ? .38f : .65f);
    const auto marker = ImGui::GetColorU32(theme.onColor);
    const auto accent = ImGui::GetColorU32(theme.brand ? theme.primary : theme.warning);
    const float collapseWidth = theme.brand ? BrandStyle::icon * 1.5f * panelScale() : 24.f;
    if (expanded && !*expanded) {
        ImGui::InvisibleButton(
            "canvas", ImVec2(canvas_size.x, (float)itemHeight));
        draw_list->AddRectFilled(
            canvas_pos,
            ImVec2(canvas_size.x + canvas_pos.x, canvas_pos.y + itemHeight),
            ruler, 0);
        char tmps[512];
        ImFormatString(tmps, IM_ARRAYSIZE(tmps), sequence->GetCollapseFmt(),
                       frameCount, sequenceCount);
        draw_list->AddText(ImVec2(canvas_pos.x + collapseWidth, canvas_pos.y + (itemHeight - ImGui::GetFontSize()) * .5f),
                           ImGui::GetColorU32(ImGuiCol_Text), tmps);
    } else {
        // Shows the bottom timeline viewport bar used for panning and zooming.
        const bool hasScrollBar = config.showScrollBar && firstFrame &&
                                  frameCount > 0 && barWidthInPixels > 0.0f;
        // test scroll area
        ImVec2 headerSize(canvas_size.x, (float)itemHeight);
        ImVec2 scrollBarSize(canvas_size.x, config.scrollBarHeight);
        ImGui::InvisibleButton("topBar", headerSize);
        const bool rulerHovered = interactive && ImGui::IsItemHovered() && io.MousePos.x >= origin;
        const bool headerActive = ImGui::IsItemActive();
        const bool headerReleased = ImGui::IsItemDeactivated() && ImGui::IsMouseReleased(0);
        const auto anchorId = ImGui::GetID("##loopAnchor");
        int loopAnchor = storage->GetInt(anchorId, -1);
        const int frameMin = sequence->GetFrameMin();
        const int frameMax = sequence->GetFrameMax();
        const auto frameAt = [&](float x) {
            return ImClamp(firstFrameUsed + int(std::floor((x - origin) / framePixelWidth)),
                           frameMin, frameMax);
        };
        if (ImGui::IsItemActivated()) {
            loopAnchor = interactive && io.KeyShift && io.MousePos.x >= origin
                             ? frameAt(io.MousePos.x) : -1;
            storage->SetInt(anchorId, loopAnchor);
        }
        auto loopRange = config.loopRange;
        if (loopAnchor >= 0 && interactive && (headerActive || headerReleased)) {
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                ImGui::ClearActiveID();
            } else {
                const int end = frameAt(io.MousePos.x);
                loopRange = std::minmax(loopAnchor, end);
                const auto [first, last] = *loopRange;
                ImGui::SetNextWindowPos({io.MousePos.x, canvas_pos.y}, ImGuiCond_Always, {0.5f, 1.0f});
                ImGui::SetTooltip("Loop  %d - %d    /    %d frames\nRelease to set    /    Esc to cancel",
                                  first, last, last - first + 1);
                if (headerReleased && currentFrame) {
                    sequence->requestedLoop = loopRange;
                    *currentFrame = first;
                    ret = true;
                }
            }
        }
        // Keep detected intervals outside editable tracks, including curve and box gestures.
        const auto contactPos = ImGui::GetCursorScreenPos();
        int hoverRow = -1;
        bool contactPressed = false;
        if (contactCount) {
            ImGui::InvisibleButton("contactRows", {canvas_size.x, contactHeight});
            if (interactive && ImGui::IsItemHovered() && io.MousePos.x >= origin) {
                hoverRow = int((io.MousePos.y - contactPos.y) / contactStep);
                contactPressed = ImGui::IsItemActivated();
            }
        }
        ImVec2 childFramePos = ImGui::GetCursorScreenPos();
        ImVec2 childFrameSize(
            canvas_size.x,
            ImMax(1.0f, canvas_size.y - config.childBottomPadding -
                            headerSize.y - (childFramePos.y - contactPos.y) -
                            (hasScrollBar ? scrollBarSize.y : 0.0f)));
        ImGui::PushStyleColor(ImGuiCol_FrameBg, 0);
        ImGui::BeginChild("SequencerContent", childFrameSize, ImGuiChildFlags_FrameStyle,
                          keyTracks ? ImGuiWindowFlags_NoScrollWithMouse : 0);
        sequence->focused = ImGui::IsWindowFocused();
        if (keyTracks && !config.curve && io.MouseWheel && io.MousePos.x < origin &&
            ImGui::IsWindowHovered())
            ImGui::SetScrollY(ImGui::GetScrollY() - io.MouseWheel * itemHeight * 3);
        const float laneHeight = keyTracks ? ImMax(float(controlHeight), ImGui::GetContentRegionAvail().y)
                                           : float(controlHeight);
        ImGui::InvisibleButton("contentBar", ImVec2(canvas_size.x, laneHeight));
        if (ImGui::IsItemActive() && ImGui::IsKeyPressed(ImGuiKey_Escape))
            ImGui::ClearActiveID();
        const bool trackActive = ImGui::IsItemActive();
        const bool clicked = ImGui::IsItemDeactivated() && ImGui::IsMouseReleased(0) &&
                             !ImGui::IsMouseDragPastThreshold(0);
        const bool trackPressed = ImGui::IsItemActivated();
        const bool trackHovered = !trackActive && !io.MouseDown[2] && ImGui::IsItemHovered();
        const bool context = !trackActive && ImGui::IsItemClicked(ImGuiMouseButton_Right);
        // Child padding must not shift the tracks relative to the ruler.
        const ImVec2 contentMin(canvas_pos.x, ImGui::GetItemRectMin().y);
        ImVec2 contentMax = ImGui::GetItemRectMax();
        if (keyTracks && !config.curve)
            contentMax.y = contentMin.y + controlHeight;
        const ImRect contentRect(contentMin, contentMax);
        const float contentHeight = contentMax.y - contentMin.y;

        // full background
        draw_list->AddRectFilled(canvas_pos, canvas_pos + canvas_size,
                                 ImGui::GetColorU32(ImGuiCol_WindowBg), 0);
        if (config.legendWidthValue) {
            const auto splitterColor = ImGui::GetColorU32(
                legendResizeHeld ? ImGuiCol_SeparatorActive :
                legendResizeHovered ? ImGuiCol_SeparatorHovered : ImGuiCol_Separator);
            draw_list->AddLine(
                ImVec2(canvas_pos.x + legendWidth, canvas_pos.y + itemHeight),
                ImVec2(canvas_pos.x + legendWidth,
                       canvas_pos.y + canvas_size.y),
                splitterColor, 1.0f);
        }

        // current frame top
        ImRect topRect(
            ImVec2(canvas_pos.x + legendWidth, canvas_pos.y),
            ImVec2(canvas_pos.x + canvas_size.x, canvas_pos.y + itemHeight));

        const bool movingCurrentFrame =
            headerActive && loopAnchor < 0 && topRect.Contains(io.MouseClickedPos[0]) &&
            !movingScrollBar && movingEntry == -1 &&
            (sequenceOptions & SequencerChangeFrame) && currentFrame &&
            *currentFrame >= 0;
        const bool scrubClip = !keyTracks && trackActive && interactive && currentFrame &&
            io.MouseClickedPos[0].x >= topRect.Min.x;
        if ((movingCurrentFrame || scrubClip) && frameCount) {
            const int previousFrame = *currentFrame;
            *currentFrame = frameAt(io.MousePos.x);
            ret = *currentFrame != previousFrame || trackPressed || ImGui::IsMouseClicked(0);
        }

        // header
        draw_list->AddRectFilled(
            canvas_pos,
            ImVec2(canvas_size.x + canvas_pos.x, canvas_pos.y + itemHeight),
            ruler, 0);
        if (sequenceOptions & SequencerAdd) {
            if (SequencerAddDelButton(
                    draw_list,
                    ImVec2(canvas_pos.x + legendWidth - itemHeight,
                           canvas_pos.y + 2),
                    true))
                ImGui::OpenPopup("addEntry");

            if (ImGui::BeginPopup("addEntry")) {
                for (int i = 0; i < sequence->GetItemTypeCount(); i++)
                    if (ImGui::Selectable(sequence->GetItemTypeName(i))) {
                        sequence->Add(i);
                        *selectedEntry = sequence->GetItemCount() - 1;
                    }

                ImGui::EndPopup();
                popupOpened = true;
            }
        }

        // Keys, ruler ticks, grid lines and the cursor share the frame center.
        const FrameTrack row{topRect.Min.x, contentMin.y, contentHeight,
                             framePixelWidth, firstFrameUsed};
        int step = 1;
        // Keep labels on round frame numbers as the user zooms.
        if (theme.brand) {
            while (step * framePixelWidth * 50 < config.minTickSpacing)
                step *= 10;
            if (step * framePixelWidth * 20 < config.minTickSpacing)
                step *= 5;
            else if (step * framePixelWidth * 10 < config.minTickSpacing)
                step *= 2;
        } else {
            while (step * framePixelWidth * 10 < config.minTickSpacing)
                step *= 2;
        }
        const int firstTick = firstFrameUsed - firstFrameUsed % step;
        const int lastTick = firstFrameUsed + ImMin(frameMax - firstFrameUsed, visibleFrameCount);
        const auto text = ImGui::GetColorU32(ImGuiCol_Text);
        const float pad = 4 * panelScale();
        for (int i = 0; i < contactCount; ++i) {
            const auto& [label, spans] = (*config.contacts)[i];
            const float y = contactPos.y + i * contactStep;
            const FrameTrack lane{row.x, y, contactStep, row.frameWidth, firstFrameUsed};
            const float right = topRect.Max.x;
            if (!compactContacts || i == 0) {
                const float height = compactContacts ? contactHeight : contactStep;
                const char* title = compactContacts ? "Contacts" : label.c_str();
                drawLegendLabel(draw_list, {canvas_pos.x + pad, y + (height - ImGui::GetFontSize()) * .5f},
                                legendWidth - 2 * pad, text, title);
            }
            draw_list->PushClipRect({lane.x, y}, {right, y + contactStep}, true);
            draw_list->AddRectFilled({lane.x, y}, {right, y + contactStep}, ruler);
            const int hoverFrame = hoverRow == i ? frameAt(io.MousePos.x) : -1;
            for (const auto& [start, end] : spans) {
                if (start > lastTick)
                    break;
                if (end < firstFrameUsed)
                    continue;
                const bool hovered = hoverFrame >= start && hoverFrame <= end;
                const auto tint = hovered ? text : theme.trackColor(i);
                lane.drawInterval(draw_list, start, end, tint, pad * 0.5f);
                if (hovered) {
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    ImGui::SetTooltip("%s    %d - %d    /    %d frames\nDouble-click to zoom", label.c_str(), start,
                                      end, end - start + 1);
                    if (contactPressed && currentFrame) {
                        sequence->contactRow = i;
                        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))
                            sequence->requestedFocus = std::make_pair(start, end);
                        *currentFrame = hoverFrame;
                        ret = true;
                    }
                }
            }
            draw_list->PopClipRect();
        }
        const float cursorX = currentFrame ? row.xAt(*currentFrame + .5) : 0.f;
        char cursorLabel[16];
        ImFormatString(cursorLabel, IM_ARRAYSIZE(cursorLabel), "%d", currentFrame ? *currentFrame : 0);
        const float cursorPadding = theme.brand ? 2 * pad : pad;
        const float cursorLabelWidth = ImGui::CalcTextSize(cursorLabel).x + 2 * cursorPadding;
        const float cursorLeft = ImMax(topRect.Min.x, ImMin(cursorX - cursorLabelWidth * .5f,
                                                            topRect.Max.x - cursorLabelWidth));
        const bool showCursor = currentFrame && firstFrame && *currentFrame >= firstFrameUsed &&
                                *currentFrame <= frameMax && cursorX <= topRect.Max.x;
        const float tickTop = theme.brand ? ImMax(0.f, (itemHeight - ImGui::GetFontSize() - 2 * pad) * .5f) : 0.f;
        float lastLabel = topRect.Min.x;
        draw_list->PushClipRect(topRect.Min, topRect.Max, true);
        for (int64_t i = firstTick; i <= lastTick; i += step) {
            const float x = row.xAt(i + 0.5);
            const bool major = i % (step * 10) == 0;
            const float length = major ? 0.36f : i % (step * 5) ? 0.14f : 0.24f;
            const float tickSize = theme.brand ? ImMin(2 * pad, length * itemHeight) : length * itemHeight;
            const auto ink = theme.brand && !major ? ImGui::GetColorU32(ImGuiCol_TextDisabled, .45f) : tick;
            draw_list->AddLine({x, topRect.Max.y - tickSize}, {x, topRect.Max.y}, ink);
            if (major || i == frameMax) {
                char label[16];
                ImFormatString(label, IM_ARRAYSIZE(label), "%d", int(i));
                const float width = ImGui::CalcTextSize(label).x;
                const float left = ImMax(topRect.Min.x + pad, ImMin(x - width * 0.5f,
                                                                    topRect.Max.x - width - pad));
                if (theme.brand && showCursor && left < cursorLeft + cursorLabelWidth + pad &&
                    left + width + pad > cursorLeft)
                    continue;
                if (left >= lastLabel) {
                    draw_list->AddText({left, topRect.Min.y + tickTop}, theme.brand ? tick : text, label);
                    lastLabel = left + width + pad;
                }
            }
        }
        draw_list->PopClipRect();
        std::optional<CurvePlot> plot;
        const ImVec2 titlePos{canvas_pos.x + (expanded ? collapseWidth : pad), canvas_pos.y + pad};
        if (config.curve) {
            const float margin = ImGui::GetFontSize();
            plot.emplace(CurvePlot{*config.curve, {row.x, row.y + margin,
                ImMax(1.f, row.height - 2 * margin), row.frameWidth, row.firstFrame}});
            const auto& curve = *config.curve;
            const float availableWidth = row.x - titlePos.x - pad;
            const bool compact = curve.axis >= 0 && ImGui::CalcTextSize(curve.title.c_str()).x > availableWidth;
            drawLegendLabel(draw_list, titlePos, availableWidth, plot->color(),
                            compact ? curve.shortTitle.c_str() : curve.title.c_str());
            plot->legend(draw_list, sequence->keyInput, canvas_pos.x + pad,
                         currentFrame ? *currentFrame : -1, trackHovered, trackPressed);
        } else {
            draw_list->AddText({titlePos.x, theme.brand ? canvas_pos.y + tickTop : titlePos.y}, tick,
                               theme.brand && keyTracks ? "Keyframes" : "Tracks");
        }
        // clip content

        draw_list->PushClipRect(childFramePos, childFramePos + childFrameSize,
                                true);

        // draw item names in the legend rect on the left
        size_t customHeight = 0;
        for (int i = 0; i < sequenceCount && !config.curve; i++) {
            const float labelPaddingX = 3.0f;
            const float textHeight = ImGui::GetTextLineHeight();
            const float rowTop = contentMin.y + i * itemHeight + customHeight;
            float labelRight =
                contentMin.x + legendWidth -
                ((sequenceOptions & SequencerDel) ? itemHeight * 2.0f : 0.0f) -
                labelPaddingX;
            ImVec2 tpos(contentMin.x + labelPaddingX,
                        rowTop + ImMax((itemHeight - textHeight) * 0.5f, 0.0f));
            if (keyTracks) {
                const auto* track = sequence->GetKeyTrack(i);
                if (io.MousePos.x < origin && io.MousePos.y >= rowTop && io.MousePos.y < rowTop + itemHeight) {
                    if (trackHovered) {
                        ImGui::SetTooltip("%s", track->label.c_str());
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    }
                    if (trackPressed)
                        sequence->keyInput.overlay = i;
                }
                const auto tint = track->locked ? ImGui::GetColorU32(ImGuiCol_TextDisabled)
                                                : track->color.value_or(theme.trackColor(i));
                if (theme.brand) {
                    const bool hovered = trackHovered && io.MousePos.y >= rowTop && io.MousePos.y < rowTop + itemHeight;
                    if (hovered)
                        draw_list->AddRectFilled({contentMin.x, rowTop}, {origin, rowTop + itemHeight},
                                                 ImGui::GetColorU32(ImGuiCol_HeaderHovered, .55f));
                    const float radius = .31f * textHeight;
                    const float x = tpos.x + pad + radius, y = rowTop + itemHeight * .5f;
                    if (i % 2)
                        draw_list->AddCircle({x, y}, radius, tint, 16, 1.5f * panelScale());
                    else
                        draw_list->AddQuad({x, y - radius}, {x + radius, y}, {x, y + radius}, {x - radius, y},
                                           tint, 1.5f * panelScale());
                    tpos.x += textHeight + pad;
                } else {
                    draw_list->AddRectFilled({tpos.x, rowTop + pad},
                        {tpos.x + pad, rowTop + itemHeight - pad}, tint, pad * 0.5f);
                    tpos.x += 3 * pad;
                }
                char count[24];
                ImFormatString(count, IM_ARRAYSIZE(count), track->locked ? "Locked  %zu" : "%zu",
                               track->intervals.size());
                const float countWidth = ImGui::CalcTextSize(count).x;
                labelRight -= countWidth + pad * 2;
                if (theme.brand && !track->intervals.empty()) {
                    draw_list->AddRectFilled({labelRight - pad, tpos.y - panelScale()},
                        {labelRight + countWidth + pad, tpos.y + textHeight + panelScale()},
                        ImGui::GetColorU32(ImGuiCol_FrameBg), ImGui::GetStyle().FrameRounding);
                }
                draw_list->AddText({labelRight, tpos.y}, tick, count);
                labelRight -= pad;
            }
            bool currentMotion = false;
            if (!keyTracks && config.motionTrack) {
                const bool overLabel = io.MousePos.x < origin && io.MousePos.y >= rowTop &&
                                       io.MousePos.y < rowTop + itemHeight;
                if (overLabel && trackPressed && interactive)
                    *config.motionTrack = i;
                currentMotion = *config.motionTrack == i;
                if (overLabel && trackHovered && interactive) {
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    ImGui::SetTooltip("Select %s", sequence->GetItemLabel(i));
                }
                if (currentMotion)
                    draw_list->AddRectFilled({contentMin.x, rowTop + 1}, {origin - pad, rowTop + itemHeight - 1},
                                             ImGui::GetColorU32(EditorWidgets::selectionFill()), rectRounding);
                if (overLabel && trackHovered && interactive)
                    draw_list->AddRectFilled({contentMin.x, rowTop + 1}, {origin - pad, rowTop + itemHeight - 1},
                                             ImGui::GetColorU32(ImGuiCol_Text, .06f), rectRounding);
            }
            if (!keyTracks && theme.brand && legendWidth >= 6 * textHeight) {
                ImU32 color = tick;
                sequence->Get(i, nullptr, nullptr, nullptr, &color);
                const float radius = textHeight * .28f;
                tpos.x += pad;
                draw_list->AddCircleFilled({tpos.x + 2 * radius, tpos.y + .5f * textHeight},
                                           radius, color);
                tpos.x += textHeight + pad;
            }
            const float labelWidth = labelRight - tpos.x;
            draw_list->PushClipRect(
                ImVec2(contentMin.x, rowTop),
                ImVec2(contentMin.x + legendWidth, rowTop + itemHeight), true);
            drawLegendLabel(draw_list, tpos, labelWidth,
                            currentMotion && theme.brand ? ImGui::GetColorU32(BrandStyle::strong) : text,
                            sequence->GetItemLabel(i));
            draw_list->PopClipRect();

            if (sequenceOptions & SequencerDel) {
                if (SequencerAddDelButton(
                        draw_list,
                        ImVec2(contentMin.x + legendWidth - itemHeight + 2 - 10,
                               tpos.y + 2),
                        false))
                    delEntry = i;

                if (SequencerAddDelButton(draw_list,
                                          ImVec2(contentMin.x + legendWidth -
                                                     itemHeight - itemHeight +
                                                     2 - 10,
                                                 tpos.y + 2),
                                          true))
                    dupEntry = i;
            }
            customHeight += sequence->GetCustomHeight(i);
        }

        // slots background
        const ImU32 trackColors[] = {ImGui::GetColorU32(ImGuiCol_FrameBg),
                                     ImGui::GetColorU32(ImGuiCol_WindowBg)};
        customHeight = 0;
        for (int i = 0; i < sequenceCount && !plot; i++) {
            ImU32 col = trackColors[theme.brand && !keyTracks ? 1 : (i & 1)];

            size_t localCustomHeight = sequence->GetCustomHeight(i);
            ImVec2 pos =
                ImVec2(contentMin.x + legendWidth,
                       contentMin.y + itemHeight * i + 1 + customHeight);
            ImVec2 sz = ImVec2(canvas_size.x + canvas_pos.x,
                               pos.y + itemHeight - 1 + localCustomHeight);
            if (!popupOpened && cy >= pos.y &&
                cy < pos.y + (itemHeight + localCustomHeight) &&
                movingEntry == -1 && cx > contentMin.x &&
                cx < contentMin.x + canvas_size.x) {
                col = ImGui::GetColorU32(ImGuiCol_HeaderHovered, 0.55f);
            }
            if (theme.brand && keyTracks) {
                if (col == trackColors[1])
                    col = ImGui::GetColorU32(ImGuiCol_FrameBg, .35f);
                draw_list->AddRectFilled(pos, sz, col, ImGui::GetStyle().FrameRounding);
                const float center = pos.y + (itemHeight - 1) * .5f;
                draw_list->AddLine({pos.x, center}, {sz.x, center},
                                   ImGui::GetColorU32(ImGuiCol_Separator, .65f));
            } else {
                draw_list->AddRectFilled(pos, sz, col, 0);
            }
            customHeight += localCustomHeight;
        }

        // Resolve the hovered curve before drawing it so the trace, marker and tooltip agree.
        const ImVec2 press = trackActive || clicked ? io.MouseClickedPos[0] : io.MousePos;
        const auto picked = plot && (trackActive || clicked || context || trackHovered)
            ? plot->pickKey(*sequence, press, keyRadius(config.itemHeight) + panelScale()) : CurveHit{};
        if (plot) {
            if (trackHovered && press.x >= row.x)
                plot->highlighted = picked.key ? picked.track - 1 : plot->pick(frameAt(press.x), press.y);
            plot->draw(draw_list, topRect.Max.x, currentFrame ? *currentFrame : -1);
        }
        draw_list->PushClipRect(childFramePos + ImVec2(float(legendWidth), 0.f),
                                childFramePos + childFrameSize, true);

        if (config.editRange) {
            const auto [start, end] = *config.editRange;
            auto fill = theme.selected;
            fill.w *= theme.brand ? .055f : .09f;
            draw_list->AddRectFilled({row.xAt(start), contentMin.y},
                                     {row.xAt(end + 1.0), contentMax.y}, ImGui::GetColorU32(fill));
        }
        for (int64_t i = firstTick; i <= lastTick; i += step) {
            const float x = row.xAt(i + 0.5);
            draw_list->AddLine({x, contentMin.y}, {x, contentMax.y},
                               i % (step * 10) ? grid : ImGui::GetColorU32(ImGuiCol_Text, theme.brand ? .12f : .22f));
        }
        if (config.editRange)
            drawRange(draw_list, row, *config.editRange, ImGui::GetColorU32(theme.selected), false);
        if (loopRange)
            drawRange(draw_list, row, *loopRange, ImGui::GetColorU32(theme.success), true);

        // selection
        bool selected = selectedEntry && (*selectedEntry >= 0);
        if (selected) {
            customHeight = 0;
            for (int i = 0; i < *selectedEntry; i++)
                customHeight += sequence->GetCustomHeight(i);
            draw_list->AddRectFilled(
                ImVec2(contentMin.x, contentMin.y +
                                         itemHeight * *selectedEntry +
                                         customHeight),
                ImVec2(contentMin.x + canvas_size.x,
                       contentMin.y + itemHeight * (*selectedEntry + 1) +
                           customHeight),
                ImGui::GetColorU32(ImGuiCol_HeaderActive), 1.f);
        }

        // Multiple editable graph tracks occupy one lane. Route the whole
        // gesture by its initial press, even as previews move the curves.
        customHeight = 0;
        for (int i = 0; i < sequenceCount; i++) {
            size_t localCustomHeight = sequence->GetCustomHeight(i);

            ImVec2 pos = ImVec2(
                contentMin.x + legendWidth - firstFrameUsed * framePixelWidth,
                contentMin.y + itemHeight * i + 1 + customHeight);
            if (const auto* track = sequence->GetKeyTrack(i)) {
                const bool onRow = press.x >= topRect.Min.x &&
                    (plot ? picked.track == i : (press.y >= pos.y - 1 && press.y < pos.y - 1 + itemHeight));
                const bool active = (trackActive || clicked || context) && onRow;
                const FrameTrack lane{row.x, pos.y, float(itemHeight), row.frameWidth, firstFrameUsed};
                const bool handle = plot && i == 0 && !config.keyDelta && !config.valueDelta &&
                    plot->handles(draw_list, *track, sequence->keyInput, press,
                                  onRow && (trackActive || clicked), trackHovered && onRow);
                const auto* hit = drawKeyTrack(
                    *track, i, draw_list, lane, onRow ? press : contentMin,
                    trackHovered && onRow && !handle, topRect.Min.y, plot ? &*plot : nullptr, config, picked);
                if (handle && active) {
                    sequence->activeKeyTrack = i;
                    sequence->keyTrackPressed = trackPressed;
                } else if (active && currentFrame && (sequenceOptions & SequencerChangeFrame)) {
                    sequence->activeKeyTrack = i;
                    sequence->keyTrackPressed = trackPressed;
                    sequence->keyInput.context = context;
                    int frame = frameAt(press.x);
                    if (hit) {
                        const auto [first, last] = *hit;
                        sequence->keyInput.hitStart = first;
                        // Bars keep their grab offset. Point keys snap to the marker center.
                        if (first == last)
                            frame = first;
                        const float dx = io.MousePos.x - press.x;
                        const float dy = press.y - io.MousePos.y;
                        const bool horizontal = ImAbs(dx) > ImAbs(dy);
                        if (trackActive)
                            ImGui::SetMouseCursor(!plot || (io.KeyShift && horizontal) ? ImGuiMouseCursor_ResizeEW :
                                                  io.KeyShift ? ImGuiMouseCursor_ResizeNS : ImGuiMouseCursor_ResizeAll);
                        if (plot && ImAbs(dy) >= io.MouseDragThreshold && (!io.KeyShift || !horizontal))
                            sequence->keyInput.valueDelta = dy * plot->unitsPerPixel(i);
                        if (!plot || !io.KeyShift || horizontal)
                            frame = ImClamp(frame + int(roundf(dx / framePixelWidth)), frameMin, frameMax);
                    } else if (plot && clicked) {
                        sequence->keyInput.overlay = plot->pick(frame, press.y);
                    } else if (!clicked && !context) {
                        // Empty space may start a box. Only seek on a click release.
                        frame = *currentFrame;
                    }
                    ret = trackPressed || context || frame != *currentFrame;
                    *currentFrame = frame;
                }
                customHeight += localCustomHeight;
                continue;
            }

            int *start, *end;
            unsigned int color;
            sequence->Get(i, &start, &end, NULL, &color);
            ImVec2 slotP1(pos.x + *start * framePixelWidth, pos.y + 2);
            ImVec2 slotP2(pos.x + *end * framePixelWidth + framePixelWidth,
                          pos.y + itemHeight - 2);
            ImVec2 slotP3(pos.x + *end * framePixelWidth + framePixelWidth,
                          pos.y + itemHeight - 2 + localCustomHeight);
            unsigned int slotColor = color | 0xFF000000;
            unsigned int slotColorHalf = (color & 0xFFFFFF) | 0x40000000;
            const int itemCurrentFrame = sequence->GetItemCurrentFrame(i);

            if (slotP1.x <= (canvas_size.x + contentMin.x) &&
                slotP2.x >= (contentMin.x + legendWidth)) {
                if (theme.brand && !localCustomHeight) {
                    const float corner = ImMin(rectRounding, (slotP2.y - slotP1.y) * .2f);
                    const bool focused = config.motionTrack && *config.motionTrack == i;
                    const auto tint = [&](float alpha) {
                        auto value = ImGui::ColorConvertU32ToFloat4(color);
                        value.w *= alpha;
                        return ImGui::ColorConvertFloat4ToU32(value);
                    };
                    draw_list->AddRectFilled(slotP1, slotP2, tint(focused ? .28f : .18f), corner);
                    // A short clip may already be on its next lap while the global cursor advances.
                    const float progress = row.xAt(itemCurrentFrame >= 0 ? itemCurrentFrame + .5 :
                                                   currentFrame ? *currentFrame + .5 : *start);
                    if (progress > slotP1.x) {
                        draw_list->PushClipRect(slotP1, {ImMin(progress, slotP2.x), slotP2.y}, true);
                        draw_list->AddRectFilled(slotP1, slotP2, tint(.19f), corner);
                        draw_list->PopClipRect();
                    }
                    draw_list->AddRect(slotP1, slotP2, tint(focused ? .84f : .46f), corner);
                    draw_list->AddRectFilled(slotP1, {ImMin(slotP2.x, slotP1.x + pad), slotP2.y}, color,
                                             corner, ImDrawFlags_RoundCornersLeft);
                } else {
                    draw_list->AddRectFilled(slotP1, slotP3, slotColorHalf, rectRounding);
                    draw_list->AddRectFilled(slotP1, slotP2, slotColor, rectRounding);
                }
            }
            if (itemCurrentFrame >= *start && itemCurrentFrame <= *end &&
                (!theme.brand || !currentFrame || *currentFrame != itemCurrentFrame)) {
                const float markerX =
                    pos.x + itemCurrentFrame * framePixelWidth +
                    framePixelWidth * 0.5f;
                if (markerX >= contentMin.x + legendWidth &&
                    markerX <= contentMin.x + canvas_size.x) {
                    draw_list->AddLine(
                        ImVec2(markerX, slotP1.y),
                        ImVec2(markerX, slotP2.y), marker,
                        std::max(2.0f, config.cursorWidth * 0.35f));
                    draw_list->AddTriangleFilled(
                        ImVec2(markerX, slotP1.y),
                        ImVec2(markerX - 4.0f, slotP1.y + 5.0f),
                        ImVec2(markerX + 4.0f, slotP1.y + 5.0f),
                        marker);
                }
            }
            if (ImRect(slotP1, slotP2).Contains(io.MousePos) &&
                io.MouseDoubleClicked[0]) {
                sequence->DoubleClick(i);
            }
            // Ensure grabbable handles
            const float max_handle_width = (slotP2.x - slotP1.x) / 3.0f;
            const float min_handle_width =
                ImMin(config.minHandleWidth, max_handle_width);
            const float handle_width = ImClamp(
                framePixelWidth / 2.0f, min_handle_width, max_handle_width);
            ImRect rects[3] = {
                ImRect(slotP1, ImVec2(slotP1.x + handle_width, slotP2.y)),
                ImRect(ImVec2(slotP2.x - handle_width, slotP1.y), slotP2),
                ImRect(slotP1, slotP2)};

            const unsigned int quadColor[] = {
                marker, marker, ImGui::GetColorU32(ImGuiCol_Text, 0.15f)};
            if (movingEntry == -1 &&
                (sequenceOptions &
                 SequencerEditStartEnd)) // TODOFOCUS &&
                                         // backgroundRect.Contains(io.MousePos))
            {
                for (int j = 2; j >= 0; j--) {
                    ImRect& rc = rects[j];
                    if (!rc.Contains(io.MousePos))
                        continue;
                    draw_list->AddRectFilled(rc.Min, rc.Max, quadColor[j],
                                             rectRounding);
                }

                for (int j = 0; j < 3; j++) {
                    ImRect& rc = rects[j];
                    if (!rc.Contains(io.MousePos))
                        continue;
                    if (!ImRect(childFramePos, childFramePos + childFrameSize)
                             .Contains(io.MousePos))
                        continue;
                    if (ImGui::IsMouseClicked(0) && !movingScrollBar &&
                        !movingCurrentFrame) {
                        movingEntry = i;
                        movingPos = cx;
                        movingPart = j + 1;
                        sequence->BeginEdit(movingEntry);
                        break;
                    }
                }
            }

            // custom draw
            if (localCustomHeight > 0) {
                ImVec2 rp(canvas_pos.x,
                          contentMin.y + itemHeight * i + 1 + customHeight);
                ImRect customRect(
                    rp + ImVec2(legendWidth - (firstFrameUsed -
                                               sequence->GetFrameMin() - 0.5f) *
                                                  framePixelWidth,
                                float(itemHeight)),
                    rp + ImVec2(legendWidth + (sequence->GetFrameMax() -
                                               firstFrameUsed - 0.5f + 2.f) *
                                                  framePixelWidth,
                                float(localCustomHeight + itemHeight)));
                ImRect clippingRect(
                    rp + ImVec2(float(legendWidth), float(itemHeight)),
                    rp + ImVec2(canvas_size.x,
                                float(localCustomHeight + itemHeight)));

                ImRect legendRect(
                    rp + ImVec2(0.f, float(itemHeight)),
                    rp + ImVec2(float(legendWidth), float(localCustomHeight)));
                ImRect legendClippingRect(
                    canvas_pos + ImVec2(0.f, float(itemHeight)),
                    canvas_pos + ImVec2(float(legendWidth),
                                        float(localCustomHeight + itemHeight)));
                customDraws.push_back({i, customRect, legendRect, clippingRect,
                                       legendClippingRect});
            } else {
                ImVec2 rp(canvas_pos.x,
                          contentMin.y + itemHeight * i + customHeight);
                ImRect customRect(
                    rp + ImVec2(legendWidth - (firstFrameUsed -
                                               sequence->GetFrameMin() - 0.5f) *
                                                  framePixelWidth,
                                float(0.f)),
                    rp + ImVec2(legendWidth + (sequence->GetFrameMax() -
                                               firstFrameUsed - 0.5f + 2.f) *
                                                  framePixelWidth,
                                float(itemHeight)));
                ImRect clippingRect(
                    rp + ImVec2(float(legendWidth), float(0.f)),
                    rp + ImVec2(canvas_size.x, float(itemHeight)));

                compactCustomDraws.push_back(
                    {i, customRect, ImRect(), clippingRect, ImRect()});
            }
            customHeight += localCustomHeight;
        }

        // moving
        if (/*backgroundRect.Contains(io.MousePos) && */ movingEntry >= 0) {
#if IMGUI_VERSION_NUM >= 18723
            ImGui::SetNextFrameWantCaptureMouse(true);
#else
            ImGui::CaptureMouseFromApp();
#endif
            int diffFrame = int((cx - movingPos) / framePixelWidth);
            if (std::abs(diffFrame) > 0) {
                int *start, *end;
                sequence->Get(movingEntry, &start, &end, NULL, NULL);
                if (selectedEntry)
                    *selectedEntry = movingEntry;
                int& l = *start;
                int& r = *end;
                if (movingPart & 1)
                    l += diffFrame;
                if (movingPart & 2)
                    r += diffFrame;
                if (l < 0) {
                    if (movingPart & 2)
                        r -= l;
                    l = 0;
                }
                if (movingPart & 1 && l > r)
                    l = r;
                if (movingPart & 2 && r < l)
                    r = l;
                movingPos += int(diffFrame * framePixelWidth);
            }
            if (!io.MouseDown[0]) {
                // single select
                if (!diffFrame && movingPart && selectedEntry) {
                    *selectedEntry = movingEntry;
                    ret = true;
                }

                movingEntry = -1;
                sequence->EndEdit();
            }
        }

        if (keyTracks && trackActive && io.MouseClickedPos[0].x >= row.x &&
            sequence->keyInput.hitStart < 0 && ImGui::IsMouseDragging(0))
            selectBox(*sequence, draw_list, row, plot ? &*plot : nullptr,
                      float(itemHeight), io.MouseClickedPos[0], io.MousePos);
        draw_list->PopClipRect();
        draw_list->PopClipRect();

        if (rulerHovered || movingCurrentFrame || scrubClip)
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        if (rulerHovered && !headerActive && !io.MouseDown[2]) {
            const int frame = frameAt(io.MousePos.x);
            const float x = row.xAt(frame + 0.5);
            draw_list->AddLine({x, topRect.Min.y}, {x, contentMax.y},
                               ImGui::GetColorU32(theme.selected), panelScale());
            ImGui::SetNextWindowPos({x, topRect.Min.y}, ImGuiCond_Always, {0.5f, 1.f});
            ImGui::SetTooltip("Frame %d    /    Shift+drag to loop", frame);
        }

        // The playhead spans the ruler and the clipped tracks.
        if (showCursor) {
            const float cursorWidth = theme.brand ? ImMin(config.cursorWidth, itemHeight * .25f) : config.cursorWidth;
            const float top = canvas_pos.y + itemHeight - cursorWidth;
            draw_list->PushClipRect({canvas_pos.x + legendWidth, canvas_pos.y},
                                    childFramePos + childFrameSize, true);
            if (theme.brand)
                draw_list->AddLine({cursorX, top}, {cursorX, contentMax.y},
                                   ImGui::GetColorU32(ImGuiCol_WindowBg, .65f), 4 * panelScale());
            draw_list->AddLine({cursorX, top}, {cursorX, contentMax.y},
                               accent, config.cursorWidth * .25f);
            draw_list->AddTriangleFilled({cursorX - cursorWidth, top},
                                         {cursorX + cursorWidth, top},
                                         {cursorX, top + cursorWidth}, accent);
            const float cap = theme.brand ? ImMax(canvas_pos.y, top - ImGui::GetFontSize() - 2 * pad) : canvas_pos.y;
            draw_list->AddRectFilled({cursorLeft, cap}, {cursorLeft + cursorLabelWidth, top + 1},
                                     accent, ImGui::GetStyle().FrameRounding);
            const float labelY = theme.brand ? (cap + top - ImGui::GetFontSize()) * .5f : cap;
            draw_list->AddText({cursorLeft + cursorPadding, labelY}, marker, cursorLabel);
            draw_list->PopClipRect();
        }

        for (auto& customDraw : customDraws)
            sequence->CustomDraw(customDraw.index, draw_list,
                                 customDraw.customRect, customDraw.legendRect,
                                 customDraw.clippingRect,
                                 customDraw.legendClippingRect);
        for (auto& customDraw : compactCustomDraws)
            sequence->CustomDrawCompact(customDraw.index, draw_list,
                                        customDraw.customRect,
                                        customDraw.clippingRect);

        // copy paste
        if (sequenceOptions & SequencerCopyPaste) {
            ImRect rectCopy(
                ImVec2(contentMin.x + 100, canvas_pos.y + 2),
                ImVec2(contentMin.x + 100 + 30, canvas_pos.y + itemHeight - 2));
            bool inRectCopy = rectCopy.Contains(io.MousePos);
            const auto copyColor = ImGui::GetColorU32(
                inRectCopy ? ImGuiCol_CheckMark : ImGuiCol_Text);
            draw_list->AddText(rectCopy.Min, copyColor, "Copy");

            ImRect rectPaste(
                ImVec2(contentMin.x + 140, canvas_pos.y + 2),
                ImVec2(contentMin.x + 140 + 30, canvas_pos.y + itemHeight - 2));
            bool inRectPaste = rectPaste.Contains(io.MousePos);
            const auto pasteColor = ImGui::GetColorU32(
                inRectPaste ? ImGuiCol_CheckMark : ImGuiCol_Text);
            draw_list->AddText(rectPaste.Min, pasteColor, "Paste");

            if (inRectCopy && io.MouseReleased[0]) {
                sequence->Copy();
            }
            if (inRectPaste && io.MouseReleased[0]) {
                sequence->Paste();
            }
        }
        //

        ImGui::EndChild();
        ImGui::PopStyleColor();
        if (config.dragStatus) {
            if (!footer)
                ImGui::BeginTooltip();
            ImGui::TextColored(config.conflict ? theme.danger : theme.success, "%s", config.dragStatus);
            if (!footer)
                ImGui::EndTooltip();
        } else if (footer) {
            if (!theme.brand)
                ImGui::TextDisabled("Wheel  Zoom     Middle drag  Pan");
            if (config.editRange) {
                if (!theme.brand)
                    ImGui::SameLine();
                ImGui::TextColored(theme.selected, "    Edit  %d - %d",
                    config.editRange->first, config.editRange->second);
            }
            if (loopRange) {
                if (!theme.brand || config.editRange)
                    ImGui::SameLine();
                ImGui::TextColored(theme.success, "    Loop  %d - %d",
                    loopRange->first, loopRange->second);
            }
            if (keyTracks && !theme.brand) {
                const char* hint = plot ? "Drag  Box select     Shift  Lock axis"
                                        : "Drag  Box select     Ctrl+click  Add     Right-click  Actions";
                const float right = canvas_pos.x + canvas_size.x - pad - ImGui::CalcTextSize(hint).x;
                if (right > ImGui::GetItemRectMax().x + pad) {
                    ImGui::SameLine();
                    ImGui::SetCursorScreenPos({right, ImGui::GetCursorScreenPos().y});
                    ImGui::TextDisabled("%s", hint);
                }
            }
        }
        if (hasScrollBar) {
            ImGui::InvisibleButton("scrollBar", scrollBarSize);
            ImVec2 scrollBarMin = ImGui::GetItemRectMin();
            ImVec2 scrollBarMax = ImGui::GetItemRectMax();

            // ratio = number of frames visible in control / number to total
            // frames

            float startFrameOffset =
                ((float)(firstFrameUsed - sequence->GetFrameMin()) /
                 (float)frameCount) *
                (canvas_size.x - legendWidth);
            ImVec2 scrollBarA(scrollBarMin.x + legendWidth, scrollBarMin.y - 2);
            ImVec2 scrollBarB(scrollBarMin.x + canvas_size.x,
                              scrollBarMax.y - 1);
            const float rounding = ImGui::GetStyle().ScrollbarRounding;

            ImRect scrollBarRect(scrollBarA, scrollBarB);
            bool inScrollBar = scrollBarRect.Contains(io.MousePos);

            draw_list->AddRectFilled(scrollBarA, scrollBarB,
                                     ImGui::GetColorU32(ImGuiCol_ScrollbarBg), rounding);

            ImVec2 scrollBarC(scrollBarMin.x + legendWidth + startFrameOffset,
                              scrollBarMin.y);
            ImVec2 scrollBarD(scrollBarMin.x + legendWidth + barWidthInPixels +
                                  startFrameOffset,
                              scrollBarMax.y - 2);
            const auto grab = movingScrollBar ? ImGuiCol_ScrollbarGrabActive :
                              inScrollBar ? ImGuiCol_ScrollbarGrabHovered : ImGuiCol_ScrollbarGrab;
            draw_list->AddRectFilled(scrollBarC, scrollBarD, ImGui::GetColorU32(grab), rounding);

            ImRect barHandleLeft(scrollBarC,
                                 ImVec2(scrollBarC.x + config.scrollBarHeight, scrollBarD.y));
            ImRect barHandleRight(ImVec2(scrollBarD.x - config.scrollBarHeight, scrollBarC.y),
                                  scrollBarD);

            bool onLeft = barHandleLeft.Contains(io.MousePos);
            bool onRight = barHandleRight.Contains(io.MousePos);

            const bool sizingRBar = scrollDrag == ResizeRight;
            const bool sizingLBar = scrollDrag == ResizeLeft;

            draw_list->AddRectFilled(
                barHandleLeft.Min, barHandleLeft.Max,
                (onLeft || sizingLBar) ? accent : tick, rounding);
            draw_list->AddRectFilled(
                barHandleRight.Min, barHandleRight.Max,
                (onRight || sizingRBar) ? accent : tick, rounding);

            ImRect scrollBarThumb(scrollBarC, scrollBarD);
            const float minBarWidth = config.minScrollBarWidth;
            const ImGuiID scrollFirst = ImGui::GetID("##scrollFirst");
            if (sizingRBar || sizingLBar || movingScrollBar)
                sequence->viewEdited = true;
            if (sizingRBar) {
                float barNewWidth =
                    ImMax(barWidthInPixels + io.MouseDelta.x, minBarWidth);
                float barRatio = barNewWidth / barWidthInPixels;
                framePixelWidthTarget = framePixelWidth =
                    framePixelWidth / barRatio;
                int newVisibleFrameCount = int(
                    (canvas_size.x - legendWidth) / framePixelWidthTarget);
                int lastFrame = *firstFrame + newVisibleFrameCount;
                if (lastFrame > sequence->GetFrameMax() &&
                    *firstFrame < sequence->GetFrameMax()) {
                    framePixelWidthTarget = framePixelWidth =
                        (canvas_size.x - legendWidth) /
                        float(sequence->GetFrameMax() - *firstFrame);
                }
            } else if (sizingLBar && fabsf(io.MouseDelta.x) > FLT_EPSILON) {
                float barNewWidth = ImMax(
                    barWidthInPixels - io.MouseDelta.x, minBarWidth);
                float barRatio = barNewWidth / barWidthInPixels;
                float previousFramePixelWidthTarget =
                    framePixelWidthTarget;
                framePixelWidthTarget = framePixelWidth =
                    framePixelWidth / barRatio;
                int newVisibleFrameCount =
                    int(visibleFrameCount / barRatio);
                int newFirstFrame = *firstFrame + newVisibleFrameCount -
                                    visibleFrameCount;
                newFirstFrame = ImClamp(
                    newFirstFrame, sequence->GetFrameMin(),
                    ImMax(sequence->GetFrameMax() - visibleFrameCount,
                          sequence->GetFrameMin()));
                if (newFirstFrame == *firstFrame) {
                    framePixelWidth = framePixelWidthTarget =
                        previousFramePixelWidthTarget;
                } else {
                    *firstFrame = newFirstFrame;
                }
            } else if (movingScrollBar && barWidthInPixels > 0.0f) {
                const float dx = io.MousePos.x - io.MouseClickedPos[0].x;
                const int offset = int(dx * visibleFrameCount / barWidthInPixels);
                *firstFrame = ImClamp(
                    storage->GetInt(scrollFirst) + offset, sequence->GetFrameMin(),
                    ImMax(sequence->GetFrameMax() - visibleFrameCount,
                          sequence->GetFrameMin()));
            } else if (ImGui::IsItemActivated() && scrollBarThumb.Contains(io.MousePos) &&
                       firstFrame && !movingCurrentFrame && movingEntry == -1) {
                scrollDrag = onRight ? ResizeRight : onLeft ? ResizeLeft : Pan;
                storage->SetInt(scrollFirst, *firstFrame);
            }
            storage->SetInt(scrollId, scrollDrag);
        }
    }

    ImGui::EndGroup();
    if (config.visibleFrames)
        *config.visibleFrames = available / framePixelWidth;
    storage->SetFloat(widthId, framePixelWidth);
    storage->SetFloat(targetId, framePixelWidthTarget);
    if (sequenceOptions & SequencerEditStartEnd) {
        storage->SetInt(entryId, movingEntry);
        storage->SetInt(posId, movingPos);
        storage->SetInt(partId, movingPart);
    }

    if (expanded && theme.brand) {
        // The ruler already owns the hit area. Reuse it without registering an overlapping button.
        const float x = canvas_pos.x + collapseWidth * .5f;
        const float y = canvas_pos.y + (itemHeight - ImGui::GetFontSize()) * .5f;
        const ImRect button(canvas_pos, {canvas_pos.x + collapseWidth, canvas_pos.y + itemHeight});
        const bool hover = button.Contains(io.MousePos) && ImGui::IsWindowHovered() &&
                           !(GImGui->CurrentItemFlags & ImGuiItemFlags_Disabled);
        if (hover) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::SetTooltip("%s tracks", *expanded ? "Collapse" : "Expand");
            if (button.Contains(io.MouseClickedPos[0]) && ImGui::IsMouseReleased(0))
                *expanded = !*expanded;
        }
        ImGui::RenderArrow(draw_list, {x - ImGui::GetFontSize() * .5f, y},
                           hover ? accent : tick, *expanded ? ImGuiDir_Down : ImGuiDir_Right, .85f);
    } else if (expanded) {
        if (SequencerAddDelButton(draw_list,
                                  ImVec2(canvas_pos.x + 2, canvas_pos.y + 2),
                                  !*expanded))
            *expanded = !*expanded;
    }

    if (delEntry != -1) {
        sequence->Del(delEntry);
        if (selectedEntry && (*selectedEntry == delEntry ||
                              *selectedEntry >= sequence->GetItemCount()))
            *selectedEntry = -1;
    }

    if (dupEntry != -1) {
        sequence->Duplicate(dupEntry);
    }
    return ret;
}
} // namespace KE::UI
