// This code is modificated from :
// https://github.com/CedricGuillemet/ImGuizmo
// v1.92.5 WIP
#include "sequencer_widget.hpp"
#include "editor_widgets.hpp"
#include "imgui.h"
#include "imgui_internal.h"
#include <cmath>
#include <cstdlib>
#include <string>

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
    if (ImGui::Button("Reset"))
        action = PlaybackAction::Reset;
    EditorWidgets::sameLineIfFits(EditorWidgets::checkboxWidth("Loop"));
    ImGui::Checkbox("Loop", &loop);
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

static std::string ellipsizeText(const char* text, float maxWidth) {
    if (!text || maxWidth <= 0.0f)
        return "";
    if (ImGui::CalcTextSize(text).x <= maxWidth)
        return text;

    constexpr const char* ellipsis = "...";
    const float ellipsisWidth = ImGui::CalcTextSize(ellipsis).x;
    if (ellipsisWidth > maxWidth)
        return "";

    const std::string source(text);
    size_t lo = 0;
    size_t hi = source.size();
    while (lo < hi) {
        const size_t mid = (lo + hi + 1) / 2;
        const std::string candidate = source.substr(0, mid) + ellipsis;
        if (ImGui::CalcTextSize(candidate.c_str()).x <= maxWidth)
            lo = mid;
        else
            hi = mid - 1;
    }
    return source.substr(0, lo) + ellipsis;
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

static int drawKeyTrack(const KeyTrack& track, ImU32 color, ImDrawList* draw, ImVec2 origin,
                        float frameWidth, float height, float pressX) {
    const FrameTrack row{origin.x, origin.y, height, frameWidth};
    const float radius = ImMax(3.0f * panelScale(), frameWidth * 0.5f);
    int frame = static_cast<int>(row.frameAt(pressX));
    float closest = radius;
    const float rounding = ImGui::GetStyle().FrameRounding;
    for (const auto& [start, end] : track.intervals) {
        if (start == end) {
            const float distance = ImAbs(pressX - row.xAt(start + 0.5));
            if (distance < closest) {
                frame = start;
                closest = distance;
            }
        }
        row.drawInterval(draw, start, end, color, rounding, radius);
    }
    return frame;
}

bool sequencer(SequenceInterface* sequence, int* currentFrame, bool* expanded,
               int* selectedEntry, int* firstFrame, int sequenceOptions,
               const SequencerConfig& config) {
    bool ret = false;
    sequence->activeKeyTrack = -1;
    sequence->keyTrackPressed = false;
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
    if (sequence->GetKeyTrack(0)) {
        const float minHeight = (sequenceCount + 1) * itemHeight +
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
        ImGui::InvisibleButton("legendResize", resizeRect.GetSize());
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

    int controlHeight = sequenceCount * itemHeight;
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
    if ((config.fitToContent || config.requestFitToContent) && firstFrame) {
        // Keep the rounded final edge away from the content clip boundary.
        const float availableWidth =
            canvas_size.x - legendWidth - rectRounding - 1.0f;
        const int inclusiveFrameCount = frameCount + 1;
        if (availableWidth > 1.0f && inclusiveFrameCount > 0) {
            framePixelWidthTarget = framePixelWidth = ImClamp(
                availableWidth / static_cast<float>(inclusiveFrameCount), 1e-4f,
                config.maxFramePixelWidth);
            *firstFrame = sequence->GetFrameMin();
        }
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
    // zoom in/out
    const int visibleFrameCount =
        (int)floorf((canvas_size.x - legendWidth) / framePixelWidth);
    const float barWidthRatio =
        ImMin(visibleFrameCount / (float)frameCount, 1.f);
    const float barWidthInPixels =
        barWidthRatio * (canvas_size.x - legendWidth);

    ImRect regionRect(canvas_pos, canvas_pos + canvas_size);

    if (firstFrame && ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows) &&
        io.MouseDown[2] && regionRect.Contains(io.MouseClickedPos[2])) {
        const ImGuiID panId = ImGui::GetID("##panFirst");
        if (ImGui::IsMouseClicked(2))
            storage->SetInt(panId, *firstFrame);
        if (io.KeyAlt) {
            const float dx = io.MousePos.x - io.MouseClickedPos[2].x;
            *firstFrame = ImClamp(
                storage->GetInt(panId, *firstFrame) - int(dx / framePixelWidth),
                sequence->GetFrameMin(),
                ImMax(sequence->GetFrameMin(), sequence->GetFrameMax() - visibleFrameCount));
        }
    }
    const float minFramePixelWidth =
        config.fitToContent ? 1e-4f : config.minFramePixelWidth;
    framePixelWidthTarget = ImClamp(framePixelWidthTarget, minFramePixelWidth,
                                    config.maxFramePixelWidth);

    framePixelWidth = ImLerp(framePixelWidth, framePixelWidthTarget,
                             ImClamp(config.framePixelLerp, 0.0f, 1.0f));

    frameCount = sequence->GetFrameMax() - sequence->GetFrameMin();
    if (visibleFrameCount >= frameCount && firstFrame)
        *firstFrame = sequence->GetFrameMin();

    const int firstFrameUsed = firstFrame ? *firstFrame : 0;
    const auto& theme = editorTheme();
    const auto ruler = ImGui::GetColorU32(ImGuiCol_Button);
    const auto tick = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    const auto grid = ImGui::GetColorU32(ImGuiCol_Separator, 0.65f);
    const auto marker = ImGui::GetColorU32(theme.onColor);
    const auto accent = ImGui::GetColorU32(theme.warning);
    if (expanded && !*expanded) {
        ImGui::InvisibleButton(
            "canvas", ImVec2(canvas_size.x - canvas_pos.x, (float)itemHeight));
        draw_list->AddRectFilled(
            canvas_pos,
            ImVec2(canvas_size.x + canvas_pos.x, canvas_pos.y + itemHeight),
            ruler, 0);
        char tmps[512];
        ImFormatString(tmps, IM_ARRAYSIZE(tmps), sequence->GetCollapseFmt(),
                       frameCount, sequenceCount);
        draw_list->AddText(ImVec2(canvas_pos.x + 26, canvas_pos.y + 2),
                           ImGui::GetColorU32(ImGuiCol_Text), tmps);
    } else {
        // Shows the bottom timeline viewport bar used for panning and zooming.
        const bool hasScrollBar = config.showScrollBar && firstFrame &&
                                  frameCount > 0 && barWidthInPixels > 0.0f;
        // test scroll area
        ImVec2 headerSize(canvas_size.x, (float)itemHeight);
        ImVec2 scrollBarSize(canvas_size.x, config.scrollBarHeight);
        ImGui::InvisibleButton("topBar", headerSize);
        const bool headerActive = ImGui::IsItemActive();
        ImVec2 childFramePos = ImGui::GetCursorScreenPos();
        ImVec2 childFrameSize(
            canvas_size.x,
            ImMax(1.0f, canvas_size.y - config.childBottomPadding -
                            headerSize.y -
                            (hasScrollBar ? scrollBarSize.y : 0.0f)));
        ImGui::PushStyleColor(ImGuiCol_FrameBg, 0);
        ImGui::BeginChild("SequencerContent", childFrameSize,
                          ImGuiChildFlags_FrameStyle);
        sequence->focused = ImGui::IsWindowFocused();
        ImGui::InvisibleButton("contentBar",
                               ImVec2(canvas_size.x, float(controlHeight)));
        const bool trackActive = ImGui::IsItemActive();
        const bool trackPressed = ImGui::IsItemActivated();
        // Child padding must not shift the tracks relative to the ruler.
        const ImVec2 contentMin(canvas_pos.x, ImGui::GetItemRectMin().y);
        const ImVec2 contentMax = ImGui::GetItemRectMax();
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
            headerActive && topRect.Contains(io.MouseClickedPos[0]) &&
            !movingScrollBar && movingEntry == -1 &&
            (sequenceOptions & SequencerChangeFrame) && currentFrame &&
            *currentFrame >= 0;
        if (movingCurrentFrame && frameCount) {
            const int previousFrame = *currentFrame;
            const int frame = firstFrameUsed +
                int((io.MousePos.x - topRect.Min.x) / framePixelWidth);
            *currentFrame = ImClamp(frame, sequence->GetFrameMin(),
                                    sequence->GetFrameMax());
            ret = *currentFrame != previousFrame;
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

        // header frame number and lines
        int modFrameCount = 10;
        int frameStep = 1;
        while ((modFrameCount * framePixelWidth) < config.minTickSpacing) {
            modFrameCount *= 2;
            frameStep *= 2;
        };
        int halfModFrameCount = modFrameCount / 2;

        auto drawLine = [&](int i, int regionHeight) {
            bool baseIndex =
                ((i % modFrameCount) == 0) ||
                (i == sequence->GetFrameMax() || i == sequence->GetFrameMin());
            bool halfIndex = (i % halfModFrameCount) == 0;
            int px = (int)canvas_pos.x + int(i * framePixelWidth) +
                     legendWidth - int(firstFrameUsed * framePixelWidth);
            int tiretStart = baseIndex ? 4 : (halfIndex ? 10 : 14);
            int tiretEnd = baseIndex ? regionHeight : itemHeight;

            if (px <= (canvas_size.x + canvas_pos.x) &&
                px >= (canvas_pos.x + legendWidth)) {
                draw_list->AddLine(
                    ImVec2((float)px, canvas_pos.y + (float)tiretStart),
                    ImVec2((float)px, canvas_pos.y + (float)tiretEnd - 1),
                    tick, 1);

                draw_list->AddLine(
                    ImVec2((float)px, canvas_pos.y + (float)itemHeight),
                    ImVec2((float)px, canvas_pos.y + (float)regionHeight - 1),
                    grid, 1);
            }

            if (baseIndex && px > (canvas_pos.x + legendWidth)) {
                char tmps[512];
                ImFormatString(tmps, IM_ARRAYSIZE(tmps), "%d", i);
                const ImVec2 textSize = ImGui::CalcTextSize(tmps);
                const float textX =
                    ImClamp((float)px + 3.f, canvas_pos.x + legendWidth + 3.f,
                            canvas_pos.x + canvas_size.x - textSize.x - 3.f);
                draw_list->AddText(ImVec2(textX, canvas_pos.y),
                                   ImGui::GetColorU32(ImGuiCol_Text), tmps);
            }
        };

        auto drawLineContent = [&](int i, int /*regionHeight*/) {
            int px = (int)canvas_pos.x + int(i * framePixelWidth) +
                     legendWidth - int(firstFrameUsed * framePixelWidth);
            int tiretStart = int(contentMin.y);
            int tiretEnd = int(contentMax.y);

            if (px <= (canvas_size.x + canvas_pos.x) &&
                px >= (canvas_pos.x + legendWidth)) {
                draw_list->AddLine(ImVec2(float(px), float(tiretStart)),
                                   ImVec2(float(px), float(tiretEnd)),
                                   grid, 1);
            }
        };
        const int frameMin = sequence->GetFrameMin();
        const int frameMax = sequence->GetFrameMax();
        for (int i = frameMin; i <= frameMax; i += frameStep) {
            drawLine(i, itemHeight);
        }
        if ((frameMax - frameMin) % frameStep != 0)
            drawLine(frameMax, itemHeight);
        // clip content

        draw_list->PushClipRect(childFramePos, childFramePos + childFrameSize,
                                true);

        // draw item names in the legend rect on the left
        size_t customHeight = 0;
        for (int i = 0; i < sequenceCount; i++) {
            const float labelPaddingX = 3.0f;
            const float textHeight = ImGui::GetTextLineHeight();
            const float rowTop = contentMin.y + i * itemHeight + customHeight;
            const float labelRight =
                contentMin.x + legendWidth -
                ((sequenceOptions & SequencerDel) ? itemHeight * 2.0f : 0.0f) -
                labelPaddingX;
            ImVec2 tpos(contentMin.x + labelPaddingX,
                        rowTop + ImMax((itemHeight - textHeight) * 0.5f, 0.0f));
            const float labelWidth = labelRight - tpos.x;
            const std::string label =
                ellipsizeText(sequence->GetItemLabel(i), labelWidth);
            draw_list->PushClipRect(
                ImVec2(contentMin.x, rowTop),
                ImVec2(contentMin.x + legendWidth, rowTop + itemHeight), true);
            draw_list->AddText(tpos, ImGui::GetColorU32(ImGuiCol_Text), label.c_str());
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
        for (int i = 0; i < sequenceCount; i++) {
            ImU32 col = trackColors[i & 1];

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
                col = ImGui::GetColorU32(ImGuiCol_HeaderHovered);
                pos.x -= legendWidth;
            }
            draw_list->AddRectFilled(pos, sz, col, 0);
            customHeight += localCustomHeight;
        }

        draw_list->PushClipRect(childFramePos + ImVec2(float(legendWidth), 0.f),
                                childFramePos + childFrameSize, true);

        // vertical frame lines in content area
        for (int i = frameMin; i <= frameMax; i += frameStep) {
            drawLineContent(i, int(contentHeight));
        }
        if ((frameMax - frameMin) % frameStep != 0)
            drawLineContent(frameMax, int(contentHeight));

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

        // slots
        customHeight = 0;
        for (int i = 0; i < sequenceCount; i++) {
            size_t localCustomHeight = sequence->GetCustomHeight(i);

            ImVec2 pos = ImVec2(
                contentMin.x + legendWidth - firstFrameUsed * framePixelWidth,
                contentMin.y + itemHeight * i + 1 + customHeight);
            if (const auto* track = sequence->GetKeyTrack(i)) {
                const ImVec2 press = io.MouseClickedPos[0];
                const bool active = trackActive && press.x >= topRect.Min.x &&
                    press.y >= pos.y - 1 && press.y < pos.y - 1 + itemHeight;
                const int anchor = drawKeyTrack(
                    *track, track->color.value_or(theme.trackColor(i)), draw_list, pos,
                    framePixelWidth, float(itemHeight),
                    active ? press.x : pos.x);
                if (active && currentFrame && (sequenceOptions & SequencerChangeFrame)) {
                    sequence->activeKeyTrack = i;
                    sequence->keyTrackPressed = trackPressed;
                    const float delta = (io.MousePos.x - press.x) / framePixelWidth;
                    const int frame = ImClamp(anchor + int(roundf(delta)),
                                              frameMin, frameMax);
                    ret = trackPressed || frame != *currentFrame;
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

            if (slotP1.x <= (canvas_size.x + contentMin.x) &&
                slotP2.x >= (contentMin.x + legendWidth)) {
                draw_list->AddRectFilled(slotP1, slotP3, slotColorHalf,
                                         rectRounding);
                draw_list->AddRectFilled(slotP1, slotP2, slotColor,
                                         rectRounding);
            }
            const int itemCurrentFrame = sequence->GetItemCurrentFrame(i);
            if (itemCurrentFrame >= *start && itemCurrentFrame <= *end) {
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

        draw_list->PopClipRect();
        draw_list->PopClipRect();

        // The playhead spans the ruler and the clipped tracks.
        if (currentFrame && firstFrame && *currentFrame >= *firstFrame &&
            *currentFrame <= sequence->GetFrameMax()) {
            const float cursorWidth = config.cursorWidth;
            float cursorOffset =
                contentMin.x + legendWidth +
                (*currentFrame - firstFrameUsed) * framePixelWidth +
                framePixelWidth / 2;
            const float top = canvas_pos.y + itemHeight - cursorWidth;
            draw_list->PushClipRect({canvas_pos.x + legendWidth, canvas_pos.y},
                                    childFramePos + childFrameSize, true);
            draw_list->AddLine({cursorOffset, top}, {cursorOffset, contentMax.y},
                               accent, cursorWidth * 0.25f);
            draw_list->AddTriangleFilled({cursorOffset - cursorWidth, top},
                                         {cursorOffset + cursorWidth, top},
                                         {cursorOffset, top + cursorWidth}, accent);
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
    storage->SetFloat(widthId, framePixelWidth);
    storage->SetFloat(targetId, framePixelWidthTarget);
    if (sequenceOptions & SequencerEditStartEnd) {
        storage->SetInt(entryId, movingEntry);
        storage->SetInt(posId, movingPos);
        storage->SetInt(partId, movingPart);
    }

    if (expanded) {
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
