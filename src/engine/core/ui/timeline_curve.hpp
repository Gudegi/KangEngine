#pragma once

#include "editor_theme.hpp"
#include "sequencer_widget.hpp"
#include <imgui_internal.h>
#include <algorithm>
#include <cmath>

namespace KE::UI {

inline float keyRadius(float rowHeight) {
    constexpr float rowFraction = 0.29f;
    return rowHeight * rowFraction;
}

struct CurveHit {
    int track = 0;
    const std::array<int, 2>* key = nullptr;
};

// The document supplies evaluated samples. The plot never interpolates sparse keys.
struct CurvePlot {
    TimelineCurve& curve;
    FrameTrack row;
    int highlighted = -1;

    const CurveSeries& series(int index) const {
        if (index)
            return curve.overlays[index - 1];
        return curve;
    }

    const CurveSeries& scaleFor(int index) const {
        if (index && curve.independent(curve.overlays[index - 1]))
            return curve.overlays[index - 1];
        return curve;
    }

    float unitsPerPixel(int index = 0) const {
        const auto& scale = scaleFor(index);
        return (scale.high - scale.low) / row.height;
    }

    float y(float value) const { return row.y + (curve.high - value) / unitsPerPixel(); }
    float yAt(int frame, float offset = 0) const { return y(curve.samples[frame] + offset); }

    float keyY(int index, int frame, float delta = 0) const {
        return row.y + (scaleFor(index).high - series(index).samples[frame] - delta) / unitsPerPixel(index);
    }

    static auto firstKey(const KeyTrack& track, double frame) {
        return std::lower_bound(track.intervals.begin(), track.intervals.end(), frame,
                                [](const auto& key, double at) { return key[0] < at; });
    }

    CurveHit pickKey(const SequenceInterface& sequence, ImVec2 press, float radius) const {
        CurveHit best;
        const double first = row.frameAt(press.x - radius);
        const double last = row.frameAt(press.x + radius);
        float closest = radius * radius;
        for (int i = 0; i < sequence.GetItemCount(); ++i) {
            const auto& track = *sequence.GetKeyTrack(i);
            if (track.locked)
                continue;
            for (auto it = firstKey(track, first); it != track.intervals.end() && (*it)[0] <= last; ++it) {
                const int frame = (*it)[0];
                const float dx = press.x - row.xAt(frame + 0.5);
                const float dy = press.y - keyY(i, frame);
                const float distance = dx * dx + dy * dy;
                if (distance < closest) {
                    closest = distance;
                    best = {i, &*it};
                }
            }
        }
        return best;
    }

    ImU32 color() const {
        const auto& theme = editorTheme();
        return ImGui::GetColorU32(curve.axis < 0 ? theme.primary : theme.axes[curve.axis]);
    }

    ImU32 overlayColor(int index) const {
        const auto& line = curve.overlays[index];
        if (line.reference)
            return ImGui::GetColorU32(ImGuiCol_TextDisabled);
        const auto& theme = editorTheme();
        if (line.axis >= 0 && line.axis != curve.axis)
            return ImGui::GetColorU32(theme.axes[line.axis]);
        return ImGui::GetColorU32(index % 2 ? theme.primary : theme.selected);
    }

    float overlayY(const CurveOverlay& line, int frame) const {
        const float value = line.values()[frame];
        if (curve.independent(line))
            return row.y + (line.high - value) * row.height / (line.high - line.low);
        return y(value);
    }

    int pick(int frame, float mouseY) const {
        float distance = ImMin(ImGui::GetFontSize() * 0.5f, std::abs(mouseY - yAt(frame)));
        int result = -1;
        for (int i = 0; i < int(curve.overlays.size()); ++i) {
            const auto& line = curve.overlays[i];
            if (line.reference)
                continue;
            const float dy = std::abs(mouseY - overlayY(line, frame));
            if (dy < distance) {
                distance = dy;
                result = i;
            }
        }
        return result;
    }

    // Keep hit testing on the committed slopes while the evaluated samples preview a drag.
    bool handles(ImDrawList* draw, const KeyTrack& track, KeyInput& input,
                 ImVec2 press, bool active, bool hovered) const {
        if (track.locked || curve.tangents.empty())
            return false;
        const auto& io = ImGui::GetIO();
        const float em = ImGui::GetFontSize();
        const float radius = em * 0.32f;
        constexpr float handleHitScale = 1.7f;
        const auto edge = ImGui::GetColorU32(ImGuiCol_Text);
        bool found = false;
        for (int i = 0; i < int(track.selected.size()); ++i) {
            if (!track.selected[i])
                continue;
            const int frame = track.intervals[i][0];
            const ImVec2 key(row.xAt(frame + 0.5), yAt(frame));
            const float scale = unitsPerPixel() * float(row.frameWidth);
            float offsets[2] = {};
            int hot = -1;
            for (int side = 0; side < 2; ++side) {
                const auto slope = curve.tangents[i][side];
                if (!slope)
                    continue;
                const int sign = side ? 1 : -1;
                const int neighbor = i + sign;
                float reach = 4 * em;
                if (neighbor >= 0 && neighbor < int(track.intervals.size())) {
                    const int gap = std::abs(track.intervals[neighbor][0] - frame);
                    reach = ImMin(reach, float(gap * row.frameWidth / 3));
                }
                const float gradient = -*slope / scale;
                // Shorten a steep handle near a plot edge so it remains reachable.
                const float lower = draw->GetClipRectMax().y - radius;
                const float upper = draw->GetClipRectMin().y + radius;
                const float room = sign * gradient > 0 ? lower - key.y : key.y - upper;
                if (gradient != 0)
                    reach = ImMin(reach, room * std::hypot(1.f, gradient) / std::abs(gradient));
                const float dx = sign * reach / std::hypot(1.f, gradient);
                if (reach < em || std::abs(dx) < 1.f)
                    continue;
                offsets[side] = dx;
                const ImVec2 tip(key.x + dx, key.y + dx * gradient);
                const bool hit = !found && (active || hovered) &&
                    std::hypot(press.x - tip.x, press.y - tip.y) <= radius * handleHitScale;
                if (hit) {
                    found = true;
                    hot = side;
                    ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
                    if (active) {
                        input.hitStart = frame;
                        input.tangentSide = side;
                        input.slope = *slope - (io.MousePos.y - press.y) * scale / dx;
                    }
                    ImGui::SetNextWindowPos({tip.x, row.y - em}, ImGuiCond_Always, {0.5f, 1.f});
                    ImGui::SetTooltip("%s   %.4f %s/frame", side ? "Out" : "In",
                                      active ? input.slope : *slope, curve.unit.c_str());
                }
            }
            for (int side = 0; side < 2; ++side) {
                const float dx = offsets[side];
                if (!dx)
                    continue;
                const bool linked = curve.linkedTangents && hot >= 0 && io.MousePos.y != press.y;
                const bool hit = hot == side;
                const float slope = active && (hit || linked) ? input.slope : *curve.tangents[i][side];
                const ImVec2 tip(key.x + dx, key.y - dx * slope / scale);
                draw->AddLine(key, tip, edge, panelScale());
                draw->AddCircleFilled(tip, radius, hit ? edge : color());
                draw->AddCircle(tip, radius, edge, 0, panelScale());
            }
        }
        return found;
    }

    void legend(ImDrawList* draw, KeyInput& input, float left, int cursor, bool hovered, bool pressed) {
        if (curve.overlays.empty())
            return;
        const float em = ImGui::GetFontSize();
        const float height = ImGui::GetFrameHeightWithSpacing();
        const float right = row.x - ImGui::CalcTextSize("-000.000").x - em;
        if (right <= left + em)
            return;
        const auto& io = ImGui::GetIO();
        const int count = int(curve.overlays.size());
        const int visible = ImMax(1, int(row.height / height));
        const bool over = io.MousePos.x >= left && io.MousePos.x < right;
        if (over && hovered)
            curve.legendOffset -= int(io.MouseWheel);
        curve.legendOffset = ImClamp(curve.legendOffset, 0, ImMax(0, count - visible));
        for (int i = curve.legendOffset; i < ImMin(count, curve.legendOffset + visible); ++i) {
            const auto& line = curve.overlays[i];
            const float top = row.y + (i - curve.legendOffset) * height;
            const bool hit = over && io.MousePos.y >= top && io.MousePos.y < top + height;
            if (hit && hovered) {
                highlighted = i;
                ImGui::SetMouseCursor(line.reference ? ImGuiMouseCursor_Arrow : ImGuiMouseCursor_Hand);
                if (cursor >= 0 && cursor < int(line.samples.size()))
                    ImGui::SetTooltip("%s    /    %.4f %s    /    %s", line.label.c_str(),
                                      line.values()[cursor], line.unit.c_str(),
                                      line.reference ? "Read only" : "Click to edit");
                draw->AddRectFilled({left, top}, {right, top + height}, ImGui::GetColorU32(ImGuiCol_HeaderHovered));
            }
            if (hit && pressed && !line.reference)
                input.overlay = i;
            const float mid = top + height * 0.5f;
            draw->AddLine({left, mid}, {left + em * 0.7f, mid}, overlayColor(i), 2 * panelScale());
            char value[48] = {};
            if (cursor >= 0 && cursor < int(line.samples.size()))
                ImFormatString(value, IM_ARRAYSIZE(value), "%.2f %s", line.values()[cursor], line.unit.c_str());
            const float x = right - ImGui::CalcTextSize(value).x;
            const auto text = ImGui::GetColorU32(ImGuiCol_Text);
            const ImVec2 pos{left + em, mid - em * 0.5f};
            const bool showValue = x > pos.x + ImGui::CalcTextSize(line.label.c_str()).x + em * 0.4f;
            const float limit = showValue ? x - em * 0.4f : right;
            ImGui::RenderTextEllipsis(draw, pos, {limit, top + height}, limit, limit, line.label.c_str(), nullptr, nullptr);
            if (showValue)
                draw->AddText({x, pos.y}, text, value);
        }
        if (visible < count) {
            const float step = row.height / count;
            draw->AddLine({right, row.y + step * curve.legendOffset},
                          {right, row.y + step * (curve.legendOffset + visible)},
                          ImGui::GetColorU32(ImGuiCol_ScrollbarGrab), 2 * panelScale());
        }
    }

    void draw(ImDrawList* draw, float right, int cursor) const {
        const float em = ImGui::GetFontSize();
        const auto text = ImGui::GetColorU32(ImGuiCol_TextDisabled);
        const auto grid = ImGui::GetColorU32(ImGuiCol_Separator);
        // Use readable 1, 2, 5 multiples anchored to zero as the plot grows.
        const double span = double(curve.high) - curve.low;
        const int minimum = row.height < 4.5f * em ? 1 : 3;
        const double target = span / ImClamp(int(row.height / (3 * em)), minimum, 24);
        const double decade = std::pow(10., std::floor(std::log10(target)));
        const double ratio = target / decade;
        const double step = decade * (ratio <= 1 ? 1 : ratio <= 2 ? 2 : ratio <= 5 ? 5 : 10);
        const double first = std::ceil(curve.low / step);
        for (int i = 0; i <= int(span / step); ++i) {
            const float value = float((first + i) * step);
            if (value > curve.high)
                break;
            const float y = this->y(value);
            char label[32];
            ImFormatString(label, IM_ARRAYSIZE(label), "%.6g", value);
            const float x = row.x - ImGui::CalcTextSize(label).x - em * 0.6f;
            draw->AddText({x, y - em * 0.5f}, text, label);
            draw->AddLine({row.x, y}, {right, y}, value == 0 ? text : grid);
        }

        const int last = ImMin(int(curve.samples.size()) - 1, int(row.frameAt(right)) + 1);
        draw->PushClipRect({row.x, row.y - em}, {right, row.y + row.height + em}, true);
        const auto trace = [&](const CurveSeries& series, const std::vector<float>& values,
                               ImU32 line, float width, const CurveOverlay* overlay = nullptr) {
            const auto position = [&](int i) {
                return ImVec2(row.xAt(i + 0.5), overlay ? overlayY(*overlay, i) : y(values[i]));
            };
            for (int i = ImMax(1, row.firstFrame); i <= last; ++i) {
                // A wrapped angle is a display discontinuity, not a full turn.
                if (series.unit == "deg" && std::abs(values[i] - values[i - 1]) > 180)
                    continue;
                draw->AddLine(position(i - 1), position(i), line, width * panelScale());
            }
            if (overlay && curve.preview.empty())
                for (int frame : overlay->markers)
                    if (frame >= row.firstFrame && frame <= last)
                        draw->AddCircle(position(frame), em * 0.22f, line, 0, panelScale());
        };
        for (int i = 0; i < int(curve.overlays.size()); ++i) {
            if (i == highlighted)
                continue;
            const auto& line = curve.overlays[i];
            trace(line, line.values(), overlayColor(i), 1.2f, &line);
        }
        if (!curve.preview.empty())
            trace(curve, curve.samples, ImGui::GetColorU32(ImGuiCol_Text, 0.3f), 1.2f);
        const auto& values = curve.values();
        trace(curve, values, color(), 2.f);
        // Reveal even a reference that coincides with the evaluated curve.
        if (highlighted >= 0) {
            const auto& line = curve.overlays[highlighted];
            trace(line, line.values(), overlayColor(highlighted), 2.5f, &line);
        }
        if (cursor >= row.firstFrame && cursor <= last)
            draw->AddCircleFilled({row.xAt(cursor + 0.5), y(values[cursor])}, em * 0.32f,
                                  ImGui::GetColorU32(editorTheme().warning));
        draw->PopClipRect();
    }
};

} // namespace KE::UI
