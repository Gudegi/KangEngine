#pragma once

#include "editor_widgets.hpp"
#include <glm/glm.hpp>
#include <optional>
#include <string>
#include <vector>

namespace KE::EditorWidgets {

inline void checkMark(ImDrawList* draw, ImVec2 center, float em, ImU32 color) {
    const ImVec2 bend(center.x - 0.1f * em, center.y + 0.24f * em);
    draw->AddLine({center.x - 0.36f * em, center.y}, bend, color, 0.13f * em);
    draw->AddLine(bend, {center.x + 0.36f * em, center.y - 0.26f * em}, color, 0.13f * em);
}

// A zero-based current step, or labels.size() once all steps are complete.
inline void steps(const std::vector<std::string>& labels, size_t current) {
    if (labels.empty() || current > labels.size())
        throw std::invalid_argument("Expected steps and a valid current step");
    const auto& theme = editorTheme();
    const float em = ImGui::GetFontSize();
    const float width = ImGui::GetContentRegionAvail().x;
    const float cell = width / labels.size();
    const auto pos = ImGui::GetCursorScreenPos();
    auto* draw = ImGui::GetWindowDrawList();
    const auto muted = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    const auto line = ImGui::GetColorU32(ImGuiCol_Separator);
    const float y = pos.y + em * 1.18f;
    ImGui::Dummy({width, em * 2.36f});
    for (size_t i = 0; i < labels.size(); ++i) {
        const auto* label = labels[i].c_str();
        const float textWidth = ImGui::CalcTextSize(label).x;
        const bool complete = i < current;
        const bool active = i == current;
        const auto accent = ImGui::GetColorU32(complete ? theme.success : theme.primary);
        const bool showLabel = textWidth + 3 * em < cell;
        const float x = pos.x + cell * (i + 0.5f) - (showLabel ? (textWidth + em) * 0.5f : 0);
        if (i)
            draw->AddLine({pos.x + i * cell - em * 0.5f, y},
                          {pos.x + i * cell + em * 0.5f, y}, complete || active ? accent : line);
        if (active || complete)
            draw->AddCircleFilled({x, y}, em * 0.74f, accent);
        else
            draw->AddCircle({x, y}, em * 0.71f, muted);
        if (complete) {
            checkMark(draw, {x, y}, em, ImGui::GetColorU32(theme.onColor));
        } else {
            const auto number = std::to_string(i + 1);
            draw->AddText({x - ImGui::CalcTextSize(number.c_str()).x / 2, y - em / 2},
                          active ? ImGui::GetColorU32(theme.onColor) : muted, number.c_str());
        }
        if (showLabel)
            draw->AddText({x + 1.15f * em, y - em / 2},
                          active ? ImGui::GetColorU32(ImGuiCol_Text) : muted, label);
    }
}

inline void status(const char* message, std::string_view tone) {
    const auto& color = editorTheme().action(tone);
    const float em = ImGui::GetFontSize();
    const auto pos = ImGui::GetCursorScreenPos();
    const ImVec2 center(pos.x + em / 2, pos.y + em / 2);
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddCircleFilled(center, em / 2, ImGui::GetColorU32(color));
    if (tone == "success")
        checkMark(draw, center, em, ImGui::GetColorU32(editorTheme().onColor));
    else {
        const char* icon = tone == "warning" || tone == "danger" ? "!" : "i";
        draw->AddText({center.x - ImGui::CalcTextSize(icon).x / 2, pos.y},
                      ImGui::GetColorU32(editorTheme().onColor), icon);
    }
    ImGui::Dummy({em, em});
    ImGui::SameLine();
    ImGui::TextWrapped("%s", message);
}

inline void progress(float fraction) {
    ScopedColors colors;
    colors.push(ImGuiCol_PlotHistogram, editorTheme().primary);
    ImGui::ProgressBar(fraction < 0 ? -float(ImGui::GetTime()) : ImSaturate(fraction),
                       {-1, ImGui::GetFontSize() * 0.42f}, "");
}

inline bool mappingRow(const char* id, const char* source, const char* target,
                       bool selected, bool conflict) {
    const auto& theme = editorTheme();
    const float em = ImGui::GetFontSize();
    const auto pos = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    const float height = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.y;
    ImGui::PushID(id);
    const bool clicked = ImGui::InvisibleButton("##row", {ImMax(1.f, width), height});
    ImGui::PopID();
    const bool hovered = ImGui::IsItemHovered();
    auto* draw = ImGui::GetWindowDrawList();
    const ImVec2 end(pos.x + width, pos.y + height);
    if (selected || hovered)
        draw->AddRectFilled(pos, end, ImGui::GetColorU32(selected ? ImGuiCol_HeaderActive :
                                                       ImGuiCol_HeaderHovered), ImGui::GetStyle().FrameRounding);
    if (selected)
        draw->AddRectFilled(pos, {pos.x + em * 0.19f, end.y}, ImGui::GetColorU32(theme.primary));

    const float mid = pos.x + width * 0.5f;
    const float y = pos.y + (height - em) / 2;
    const bool mapped = *target != 0;
    const auto muted = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    const auto text = ImGui::GetColorU32(ImGuiCol_Text);
    const auto accent = conflict ? ImGui::GetColorU32(theme.warning) :
        mapped ? ImGui::GetColorU32(theme.success) : muted;
    const float center = y + em / 2;
    if (conflict) {
        draw->AddCircleFilled({mid, center}, em * 0.48f, accent);
        draw->AddText({mid - ImGui::CalcTextSize("!").x / 2, y}, ImGui::GetColorU32(theme.onColor), "!");
    } else if (mapped) {
        draw->AddLine({mid - em * 0.52f, center}, {mid + em * 0.36f, center}, accent, em * 0.1f);
        draw->AddTriangleFilled({mid + em * 0.52f, center}, {mid + em * 0.12f, center - em * 0.3f},
                                {mid + em * 0.12f, center + em * 0.3f}, accent);
    } else {
        draw->AddCircle({mid, center}, em * 0.25f, muted);
    }
    const auto cell = [&](float left, float right, const char* value, ImU32 color) {
        const ImVec4 clip(left, pos.y, right, end.y);
        draw->AddText(nullptr, 0, {left, y}, color, value, nullptr, 0, &clip);
    };
    cell(pos.x + em * 0.55f, mid - em, source, text);
    cell(mid + em, end.x, mapped ? target : "Unmapped", mapped ? text : muted);
    if (hovered)
        ImGui::SetItemTooltip("%s  ->  %s", source, mapped ? target : "Unmapped");
    return clicked;
}

inline void viewportPair(ImVec2 origin, ImVec2 size, const glm::mat4& viewProjection,
                         const char* source, const char* target,
                         const std::optional<glm::vec3>& a, const std::optional<glm::vec3>& b) {
    const auto& theme = editorTheme();
    const float em = ImGui::GetFontSize();
    auto* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(origin, {origin.x + size.x, origin.y + size.y}, true);
    const auto tag = [&](const char* label, float center, const ImVec4& tint) {
        if (!*label)
            return;
        const auto width = ImGui::CalcTextSize(label).x + 2 * em;
        const auto x = origin.x + size.x * center - width * 0.5f;
        const auto y = origin.y + size.y - 2.9f * em;
        draw->AddRectFilled({x, y}, {x + width, y + 1.9f * em}, ImGui::GetColorU32(tint), em);
        draw->AddText({x + em, y + em * 0.45f}, ImGui::GetColorU32(theme.onColor), label);
    };
    tag(source, *target ? 0.28f : 0.5f, theme.selected);
    tag(target, *source ? 0.72f : 0.5f, theme.warning);

    const auto project = [&](const std::optional<glm::vec3>& point) -> std::optional<ImVec2> {
        if (!point)
            return {};
        const auto p = viewProjection * glm::vec4(*point, 1.f);
        if (p.w <= 0 || glm::abs(p.x) > p.w || glm::abs(p.y) > p.w)
            return {};
        return ImVec2(origin.x + (1.f + p.x / p.w) * size.x / 2,
                      origin.y + (1.f - p.y / p.w) * size.y / 2);
    };
    const auto left = project(a), right = project(b);
    if (left && right) {
        draw->AddLine(*left, *right, IM_COL32(0, 0, 0, 125), em * 0.27f);
        draw->AddLine(*left, *right, ImGui::GetColorU32(theme.primary), em * 0.13f);
    }
    const auto marker = [&](ImVec2 p, const ImVec4& tint) {
        draw->AddCircleFilled(p, em * 0.78f, IM_COL32(0, 0, 0, 150));
        draw->AddCircle(p, em * 0.69f, ImGui::GetColorU32(tint), 0, em * 0.16f);
        draw->AddCircleFilled(p, em * 0.26f, ImGui::GetColorU32(tint));
    };
    if (left)
        marker(*left, theme.selected);
    if (right)
        marker(*right, theme.warning);
    draw->PopClipRect();
}

} // namespace KE::EditorWidgets
