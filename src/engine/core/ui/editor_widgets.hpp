#pragma once

#include "editor_theme.hpp"
#include <imgui_internal.h>
#include <string>
#include <utility>
#include <vector>

namespace KE::EditorWidgets {

struct ScopedColors {
    int count = 0;
    void push(ImGuiCol role, const ImVec4& color) {
        ImGui::PushStyleColor(role, color);
        ++count;
    }
    ~ScopedColors() { ImGui::PopStyleColor(count); }
};

inline void heading(const char* label, float scale = EditorTheme::headingScale) {
    struct FontScope {
        float previous = ImGui::GetCurrentWindow()->FontWindowScale;
        ~FontScope() { ImGui::SetWindowFontScale(previous); }
    } font;
    ImGui::SetWindowFontScale(font.previous * scale);
    ImGui::TextWrapped("%s", label);
}

inline void hint(const char* label) {
    ScopedColors colors;
    colors.push(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    ImGui::TextWrapped("%s", label);
}

inline float buttonWidth(const char* label) {
    return ImGui::CalcTextSize(label, nullptr, true).x + 2 * ImGui::GetStyle().FramePadding.x;
}

inline float checkboxWidth(const char* label) {
    return ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x +
           ImGui::CalcTextSize(label, nullptr, true).x;
}

inline void sameLineIfFits(float width) {
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + width <= right)
        ImGui::SameLine();
}

// Keep labels on one grid. Long captions move above the controls as a unit.
inline void fieldLabel(const char* label, float minWidth, bool framed = true) {
    const float available = ImGui::GetContentRegionAvail().x;
    const float column = ImMin(available * 0.36f, ImGui::GetFontSize() * 9.f);
    const float x = ImGui::GetCursorPosX();
    const bool inlineLabel = column + minWidth <= available &&
        ImGui::CalcTextSize(label).x + ImGui::GetStyle().ItemSpacing.x <= column;
    if (framed && inlineLabel)
        ImGui::AlignTextToFramePadding();
    hint(label);
    if (inlineLabel)
        ImGui::SameLine(x + column);
}

// Use the visible label for sizing, ignoring ImGui's hidden ID suffix.
inline std::pair<float, int> buttonRow(const std::vector<std::string>& labels,
                                       const char* caption, bool stretch) {
    const int count = int(labels.size());
    if (!count)
        return {0, 1};
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    float cell = ImGui::GetFrameHeight();
    float natural = 0;
    for (const auto& label : labels) {
        const float width = buttonWidth(label.c_str());
        natural += width + gap;
        cell = ImMax(cell, width);
    }
    if (caption)
        fieldLabel(caption, natural - gap);
    const float space = ImGui::GetContentRegionAvail().x + gap;
    const int capacity = ImClamp(int(space / (cell + gap)), 1, count);
    // Prefer natural widths to orphaning a short option on a second line.
    if (capacity < count && natural <= space)
        return {0, count};
    const int rows = (count + capacity - 1) / capacity;
    const int columns = (count + rows - 1) / rows;
    return {stretch ? ImMax(1.f, IM_TRUNC(space / columns - gap)) : cell, columns};
}

inline void alignEnd(float width) {
    const float x = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - width;
    if (ImGui::GetWindowPos().x + x >= ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x)
        ImGui::SameLine(x);
}

inline void toolbarDivider() {
    const auto& style = ImGui::GetStyle();
    const float gap = style.ItemSpacing.x;
    if (ImGui::GetItemRectMax().x + 3 * gap >
        ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x)
        return;
    ImGui::SameLine();
    const auto pos = ImGui::GetCursorScreenPos();
    const float x = pos.x + gap * 0.5f;
    const float height = ImGui::GetFrameHeight();
    ImGui::Dummy({gap, height});
    ImGui::GetWindowDrawList()->AddLine({x, pos.y + style.FramePadding.y},
        {x, pos.y + height - style.FramePadding.y}, ImGui::GetColorU32(ImGuiCol_Separator));
}

inline ImVec4 selectionFill() {
    return ImLerp(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg), editorTheme().selected, 0.25f);
}

inline void markSelected() {
    const auto min = ImGui::GetItemRectMin();
    const auto max = ImGui::GetItemRectMax();
    const float inset = ImGui::GetStyle().FrameRounding;
    const float stroke = ImMax(1.f, 0.13f * ImGui::GetFontSize());
    const float bottom = max.y - 1.f;
    ImGui::GetWindowDrawList()->AddRectFilled(
        {min.x + inset, bottom - stroke}, {max.x - inset, bottom},
        ImGui::GetColorU32(editorTheme().selected));
}

inline bool button(const char* label, std::string_view tone = "neutral", float width = 0,
                   const char* tooltip = nullptr) {
    const float available = ImMax(1.f, ImGui::GetContentRegionAvail().x);
    const float needed = buttonWidth(label);
    const float size = width < 0 ? available : ImMin(width > 0 ? width : needed, available);
    bool clicked;
    if (tone == "quiet") {
        ScopedColors colors;
        colors.push(ImGuiCol_Button, editorTheme().action(tone));
        clicked = ImGui::Button(label, {size, 0});
    } else if (tone == "neutral" ||
               (tone == "primary" && (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled))) {
        clicked = ImGui::Button(label, {size, 0});
    } else {
        const auto& theme = editorTheme();
        const bool selected = tone == "selected";
        const auto fill = selected ? selectionFill() : theme.action(tone);
        const auto& highlight = selected ? theme.selected : theme.onColor;
        ScopedColors colors;
        if (!selected)
            colors.push(ImGuiCol_Text, theme.onColor);
        colors.push(ImGuiCol_Button, fill);
        colors.push(ImGuiCol_ButtonHovered, ImLerp(fill, highlight, 0.14f));
        colors.push(ImGuiCol_ButtonActive, ImLerp(fill, highlight, 0.27f));
        clicked = ImGui::Button(label, {size, 0});
        if (selected)
            markSelected();
    }
    if (ImGui::IsItemHovered() || ImGui::IsItemActive())
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    if (tooltip) {
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("%s", tooltip);
    } else if (size < needed)
        ImGui::SetItemTooltip("%.*s", int(ImGui::FindRenderedTextEnd(label) - label), label);
    return clicked;
}

inline void section(const char* label) {
    const float em = ImGui::GetFontSize();
    ImGui::Dummy({0, em * 0.3f});
    const auto pos = ImGui::GetCursorScreenPos();
    const float right = pos.x + ImGui::GetContentRegionAvail().x;
    auto* draw = ImGui::GetWindowDrawList();
    heading(label, EditorTheme::sectionScale);
    const float start = ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x;
    if (start < right) {
        const float y = pos.y + ImGui::GetItemRectSize().y * 0.5f;
        draw->AddLine({start, y}, {right, y}, ImGui::GetColorU32(ImGuiCol_Separator));
    }
}

inline void propertyRow(const char* label, const char* value) {
    fieldLabel(label, 5 * ImGui::GetFontSize(), false);
    ImGui::TextWrapped("%s", value);
}

inline bool vector3(const char* label, float* values, float speed, bool readOnly) {
    const auto& theme = editorTheme();
    const float available = ImGui::GetContentRegionAvail().x;
    const auto& style = ImGui::GetStyle();
    const float cell = ImGui::CalcTextSize("X-000.000").x + style.ItemInnerSpacing.x +
                       2 * style.CellPadding.x + (readOnly ? 0 : 2 * style.FramePadding.x);
    const bool stacked = available < 3 * cell;
    hint(label);
    bool changed = false;
    if (ImGui::BeginTable(label, stacked ? 1 : 3, ImGuiTableFlags_SizingStretchSame)) {
        for (int i = 0; i < 3; ++i) {
            ImGui::TableNextColumn();
            if (!readOnly)
                ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme.axes[i], "%s", EditorTheme::axisLabels[2 * i]);
            const float axisGap = ImGui::GetFontSize() - ImGui::GetItemRectSize().x;
            ImGui::SameLine(0, ImMax(0.f, axisGap) + style.ItemInnerSpacing.x);
            if (readOnly) {
                // Suppress negative zero at the displayed precision.
                ImGui::Text("%.3f", ImAbs(values[i]) < 0.0005f ? 0.f : values[i]);
            } else {
                ImGui::PushID(i);
                ImGui::SetNextItemWidth(-1);
                changed |= ImGui::DragFloat("##value", values + i, speed);
                ImGui::PopID();
            }
        }
        ImGui::EndTable();
    }
    return changed;
}

} // namespace KE::EditorWidgets
