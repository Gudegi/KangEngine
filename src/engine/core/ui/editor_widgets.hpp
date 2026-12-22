#pragma once

#include "editor_theme.hpp"
#include <imgui_internal.h>
#include <glm/gtc/quaternion.hpp>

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

inline void markSelected() {
    const auto min = ImGui::GetItemRectMin();
    const auto max = ImGui::GetItemRectMax();
    const float inset = ImGui::GetStyle().FrameRounding;
    const float stroke = ImMax(1.f, 0.13f * ImGui::GetFontSize());
    const float bottom = max.y - 1.f;
    ImGui::GetWindowDrawList()->AddRectFilled(
        {min.x + inset, bottom - stroke}, {max.x - inset, bottom},
        ImGui::GetColorU32(ImGuiCol_Text));
}

inline bool button(const char* label, std::string_view tone = "neutral", float width = 0,
                   const char* tooltip = nullptr) {
    const float available = ImMax(1.f, ImGui::GetContentRegionAvail().x);
    const float needed = buttonWidth(label);
    const float size = width < 0 ? available : ImMin(width > 0 ? width : needed, available);
    bool clicked;
    if (tone == "neutral") {
        clicked = ImGui::Button(label, {size, 0});
    } else {
        const auto& theme = editorTheme();
        const auto& fill = theme.action(tone);
        const auto hover = ImLerp(fill, ImGui::GetStyleColorVec4(ImGuiCol_Text), 0.23f);
        ScopedColors colors;
        colors.push(ImGuiCol_Text, theme.onColor);
        colors.push(ImGuiCol_Button, fill);
        colors.push(ImGuiCol_ButtonHovered, hover);
        colors.push(ImGuiCol_ButtonActive, ImLerp(fill, theme.onColor, 0.09f));
        clicked = ImGui::Button(label, {size, 0});
        if (tone == "selected")
            markSelected();
    }
    if (tooltip)
        ImGui::SetItemTooltip("%s", tooltip);
    else if (size < needed)
        ImGui::SetItemTooltip("%.*s", int(ImGui::FindRenderedTextEnd(label) - label), label);
    return clicked;
}

inline void section(const char* label) {
    ImGui::Spacing();
    const float em = ImGui::GetFontSize();
    const auto pos = ImGui::GetCursorScreenPos();
    const float right = pos.x + ImGui::GetContentRegionAvail().x;
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(pos, {pos.x + 0.2f * em, pos.y + em * EditorTheme::sectionScale},
                        ImGui::GetColorU32(ImGuiCol_CheckMark), 0.1f * em);
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 0.7f * em);
    heading(label, EditorTheme::sectionScale);
    const float start = ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x;
    if (start < right) {
        const float y = pos.y + ImGui::GetItemRectSize().y * 0.5f;
        draw->AddLine({start, y}, {right, y}, ImGui::GetColorU32(ImGuiCol_Separator));
    }
}

inline glm::vec3 rotationDegrees(const glm::quat& rotation) {
    return glm::degrees(glm::eulerAngles(glm::normalize(rotation)));
}

inline void propertyRow(const char* label, const char* value) {
    const float available = ImGui::GetContentRegionAvail().x;
    const float column = ImMax(ImGui::CalcTextSize(label).x + ImGui::GetStyle().ItemSpacing.x,
                               ImMin(available * 0.38f, ImGui::GetFontSize() * 10));
    const float x = ImGui::GetCursorPosX();
    hint(label);
    if (available - column > 5 * ImGui::GetFontSize())
        ImGui::SameLine(x + column);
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
            ImGui::SameLine(0, ImGui::GetStyle().ItemInnerSpacing.x);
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
