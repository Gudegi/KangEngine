#pragma once

#include <imgui_internal.h>
#include <stdexcept>
#include <string_view>

namespace KE::EditorWidgets {

inline void heading(const char* label, float scale = 1.2f) {
    const float previous = ImGui::GetCurrentWindow()->FontWindowScale;
    ImGui::SetWindowFontScale(previous * scale);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(label);
    ImGui::PopTextWrapPos();
    ImGui::SetWindowFontScale(previous);
}

inline void sameLineIfFits(float width) {
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + width <= right)
        ImGui::SameLine();
}

inline ImVec4 ink(const ImVec4& fill) {
    const float light = 0.2126f * fill.x + 0.7152f * fill.y + 0.0722f * fill.z;
    return light > 0.56f ? ImVec4(0.06f, 0.06f, 0.10f, 1) : ImVec4(1, 1, 1, 1);
}

inline bool button(const char* label, std::string_view tone = "neutral", float width = 0) {
    if (tone == "neutral")
        return ImGui::Button(label, {width, 0});

    ImVec4 fill;
    if (tone == "primary")
        fill = ImGui::GetStyleColorVec4(ImGuiCol_CheckMark);
    else if (tone == "selected")
        fill = ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive);
    else if (tone == "danger")
        fill = {0.76f, 0.22f, 0.30f, 1};
    else if (tone == "success")
        fill = {0.08f, 0.46f, 0.35f, 1};
    else if (tone == "warning")
        fill = {0.98f, 0.72f, 0.34f, 1};
    else
        throw std::invalid_argument("Unknown editor button tone");

    fill.w = 1;
    const auto text = ink(fill);
    ImGui::PushStyleColor(ImGuiCol_Text, text);
    ImGui::PushStyleColor(ImGuiCol_Button, fill);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImLerp(fill, text, 0.10f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImLerp(fill, text, 0.16f));
    const bool clicked = ImGui::Button(label, {width, 0});
    ImGui::PopStyleColor(4);
    return clicked;
}

inline void section(const char* label) {
    ImGui::Spacing();
    const float em = ImGui::GetFontSize();
    const auto pos = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddRectFilled(
        pos, {pos.x + 0.2f * em, pos.y + em},
        ImGui::GetColorU32(ImGuiCol_CheckMark), 0.1f * em);
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 0.7f * em);
    ImGui::TextUnformatted(label);
}

inline void propertyRow(const char* label, const char* value) {
    const float available = ImGui::GetContentRegionAvail().x;
    const float column = ImMax(ImGui::CalcTextSize(label).x + ImGui::GetStyle().ItemSpacing.x,
                               ImMin(available * 0.38f, ImGui::GetFontSize() * 10));
    const float x = ImGui::GetCursorPosX();
    ImGui::TextDisabled("%s", label);
    if (available - column > 5 * ImGui::GetFontSize())
        ImGui::SameLine(x + column);
    ImGui::TextWrapped("%s", value);
}

inline bool vector3(const char* label, float* values, float speed, bool readOnly) {
    static constexpr const char* axes[] = {"X", "Y", "Z"};
    static constexpr ImVec4 colors[] = {
        {0.90f, 0.39f, 0.43f, 1}, {0.34f, 0.76f, 0.53f, 1}, {0.36f, 0.61f, 0.98f, 1}};
    const float available = ImGui::GetContentRegionAvail().x;
    const auto& style = ImGui::GetStyle();
    const float cell = ImGui::CalcTextSize("X-000.000").x + style.ItemInnerSpacing.x +
                       2 * style.CellPadding.x + (readOnly ? 0 : 2 * style.FramePadding.x);
    const bool stacked = available < 3 * cell;
    ImGui::TextDisabled("%s", label);
    bool changed = false;
    if (ImGui::BeginTable(label, stacked ? 1 : 3, ImGuiTableFlags_SizingStretchSame)) {
        for (int i = 0; i < 3; ++i) {
            ImGui::TableNextColumn();
            if (!readOnly)
                ImGui::AlignTextToFramePadding();
            ImGui::TextColored(colors[i], "%s", axes[i]);
            ImGui::SameLine(0, ImGui::GetStyle().ItemInnerSpacing.x);
            if (readOnly) {
                ImGui::Text("%.3f", values[i]);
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
