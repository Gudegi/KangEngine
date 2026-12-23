#pragma once

#include <imgui.h>
#include <stdexcept>
#include <string_view>

namespace KE {

inline constexpr float panelFontSize = 14.0f;

// ImGui's effective font size already includes DPI and the user scale.
inline float panelScale() { return ImGui::GetFontSize() / panelFontSize; }

// ImGui owns the standard control colors. Only editor-specific roles live here.
struct EditorTheme {
    const char* name;
    void (*baseColors)(ImGuiStyle*);
    ImVec4 primary, selected, success, warning, danger;
    ImVec4 axes[3];
    ImVec4 onColor;

    static constexpr float headingScale = 1.3f;
    static constexpr float sectionScale = 1.14f;
    static constexpr float titleScale = 1.45f;
    static constexpr const char* axisLabels[] = {"X", "-X", "Y", "-Y", "Z", "-Z"};

    const ImVec4& action(std::string_view tone) const {
        if (tone == "quiet") {
            static constexpr ImVec4 transparent{0, 0, 0, 0};
            return transparent;
        }
        if (tone == "neutral")
            return ImGui::GetStyleColorVec4(ImGuiCol_Button);
        if (tone == "primary")
            return primary;
        if (tone == "selected")
            return selected;
        if (tone == "success")
            return success;
        if (tone == "warning")
            return warning;
        if (tone == "danger")
            return danger;
        throw std::invalid_argument("Unknown editor button tone");
    }

    ImU32 trackColor(size_t index) const {
        // Use contrasting colors for adjacent tracks and reserve warning for the playhead.
        const ImVec4* colors[] = {&axes[2], &success, &danger, &primary, &selected};
        return ImGui::GetColorU32(*colors[index % IM_ARRAYSIZE(colors)]);
    }
};

// Preferences persist the index. Append presets without reordering existing ones.
// Colored controls and axis labels share one contrasting foreground per preset.
inline constexpr EditorTheme editorThemes[] = {
    {"Dracula", nullptr,
     {0.74f, 0.58f, 0.98f, 1}, {0.55f, 0.76f, 1, 1},
     {0.39f, 0.85f, 0.65f, 1}, {1, 0.76f, 0.40f, 1}, {1, 0.52f, 0.58f, 1},
     {{1, 0.49f, 0.54f, 1}, {0.42f, 0.86f, 0.57f, 1}, {0.46f, 0.71f, 1, 1}},
     {0.06f, 0.05f, 0.10f, 1}},
    {"Dark", ImGui::StyleColorsDark,
     {0.38f, 0.70f, 1, 1}, {0.40f, 0.83f, 0.86f, 1},
     {0.35f, 0.82f, 0.55f, 1}, {1, 0.72f, 0.30f, 1}, {1, 0.49f, 0.44f, 1},
     {{1, 0.46f, 0.45f, 1}, {0.37f, 0.82f, 0.49f, 1}, {0.40f, 0.70f, 1, 1}},
     {0.03f, 0.06f, 0.09f, 1}},
    {"Light", ImGui::StyleColorsLight,
     {0.09f, 0.31f, 0.69f, 1}, {0.02f, 0.40f, 0.45f, 1},
     {0.02f, 0.40f, 0.25f, 1}, {0.56f, 0.29f, 0.01f, 1}, {0.70f, 0.12f, 0.20f, 1},
     {{0.72f, 0.13f, 0.21f, 1}, {0.03f, 0.42f, 0.22f, 1}, {0.10f, 0.33f, 0.73f, 1}},
     {1, 1, 1, 1}},
};

inline const EditorTheme& editorTheme() {
    // Native contexts borrow their PanelManager's theme. Standalone and web
    // hosts use the default preset without requiring a preferences service.
    const auto* theme = static_cast<const EditorTheme*>(ImGui::GetIO().UserData);
    return theme ? *theme : editorThemes[0];
}

} // namespace KE
