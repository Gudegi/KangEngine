#pragma once

#include <imgui.h>
#include <stdexcept>
#include <string_view>

namespace KE {

inline constexpr float panelFontSize = 14.0f;

// Logical pixels at the default text size. ImGui scales the style once per change.
namespace BrandStyle {
inline constexpr float small = 4, gap = 8, padding = 12, icon = 16;
inline constexpr float radius = 6, rowGap = 6, controlHeight = 28;
inline constexpr float compactHeight = 20, compactWidthEm = 17, compactHeightEm = 42;
inline constexpr float toolbarHeight = 34, tabHeight = 28, disclosureHeight = 30;
inline constexpr float detailRowHeight = 38, treeHeight = 28;
inline constexpr float toolWidth = 288, inspectorWidth = 328;
inline constexpr float timelineHeight = 184;
inline constexpr float labelScale = 16 / panelFontSize;
inline constexpr float hintScale = 13 / panelFontSize;

constexpr ImVec4 rgb(unsigned hex, float alpha = 1.f) {
    return {float(hex >> 16) / 255, float((hex >> 8) & 255) / 255,
            float(hex & 255) / 255, alpha};
}

inline constexpr auto strong = rgb(0xf4f5f7);
inline constexpr auto accent = rgb(0x9bc6b4);
inline constexpr auto lilac = rgb(0xc0ade9);
inline constexpr auto selected = rgb(0x263632);
inline constexpr auto activeTab = rgb(0x2a2c30);
inline constexpr auto muted = rgb(0xa5aab5);
inline constexpr auto floating = rgb(0x17191d, .94f);
} // namespace BrandStyle

// ImGui's effective font size already includes DPI and the user scale.
inline float panelScale() { return ImGui::GetFontSize() / panelFontSize; }

// ImGui owns the standard control colors. Only editor-specific roles live here.
struct EditorTheme {
    const char* name;
    void (*baseColors)(ImGuiStyle*);
    ImVec4 primary, selected, success, warning, danger;
    ImVec4 axes[3];
    ImVec4 onColor;
    bool brand = false;
    // Borrowed from the current context's atlas. The default face also
    // contains the merged icon and Korean glyphs.
    ImFont* medium = nullptr;
    ImFont* bold = nullptr;

    static constexpr float headingScale = 1.3f;
    static constexpr float sectionScale = 1.14f;
    static constexpr float titleScale = 1.45f;
    static constexpr float buttonHoverMix = 0.14f;
    static constexpr float buttonActiveMix = 0.27f;
    static constexpr ImU32 linkShadow = IM_COL32(0, 0, 0, 125);
    static constexpr ImU32 markerShadow = IM_COL32(0, 0, 0, 150);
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
        // Use contrasting colors for adjacent tracks.
        const ImVec4* colors[] = {&axes[2], &success, &danger, &primary, brand ? &axes[0] : &selected};
        return ImGui::GetColorU32(*colors[index % IM_ARRAYSIZE(colors)]);
    }

    // Color follows the motion across the list, playback inspector and timeline.
    const ImVec4& motionColor(size_t index) const {
        const ImVec4* colors[] = {&primary, &axes[2], &BrandStyle::lilac, &warning, &axes[0]};
        return *colors[index % IM_ARRAYSIZE(colors)];
    }
};

// Preferences persist the index. Append presets without reordering existing ones.
// Colored controls and axis labels share one contrasting foreground per preset.
inline constexpr int brandThemeIndex = 3;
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
    {"KE", nullptr, BrandStyle::accent, BrandStyle::accent,
     BrandStyle::rgb(0x8bd5a5), BrandStyle::rgb(0xf0c17e), BrandStyle::rgb(0xf58c8c),
     {BrandStyle::rgb(0xf18b91), BrandStyle::rgb(0x91cfa0), BrandStyle::rgb(0x89b5f5)},
     BrandStyle::rgb(0x12231e), true},
};

inline const EditorTheme& editorTheme() {
    // Hosts own their atlas handles. A bare ImGui context has no custom fonts.
    const auto* theme = static_cast<const EditorTheme*>(ImGui::GetIO().UserData);
    return theme ? *theme : editorThemes[0];
}

} // namespace KE
