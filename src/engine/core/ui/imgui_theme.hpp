#pragma once

#include "editor_theme.hpp"
#include "utils/asset_path.hpp"
#include <ImGuizmo.h>
#include <imgui_internal.h>
#include <IconsFontAwesome7.h>

namespace KE {

// GLFW uses logical coordinates on Retina. The web canvas already supplies
// framebuffer pixels, so only GLFW needs a separate rasterization density.
inline ImFont* addPanelFont(ImFontAtlas& atlas, const char* path, float size,
                            bool korean, float density = 1.0f, bool merge = false) {
    ImFontConfig config;
    config.MergeMode = merge;
    config.OversampleH = 2;
    config.OversampleV = 1;
    if (editorTheme().brand && !korean)
        config.RasterizerMultiply = 1.12f;
    // Keep scaled headings crisp at 1x without enlarging the Korean fallback atlas.
    config.RasterizerDensity = !korean && editorTheme().brand ? ImMax(2.f, density) : density;
    return atlas.AddFontFromFileTTF(
        path, size, &config, korean ? atlas.GetGlyphRangesKorean() : nullptr);
}

// Merge into the text font at its current pixel size. ImGui retains the
// glyph range until the host builds the atlas.
inline bool mergeFontAwesome(ImFontAtlas& atlas, const char* path,
                             float textSize, float density = 1.0f) {
    // Match the text's cap height while leaving room for the font's descenders.
    const float iconSize = textSize * (editorTheme().brand ? BrandStyle::icon / panelFontSize : 0.9f);
    ImFontConfig config;
    config.MergeMode = true;
    config.PixelSnapH = true;
    config.RasterizerDensity = density;
    config.GlyphMinAdvanceX = iconSize;
    static const ImWchar ranges[] = {ICON_MIN_FA, ICON_MAX_16_FA, 0};
    return atlas.AddFontFromFileTTF(path, iconSize, &config, ranges) != nullptr;
}

inline bool addPanelIcons(ImFontAtlas& atlas, EditorTheme& theme, const std::string& path,
                          float size, float density) {
    if (!mergeFontAwesome(atlas, path.c_str(), size, density))
        return false;
    if (theme.brand) {
        theme.medium = addPanelFont(atlas, getAssetPath("fonts/Roboto/Roboto-Medium.ttf").c_str(),
                                     size, false, density);
        theme.bold = addPanelFont(atlas, getAssetPath("fonts/Roboto/Roboto-Bold.ttf").c_str(),
                                   size, false, density);
    }
    return atlas.Build();
}

inline bool loadPanelFonts(ImFontAtlas& atlas, EditorTheme& theme, float size, float density) {
    theme.medium = theme.bold = nullptr;
    atlas.Clear();
    const auto korean = getAssetPath("fonts/godoFont/GodoM.ttf");
    // The first face supplies Latin. Merge only missing glyphs from Godo.
    const bool merge = theme.brand && addPanelFont(
        atlas, getAssetPath("fonts/Roboto/Roboto-Regular.ttf").c_str(), size, false, density);
    if (!addPanelFont(atlas, korean.c_str(), size, true, density, merge) && !merge)
        atlas.AddFontDefault();
    return addPanelIcons(atlas, theme, getAssetPath("fonts/IconFont/fa-solid-900.ttf"), size, density);
}

inline void applyGizmoColors(const EditorTheme& theme) {
    auto& gizmo = ImGuizmo::GetStyle();
    for (int i = 0; i < 3; ++i) {
        gizmo.Colors[ImGuizmo::DIRECTION_X + i] = theme.axes[i];
        auto& plane = gizmo.Colors[ImGuizmo::PLANE_X + i];
        const float alpha = plane.w;
        plane = theme.axes[i];
        plane.w = alpha;
    }
}

inline void applyBrandStyle(ImGuiStyle& style) {
    using namespace BrandStyle;
    constexpr auto shell = rgb(0x16171a);
    constexpr auto panel = rgb(0x18191c);
    constexpr auto field = rgb(0x24262b);
    constexpr auto border = rgb(0x2e3035);
    constexpr auto hover = rgb(0x313439);
    constexpr auto pressed = rgb(0x3a3e43);
    auto& c = style.Colors;
    c[ImGuiCol_Text] = rgb(0xced1d7);
    c[ImGuiCol_TextDisabled] = muted;
    c[ImGuiCol_WindowBg] = panel;
    c[ImGuiCol_MenuBarBg] = c[ImGuiCol_DockingEmptyBg] = shell;
    c[ImGuiCol_TitleBg] = c[ImGuiCol_TitleBgCollapsed] = shell;
    c[ImGuiCol_TitleBgActive] = shell;
    c[ImGuiCol_PopupBg] = rgb(0x1e2024);
    c[ImGuiCol_Border] = c[ImGuiCol_Separator] = border;
    c[ImGuiCol_SeparatorHovered] = c[ImGuiCol_SeparatorActive] = accent;
    c[ImGuiCol_FrameBg] = field;
    c[ImGuiCol_Button] = rgb(0x2a2d32);
    c[ImGuiCol_ButtonHovered] = c[ImGuiCol_FrameBgHovered] = hover;
    c[ImGuiCol_ButtonActive] = c[ImGuiCol_FrameBgActive] = pressed;
    c[ImGuiCol_Header] = field;
    c[ImGuiCol_HeaderHovered] = hover;
    c[ImGuiCol_HeaderActive] = pressed;
    c[ImGuiCol_Tab] = c[ImGuiCol_TabDimmed] = shell;
    c[ImGuiCol_TabHovered] = hover;
    c[ImGuiCol_TabSelected] = c[ImGuiCol_TabDimmedSelected] = shell;
    c[ImGuiCol_TabSelectedOverline] = c[ImGuiCol_TabDimmedSelectedOverline] = shell;
    c[ImGuiCol_CheckMark] = c[ImGuiCol_NavCursor] = c[ImGuiCol_TextLink] = accent;
    c[ImGuiCol_TextSelectedBg] = {accent.x, accent.y, accent.z, .3f};
    // Slider values are printed over the handle, even while dragging.
    c[ImGuiCol_SliderGrab] = rgb(0x38564d);
    c[ImGuiCol_SliderGrabActive] = rgb(0x3c5d52);
    c[ImGuiCol_ScrollbarBg] = rgb(0, 0);
    c[ImGuiCol_ScrollbarGrab] = pressed;
    c[ImGuiCol_ScrollbarGrabHovered] = rgb(0x51565d);
    c[ImGuiCol_ScrollbarGrabActive] = c[ImGuiCol_TextDisabled];
    c[ImGuiCol_TableHeaderBg] = field;
    c[ImGuiCol_TableRowBgAlt] = rgb(0xffffff, .018f);
    c[ImGuiCol_TableBorderStrong] = c[ImGuiCol_TableBorderLight] = border;
    c[ImGuiCol_ResizeGrip] = border;
    c[ImGuiCol_ResizeGripHovered] = c[ImGuiCol_ResizeGripActive] = accent;
    c[ImGuiCol_DockingPreview] = c[ImGuiCol_DragDropTarget] = accent;
    c[ImGuiCol_PlotHistogram] = c[ImGuiCol_PlotLinesHovered] = accent;
    c[ImGuiCol_PlotHistogramHovered] = strong;
    c[ImGuiCol_ModalWindowDimBg] = rgb(0x08090a, .65f);

    style.WindowPadding = {padding, padding};
    style.FramePadding = {gap, (controlHeight - panelFontSize) * .5f};
    style.ItemSpacing = {gap, rowGap};
    style.ItemInnerSpacing = {small, small};
    style.CellPadding = {small, small};
    style.IndentSpacing = icon;
    style.ScrollbarSize = gap;
    style.WindowRounding = style.PopupRounding = gap;
    style.FrameRounding = style.ChildRounding = radius;
    style.TabRounding = style.TabBarOverlineSize = style.TabBarBorderSize = 0;
    style.TabCloseButtonMinWidthSelected = style.TabCloseButtonMinWidthUnselected = 0;
    style.WindowMenuButtonPosition = ImGuiDir_Right;
    style.DockingSeparatorSize = 1;
    style.GrabRounding = style.ScrollbarRounding = radius;
}

// Adapted from
// https://github.com/ocornut/imgui/issues/707#issuecomment-1372640066
inline void applyDraculaTheme(ImGuiStyle& style) {
    auto& colors = style.Colors;
    colors[ImGuiCol_WindowBg] = ImVec4{0.1f, 0.1f, 0.13f, 1.0f};
    colors[ImGuiCol_MenuBarBg] = ImVec4{0.16f, 0.16f, 0.21f, 1.0f};

    // Border
    colors[ImGuiCol_Border] = ImVec4{0.44f, 0.37f, 0.61f, 0.29f};
    colors[ImGuiCol_BorderShadow] = ImVec4{0.0f, 0.0f, 0.0f, 0.24f};

    // Text
    colors[ImGuiCol_Text] = ImVec4{1.0f, 1.0f, 1.0f, 1.0f};
    colors[ImGuiCol_TextDisabled] = ImVec4{0.5f, 0.5f, 0.5f, 1.0f};

    // Headers
    colors[ImGuiCol_Header] = ImVec4{0.13f, 0.13f, 0.17f, 1.0f};
    colors[ImGuiCol_HeaderHovered] = ImVec4{0.19f, 0.2f, 0.25f, 1.0f};
    colors[ImGuiCol_HeaderActive] = ImVec4{0.16f, 0.16f, 0.21f, 1.0f};

    // Buttons
    colors[ImGuiCol_Button] = ImVec4{0.13f, 0.13f, 0.17f, 1.0f};
    colors[ImGuiCol_ButtonHovered] = ImVec4{0.19f, 0.2f, 0.25f, 1.0f};
    colors[ImGuiCol_ButtonActive] = ImVec4{0.16f, 0.16f, 0.21f, 1.0f};
    colors[ImGuiCol_CheckMark] = editorThemes[0].primary;

    // Popups
    colors[ImGuiCol_PopupBg] = ImVec4{0.1f, 0.1f, 0.13f, 0.92f};

    // Slider
    colors[ImGuiCol_SliderGrab] = ImVec4{0.44f, 0.37f, 0.61f, 0.54f};
    colors[ImGuiCol_SliderGrabActive] = ImVec4{0.74f, 0.58f, 0.98f, 0.54f};

    // Frame BG
    colors[ImGuiCol_FrameBg] = ImVec4{0.13f, 0.13f, 0.17f, 1.0f};
    colors[ImGuiCol_FrameBgHovered] = ImVec4{0.19f, 0.2f, 0.25f, 1.0f};
    colors[ImGuiCol_FrameBgActive] = ImVec4{0.16f, 0.16f, 0.21f, 1.0f};

    // Tabs
    colors[ImGuiCol_Tab] = ImVec4{0.16f, 0.16f, 0.21f, 1.0f};
    colors[ImGuiCol_TabHovered] = ImVec4{0.24f, 0.24f, 0.32f, 1.0f};
    colors[ImGuiCol_TabSelected] = ImVec4{0.26f, 0.24f, 0.36f, 1.0f};
    colors[ImGuiCol_TabSelectedOverline] = colors[ImGuiCol_CheckMark];
    colors[ImGuiCol_TabDimmed] = colors[ImGuiCol_Tab];
    colors[ImGuiCol_TabDimmedSelected] = ImVec4{0.21f, 0.20f, 0.29f, 1.0f};
    colors[ImGuiCol_TabDimmedSelectedOverline] = colors[ImGuiCol_SliderGrabActive];

    // Title
    colors[ImGuiCol_TitleBg] = ImVec4{0.16f, 0.16f, 0.21f, 1.0f};
    colors[ImGuiCol_TitleBgActive] = ImVec4{0.16f, 0.16f, 0.21f, 1.0f};
    colors[ImGuiCol_TitleBgCollapsed] = ImVec4{0.16f, 0.16f, 0.21f, 1.0f};

    // Scrollbar
    colors[ImGuiCol_ScrollbarBg] = ImVec4{0.1f, 0.1f, 0.13f, 1.0f};
    colors[ImGuiCol_ScrollbarGrab] = ImVec4{0.16f, 0.16f, 0.21f, 1.0f};
    colors[ImGuiCol_ScrollbarGrabHovered] = ImVec4{0.19f, 0.2f, 0.25f, 1.0f};
    colors[ImGuiCol_ScrollbarGrabActive] = ImVec4{0.24f, 0.24f, 0.32f, 1.0f};

    // Separator
    colors[ImGuiCol_Separator] = ImVec4{0.44f, 0.37f, 0.61f, 1.0f};
    colors[ImGuiCol_SeparatorHovered] = ImVec4{0.74f, 0.58f, 0.98f, 1.0f};
    colors[ImGuiCol_SeparatorActive] = ImVec4{0.84f, 0.58f, 1.0f, 1.0f};

    // Resize Grip
    colors[ImGuiCol_ResizeGrip] = ImVec4{0.44f, 0.37f, 0.61f, 0.29f};
    colors[ImGuiCol_ResizeGripHovered] = ImVec4{0.74f, 0.58f, 0.98f, 0.29f};
    colors[ImGuiCol_ResizeGripActive] = ImVec4{0.84f, 0.58f, 1.0f, 0.29f};

    // Docking
    colors[ImGuiCol_DockingPreview] = ImVec4{0.44f, 0.37f, 0.61f, 1.0f};

    style.TabRounding = 4;
    style.ScrollbarRounding = 9;
    style.WindowRounding = 7;
    style.GrabRounding = 3;
    style.FrameRounding = 3;
    style.PopupRounding = 4;
    style.ChildRounding = 4;
}

// Install once for the entire workspace, including menus and modal windows.
inline void applyWorkspaceStyle(ImGuiStyle& style) {
    auto& colors = style.Colors;
    const auto surface = colors[ImGuiCol_WindowBg];
    const auto text = colors[ImGuiCol_Text];
    const auto accent = editorTheme().primary;
    colors[ImGuiCol_CheckMark] = colors[ImGuiCol_NavCursor] = accent;
    colors[ImGuiCol_TabSelectedOverline] = colors[ImGuiCol_SliderGrabActive] = accent;
    colors[ImGuiCol_FrameBg] = ImLerp(surface, text, 0.09f);
    colors[ImGuiCol_FrameBgHovered] = ImLerp(surface, accent, 0.20f);
    colors[ImGuiCol_FrameBgActive] = ImLerp(surface, accent, 0.28f);
    colors[ImGuiCol_Header] = ImLerp(surface, accent, 0.14f);
    colors[ImGuiCol_HeaderHovered] = ImLerp(surface, accent, 0.30f);
    colors[ImGuiCol_HeaderActive] = ImLerp(surface, accent, 0.42f);
    colors[ImGuiCol_TabSelected] = ImLerp(surface, accent, 0.20f);
    colors[ImGuiCol_Button] = ImLerp(surface, text, 0.13f);
    colors[ImGuiCol_ButtonHovered] = colors[ImGuiCol_HeaderHovered];
    colors[ImGuiCol_ButtonActive] = colors[ImGuiCol_HeaderActive];
    colors[ImGuiCol_TextDisabled] = ImLerp(surface, text, 0.68f);
    colors[ImGuiCol_Separator] = ImLerp(surface, text, 0.28f);
    colors[ImGuiCol_SeparatorHovered] = colors[ImGuiCol_SeparatorActive] = accent;
    colors[ImGuiCol_ScrollbarGrab] = colors[ImGuiCol_Separator];
    colors[ImGuiCol_ScrollbarGrabHovered] = ImLerp(surface, text, 0.46f);
    colors[ImGuiCol_ScrollbarGrabActive] = accent;
}

} // namespace KE
