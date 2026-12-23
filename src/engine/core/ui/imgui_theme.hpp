#pragma once

#include "editor_theme.hpp"
#include <imgui_internal.h>
#include <IconsFontAwesome7.h>

namespace KE {

// GLFW uses logical coordinates on Retina. The web canvas already supplies
// framebuffer pixels, so only GLFW needs a separate rasterization density.
inline ImFont* addPanelFont(ImFontAtlas& atlas, const char* path, float size,
                            bool korean, float density = 1.0f) {
    ImFontConfig config;
    config.OversampleH = 2;
    config.OversampleV = 1;
    config.RasterizerDensity = density;
    return atlas.AddFontFromFileTTF(
        path, size, &config, korean ? atlas.GetGlyphRangesKorean() : nullptr);
}

// Merge into the text font at its current pixel size. ImGui retains the
// glyph range until the host builds the atlas.
inline bool mergeFontAwesome(ImFontAtlas& atlas, const char* path,
                             float textSize, float density = 1.0f) {
    // Match the text's cap height while leaving room for the font's descenders.
    const float iconSize = textSize * 0.9f;
    ImFontConfig config;
    config.MergeMode = true;
    config.PixelSnapH = true;
    config.RasterizerDensity = density;
    config.GlyphMinAdvanceX = iconSize;
    static const ImWchar ranges[] = {ICON_MIN_FA, ICON_MAX_16_FA, 0};
    return atlas.AddFontFromFileTTF(path, iconSize, &config, ranges) != nullptr;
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
