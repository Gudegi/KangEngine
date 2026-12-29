///
/// Author Kyungwon Kang, 2024/11
///

#ifndef _PANEL_MANAGER_HPP_
#define _PANEL_MANAGER_HPP_

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "editor_theme.hpp"
#include "panel_layout.hpp"
#ifdef __APPLE__
#include "engine/core/window/mac_editor.hpp"
#endif
#include "engine/graphics/backend/base/graphics_device.hpp"

namespace KE {
class ImGuiRhiRenderer;

class PanelManager : public PanelLayout {
  private:
    EditorTheme _theme = editorThemes[brandThemeIndex];
    float _fontSize;
    float _fontDensity = 1.0f;
    float _dpiScale = 1.0f;
    bool _initialized = false;
    std::unique_ptr<ImGuiRhiRenderer> _renderer;

    ///
    /// @brief Scale imgui contents correspondings to glfw monitor size.
    ///
    void scaleDPI(GLFWwindow* window);

    ///
    /// @brief Get DPI scale factor from window
    ///
    float getDPIScale(GLFWwindow* window);

  public:
    ///
    /// @brief Construct the manager that initializes imgui, scales, and, sets
    /// theme.
    ///
    PanelManager();

    ///
    /// @brief Destruct panel manager
    /// @todo check it is ok that when you terminate imgui.
    ///
    ~PanelManager();

    void init(GLFWwindow* window, Backend::GraphicsDevice* device);
    // Register a borrowed texture for the current UI frame only.
    ImTextureID textureId(Backend::Texture* texture);
    void shutdown();
    void applyAppearance(int theme, float scale, float fontSize);
#ifdef __APPLE__
    void syncMacWindow(GLFWwindow* window, bool projectMenus);
    std::unique_ptr<MacEditor> macEditor;
#endif
    bool showTooltips = true;

    int defaultFontSize(int theme) const {
        return hasWorkspace() && !editorThemes[theme].brand ? 16 : int(panelFontSize);
    }
    float getFontSize() const { return _fontSize; }

    void setFontSize(float fontSize) { _fontSize = fontSize; }

    ///
    /// @brief prepare new frames. This should be called on top of main render
    /// loop.
    ///
    void preRender(int width = 0, int height = 0, float deltaTime = 1.0f / 60.0f);

    ///
    /// @brief finalize imgui's render function. This should be called on bottom
    /// of main render loop.
    ///
    void postRender(Backend::RenderTarget* target = nullptr);

    ///
    /// @brief Load a font from file path with specified size.
    /// @param fontPath Path to the font file (TTF format)
    /// @param fontSize Font size in pixels
    /// @param loadKorean Whether to load Korean glyph ranges (default: true)
    /// @return true if font loaded successfully, false otherwise
    ///
    bool loadFont(const std::string& fontPath, float fontSize,
                  bool loadKorean = true);
    bool loadFont(const std::string& fontPath, bool loadKorean = true);
    bool mergeIconFont(const std::string& fontPath);
};

} // namespace KE

#endif
