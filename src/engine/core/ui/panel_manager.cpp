#include "panel_manager.hpp"
#include "imgui_rhi_renderer.hpp"
#include "imgui_theme.hpp"
#include "preferences.hpp"
#include "utils/asset_path.hpp"
#include <imgui_internal.h>
#include <ImGuizmo.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <implot.h>

namespace KE {

PanelManager::PanelManager() : _fontSize(panelFontSize) {}

PanelManager::~PanelManager() { shutdown(); }

void PanelManager::shutdown() {
#ifdef __APPLE__
    macEditor.reset();
#endif
    if (_initialized) {
        _renderer.reset();
        if (ImGui::GetIO().BackendPlatformUserData)
            ImGui_ImplGlfw_Shutdown();
        ImPlot::DestroyContext();
        // ImGui writes the last frame's settings while destroying the context.
        ImGui::DestroyContext();
        _initialized = false;
    }
    clearPanels();
}

#ifdef __APPLE__
void PanelManager::syncMacWindow(GLFWwindow* window, bool projectMenus) {
    if (!_theme.brand || !window)
        macEditor.reset();
    else if (!macEditor && glfwGetWindowAttrib(window, GLFW_VISIBLE))
        macEditor = std::make_unique<MacEditor>(window, projectMenus, *this);
}
#endif

void PanelManager::init(GLFWwindow* window, Backend::GraphicsDevice* device) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    _initialized = true;
    _workspaceIni = Preferences::settingsPath("layout.ini").u8string();
    ImGuiIO& io = ImGui::GetIO();
    io.UserData = &_theme;
    io.ConfigFlags |=
        ImGuiConfigFlags_NavEnableKeyboard; // Enable Keyboard Controls
    // io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;      // Enable
    // Gamepad Controls
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;

    if (!device)
        throw std::invalid_argument("PanelManager requires a graphics device");
    if (window)
        ImGui_ImplGlfw_InitForOther(window, true);
    else
        io.IniFilename = nullptr;
    _renderer = std::make_unique<ImGuiRhiRenderer>(*device);
    if (window)
        scaleDPI(window);
}

float PanelManager::getDPIScale(GLFWwindow* window) {
    float xScale, yScale;
    GLFWmonitor* monitor = glfwGetWindowMonitor(window);
    if (!monitor) {
        monitor = glfwGetPrimaryMonitor();
    }
    glfwGetMonitorContentScale(monitor, &xScale, &yScale);
    return (xScale + yScale) * 0.5f;
}

void PanelManager::scaleDPI(GLFWwindow* window) {
#ifdef __APPLE__
    int width, pixels;
    glfwGetWindowSize(window, &width, nullptr);
    glfwGetFramebufferSize(window, &pixels, nullptr);
    if (width > 0 && pixels > 0)
        _fontDensity = float(pixels) / width;
#elif defined(__linux__)
    // A hidden OpenGL context captures fixed-size images like windowless WebGPU.
    if (glfwGetWindowAttrib(window, GLFW_VISIBLE))
        _dpiScale = getDPIScale(window);
#endif
}

void PanelManager::applyAppearance(int theme, float scale, float fontSize) {
    if (theme < 0 || theme >= IM_ARRAYSIZE(editorThemes))
        throw std::out_of_range("Unknown editor theme");
    const bool fontChanged = _theme.brand != editorThemes[theme].brand;
    // A scale-only change keeps both the atlas and its weight variants.
    if (fontChanged || !_theme.brand)
        _theme = editorThemes[theme];

    // Rebuild from unscaled metrics so repeated changes do not compound.
    auto& style = ImGui::GetStyle();
    style = ImGuiStyle();
    if (_theme.brand) {
        applyBrandStyle(style);
    } else {
        applyDraculaTheme(style);
        if (_theme.baseColors)
            _theme.baseColors(&style);
        if (hasWorkspace())
            applyWorkspaceStyle(style);
    }

    applyGizmoColors(_theme);

    auto& io = ImGui::GetIO();
    io.FontGlobalScale = _dpiScale * scale;
    style.ScaleAllSizes(io.FontGlobalScale * (fontSize / panelFontSize));
    if (fontChanged || _fontSize != fontSize || io.Fonts->Fonts.empty()) {
        _fontSize = fontSize;
        _renderer->invalidateFontAtlas();
        if (!loadPanelFonts(*io.Fonts, _theme, fontSize, _fontDensity))
            std::cerr << "Failed to build the UI font atlas" << std::endl;
    }
}

bool PanelManager::loadFont(const std::string& fontPath, bool loadKorean) {
    return loadFont(fontPath, _fontSize, loadKorean);
}

bool PanelManager::loadFont(const std::string& fontPath, float fontSize,
                            bool loadKorean) {
    ImGuiIO& io = ImGui::GetIO();
    _renderer->invalidateFontAtlas();
    _theme.medium = _theme.bold = nullptr;
    io.Fonts->Clear();

    // Build once after merging icons. Text-only atlases build on first upload.
    ImFont* font = addPanelFont(*io.Fonts, fontPath.c_str(), fontSize,
                                loadKorean, _fontDensity);
    if (!font) {
        std::cerr << "Failed to load font: " << fontPath
                  << ", using default font" << std::endl;
        io.Fonts->AddFontDefault();
        return false;
    }

    return true;
}

bool PanelManager::mergeIconFont(const std::string& fontPath) {
    ImGuiIO& io = ImGui::GetIO();
    if (!addPanelIcons(*io.Fonts, _theme, fontPath, _fontSize, _fontDensity)) {
        std::cerr << "Failed to load icon font: " << fontPath << std::endl;
        return false;
    }
    _renderer->invalidateFontAtlas();
    return true;
}

void PanelManager::preRender(int width, int height, float deltaTime) {
    _renderer->newFrame();
    if (ImGui::GetIO().BackendPlatformUserData) {
        ImGui_ImplGlfw_NewFrame();
    } else {
        auto& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(float(width), float(height));
        io.DisplayFramebufferScale = ImVec2(1, 1);
        io.DeltaTime = deltaTime > 0 ? deltaTime : 1.0f / 60.0f;
    }
    ImGui::NewFrame();
    ImGuizmo::BeginFrame();

    beginDockSpace(panelScale());
}

void PanelManager::postRender(Backend::RenderTarget* target) {
    // All panels share this context. Keep drag previews even with hints off.
    if (!showTooltips) {
        auto& context = *ImGui::GetCurrentContext();
        if (!context.DragDropActive) {
            for (auto* window : context.Windows)
                if (window->Flags & ImGuiWindowFlags_Tooltip)
                    window->Hidden = true;
        }
    }
    ImGui::Render();
    _renderer->render(ImGui::GetDrawData(), target);
}

ImTextureID PanelManager::textureId(Backend::Texture* texture) {
    return _renderer->textureId(texture);
}

} // namespace KE
