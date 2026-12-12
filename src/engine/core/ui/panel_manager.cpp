#include "panel_manager.hpp"
#include "imgui_rhi_renderer.hpp"
#include "imgui_theme.hpp"
#include <ImGuizmo.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <implot.h>

namespace KE {

PanelManager::PanelManager() {}

PanelManager::~PanelManager() { shutdown(); }

void PanelManager::shutdown() {
    _panels.clear();
    if (!_initialized)
        return;
    _renderer.reset();
    if (ImGui::GetIO().BackendPlatformUserData)
        ImGui_ImplGlfw_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    _initialized = false;
}

void PanelManager::init(GLFWwindow* window, Backend::GraphicsDevice* device) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    _initialized = true;
    ImGuiIO& io = ImGui::GetIO();
    (void)io;
    io.ConfigFlags |=
        ImGuiConfigFlags_NavEnableKeyboard; // Enable Keyboard Controls
    // io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;      // Enable
    // Gamepad Controls
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    applyDraculaTheme(ImGui::GetStyle());

    if (!device)
        throw std::invalid_argument("PanelManager requires a graphics device");
    if (window)
        ImGui_ImplGlfw_InitForOther(window, true);
    else
        io.IniFilename = nullptr;
    _renderer = std::make_unique<ImGuiRhiRenderer>(*device);
    if (window)
        scaleDPI(window);

    // Load default font
#ifdef __APPLE__
    // TODO: improve me.
    _fontSize = 13.0f;
#else
    _fontSize = 13.0f; //  * dpiScale;
#endif
    // loadFont("./assets/fonts/godoFont/GodoM.ttf", fontSize, true);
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
    float dpiScale = getDPIScale(window);

#ifdef __linux__
    ImGuiIO& io = ImGui::GetIO();
    ImGuiStyle& style = ImGui::GetStyle();
    style.ScaleAllSizes(dpiScale);
    io.FontGlobalScale = dpiScale;
#endif
}

bool PanelManager::loadFont(const std::string& fontPath, bool loadKorean) {
    return loadFont(fontPath, _fontSize, loadKorean);
}

bool PanelManager::loadFont(const std::string& fontPath, float fontSize,
                            bool loadKorean) {
    ImGuiIO& io = ImGui::GetIO();
    _renderer->invalidateFontAtlas();
    io.Fonts->Clear();

    ImFontConfig config;
    config.OversampleH = 2;
    config.OversampleV = 2;

    ImFont* font = nullptr;
    if (loadKorean) {
        font = io.Fonts->AddFontFromFileTTF(fontPath.c_str(), fontSize, &config,
                                            io.Fonts->GetGlyphRangesKorean());
    } else {
        font =
            io.Fonts->AddFontFromFileTTF(fontPath.c_str(), fontSize, &config);
    }

    if (!font) {
        std::cerr << "Failed to load font: " << fontPath
                  << ", using default font" << std::endl;
        io.Fonts->AddFontDefault();
        io.Fonts->Build();
        return false;
    }

    io.Fonts->Build();
    return true;
}

bool PanelManager::mergeIconFont(const std::string& fontPath) {
    ImGuiIO& io = ImGui::GetIO();
    if (!mergeFontAwesome(*io.Fonts, fontPath.c_str(), _fontSize)) {
        std::cerr << "Failed to load icon font: " << fontPath << std::endl;
        return false;
    }

    io.Fonts->Build();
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

    beginDockSpace(ImGui::GetIO().FontGlobalScale);
}

void PanelManager::postRender(Backend::RenderTarget* target) {
    ImGui::Render();
    _renderer->render(ImGui::GetDrawData(), target);
}

ImTextureID PanelManager::textureId(Backend::Texture* texture) {
    return _renderer->textureId(texture);
}

} // namespace KE
