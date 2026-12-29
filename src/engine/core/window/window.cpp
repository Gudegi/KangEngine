#include "window.hpp"
#include "engine/core/app/app.hpp"
#include "utils/asset_path.hpp"
#include <fmt/base.h>
#include <fstream>
#include <stb_image.h>
#include <stdexcept>

namespace KE {

Window::Window() {
    _width = 1920;
    _height = 1080;
    _logicalWidth = _width;
    _logicalHeight = _height;
}

Window::~Window() { close(); }

void Window::close() {
    if (!_window)
        return;
    glfwDestroyWindow(_window);
    _window = nullptr;
    _iconAttempted = false;
    glfwTerminate();
}

void Window::init(int width, int height, bool headless,
                  Backend::BackendType graphicsBackend) {
    if (_window && _graphicsBackend != graphicsBackend)
        throw std::logic_error(
            "close the window before changing graphics backend");
    _graphicsBackend = graphicsBackend;
    _width = width;
    _height = height;
    if (!_window)
        initGlfw();
    GLFWmonitor* monitor = glfwGetPrimaryMonitor();
    if (!monitor) {
        monitor = glfwGetPrimaryMonitor();
    }
    int windowWidth = _width;
    int windowHeight = _height;
#ifdef __APPLE__
    float xscale, yscale;
    glfwGetMonitorContentScale(monitor, &xscale, &yscale);
    if (xscale > 0.0f && yscale > 0.0f) {
        windowWidth = static_cast<int>(_width / xscale);
        windowHeight = static_cast<int>(_height / yscale);
    }
#endif
    if (!_window) {
        // Avoid asynchronous resizing from a temporary default window size.
        if (_startMaximized && !headless)
            glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);
        auto create = [&] {
            return glfwCreateWindow(windowWidth, windowHeight, "KangEngine", nullptr, nullptr);
        };
#ifndef __APPLE__
        // Some drivers expose exactly the requested version. Prefer compute
        // when available, retaining the 4.1 renderer on older systems.
        if (_graphicsBackend == Backend::BackendType::OpenGL) {
            glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
            _window = create();
            glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
            if (!_window)
                glfwGetError(nullptr);
        }
#endif
        if (!_window)
            _window = create();
        if (!_window) {
            glfwTerminate();
            throw std::runtime_error("Failed to create GLFW window");
        }
        if (_graphicsBackend == Backend::BackendType::OpenGL) {
            makeContextCurrent();
            initGlad();
        }
    } else {
        glfwSetWindowSize(_window, windowWidth, windowHeight);
    }
    if (headless)
        glfwHideWindow(_window);
    else {
        if (!_iconAttempted) {
            initIcon();
            _iconAttempted = true;
        }
#if defined(__linux__) || defined(__APPLE__)
        initDockIcon();
#endif
        glfwShowWindow(_window);
    }
    // Read back actual logical size (differ due to DPI scaling)
    glfwGetWindowSize(_window, &_logicalWidth, &_logicalHeight);
    glfwGetFramebufferSize(_window, &_width, &_height);
}

void Window::makeContextCurrent() {
    if (_window && _graphicsBackend == Backend::BackendType::OpenGL)
        glfwMakeContextCurrent(_window);
}

void Window::initGlfw() {
#ifdef __APPLE__
    // Prevent changing current directory
    glfwInitHint(GLFW_COCOA_CHDIR_RESOURCES, GLFW_FALSE);
#endif
    if (glfwInit() != GLFW_TRUE)
        throw std::runtime_error("Failed to initialize GLFW");
    std::ifstream mappingFile(getAssetPath("gamepad/gamecontrollerdb.txt"));
    if (mappingFile) {
        const std::string mappings{
            std::istreambuf_iterator<char>(mappingFile),
            std::istreambuf_iterator<char>()};
        if (!mappings.empty() &&
            glfwUpdateGamepadMappings(mappings.c_str()) != GLFW_TRUE) {
            fmt::println(stderr, "Failed to load gamepad mappings");
        }
    }
    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
#ifdef __linux__
    // Match the desktop entry for both native Wayland and X11 windows.
    glfwWindowHintString(GLFW_X11_CLASS_NAME, "KangEngine");
    glfwWindowHintString(GLFW_X11_INSTANCE_NAME, "KangEngine");
    glfwWindowHintString(GLFW_WAYLAND_APP_ID, "KangEngine");
#endif
    if (_graphicsBackend != Backend::BackendType::OpenGL) {
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        return;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif
}

void Window::initIcon() {
    // Cocoa and Wayland use application metadata instead of per-window icons.
    const int platform = glfwGetPlatform();
    if (platform != GLFW_PLATFORM_X11 && platform != GLFW_PLATFORM_WIN32)
        return;

    const std::string path = getAssetPath("branding/favicon-512.png");
    GLFWimage icon{};
    int channels = 0;
    // GLFW expects rows starting at the top left, unlike flipped textures.
    stbi_set_flip_vertically_on_load_thread(false);
    icon.pixels = stbi_load(path.c_str(), &icon.width, &icon.height, &channels,
                            STBI_rgb_alpha);
    if (!icon.pixels) {
        fmt::println(stderr, "Failed to load window icon: {}", path);
        return;
    }
    glfwSetWindowIcon(_window, 1, &icon);
    stbi_image_free(icon.pixels);
}

void Window::initGlad() {
    if (_window == nullptr)
        return;

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        close();
        throw std::runtime_error("Failed to initialize GLAD");
    }
}

} // namespace KE
