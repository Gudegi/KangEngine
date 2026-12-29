#ifndef _WINDOW_HPP_
#define _WINDOW_HPP_

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include "engine/graphics/backend/base/rhi_types.hpp"

namespace KE {

class Window

{

  private:
    int _width, _height;               // framebuffer pixels
    int _logicalWidth, _logicalHeight; // screen/logical pixels
    GLFWwindow* _window = nullptr;
    bool _iconAttempted = false;
    bool _startMaximized = false;
    Backend::BackendType _graphicsBackend = Backend::BackendType::OpenGL;
    void initGlfw();
    void initGlad();
    void initIcon();
#if defined(__linux__) || defined(__APPLE__)
    void initDockIcon();
#endif

  public:
    Window();
    ~Window();
    void close();
    // No-op for windows without a graphics context.
    void makeContextCurrent();
    void maximizeOnStart() { _startMaximized = true; }
    // Creates the window and graphics context on first initialization.
    void
    init(int width, int height, bool headless = false,
         Backend::BackendType graphicsBackend = Backend::BackendType::OpenGL);
    GLFWwindow* getGlfwWindow() const { return _window; }
    int getLogicalWidth() const { return _logicalWidth; }
    int getLogicalHeight() const { return _logicalHeight; }
};

} // namespace KE

#endif
