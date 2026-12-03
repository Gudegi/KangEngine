#include "webgpu_glfw_surface.hpp"
#include <webgpu/webgpu_cpp.h>
#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_X11
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#include <stdexcept>

namespace KE::Backend {

bool isGlfwSurfaceVisible(GLFWwindow* window) {
    return glfwGetWindowAttrib(window, GLFW_VISIBLE) &&
           !glfwGetWindowAttrib(window, GLFW_ICONIFIED);
}

wgpu::Surface createGlfwSurface(const wgpu::Instance& instance,
                                GLFWwindow* window) {
    if (glfwGetPlatform() != GLFW_PLATFORM_X11)
        throw std::runtime_error(
            "WebGPU surface creation requires GLFW's X11 backend");
    wgpu::SurfaceSourceXlibWindow source;
    source.display = glfwGetX11Display();
    source.window = glfwGetX11Window(window);
    wgpu::SurfaceDescriptor desc;
    desc.nextInChain = &source;
    return instance.CreateSurface(&desc);
}

} // namespace KE::Backend
