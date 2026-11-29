#pragma once

struct GLFWwindow;

namespace wgpu {
class Instance;
class Surface;
} // namespace wgpu

namespace KE::Backend {
wgpu::Surface createGlfwSurface(const wgpu::Instance& instance,
                                GLFWwindow* window);
} // namespace KE::Backend
