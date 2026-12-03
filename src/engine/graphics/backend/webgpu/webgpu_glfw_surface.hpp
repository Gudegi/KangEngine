#pragma once

struct GLFWwindow;

namespace wgpu {
class Instance;
class Surface;
} // namespace wgpu

namespace KE::Backend {
wgpu::Surface createGlfwSurface(const wgpu::Instance& instance,
                                GLFWwindow* window);
// Includes occlusion by other windows on macOS; Linux checks hidden/minimized.
bool isGlfwSurfaceVisible(GLFWwindow* window);
} // namespace KE::Backend
