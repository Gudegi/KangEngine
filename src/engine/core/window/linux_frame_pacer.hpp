#pragma once

#include "display_timing.hpp"
#include "engine/graphics/backend/webgpu/webgpu_glfw_surface.hpp"
#include <GLFW/glfw3.h>
#include <algorithm>
#include <chrono>
#include <thread>

namespace KE {

// Pace WebGPU frame starts on X11. Dawn still owns FIFO presentation.
class LinuxFramePacer {
  public:
    enum class Tick { Ready, Pending, Unavailable };

    explicit LinuxFramePacer(GLFWwindow* window) : _window(window) {}

    Tick waitForTick() {
        // Perform synchronous X11 queries before waiting for the deadline.
        if (!Backend::isGlfwSurfaceVisible(_window)) {
            pause();
            return Tick::Unavailable;
        }

        // Follow monitor changes without querying XRandR on every frame.
        if (glfwGetTime() >= _nextMonitorCheck) {
            const double interval = displayInterval();
            if (interval != _interval)
                _nextStart = 0.0;
            _interval = interval;
            _nextMonitorCheck = glfwGetTime() + 1.0;
        }
        if (_interval == 0.0)
            return Tick::Unavailable;

        const double remaining = _nextStart - glfwGetTime();
        if (remaining > 0.0) {
            constexpr double pollInterval = 1.0 / 60.0;
            std::this_thread::sleep_for(std::chrono::duration<double>(
                std::min(remaining, pollInterval)));
            if (remaining > pollInterval)
                return Tick::Pending;
        }

        _nextStart =
            detail::nextDisplayStart(_nextStart, glfwGetTime(), _interval);
        return Tick::Ready;
    }

    void pause() {
        _nextStart = 0.0;
        _nextMonitorCheck = 0.0;
    }

  private:
    double displayInterval() const {
        int x, y, width, height;
        glfwGetWindowPos(_window, &x, &y);
        glfwGetWindowSize(_window, &width, &height);

        // A window spanning displays follows the one with the largest overlap.
        int count = 0;
        GLFWmonitor** monitors = glfwGetMonitors(&count);
        int largestArea = 0;
        int hz = 0;
        for (int i = 0; i < count; ++i) {
            const auto* mode = glfwGetVideoMode(monitors[i]);
            if (!mode)
                continue;
            int left, top;
            glfwGetMonitorPos(monitors[i], &left, &top);
            const int w =
                std::min(x + width, left + mode->width) - std::max(x, left);
            const int h =
                std::min(y + height, top + mode->height) - std::max(y, top);
            if (w > 0 && h > 0 && w * h > largestArea) {
                largestArea = w * h;
                hz = mode->refreshRate;
            }
        }
        return hz > 0 ? 1.0 / hz : 0.0;
    }

    GLFWwindow* _window;
    double _interval = 0.0;
    double _nextStart = 0.0;
    double _nextMonitorCheck = 0.0;
};

} // namespace KE
