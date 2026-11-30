#include "engine/core/window/window.hpp"
#include "engine/graphics/backend/webgpu/webgpu_device.hpp"
#include "engine/graphics/backend/webgpu/webgpu_glfw_surface.hpp"
#include <iostream>
#include <stdexcept>

using namespace KE;
using namespace KE::Backend;

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void waitForVisibility(GLFWwindow* window, bool visible) {
    const double deadline = glfwGetTime() + 1.0;
    do {
        glfwPollEvents();
        if (isGlfwSurfaceVisible(window) == visible)
            return;
        glfwWaitEventsTimeout(0.05);
    } while (glfwGetTime() < deadline);
    throw std::runtime_error("window visibility did not settle");
}

void presentFrame(WebGPUDevice& device, GLFWwindow* window) {
    device.beginFrame();
    require(!device.currentSurfaceView(), "surface acquired at frame start");
    {
        auto target = device.createPresentationTarget(LoadOp::Clear,
                                                      {0.1f, 0.2f, 0.3f, 1});
        require(target != nullptr, "presentation target unavailable");
        auto* view = device.currentSurfaceView();
        require(device.acquireSurfaceView() == view,
                "surface acquired more than once per frame");
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        require(view->getTexture()->getWidth() == width &&
                    view->getTexture()->getHeight() == height,
                "surface extent does not match the framebuffer");
        auto encoder = device.createCommandEncoder();
        auto pass = encoder->beginRenderPass(target.get());
        pass->end();
        auto commands = encoder->finish();
        device.submit(*commands);
    }
    device.endFrame();
    require(!device.currentSurfaceView(), "surface retained after presentation");
    device.checkError();
    glfwWaitEventsTimeout(0.05);
}
} // namespace

int main() {
    try {
        // Keep this lifecycle check small and paced; it is not a benchmark.
        Window window;
        window.init(160, 120, true, BackendType::WebGPU);
        auto* handle = window.getGlfwWindow();
        WebGPUDevice device;
        device.initialize(handle);
        require(device.setVSync(true), "VSync was not enabled");

        device.beginFrame();
        require(!device.currentSurfaceView(), "offscreen frame acquired a surface");
        bool nestedRejected = false;
        try {
            device.beginFrame();
        } catch (const std::logic_error&) {
            nestedRejected = true;
        }
        require(nestedRejected, "nested frame accepted before surface acquisition");
        device.abortFrame();
        presentFrame(device, handle);

        glfwShowWindow(handle);
        waitForVisibility(handle, true);
        presentFrame(device, handle);
        glfwHideWindow(handle);
        waitForVisibility(handle, false);
        device.beginFrame();
        require(!device.createPresentationTarget(),
                "hidden window attempted surface acquisition");
        require(!device.acquireSurfaceView(), "hidden frame retried acquisition");
        device.endFrame();

        glfwShowWindow(handle);
        waitForVisibility(handle, true);
        device.beginFrame();
        require(device.acquireSurfaceView() != nullptr,
                "surface did not recover after showing the window");
        device.abortFrame();
        presentFrame(device, handle);
        glfwSetWindowSize(handle, 96, 72);
        glfwWaitEventsTimeout(0.05);
        glfwPollEvents();
        presentFrame(device, handle);
        std::cout << "PASS: deferred surface acquisition, hidden window, resize and abort recovery\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
