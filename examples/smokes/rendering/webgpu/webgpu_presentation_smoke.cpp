#include "engine/core/window/window.hpp"
#include "engine/core/app/app.hpp"
#include "engine/core/window/display_timing.hpp"
#ifdef __APPLE__
#include "engine/core/window/mac_display_link.hpp"
#endif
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

void waitForIconified(GLFWwindow* window, bool iconified) {
    const double deadline = glfwGetTime() + 3.0;
    do {
        glfwPollEvents();
        if (bool(glfwGetWindowAttrib(window, GLFW_ICONIFIED)) == iconified)
            return;
        glfwWaitEventsTimeout(0.05);
    } while (glfwGetTime() < deadline);
    throw std::runtime_error(iconified ? "window did not minimize"
                                       : "window did not restore");
}

using KE::detail::nextDisplayStart;
constexpr double period = 1.0 / 120.0;
constexpr double firstTarget = 10.0;
constexpr double nextTarget = firstTarget + period;

#ifdef __APPLE__
// A 120 Hz callback can be timely when delivered and slightly late when consumed.
using KE::detail::canConsumeDisplayTarget;
static_assert(canConsumeDisplayTarget(firstTarget, 0.0, firstTarget - 0.00008, 0.0));
static_assert(canConsumeDisplayTarget(nextTarget, firstTarget, nextTarget + 0.00039, nextTarget));
static_assert(!canConsumeDisplayTarget(nextTarget, nextTarget, nextTarget + 0.00039, nextTarget));
static_assert(!canConsumeDisplayTarget(firstTarget, 0.0, nextTarget, 0.0));
static_assert(!canConsumeDisplayTarget(nextTarget, firstTarget, firstTarget, nextTarget));
static_assert(canConsumeDisplayTarget(nextTarget, firstTarget, nextTarget - 0.0005, nextTarget));
#endif

// A slight delay preserves phase, a missed frame resets it, and a display
// without an interval still needs an actual tick for every frame.
static_assert(nextDisplayStart(0.0, firstTarget, period) == nextTarget);
static_assert(nextDisplayStart(firstTarget, firstTarget + 0.001, period) == nextTarget);
static_assert(nextDisplayStart(firstTarget, nextTarget, period) == nextTarget + period);
static_assert(nextDisplayStart(firstTarget, firstTarget, 0.0) == 0.0);
static_assert(nextDisplayStart(0.0, firstTarget, 1.0 / 60.0) == firstTarget + 1.0 / 60.0);

class PacingApp final : public App {
    void postRender() override {
        // Each transition takes effect on the next frame in the same App loop.
        switch (_frameIndex) {
        case 11:
            setVSync(false);
            break;
        case 15:
            setVSync(true);
            setRenderHz(60.0f);
            break;
        case 19:
            setRenderHz(0.0f);
            glfwHideWindow(getWindow());
            waitForVisibility(getWindow(), false);
            break;
        case 23:
            glfwShowWindow(getWindow());
            waitForVisibility(getWindow(), true);
            break;
        case 35:
            requestClose();
            break;
        }
    }
};

void checkAppDisplayPacing() {
    PacingApp app;
    app.initialize(160, 120, true, UpAxis::Y, BackendType::WebGPU);
    waitForVisibility(app.getWindow(), true);
    app.getRenderer().setProfilerEnabled(true);
    app.start(false);

    const auto history = app.getRenderer().frameProfileHistory();
    require(history.size() == 36, "paced App did not reach its close request");
    bool pacedBefore = false;
    bool pacedAfter = false;
    for (const auto& frame : history) {
        const bool paced = frame->metadata.count("frame_pacing") != 0;
        if (frame->frameIndex <= 11)
            pacedBefore |= paced;
        else if (frame->frameIndex <= 23)
            require(!paced, "display pacing overrode a fallback frame");
        else
            pacedAfter |= paced;
    }
    require(pacedBefore && pacedAfter,
            "App did not pace visible VSync frames before and after restore");
    app.close();
}
} // namespace

int main() {
    try {
        // Keep this lifecycle check small and paced; it is not a benchmark.
        Window window;
        window.init(160, 120, false, BackendType::WebGPU);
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
        for (int i = 0; i < 3; ++i) {
            std::cout << "Checking minimize/restore cycle " << i + 1
                      << std::endl;
            glfwIconifyWindow(handle);
            waitForIconified(handle, true);
            device.beginFrame();
            require(!device.createPresentationTarget(),
                    "minimized window attempted surface acquisition");
            require(!device.acquireSurfaceView(),
                    "minimized frame retried acquisition");
            device.endFrame();

            // Let the desktop's minimize transition finish before restoring.
            const double restoreAt = glfwGetTime() + 0.5;
            while (glfwGetTime() < restoreAt)
                glfwWaitEventsTimeout(0.05);
            glfwRestoreWindow(handle);
            glfwFocusWindow(handle);
            waitForIconified(handle, false);
            waitForVisibility(handle, true);
            presentFrame(device, handle);
        }
        device.shutdown();
        window.close();
#ifdef __APPLE__
        if (__builtin_available(macOS 14.0, *))
            checkAppDisplayPacing();
#else
        checkAppDisplayPacing();
#endif
        std::cout << "PASS: deferred surface acquisition, hide/show, "
                     "minimize/restore, resize and abort recovery\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
