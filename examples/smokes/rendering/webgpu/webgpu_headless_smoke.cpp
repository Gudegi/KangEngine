#include "engine/core/app/app.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace KE;

namespace {
int glfwErrors = 0;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class HeadlessApp : public App {
  public:
    bool rejectFrame = false;
    void postRender() override {
        if (rejectFrame)
            throw std::runtime_error("Rejected headless frame");
    }
};

RenderImageCapture waitForImage(Renderer& renderer) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        if (auto result = renderer.pollImage())
            return std::move(*result);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("Asynchronous image did not complete");
}

void checkAsyncCapture(App& app) {
    auto& renderer = app.getRenderer();
    require(renderer.capabilities().asyncImageReadback,
            "WebGPU did not report asynchronous capture support");
    require(!renderer.pollImage(), "empty capture queue returned an image");
    const auto expected = renderer.readImage(true);
    const auto first = renderer.requestImage();
    require(first && renderer.requestImage() && renderer.requestImage(),
            "capture queue rejected its first three requests");
    require(!renderer.requestImage(), "capture queue did not enforce capacity");

    // Submitted copies must survive replacement of the source framebuffer.
    app.resizeHeadless(37, 23);
    for (uint64_t offset = 0; offset < 3; ++offset) {
        auto capture = waitForImage(renderer);
        require(capture.requestId == *first + offset &&
                    capture.image.width == expected.width &&
                    capture.image.height == expected.height &&
                    capture.image.pixels == expected.pixels,
                "pending image changed after source resize");
    }
    app.drawFrame();
    const auto resized = renderer.readImage(true);
    require(resized.width == 37 && resized.height == 23,
            "resized frame dimensions are incorrect");
    const auto next = renderer.requestImage();
    auto capture = waitForImage(renderer);
    require(next && capture.requestId == *next &&
                capture.image.pixels == resized.pixels,
            "capture slot reuse failed after resize");

    bool rejected = false;
    std::thread wrongThread([&] {
        try {
            renderer.pollImage();
        } catch (const std::runtime_error&) {
            rejected = true;
        }
    });
    wrongThread.join();
    require(rejected, "capture accepted a non-owner thread");
    app.resizeHeadless(64, 48);
    app.drawFrame();
}
} // namespace

int main() {
    try {
        // No glfwInit: catch accidental window-system calls, including timers.
        glfwSetErrorCallback([](int, const char*) { ++glfwErrors; });
        for (int session = 0; session < 2; ++session) {
            HeadlessApp app;
            app.initialize(64, 48, true, UpAxis::Y,
                           Backend::BackendType::WebGPU,
                           Scene::BackendType::Native, true);
            require(app.getWindow() == nullptr, "headless App created a window");
            require(ImGui::GetCurrentContext() == nullptr,
                    "headless App initialized ImGui");
            app.setVSync(true);
            require(!app.getVSync(), "headless App reported active VSync");
            auto& settings = app.getRenderer().settings();
            settings.gamma = 1;
            settings.toneMapMode = ToneMapMode::None;
            settings.background.backgroundColor = {0, 1, 0, 1};
            app.processEvents();
            app.updateAndDraw();
            auto image = app.getRenderer().readImage(true);
            require(image.width == 64 && image.height == 48 &&
                        image.pixels[1] == 255,
                    "headless render output is incorrect");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            settings.background.backgroundColor = {0, 0, 1, 1};
            app.updateAndDraw();
            require(app.getDeltaTime() > 0, "headless frame timer did not advance");
            image = app.getRenderer().readImage(true);
            require(image.pixels[1] == 0 && image.pixels[2] == 255,
                    "headless frame did not update");

            app.rejectFrame = true;
            bool rejected = false;
            try {
                app.drawFrame();
            } catch (const std::runtime_error& error) {
                rejected = std::string(error.what()) == "Rejected headless frame";
            }
            require(rejected, "callback failure was not propagated");
            app.rejectFrame = false;
            app.drawFrame();
            app.checkError();
            checkAsyncCapture(app);
            // Closing with an outstanding map must not leave a dangling callback.
            require(app.getRenderer().requestImage().has_value(),
                    "capture before close was rejected");
            app.requestClose();
            require(app.shouldClose(), "headless close request was ignored");
            app.close();
            app.close();
        }
        require(glfwErrors == 0, "headless path called uninitialized GLFW");
        glfwSetErrorCallback(nullptr);
        std::cout << "PASS: windowless WebGPU rendering, timer, capture, retry and close\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
