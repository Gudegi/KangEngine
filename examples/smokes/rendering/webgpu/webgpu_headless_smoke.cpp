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
