#include "engine/core/app/app.hpp"
#include "engine/scene/render/render_scene_data.hpp"
#include <stb_image_write.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

using namespace KE;
namespace {
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
struct Fixture {
    std::filesystem::path directory =
        std::filesystem::temp_directory_path() /
        ("kang_skybox_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));
    std::vector<std::string> faces;
    Fixture() {
        std::filesystem::create_directory(directory);
        constexpr int side = 16;
        std::vector<uint8_t> horizontal(side * 4 * side * 3 * 4),
            vertical(side * 3 * side * 4 * 4);
        for (int face = 0; face < 6; ++face) {
            std::vector<uint8_t> pixels(side * side * 4);
            for (int y = 0; y < side; ++y)
                for (int x = 0; x < side; ++x) {
                    const int offset = (y * side + x) * 4;
                    pixels[offset] = 30 + face * 30;
                    pixels[offset + 1] = 20 + x * 12;
                    pixels[offset + 2] = 10 + y * 13;
                    pixels[offset + 3] = 255;
                }
            const auto path = directory / (std::to_string(face) + ".png");
            require(stbi_write_png(path.string().c_str(), side, side, 4,
                                   pixels.data(), side * 4),
                    "face write failed");
            faces.push_back(path.string());
            for (bool crossHorizontal : {true, false}) {
                const int columns[] = {2, 0, 1, 1, 1, crossHorizontal ? 3 : 1};
                const int rows[] = {1, 1, 0, 2, 1, crossHorizontal ? 1 : 3};
                auto& cross = crossHorizontal ? horizontal : vertical;
                const int width = side * (crossHorizontal ? 4 : 3);
                for (int y = 0; y < side; ++y)
                    std::copy_n(pixels.data() + y * side * 4, side * 4,
                                cross.data() +
                                    ((rows[face] * side + y) * width +
                                     columns[face] * side) *
                                        4);
            }
        }
        require(stbi_write_png((directory / "horizontal.png").string().c_str(),
                               side * 4, side * 3, 4, horizontal.data(),
                               side * 16),
                "cross write failed");
        require(stbi_write_png((directory / "vertical.png").string().c_str(),
                               side * 3, side * 4, 4, vertical.data(),
                               side * 12),
                "cross write failed");
    }
    ~Fixture() {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
};
std::vector<RenderImage> render(Backend::BackendType backend,
                                const Fixture& fixture) {
    App app;
    app.initialize(64, 64, true, UpAxis::Y, backend, Scene::BackendType::Native,
                   true);
    auto& renderer = app.getRenderer();
    renderer.settings().gamma = 1;
    renderer.settings().toneMapMode = ToneMapMode::None;
    renderer.settings().bloom.enabled = false;
    app.getRasterizer()->setShadowDistance(0);
    app.getCamera().setCameraPos({0, 0, 0});
    std::vector<RenderImage> images;
    for (const auto axis : {UpAxis::Y, UpAxis::Z}) {
        for (int layout = 0; layout < 3; ++layout) {
            if (layout == 0)
                app.getRasterizer()->setSkybox(fixture.faces, axis);
            else
                app.getRasterizer()->setSkybox(
                    (fixture.directory /
                     (layout == 1 ? "horizontal.png" : "vertical.png"))
                        .string(),
                    axis);
            if (layout == 0) {
                std::vector<Scene::RenderCameraSource> cameras(2);
                cameras[1].world[0].x = cameras[1].world[2].z = -1.f;
                std::vector<uint8_t> rgb(2 * 64 * 64 * 3);
                auto capture = [&](bool tiled) {
                    renderer.renderViews(nullptr, {cameras, 64, 64, axis, rgb.data(), rgb.size(),
                                                   {}, false, false, {}, {}, tiled});
                };
                capture(false);
                const auto reference = rgb;
                capture(true);
                for (size_t i = 0; i < rgb.size(); ++i)
                    require(std::abs(int(rgb[i]) - reference[i]) <= 1,
                            "skybox tile used the wrong orientation or viewport");
            }
            const glm::vec3 directions[] = {{1, 0, 0},       {-1, 0, 0},
                                            {.02f, 1, .02f}, {.02f, -1, .02f},
                                            {0, 0, 1},       {0, 0, -1}};
            for (int face = 0; face < 6; ++face) {
                app.getCamera().setTargetPos(directions[face]);
                app.processEvents();
                app.drawFrame();
                app.checkError();
                auto image = renderer.readImage(true);
                if (axis == UpAxis::Y) {
                    const auto center =
                        (size_t(image.height / 2) * image.width +
                         image.width / 2) *
                        3;
                    require(std::abs(int(image.pixels[center]) -
                                     (30 + face * 30)) <= 1,
                            "skybox face order/color is wrong");
                }
                if (layout > 0) {
                    const auto& separate =
                        images[images.size() - size_t(layout * 6)];
                    require(
                        separate.pixels == image.pixels,
                        "cross face orientation differs from separate faces");
                }
                images.push_back(std::move(image));
            }
        }
    }
    app.close();
    return images;
}
} // namespace
int main() {
    try {
        Fixture fixture;
        const auto gl = render(Backend::BackendType::OpenGL, fixture);
        const auto gpu = render(Backend::BackendType::WebGPU, fixture);
        for (size_t i = 0; i < gl.size(); ++i) {
            double sum = 0;
            for (size_t p = 0; p < gl[i].pixels.size(); ++p)
                sum += std::abs(int(gl[i].pixels[p]) - int(gpu[i].pixels[p]));
            require(sum / gl[i].pixels.size() < 1,
                    "WebGPU skybox orientation differs from OpenGL");
        }
        std::cout << "PASS: six cubemap faces, horizontal/vertical crosses, "
                     "Y/Z up and GL/WebGPU orientation\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
