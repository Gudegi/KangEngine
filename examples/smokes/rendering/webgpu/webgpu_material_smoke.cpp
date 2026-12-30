#include "engine/core/app/app.hpp"
#include "engine/graphics/material/material.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/native/prim.hpp"
#include <stb_image_write.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

using namespace KE;

namespace {
struct Fixture {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("kang_webgpu_material_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".png");
    std::filesystem::path scalarPath = path.string() + ".scalar.png";
    std::filesystem::path checkerPath = path.string() + ".checker.png";
    std::filesystem::path oddPath = path.string() + ".odd.png";
    Fixture() {
        // Asymmetric rows detect texture orientation and sRGB conversion
        // errors.
        const unsigned char pixels[] = {180, 60, 30,  255, 30,  190, 70, 255,
                                        40,  60, 200, 0,   160, 100, 40, 0};
        if (!stbi_write_png(path.string().c_str(), 2, 2, 4, pixels, 8))
            throw std::runtime_error("Could not write texture fixture");
        const unsigned char scalar[] = {80, 100, 120, 140, 160, 180, 200, 220};
        if (!stbi_write_png(scalarPath.string().c_str(), 4, 2, 1, scalar, 4))
            throw std::runtime_error("Could not write scalar texture fixture");
        std::vector<unsigned char> checker(128 * 64 * 3);
        for (size_t y = 0; y < 64; ++y)
            for (size_t x = 0; x < 128; ++x)
                for (size_t c = 0; c < 3; ++c)
                    checker[(y * 128 + x) * 3 + c] = (x + y) % 2 ? 192 : 64;
        if (!stbi_write_png(checkerPath.string().c_str(), 128, 64, 3,
                            checker.data(), 128 * 3))
            throw std::runtime_error("Could not write mipmap fixture");
        std::vector<unsigned char> odd(127 * 63, 100);
        if (!stbi_write_png(oddPath.string().c_str(), 127, 63, 1, odd.data(),
                            127))
            throw std::runtime_error("Could not write odd mipmap fixture");
    }
    ~Fixture() {
        std::error_code error;
        std::filesystem::remove(path, error);
        std::filesystem::remove(scalarPath, error);
        std::filesystem::remove(checkerPath, error);
        std::filesystem::remove(oddPath, error);
    }
};

using Samples = std::vector<std::vector<int>>;

std::vector<int> sample(App& app) {
    app.processEvents();
    app.drawFrame();
    app.checkError();
    const auto image = app.getRenderer().readImage(true);
    std::vector<int> values;
    // Sample the face interior, away from rasterization/MSAA edge differences.
    for (int y = -3; y <= 3; ++y)
        for (int x = -3; x <= 3; ++x)
            for (int c = 0; c < 3; ++c)
                values.push_back(
                    image.pixels[(size_t(image.height / 2 +
                                         y * image.height / 50) *
                                      image.width +
                                  image.width / 2 + x * image.width / 50) *
                                     3 +
                                 c]);
    return values;
}

Samples render(Backend::BackendType backend, const Fixture& fixture) {
    App app;
    app.initialize(160, 160, true, UpAxis::Y, backend,
                   Scene::BackendType::Native, true);
    app.getCamera().setCameraPos({0, 0, 4});
    app.getCamera().setTargetPos({0, 0, 0});
    auto& renderer = app.getRenderer();
    auto& settings = renderer.settings();
    settings.gamma = 1;
    settings.toneMapMode = ToneMapMode::None;
    settings.bloom.enabled = false;
    settings.background.backgroundColor = {0, 0, 0, 1};
    app.getRasterizer()->setShadowDistance(0);

    auto* sun = app.getScene()->getPrimAtPath("/lights/default_directional");
    DirectionalLight light;
    light.direction = {0.3f, -0.2f, -1};
    light.intensity = 0.6f;
    light.ambient = {0.15f, 0.15f, 0.15f};
    sun->setDirectionalLight(light);
    Scene::PointLight point;
    point.position = {1, 1, 2};
    point.color = {1, 0.4f, 0.2f};
    point.intensity = 2;
    app.getScene()
        ->definePrim("/point", Scene::PrimType::Light)
        ->setPointLight(point);
    Scene::SpotLight spot;
    spot.position = {-0.5f, 0, 2};
    spot.color = {0.3f, 0.5f, 1};
    spot.intensity = 2;
    app.getScene()
        ->definePrim("/spot", Scene::PrimType::Light)
        ->setSpotLight(spot);

    auto* linear = app.loadTexture(fixture.path.string(), true, false);
    auto* srgb = app.loadTexture(fixture.path.string(), true, true);
    auto* scalar = app.loadTexture(fixture.scalarPath.string(), true, false);
    auto mesh =
        std::make_shared<Scene::MeshData>(Scene::Prim::createCubeData(1));
    mesh->colors.assign(mesh->vertices.size(), {0.9f, 0.8f, 1.0f});
    const auto meshId =
        app.getSceneResourceManager().registerMesh("cube", mesh);
    auto* prim = app.getScene()->definePrim("/cube", Scene::PrimType::Mesh);
    prim->setMeshData(mesh);
    prim->getMeshComponent()->setResourceHandle(meshId);
    prim->setDisplayColorAlpha({0.8f, 0.7f, 0.6f, 1});

    Samples output;
    auto* rectPrim =
        app.getScene()->definePrim("/rect", Scene::PrimType::Light);
    rectPrim->setLocalTranslation({0, .5f, 2});
    for (int variant = 0; variant < 13; ++variant) {
        Scene::RectLight rect;
        rect.intensity = variant >= 9 ? 4 : 0;
        rect.width = 2;
        rect.height = 1;
        rect.diffuse = variant == 10 ? 0 : 1;
        rect.specular = variant == 11 ? 0 : 1;
        rectPrim->setRectLight(rect);
        if (variant == 12)
            rectPrim->setLocalRotation(
                glm::angleAxis(glm::pi<float>(), glm::vec3(0, 1, 0)));
        std::unique_ptr<Material> material;
        if (variant < 3 || variant == 8) {
            auto color = std::make_unique<ColorMaterial>(
                variant == 8   ? ColorStyle::DebugChecker
                : variant == 0 ? ColorStyle::Untextured
                : variant == 1 ? ColorStyle::Textured
                               : ColorStyle::Unlit);
            color->baseColorTexture = linear;
            material = std::move(color);
        } else if (variant == 3) {
            auto phong = std::make_unique<PhongMaterial>();
            phong->diffuseMap = srgb;
            phong->specularMap = linear;
            material = std::move(phong);
        } else {
            auto pbr = std::make_unique<PBRMaterial>();
            pbr->baseColorTexture = variant == 7 ? scalar : srgb;
            pbr->metallic = 0.3f;
            pbr->roughness = 0.7f;
            if (variant == 5) {
                pbr->normalTexture = linear;
                pbr->ormTexture = linear;
                pbr->emissiveColor = {0.2f, 0.1f, 0.3f};
                pbr->emissiveStrength = 0.4f;
                pbr->emissiveTexture = srgb;
            }
            material = std::move(pbr);
        }
        auto* owned = app.rememberMaterial(std::move(material));
        const auto handle = app.addRenderable(owned, prim);
        if (variant == 6)
            app.setRenderableAlphaMode(handle, AlphaMode::Mask, 0.5f);
        output.push_back(sample(app));
        if (*std::max_element(output.back().begin(), output.back().end()) < 10)
            throw std::runtime_error("Material rendered an empty image: " +
                                     std::to_string(variant));

        if (variant == 1 || variant == 3 || variant == 4) {
            // The same textured, Phong or PBR batch must pick up an edit once.
            renderer.setProfilerEnabled(true);
            app.setRenderableAlphaMode(handle, AlphaMode::Mask, 0.25f);
            const auto before = sample(app);
            app.setRenderableAlphaMode(handle, AlphaMode::Mask, 0.75f);
            const auto edited = sample(app);
            const auto editProfile = renderer.latestFrameProfile();
            const auto repeated = sample(app);
            const auto repeatProfile = renderer.latestFrameProfile();
            renderer.setProfilerEnabled(false);
            if (edited == before || repeated != edited)
                throw std::runtime_error("Material alpha cutoff did not persist");
            if (repeatProfile->counters.bufferUploadBytes >=
                editProfile->counters.bufferUploadBytes)
                throw std::runtime_error("Unchanged material was uploaded again");
        }

        if (variant == 5) {
            // Exercise every tone map and both bloom blur directions on scene
            // HDR.
            settings.bloom.enabled = true;
            settings.bloom.threshold = 0.05f;
            settings.bloom.iterations = 2;
            settings.bloom.intensity = 0.4f;
            for (int mode = 1; mode <= 4; ++mode) {
                settings.toneMapMode = static_cast<ToneMapMode>(mode);
                output.push_back(sample(app));
            }
            settings.bloom.enabled = false;
            settings.toneMapMode = ToneMapMode::None;
        }
        app.removePrim(handle, prim);
    }
    // A heavily minified checker must converge to its linear-space average.
    auto mipMesh =
        std::make_shared<Scene::MeshData>(Scene::Prim::createCubeData(1));
    for (auto& uv : mipMesh->uvs)
        uv *= 128;
    auto* mipPrim =
        app.getScene()->definePrim("/mipmap", Scene::PrimType::Mesh);
    mipPrim->setMeshData(mipMesh);
    mipPrim->getMeshComponent()->setResourceHandle(
        app.getSceneResourceManager().registerMesh("mipmap", mipMesh));
    mipPrim->setDisplayColorAlpha({1, 1, 1, 1});
    for (int variant = 0; variant < 3; ++variant) {
        auto material = std::make_unique<ColorMaterial>(ColorStyle::Unlit);
        material->baseColorTexture = app.loadTexture(
            (variant == 2 ? fixture.oddPath : fixture.checkerPath).string(),
            false, variant == 1);
        if (backend == Backend::BackendType::WebGPU &&
            material->baseColorTexture->getMipLevelCount() !=
                (variant == 2 ? 7u : 8u))
            throw std::runtime_error("image mip chain is incomplete");
        const auto handle = app.addRenderable(
            app.rememberMaterial(std::move(material)), mipPrim);
        const auto values = sample(app);
        for (size_t idx = 0; idx < values.size(); ++idx) {
            const int expected = variant == 0   ? 128
                                 : variant == 1 ? 74
                                                : (idx % 3 == 0 ? 100 : 0);
            if (std::abs(values[idx] - expected) > 3)
                throw std::runtime_error(
                    "minified texture did not sample linear-space mipmaps");
        }
        output.push_back(values);
        app.removePrim(handle, mipPrim);
    }
    app.close();
    return output;
}
} // namespace

int main() {
    try {
        Fixture fixture;
        const auto gl = render(Backend::BackendType::OpenGL, fixture);
        const auto gpu = render(Backend::BackendType::WebGPU, fixture);
        for (size_t test = 0; test < gl.size(); ++test) {
            int worst = 0;
            for (size_t i = 0; i < gl[test].size(); ++i)
                worst = std::max(worst, std::abs(gl[test][i] - gpu[test][i]));
            std::cout << "Case " << test << ": maximum RGB error " << worst
                      << "/255\n";
            if (worst > 5)
                throw std::runtime_error(
                    "WebGPU material/post output differs from OpenGL");
        }
        std::cout << "PASS: WebGPU Color/Unlit/Phong/PBR, textures, lights, "
                     "alpha mask, bloom and tone maps match OpenGL\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
