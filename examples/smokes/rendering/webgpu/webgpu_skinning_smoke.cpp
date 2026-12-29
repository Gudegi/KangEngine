#include "engine/core/app/app.hpp"
#include "engine/graphics/material/material.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace KE;

namespace {
class WireframeApp : public App {
  public:
    void setWireframe(bool enabled) { _renderWireframe = enabled; }
};
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

RenderImage capture(App& app) {
    app.processEvents();
    app.drawFrame();
    app.checkError();
    return app.getRenderer().readImage(true);
}

double difference(const RenderImage& a, const RenderImage& b) {
    require(a.width == b.width && a.height == b.height,
            "image dimensions changed");
    double total = 0;
    for (size_t i = 0; i < a.pixels.size(); ++i)
        total += std::abs(int(a.pixels[i]) - int(b.pixels[i]));
    return total / a.pixels.size();
}

Scene::Prim* define(App& app, const std::string& path,
                    const Scene::MeshData& mesh) {
    auto source = std::make_shared<Scene::MeshData>(mesh);
    auto id = app.getSceneResourceManager().registerMesh(path, source);
    auto* prim = app.getScene()->definePrim(path, Scene::PrimType::Mesh);
    prim->setMeshData(source);
    prim->getMeshComponent()->setResourceHandle(id);
    prim->setDisplayColorAlpha({.7f, .5f, .3f, 1});
    return prim;
}

std::vector<RenderImage> render(Backend::BackendType backend) {
    WireframeApp app;
    app.initialize(192, 192, true, UpAxis::Y, backend,
                   Scene::BackendType::Native, true);
    app.getCamera().setCameraPos({0, 0, 4});
    app.getCamera().setTargetPos({0, 0, 0});
    auto& renderer = app.getRenderer();
    renderer.settings().gamma = 1;
    renderer.settings().toneMapMode = ToneMapMode::None;
    renderer.settings().bloom.enabled = false;
    renderer.settings().background.backgroundColor = {0, 0, 0, 1};
    app.getRasterizer()->setShadowDistance(0);

    std::vector<Scene::RenderCameraSource> cameras(1);
    cameras[0].world[3].z = 4;
    auto captureDepth = [&] {
        std::vector<float> depth(64 * 64);
        CameraSurfaces outputs{depth.data(), nullptr, nullptr, depth.size()};
        renderer.renderViews(nullptr, {cameras, 64, 64, UpAxis::Y, nullptr, 0,
                                       {}, false, false, outputs});
        return depth;
    };
    std::vector<RenderImage> images;
    for (int variant = 0; variant < 12; ++variant) {
        Scene::SkinnedMeshData skin;
        skin.mesh = Scene::Prim::createCubeData(.8f);
        if (variant >= 6)
            skin.mesh.colors.assign(skin.mesh.vertices.size(), {.4f, .8f, .6f});
        skin.boneIndices.assign(skin.mesh.vertices.size(), {127, -1, -1, -1});
        skin.boneWeights.assign(skin.mesh.vertices.size(), {1, 0, 0, 0});
        std::unique_ptr<Material> material;
        const int family = variant % 6;
        if (family == 3)
            material = std::make_unique<PhongMaterial>();
        else if (family == 4)
            material = std::make_unique<PBRMaterial>();
        else
            material = std::make_unique<ColorMaterial>(
                family == 0   ? ColorStyle::Untextured
                : family == 1 ? ColorStyle::Textured
                : family == 2 ? ColorStyle::Unlit
                              : ColorStyle::DebugChecker);
        auto* owned = app.rememberMaterial(std::move(material));
        const std::string path = "/skin" + std::to_string(variant);
        auto* prim = define(app, path, skin.mesh);
        const auto handle = app.addSkinnedRenderable(owned, prim, skin);
        const auto initial = capture(app);
        std::vector<glm::mat4> bones(Scene::MaxSkinningBones, glm::mat4(1));
        bones.back() = glm::translate(glm::mat4(1), {.65f, .25f, 0}) *
                       glm::rotate(glm::mat4(1), .4f, glm::vec3(0, 1, 0));
        app.updateRenderableSkinningMatrices(handle, bones);
        const auto posed = capture(app);
        const auto posedDepth = captureDepth();
        require(difference(initial, posed) > 1,
                "bone update did not move rendered vertices");
        images.push_back(posed);
        app.setWireframe(true);
        const auto wire = capture(app);
        require(difference(posed, wire) > .5,
                "skinned wireframe did not change filled rendering");
        app.setWireframe(false);

        // Compare GPU deformation with an independently posed static mesh.
        Scene::MeshData reference = skin.mesh;
        for (auto& p : reference.vertices)
            p = glm::vec3(bones.back() * glm::vec4(p, 1));
        for (auto& n : reference.normals)
            n = glm::mat3(bones.back()) * n;
        prim->setVisible(false);
        auto* expected = define(app, path + "_reference", reference);
        app.addRenderable(owned, expected);
        require(difference(posed, capture(app)) < .15,
                "GPU skinning differs from CPU-posed mesh");
        const auto referenceDepth = captureDepth();
        require(*std::max_element(posedDepth.begin(), posedDepth.end()) > 3 &&
                    std::equal(posedDepth.begin(), posedDepth.end(), referenceDepth.begin(),
                               [](float a, float b) { return std::abs(a - b) < 1e-4f; }),
                "skinned camera depth differs from CPU-posed mesh");
        app.setWireframe(true);
        require(difference(wire, capture(app)) < .15,
                "wireframe skinning differs from CPU-posed mesh");
        app.setWireframe(false);
        expected->setVisible(false);
        prim->setVisible(true);
        require(difference(posed, capture(app)) == 0,
                "restoring visibility changed the posed surface");
        require(prim->getMeshData()->vertices == skin.mesh.vertices,
                "source mesh was deformed");

        app.selectPrim(prim);
        auto outlined = capture(app);
        std::cout << "Variant " << variant << " selected=" << app.hasSelection()
                  << " outline error=" << difference(posed, outlined) << '\n';
        require(difference(posed, outlined) > .2,
                "selected skinned surface has no outline");
        images.push_back(std::move(outlined));
        app.clearSelection();
        require(difference(posed, capture(app)) == 0,
                "selection changed normal geometry/color buffers");

        if (variant == 10) {
            for (const auto mode :
                 {RenderViewMode::Depth, RenderViewMode::Normals,
                  RenderViewMode::ObjectIds}) {
                renderer.setViewMode(mode, 10);
                auto image = capture(app);
                require(difference(posed, image) > .2,
                        "inspection output did not change");
                images.push_back(std::move(image));
            }
            renderer.setViewMode(RenderViewMode::RGB);
            require(difference(posed, capture(app)) == 0,
                    "RGB restoration changed the posed surface");
        }
        prim->setVisible(false);
    }
    app.close();
    return images;
}
} // namespace

int main() {
    try {
        const auto gl = render(Backend::BackendType::OpenGL);
        const auto gpu = render(Backend::BackendType::WebGPU);
        require(gl.size() == gpu.size(), "comparison case count changed");
        for (size_t i = 0; i < gl.size(); ++i) {
            const auto error = difference(gl[i], gpu[i]);
            std::cout << "Skin/selection/inspection " << i << ": " << error
                      << " /255 mean error\n";
            require(error < 1,
                    "WebGPU skin/selection/inspection differs from OpenGL");
        }
        std::cout << "PASS: skinned shader families, vertex colors, bone 127, "
                     "CPU reference, selection and inspection\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
