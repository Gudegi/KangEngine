// Round-trip local transforms and shared resources without a graphics device.
#include "engine/scene/io/scene_archive.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/native/xform_token.hpp"
#include "engine/scene/render/render_scene_data_collector.hpp"
#include "geometry/primitive_mesh.hpp"

#include <iostream>
#include <iterator>
#include <stdexcept>

using namespace KE;
using namespace KE::Scene;

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

std::string makeScene() {
    PBRMaterial red;
    red.baseColor = {1, 0, 0, 1};
    NativeScene scene;
    SceneResourceManager resources(&scene);
    resources.registerMesh("unused", std::make_shared<MeshData>());
    const auto mesh = std::make_shared<MeshData>(Geometry::createCube());
    const auto handle = resources.registerMesh("Cube", mesh);
    resources.registerMaterial("Red", &red);

    auto* group = scene.definePrim("/World", PrimType::Xform);
    group->setLocalScale({2, 3, 4});
    group->setLocalRotationAxisAngle({0, 0, 1}, glm::radians(90.0f));
    group->setLocalTranslation({1, 2, 3});
    group->setActive(false);
    group->addChild("Empty", PrimType::Xform);

    for (const auto* name : {"상자A", "상자B"}) {
        auto* child = group->addChild(name, PrimType::Mesh);
        child->setMeshData(mesh);
        child->getMeshComponent()->setResourceHandle(handle);
        child->setMaterial(&red);
        child->addRenderComponent();
    }
    auto* a = group->getChild("상자A");
    a->setAttribute(XformTokens::translate, glm::vec3(1, 0, 0));
    a->setAttribute(XformTokens::scale, glm::vec3(2));
    a->setXformOpOrder({"xformOp:translate", "xformOp:scale"});
    auto* b = group->getChild("상자B");
    glm::mat4 local(1);
    local[1][0] = 0.25f;
    b->setLocalMatrix(local);
    b->setVisible(false);
    b->getRenderComponent()->setCastsShadow(false);

    auto* camera = scene.definePrim("/camera", PrimType::Camera);
    camera->addCameraComponent()->setPerspective(62, 0.1f, 500);
    return SceneArchive::write(resources, UpAxis::Z, 0.01);
}

void checkScene(const std::string& text) {
    auto doc = SceneArchive::read(text);
    require(doc->upAxis == UpAxis::Z && doc->metersPerUnit == 0.01,
            "lost units");
    require(doc->resources.size() == 2, "unexpected resource count");
    require(SceneArchive::write(doc->resources, doc->upAxis,
                                doc->metersPerUnit) == text,
            "unstable scene output");

    auto* group = doc->scene.getPrimAtPath("/World");
    auto* a = doc->scene.getPrimAtPath("/World/상자A");
    auto* b = doc->scene.getPrimAtPath("/World/상자B");
    require(group && a && b && group->getChild("Empty"), "lost hierarchy");
    require(a->getMeshData() && a->getMeshData() == b->getMeshData() &&
                a->getMeshData()->vertices == Geometry::createCube().vertices &&
                a->getMaterial() == b->getMaterial(),
            "lost shared resources");
    require(!group->isActive() && a->isVisible() && !b->isVisible() &&
                b->isActive() && !b->getRenderComponent()->castsShadow(),
            "lost flags");
    require(b->computeLocalMatrix()[1][0] == 0.25f, "lost shear");
    require(glm::distance(a->getWorldTranslation(), glm::vec3(1, 6, 3)) < 1e-5f,
            "changed transform order");

    group->setActive(true);
    group->setLocalTranslation({2, 3, 4});
    require(glm::distance(a->getWorldTranslation(), glm::vec3(2, 7, 4)) < 1e-5f,
            "parent motion did not apply exactly once");
    const auto* camera = doc->scene.getPrimAtPath("/camera");
    require(camera && camera->hasCameraComponent() &&
                camera->getCameraComponent()->verticalFovDegrees() == 62,
            "lost camera");
    RenderSceneDataCollector collector;
    const auto frame = collector.collect(doc->scene, doc->resources, "/camera");
    require(frame.objects.size() == 2 && frame.objects[0].visible &&
                !frame.objects[1].visible &&
                frame.objects[0].mesh.resource ==
                    frame.objects[1].mesh.resource,
            "invalid render input");
}

void checkEdits(std::string text) {
    const std::string color = "baseColor: [1, 0, 0, 1]";
    text.replace(text.find(color), color.size(), "baseColor: [0, 1, 0, 1]");
    auto doc = SceneArchive::read(text);
    auto* a = doc->scene.getPrimAtPath("/World/상자A");
    auto* b = doc->scene.getPrimAtPath("/World/상자B");
    auto* edited = dynamic_cast<PBRMaterial*>(b->getMaterial());
    require(edited && edited == a->getMaterial() &&
                edited->baseColor == glm::vec4(0, 1, 0, 1),
            "shared material edit lost");

    // A second material named Red must remain distinct after reloading.
    doc->materials.push_back(std::make_unique<PBRMaterial>());
    auto* other = doc->materials.back().get();
    doc->resources.registerMaterial("Red", other);
    b->setMaterial(other);

    auto* root = doc->scene.getRootPrim();
    root->setLocalTranslation({0, 4, 0});
    root->setVisible(false);
    root->setActive(false);
    auto copy = SceneArchive::read(
        SceneArchive::write(doc->resources, doc->upAxis, doc->metersPerUnit));
    require(copy->resources.size() == 3 &&
                copy->scene.getPrimAtPath("/World/상자A")->getMaterial() !=
                    copy->scene.getPrimAtPath("/World/상자B")->getMaterial(),
            "merged distinct materials with the same name");
    auto* restored = copy->scene.getRootPrim();
    require(
        !restored->isVisible() && !restored->isActive() &&
            restored->computeLocalMatrix() == root->computeLocalMatrix() &&
            copy->scene.getPrimAtPath("/World/상자A")->getWorldTranslation() ==
                a->getWorldTranslation(),
        "lost root state");
}

void reject(const std::string& text) {
    try {
        SceneArchive::read(text);
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("accepted invalid archive");
}

void checkEditor() {
    SceneDocument doc;
    auto light = [&](const char* path) {
        return doc.scene.definePrim(path, PrimType::Light);
    };
    light("/sun")->setDirectionalLight(DirectionalLight{});
    PointLight point;
    point.position = {1, 2, 3};
    point.range = 12;
    light("/point")->setPointLight(point);
    SpotLight spot;
    spot.innerConeAngle = 0.12f;
    spot.direction = {0, -1, 0};
    light("/spot")->setSpotLight(spot);
    RectLight rect;
    rect.width = 3;
    rect.exposure = 1.5f;
    light("/rect")->setRectLight(rect);
    DomeLight dome;
    dome.enableColorTemperature = true;
    dome.colorTemperature = 4200;
    light("/dome")->setDomeLight(dome);

    doc.editor.viewport = SceneViewport{{3, 2, 5}, {0, 0, 0}, 2};
    auto& timeline = doc.editor.timeline.emplace();
    timeline.frame = 7;
    timeline.speed = 1.5f;
    timeline.loop = false;
    auto keys = std::make_shared<SceneTimeline::Track>();
    (*keys)[7] = {{2, 3, 4}, {1, 2, 3}, glm::quat(0, 1, 0, 0)};
    timeline.tracks.emplace("/spot", std::move(keys));
    const auto text =
        SceneArchive::write(doc.resources, UpAxis::Y, 1, {}, doc.editor);
    const auto copy = SceneArchive::read(text);
    auto& scene = copy->scene;
    require(scene.getPrimAtPath("/sun")->hasLightComponent() &&
                scene.getPrimAtPath("/point")->getPointLight().position ==
                    point.position &&
                scene.getPrimAtPath("/point")->getPointLight().range ==
                    point.range &&
                scene.getPrimAtPath("/spot")->getSpotLight().innerConeAngle ==
                    spot.innerConeAngle &&
                scene.getPrimAtPath("/rect")->getRectLight().exposure ==
                    rect.exposure &&
                scene.getPrimAtPath("/dome")->getDomeLight().colorTemperature ==
                    dome.colorTemperature,
            "lost light settings");
    const auto& saved = copy->editor.timeline.value();
    require(saved.frame == 7 && saved.speed == 1.5f && !saved.loop &&
                saved.tracks.at("/spot")->at(7).rotation.x == 1 &&
                copy->editor.viewport.value().scale == 2,
            "lost editor state");

    const SceneViewport live{{4, 3, 6}, {0, 0, 0}, 3};
    const auto capture = SceneArchive::read(
        SceneArchive::write(doc.resources, UpAxis::Y, 1, {}, doc.editor, live));
    require(capture->editor.viewport->position == live.position &&
                capture->editor.timeline->frame == saved.frame &&
                doc.editor.viewport->scale == 2,
            "capturing the live view changed the stored viewport or timeline");

    auto broken = text;
    broken.replace(broken.find("/spot:"), 6, "/missing:");
    reject(broken);
    broken = text;
    broken.replace(broken.find("speed: 1.5"), 10, "speed: 0");
    reject(broken);
}

void checkSkinSharing() {
    const auto doc = SceneArchive::read(R"(version: 1
upAxis: Y
metersPerUnit: 1
resources:
  meshes:
    Tri: {vertices: [[0,0,0], [1,0,0], [0,1,0]], indices: [0,1,2]}
  materials:
    Red: {type: PBR, baseColor: [1,0,0,1]}
scene:
  Rig:
    type: Xform
    children:
      Bones: {type: Xform}
      A: {type: Mesh, mesh: Tri, material: Red}
      B: {type: Mesh, mesh: Tri, material: Red}
      C: {type: Mesh, mesh: Tri, material: Red}
      Static: {type: Mesh, mesh: Tri, material: Red}
skeletonRoots: [/Rig]
skeletons:
  /Rig/Bones:
    - name: root
      parent: -1
      bind: &identity [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]]
      rest: *identity
    - {name: root/tip, parent: 0, bind: *identity, rest: *identity}
skins:
  /Rig/A: &skin
    skeleton: /Rig/Bones
    geometryBind: *identity
    jointIndices: &ids [[0,1,0,0], [0,1,0,0], [0,1,0,0]]
    jointWeights: [[1,0,0,0], [1,0,0,0], [1,0,0,0]]
  /Rig/B: *skin
  /Rig/C:
    skeleton: /Rig/Bones
    geometryBind: *identity
    jointIndices: *ids
    jointWeights: [[0,1,0,0], [1,0,0,0], [1,0,0,0]]
)");
    const auto& skins = doc->editor.skins;
    const auto& a = skins.at("/Rig/A").source;
    const auto& c = skins.at("/Rig/C").source;
    auto* mesh = doc->scene.getPrimAtPath("/Rig/Static");
    require(mesh->getMeshData().get() == &a->mesh &&
                skins.at("/Rig/B").source == a,
            "duplicated bind mesh");
    require(c != a && c->mesh.vertices == a->mesh.vertices &&
                c->boneWeights[0].y == 1 && a->boneWeights[0].x == 1,
            "merged different skin weights");
}

void checkReferences() {
    const std::string header = "version: 1\nupAxis: Y\nmetersPerUnit: 1\n";
    const auto text = header + R"(resources:
  meshes:
    Cube: {source: meshes/cube.obj}
  materials:
    Red: {type: PBR, baseColor: [1, 0, 0, 1]}
scene:
  A: {type: Mesh, mesh: Cube, material: Red}
  B: {type: Mesh, mesh: Cube, material: Red}
)";
    int loads = 0;
    const auto doc = SceneArchive::read(text, [&](const std::string& path) {
        require(path == "meshes/cube.obj", "incorrect relative path");
        ++loads;
        return Geometry::createCube();
    });
    const auto saved =
        SceneArchive::write(doc->resources, doc->upAxis, doc->metersPerUnit);
    require(loads == 1 &&
                saved.find("source: meshes/cube.obj") != std::string::npos &&
                saved.find("vertices:") == std::string::npos,
            "duplicated source mesh");

    reject(text);
    reject("KSCN");
    reject("version: 2\nupAxis: Y\nmetersPerUnit: 1\nscene: {}");
    reject(header + "scene: {A: {type: Xform");
    reject(header +
           "scene: {A: {type: Xform, transform: {scale: [1, .nan, 1]}}}");
    reject(header + "scene: {A: {type: Xform}, A: {type: Xform}}");
    reject(header + "scene: {A: {type: Mesh, mesh: Missing, material: Red}}");
    reject(header + "scene: {A: &a {type: Xform, children: {B: *a}}}");
    reject(header + "scene: {}\n---\nscene: {}");
    reject(header + "scene: {}\nresources: {meshes: {M: {vertices: [[0, 1, "
                    "2]], indices: [0, 1, 2]}}}");
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--write") {
        std::cout << makeScene();
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--read")
        checkScene(std::string(std::istreambuf_iterator<char>(std::cin), {}));
    else {
        const auto text = makeScene();
        checkScene(text);
        checkEdits(text);
    }
    checkReferences();
    checkSkinSharing();
    checkEditor();
    std::cout << "PASS: scene archive\n";
}
