#include "scene_editor.hpp"
#include "scene_reader.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/io/scene_archive.hpp"
#include "geometry/primitive_mesh.hpp"
#include <algorithm>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/matrix_decompose.hpp>

namespace KE::Web {
namespace {

using namespace Scene;

MeshData shape(const std::string& kind) {
    if (kind == "Sphere")
        return Geometry::createSphere(0.5f, 32, 16);
    if (kind == "Cylinder")
        return Geometry::createCylinder(0.5f, 1);
    if (kind == "Plane")
        return Geometry::createPlane(2);
    return Geometry::createCube();
}

bool fitsHierarchy(Prim& prim, int depth) {
    if (depth >= SceneEditor::maxDepth)
        return false;
    for (auto* child : prim.getChildren())
        if (!fitsHierarchy(*child, depth + 1))
            return false;
    return true;
}

void checkHierarchy(Prim& root) {
    size_t count = 0;
    auto visit = [&](auto& self, Prim& parent, int depth) -> void {
        for (auto* child : parent.getChildren()) {
            if (child->getPath() == "/.Resources")
                continue;
            if (child->hasLightComponent() &&
                ((child->getLightType() == LightType::Dome &&
                  !child->getDomeLight().texturePath.empty()) ||
                 (child->getLightType() == LightType::Rect &&
                  !child->getRectLight().texturePath.empty())))
                throw std::invalid_argument(
                    "Open textured lights in the Native App");
            if (++count > SceneEditor::maxItems ||
                depth >= SceneEditor::maxDepth ||
                child->getName().size() > 1024)
                throw std::invalid_argument("Scene exceeds editor limits");
            self(self, *child, depth + 1);
        }
    };
    visit(visit, root, 0);
}

void applyMaterial(PBRMaterial& material, const RenderMaterialData& values) {
    material.baseColor = values.baseColor;
    material.metallic = values.metallic;
    material.roughness = values.roughness;
    material.emissiveColor = values.emissiveColor;
    material.emissiveStrength = values.emissiveStrength;
}

} // namespace

SceneEditor::SceneEditor() { frameCamera(glm::vec3(0), 1); }

SceneEditor::SceneEditor(std::unique_ptr<SceneDocument> document)
    : assets(std::move(document)) {
    checkHierarchy(*assets.scene.getRootPrim());
    auto& state = assets.document->editor;
    if (state.timeline) {
        frame = state.timeline->frame;
        endFrame = state.timeline->endFrame;
        speed = state.timeline->speed;
        loop = state.timeline->loop;
        for (const auto& [path, keys] : state.timeline->tracks)
            _tracks.emplace(find(path), *keys);
        state.timeline.reset();
    }
}

std::string SceneEditor::save(const Orbit& orbit) const {
    if (simulating())
        throw std::runtime_error("Stop scene physics before saving");
    checkHierarchy(*assets.scene.getRootPrim());
    SceneEditorState state;
    state.viewport = orbit;
    auto& timeline = state.timeline.emplace();
    timeline.frame = frame;
    timeline.endFrame = endFrame;
    timeline.speed = speed;
    timeline.loop = loop;
    for (const auto& [prim, keys] : _tracks)
        timeline.tracks.emplace(prim->getPath(), std::make_shared<const Track>(keys));

    const auto& doc = *assets.document;
    auto text = SceneArchive::write(assets.resources, doc.upAxis,
                                    doc.metersPerUnit, {}, state);
    if (text.size() > maxPacketBytes)
        throw std::runtime_error("Scene exceeds the limit of about 67 MB");
    return text;
}

std::unique_ptr<SceneEditor> SceneEditor::load(const uint8_t* data, size_t size,
                                               Orbit& orbit,
                                               const std::string& directory) {
    if (!data || size > maxPacketBytes)
        throw std::invalid_argument("Expected a scene up to about 67 MB");
    const std::string_view text(reinterpret_cast<const char*>(data), size);
    auto doc = SceneArchive::read(text, std::filesystem::path(directory));
    orbit = doc->editor.viewport.value_or(Orbit{{3.5f, 2.5f, 5}, {0, 0, 0}, 1});
    return std::make_unique<SceneEditor>(std::move(doc));
}

void SceneEditor::frameCamera(glm::vec3 target, float scale) {
    auto* camera = find("/camera");
    camera->setWorldMatrix(
        glm::inverse(glm::lookAt(target + glm::vec3(3.5f, 2.5f, 5) * scale,
                                 target, glm::vec3(0, 1, 0))));
    camera->getCameraComponent()->setPerspective(45, 0.01f * scale,
                                                 100 * scale);
}

Scene::Prim* SceneEditor::find(const std::string& path) {
    if (path.empty() || path == "/.Resources" ||
        path.rfind("/.Resources/", 0) == 0)
        return nullptr;
    return assets.scene.getPrimAtPath(path);
}

Scene::Prim* SceneEditor::create(const std::string& kind,
                                 const glm::vec3& center,
                                 const glm::mat4& cameraWorld) {
    using namespace Scene;
    const bool mesh = kind == "Cube" || kind == "Sphere" ||
                      kind == "Cylinder" || kind == "Plane";
    const auto type = mesh               ? PrimType::Mesh
                      : kind == "Group"  ? PrimType::Xform
                      : kind == "Camera" ? PrimType::Camera
                                         : PrimType::Light;
    std::string path;
    do {
        path = "/" + kind + "_" + std::to_string(_next++);
    } while (find(path));
    auto* prim = assets.scene.definePrim(path, type);
    if (mesh) {
        auto& source = _shapes[kind];
        if (!source)
            source = std::make_shared<MeshData>(shape(kind));
        prim->setMeshData(source);
        assets.bind(*prim, glm::vec4(1));
        prim->setLocalTranslation(center);
    } else if (kind == "Camera") {
        prim->addCameraComponent()->setPerspective(45, 0.1f, 100);
        prim->setWorldMatrix(cameraWorld);
    } else if (kind == "Directional") {
        prim->setDirectionalLight(DirectionalLight{});
    } else if (kind == "Point") {
        PointLight light;
        light.position = center + glm::vec3(0, 2, 2);
        prim->setPointLight(light);
    } else if (kind == "Spot") {
        SpotLight light;
        light.position = center + glm::vec3(0, 2, 2);
        light.direction = glm::normalize(glm::vec3(0, -1, -1));
        prim->setSpotLight(light);
    } else if (kind == "Rect") {
        prim->setRectLight(RectLight{});
        prim->setLocalTranslation(center + glm::vec3(0, 0, 2));
    } else if (kind == "Dome") {
        prim->setDomeLight(DomeLight{});
    }
    dirty = true;
    return prim;
}

bool SceneEditor::remove(const std::string& path) {
    auto* prim = find(path);
    if (!prim || !prim->getParent() || path == "/camera")
        return false;
    // Prim::traverse skips inactive children, whose stored values also expire.
    const auto forget = [&](auto& self, Scene::Prim* item) -> void {
        _original.erase(item);
        _tracks.erase(item);
        for (auto* child : item->getChildren())
            self(self, child);
    };
    forget(forget, prim);
    if (_tracks.empty())
        playing = false;
    if (!assets.scene.removePrim(path))
        return false;
    assets.resources.invalidateUsageCache();
    dirty = true;
    return true;
}

bool SceneEditor::move(const std::string& path, const std::string& parent) {
    auto* prim = find(path);
    auto* target = find(parent);
    const int depth =
        parent == "/" ? 0 : std::count(parent.begin(), parent.end(), '/');
    if (!prim || !target || path == "/camera" || track(prim) ||
        (parent != "/" && target->getType() != Scene::PrimType::Xform) ||
        !fitsHierarchy(*prim, depth) || !prim->reparent(*target))
        return false;

    // A previous local transform was relative to a different parent.
    auto it = _original.find(prim);
    if (it != _original.end())
        it->second.local = prim->computeLocalMatrix();
    assets.resources.invalidateUsageCache();
    dirty = true;
    return true;
}

glm::vec3 SceneEditor::projection(Scene::Prim& prim) {
    const auto camera = prim.getCameraComponent();
    return {camera->verticalFovDegrees(), camera->nearPlane(),
            camera->farPlane()};
}

glm::vec4 SceneEditor::emission(Scene::Prim& prim) {
    const auto values = [](const auto& light) {
        return glm::vec4(light.color, light.intensity);
    };
    switch (prim.getLightType()) {
    case Scene::LightType::Directional:
        return values(prim.getDirectionalLight());
    case Scene::LightType::Point:
        return values(prim.getPointLight());
    case Scene::LightType::Spot:
        return values(prim.getSpotLight());
    case Scene::LightType::Rect:
        return values(prim.getRectLight());
    case Scene::LightType::Dome:
        return values(prim.getDomeLight());
    }
    throw std::logic_error("Invalid light type");
}

void SceneEditor::setEmission(Scene::Prim& prim, glm::vec4 value) {
    const auto updated = [&](auto light) {
        light.color = glm::vec3(value);
        light.intensity = value.w;
        return light;
    };
    switch (prim.getLightType()) {
    case Scene::LightType::Directional:
        prim.setDirectionalLight(updated(prim.getDirectionalLight()));
        break;
    case Scene::LightType::Point:
        prim.setPointLight(updated(prim.getPointLight()));
        break;
    case Scene::LightType::Spot:
        prim.setSpotLight(updated(prim.getSpotLight()));
        break;
    case Scene::LightType::Rect:
        prim.setRectLight(updated(prim.getRectLight()));
        break;
    case Scene::LightType::Dome:
        prim.setDomeLight(updated(prim.getDomeLight()));
        break;
    }
}

Scene::Prim& SceneEditor::edit(Scene::Prim& prim) {
    dirty = true;
    if (_original.count(&prim))
        return prim;
    Original original{prim.computeLocalMatrix(), prim.isVisible()};
    if (auto render = prim.getRenderComponent()) {
        original.doubleSided = render->isDoubleSided();
        original.castsShadow = render->castsShadow();
    }
    if (prim.hasLightComponent())
        original.light = emission(prim);
    if (prim.hasCameraComponent())
        original.camera = projection(prim);
    _original.emplace(&prim, original);
    return prim;
}

void SceneEditor::material(Scene::Prim& prim,
                           const Scene::RenderMaterialData& values) {
    auto* pbr = dynamic_cast<PBRMaterial*>(prim.getMaterial());
    if (!pbr)
        return;
    auto [it, added] = _materials.try_emplace(pbr);
    if (added) {
        auto& previous = it->second;
        previous.baseColor = pbr->baseColor;
        previous.metallic = pbr->metallic;
        previous.roughness = pbr->roughness;
        previous.emissiveColor = pbr->emissiveColor;
        previous.emissiveStrength = pbr->emissiveStrength;
    }
    applyMaterial(*pbr, values);
    dirty = true;
}

void SceneEditor::reset() {
    playing = false;
    for (const auto& [prim, original] : _original) {
        prim->setLocalMatrix(original.local);
        prim->setVisible(original.visible);
        if (auto render = prim->getRenderComponent()) {
            render->setDoubleSided(original.doubleSided);
            render->setCastsShadow(original.castsShadow);
        }
        if (prim->hasLightComponent())
            setEmission(*prim, original.light);
        if (auto camera = prim->getCameraComponent())
            camera->setPerspective(original.camera.x, original.camera.y,
                                   original.camera.z);
    }
    for (const auto& [pbr, values] : _materials)
        applyMaterial(*pbr, values);
    _original.clear();
    _materials.clear();
    dirty = true;
}

bool SceneEditor::key(Scene::Prim& prim) {
    Pose pose;
    glm::vec3 skew;
    glm::vec4 perspective;
    if (!glm::decompose(prim.computeLocalMatrix(), pose.scale, pose.rotation,
                        pose.translation, skew, perspective) ||
        glm::length(skew) > 1e-5f)
        return false;
    pose.rotation = glm::normalize(pose.rotation);
    _tracks[&prim][frame] = pose;
    return true;
}

const SceneEditor::Track* SceneEditor::track(Scene::Prim* prim) const {
    const auto it = _tracks.find(prim);
    return it == _tracks.end() ? nullptr : &it->second;
}

void SceneEditor::eraseKey(Scene::Prim& prim) {
    auto it = _tracks.find(&prim);
    if (it == _tracks.end())
        return;
    it->second.erase(frame);
    if (it->second.empty())
        _tracks.erase(it);
    if (_tracks.empty())
        playing = false;
    seek(frame);
}

void SceneEditor::seek(int index) {
    frame = std::clamp(index, 0, endFrame);
    _fraction = 0;
    for (const auto& [prim, keys] : _tracks) {
        const auto local = Scene::SceneTimeline::sample(keys, frame).matrix();
        // Held keys must not invalidate an otherwise static scene every frame.
        if (prim->computeLocalMatrix() != local)
            edit(*prim).setLocalMatrix(local);
    }
}

bool SceneEditor::tick(double seconds) {
#ifdef KANGENGINE_USE_PHYSX
    if (physics.active()) {
        if (!physics.advance(seconds))
            return false;
        dirty = true;
        return true;
    }
#endif
    if (!playing || seconds <= 0 || seconds > 0.25)
        return false;
    const double frames = _fraction + seconds * fps * speed;
    if (frames < 1) {
        _fraction = frames;
        return false;
    }
    int next = frame + int(frames);
    if (next > endFrame) {
        if (loop)
            next %= endFrame + 1;
        else {
            next = endFrame;
            playing = false;
        }
    }
    seek(next);
    _fraction = frames - int(frames);
    return true;
}

} // namespace KE::Web
