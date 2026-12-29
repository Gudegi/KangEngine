#include "base_panel.hpp"
#include "editor_widgets.hpp"
#include "utils/asset_path.hpp"
#include "preferences.hpp"
#include "file_dialog.hpp"
#include "scene_widgets.hpp"
#include "renderer_widgets.hpp"
#include "imgui.h"
#include <implot.h>
#include "engine/core/app/app.hpp"
#include "engine/graphics/backend/base/graphics_device.hpp"
#include "engine/graphics/material/material.hpp"
#include "engine/graphics/material/colors.hpp"
#include "engine/graphics/renderer/rasterizer.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_extension.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/articulation_component.hpp"
#include "engine/scene/component/articulation_binding_component.hpp"
#include "engine/scene/component/collision_shape_component.hpp"
#include "engine/scene/component/light_component.hpp"
#include "engine/scene/component/material_binding_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/resource_component.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/component/transform_component.hpp"
#include "engine/scene/native/xform_token.hpp"
#include "engine/scene/prim_path.hpp"
#include "engine/scene/usd/usd_scene_io.hpp"
#include <IconsFontAwesome7.h>
#include <algorithm>
#include <array>
#include <cfloat>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <glm/gtx/quaternion.hpp>
#include <map>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace KE {
namespace {


using SceneWidgets::primTypeLabel;

struct InspectorTransform : Scene::TransformKey {
    bool sampled = false;
    bool hasShear = false;
};

bool readLocalTransform(Scene::Prim& prim, const App& app, InspectorTransform& local) {
    const auto matrix = prim.computeLocalMatrix();
    bool sampled;
    if (const auto pose = app.editableLocalTRS(prim, matrix, sampled)) {
        local = {*pose, sampled};
        return true;
    }

    glm::vec3 skew;
    glm::vec4 perspective;
    if (!glm::decompose(matrix, local.scale, local.rotation,
                        local.translation, skew, perspective))
        return false;
    // Match the affine and shear tolerances in TransformComponent::prepareTRS.
    local.hasShear = glm::length(skew) > 1e-5f &&
                     glm::length(perspective - glm::vec4(0, 0, 0, 1)) <= 1e-5f;
    return true;
}

const char* lightTypeLabel(Scene::LightType type) {
    switch (type) {
    case Scene::LightType::Directional:
        return "Directional";
    case Scene::LightType::Point:
        return "Point";
    case Scene::LightType::Spot:
        return "Spot";
    case Scene::LightType::Rect:
        return "Rect";
    case Scene::LightType::Dome:
        return "Dome";
    }
    return "Unknown";
}

const char* cameraProjectionTypeLabel(Scene::CameraProjectionType type) {
    switch (type) {
    case Scene::CameraProjectionType::Perspective:
        return "Perspective";
    case Scene::CameraProjectionType::Orthographic:
        return "Orthographic";
    }
    return "Unknown";
}

bool isCameraPrim(const Scene::Prim* prim) {
    return prim && prim->getType() == Scene::PrimType::Camera &&
           prim->hasCameraComponent();
}

bool hasCameraPrim(const Scene::Prim* prim) {
    if (!prim || isCameraPrim(prim))
        return prim != nullptr;
    bool found = false;
    prim->forEachChild([&](const Scene::Prim& child) {
        if (!found)
            found = hasCameraPrim(&child);
    });
    return found;
}

std::vector<Scene::Prim*> collectCameraPrims(Scene::SceneBackend* scene) {
    std::vector<Scene::Prim*> cameras;
    if (!scene || !scene->getRootPrim())
        return cameras;
    scene->getRootPrim()->traverse([&](Scene::Prim* prim) {
        if (isCameraPrim(prim)) {
            cameras.push_back(prim);
        }
    });
    std::sort(cameras.begin(), cameras.end(),
              [](const Scene::Prim* lhs, const Scene::Prim* rhs) {
                  return lhs->getPath() < rhs->getPath();
              });
    return cameras;
}

std::string cameraDisplayName(const Scene::Prim* prim) {
    if (!prim)
        return "None";
    return std::string(ICON_FA_CAMERA " ") + prim->getPath();
}

Scene::Prim* defineEditorPrim(Scene::SceneBackend& scene, const std::string& base,
                              Scene::PrimType type) {
    const auto path = Scene::PrimPath::nextAvailable(scene, base, 10000);
    return scene.definePrim(path.empty() ? base + "_many" : path, type);
}

bool isEngineOwnedPrim(const Scene::Prim* prim) {
    return prim && prim->getPath() == "/lights/default_directional";
}

bool isResourceNamespacePrim(const Scene::Prim* prim) {
    if (!prim)
        return false;
    return SceneTree::isResource(prim->getPath());
}

bool subtreeHasResourceNamespacePrim(Scene::Prim* prim) {
    if (!prim)
        return false;
    bool found = false;
    prim->traverse([&](Scene::Prim* child) {
        if (isResourceNamespacePrim(child))
            found = true;
    });
    return found;
}

bool subtreeHasEngineOwnedPrim(Scene::Prim* prim) {
    if (!prim)
        return false;
    bool found = false;
    prim->traverse([&](Scene::Prim* child) {
        if (isEngineOwnedPrim(child))
            found = true;
    });
    return found;
}

bool subtreeHasExternalPrim(App* app, Scene::Prim* prim) {
    if (!app || !prim)
        return false;
    bool found = false;
    prim->traverse([&](Scene::Prim* child) {
        TransformSource source = TransformSource::SceneGraph;
        if (app->getPrimTransformSource(child, source) &&
            source == TransformSource::ExternalBuffer) {
            found = true;
        }
    });
    return found;
}

Scene::Prim* addLightPrim(App* app, Scene::LightType type) {
    if (!app || !app->getScene())
        return nullptr;

    const char* baseName = "light";
    switch (type) {
    case Scene::LightType::Directional:
        baseName = "directional";
        break;
    case Scene::LightType::Point:
        baseName = "point";
        break;
    case Scene::LightType::Spot:
        baseName = "spot";
        break;
    case Scene::LightType::Rect:
        baseName = "rect";
        break;
    case Scene::LightType::Dome:
        baseName = "dome";
        break;
    }

    Scene::Prim* prim = defineEditorPrim(
        *app->getScene(), std::string("/lights/") + baseName, Scene::PrimType::Light);
    if (!prim)
        return nullptr;

    switch (type) {
    case Scene::LightType::Directional: {
        Scene::Prim* defaultLight = app->getScene()->getPrimAtPath("/lights/default_directional");
        Scene::DirectionalLight light = defaultLight
            ? defaultLight->getDirectionalLight() : Scene::DirectionalLight{};
        prim->setDirectionalLight(light);
        break;
    }
    case Scene::LightType::Point: {
        Scene::PointLight light;
        light.position = glm::vec3(0.0f, 2.0f, 2.0f);
        prim->setPointLight(light);
        break;
    }
    case Scene::LightType::Spot: {
        Scene::SpotLight light;
        light.position = glm::vec3(0.0f, 2.0f, 2.0f);
        light.direction = glm::normalize(glm::vec3(0.0f, -1.0f, -1.0f));
        prim->setSpotLight(light);
        break;
    }
    case Scene::LightType::Rect:
        prim->setRectLight(Scene::RectLight{});
        break;
    case Scene::LightType::Dome:
        prim->setDomeLight(Scene::DomeLight{});
        break;
    }

    app->selectPrim(prim);
    return prim;
}

bool setCameraWorldOrientation(Scene::Prim& prim, const glm::vec3& forward,
                               const glm::vec3& up);

void applyViewportCamera(Scene::Prim& prim, Camera& camera) {
    // Preserve the world view even under a transformed camera parent.
    prim.setWorldMatrix(camera.getInvViewMatrix());
    prim.getCameraComponent()->setPerspective(
        camera.getFoV(), camera.getNearPlane(), camera.getFarPlane());
}

Scene::Prim* addCameraPrim(App* app) {
    if (!app || !app->getScene())
        return nullptr;

    Scene::Prim* prim = defineEditorPrim(*app->getScene(), "/cameras/camera",
                                        Scene::PrimType::Camera);
    if (!prim)
        return nullptr;

    prim->addCameraComponent();
    applyViewportCamera(*prim, app->getCamera());
    app->selectPrim(prim);
    return prim;
}

bool drawLightComponentEditor(Scene::Prim& prim, bool editable) {
    if (prim.getType() != Scene::PrimType::Light)
        return false;

    if (editable && !prim.hasLightComponent())
        prim.addLightComponent();

    auto component = prim.getLightComponent();
    if (!component || !component->isAttached())
        return false;

    bool changed = false;
    ImGui::PushID("LightComponent");
    if (!editable)
        ImGui::BeginDisabled();

    EditorWidgets::propertyRow("Type", lightTypeLabel(component->type()));

    EditorWidgets::propertyRow("Source", "LightComponent");
    EditorWidgets::fieldLabel("Version", 5 * ImGui::GetFontSize(), false);
    ImGui::Text("%llu", static_cast<unsigned long long>(component->version()));

    switch (component->type()) {
    case Scene::LightType::Rect:
    case Scene::LightType::Dome: {
        const bool isRect = component->type() == Scene::LightType::Rect;
        auto rect = component->rectLight();
        auto dome = component->domeLight();
        Scene::LightEmission& light = isRect
            ? static_cast<Scene::LightEmission&>(rect)
            : static_cast<Scene::LightEmission&>(dome);
        bool lightChanged =
            SceneWidgets::light(&light.color.x, light.intensity, 1.0f);
        lightChanged |= ImGui::DragFloat(EditorWidgets::fieldId("##Exposure (stops)"), &light.exposure, 0.1f, -30.0f, 30.0f);
        lightChanged |= ImGui::Checkbox("Color temperature", &light.enableColorTemperature);
        if (light.enableColorTemperature)
            lightChanged |= ImGui::SliderFloat(EditorWidgets::fieldId("##Temperature (K)"), &light.colorTemperature, 1000.0f, 10000.0f);
        lightChanged |= ImGui::SliderFloat(EditorWidgets::fieldId("##Diffuse"), &light.diffuse, 0.0f, 1.0f);
        lightChanged |= ImGui::SliderFloat(EditorWidgets::fieldId("##Specular"), &light.specular, 0.0f, 1.0f);
        if (isRect) {
            lightChanged |= ImGui::DragFloat(EditorWidgets::fieldId("##Width"), &rect.width, 0.01f, 0.001f, FLT_MAX);
            lightChanged |= ImGui::DragFloat(EditorWidgets::fieldId("##Height"), &rect.height, 0.01f, 0.001f, FLT_MAX);
            lightChanged |= ImGui::Checkbox("Normalize by world area", &light.normalize);
            ImGui::TextDisabled("Local XY rectangle, emits toward -Z");
        } else {
            ImGui::TextDisabled("Uniform diffuse environment; no specular IBL");
        }
        if (lightChanged) {
            if (isRect)
                prim.setRectLight(rect);
            else
                prim.setDomeLight(dome);
            changed = true;
        }
        break;
    }
    case Scene::LightType::Directional: {
        Scene::DirectionalLight light = component->directionalLight();
        glm::vec3 direction = light.direction;
        glm::vec3 ambient = light.ambient;
        float color[3] = {light.color.r, light.color.g, light.color.b};
        bool lightChanged = false;
        lightChanged |= EditorWidgets::vector3("Local ray direction", &direction.x, 0.02f, false);
        lightChanged |= SceneWidgets::light(color, light.intensity);
        lightChanged |= ImGui::ColorEdit3(EditorWidgets::fieldId("##Ambient", 11), &ambient.x);
        if (lightChanged) {
            if (glm::length(direction) > 1e-4f)
                light.direction = glm::normalize(direction);
            light.color = glm::vec3(color[0], color[1], color[2]);
            light.ambient = ambient;
            prim.setDirectionalLight(light);
            changed = true;
        }
        break;
    }
    case Scene::LightType::Point: {
        Scene::PointLight light = component->pointLight();
        float color[3] = {light.color.r, light.color.g, light.color.b};
        bool lightChanged = false;
        lightChanged |= EditorWidgets::vector3("Local position", &light.position.x, 0.01f, false);
        lightChanged |= SceneWidgets::light(color, light.intensity);
        lightChanged |=
            ImGui::DragFloat(EditorWidgets::fieldId("##Range"), &light.range, 0.05f, 0.0f, FLT_MAX);
        if (lightChanged) {
            light.color = glm::vec3(color[0], color[1], color[2]);
            prim.setPointLight(light);
            changed = true;
        }
        break;
    }
    case Scene::LightType::Spot: {
        Scene::SpotLight light = component->spotLight();
        glm::vec3 direction = light.direction;
        float color[3] = {light.color.r, light.color.g, light.color.b};
        float innerDegrees = glm::degrees(light.innerConeAngle);
        float outerDegrees = glm::degrees(light.outerConeAngle);
        bool lightChanged = false;
        lightChanged |= EditorWidgets::vector3("Local position", &light.position.x, 0.01f, false);
        lightChanged |= EditorWidgets::vector3("Local ray direction", &direction.x, 0.02f, false);
        lightChanged |= SceneWidgets::light(color, light.intensity);
        lightChanged |=
            ImGui::DragFloat(EditorWidgets::fieldId("##Range"), &light.range, 0.05f, 0.0f, FLT_MAX);
        lightChanged |= ImGui::SliderFloat(EditorWidgets::fieldId("##Inner Cone"), &innerDegrees, 0.0f,
                                           179.0f, "%.1f deg");
        lightChanged |= ImGui::SliderFloat(EditorWidgets::fieldId("##Outer Cone"), &outerDegrees, 0.0f,
                                           179.0f, "%.1f deg");
        if (lightChanged) {
            if (glm::length(direction) > 1e-4f)
                light.direction = glm::normalize(direction);
            light.color = glm::vec3(color[0], color[1], color[2]);
            light.innerConeAngle = glm::radians(std::max(0.0f, innerDegrees));
            light.outerConeAngle =
                glm::radians(std::max(innerDegrees, outerDegrees));
            prim.setSpotLight(light);
            changed = true;
        }
        break;
    }
    }

    if (!editable)
        ImGui::EndDisabled();
    ImGui::PopID();
    return changed;
}

bool drawCameraComponentEditor(App* app, Scene::Prim& prim, bool editable) {
    if (prim.getType() != Scene::PrimType::Camera)
        return false;

    if (editable && !prim.hasCameraComponent())
        prim.addCameraComponent();

    auto component = prim.getCameraComponent();
    if (!component || !component->isAttached())
        return false;

    bool changed = false;
    ImGui::PushID("CameraComponent");
    if (!editable)
        ImGui::BeginDisabled();

    EditorWidgets::propertyRow("Source", "CameraComponent");
    EditorWidgets::propertyRow("Type", cameraProjectionTypeLabel(component->projectionType()));
    EditorWidgets::fieldLabel("Version", 5 * ImGui::GetFontSize(), false);
    ImGui::Text("%llu", static_cast<unsigned long long>(component->version()));
    if (app) {
        const bool active = app->activeSceneCameraPath() == prim.getPath();
        EditorWidgets::propertyRow("Scene View", active ? "Camera View / Viewer Source" : "Editor View");
        if (!active) {
            if (ImGui::Button("Use as Scene Camera"))
                app->setActiveSceneCamera(&prim);
        } else {
            if (ImGui::Button("Clear Scene Camera"))
                app->clearActiveSceneCamera();
        }
    }

    const char* projectionLabels[] = {"Perspective", "Orthographic"};
    int projection = static_cast<int>(component->projectionType());
    float fov = component->verticalFovDegrees();
    float orthoSize = component->orthographicSize();
    float nearPlane = component->nearPlane();
    float farPlane = component->farPlane();

    bool projectionChanged = false;
    projectionChanged |=
        ImGui::Combo(EditorWidgets::fieldId("##Projection"), &projection, projectionLabels,
                     static_cast<int>(std::size(projectionLabels)));
    if (projection ==
        static_cast<int>(Scene::CameraProjectionType::Perspective)) {
        projectionChanged |=
            ImGui::SliderFloat(EditorWidgets::fieldId("##Vertical FOV"), &fov, 1.0f, 179.0f, "%.1f deg");
    } else {
        projectionChanged |= ImGui::DragFloat(EditorWidgets::fieldId("##Orthographic Size"), &orthoSize,
                                              0.05f, 0.001f, FLT_MAX, "%.3f");
    }
    projectionChanged |=
        ImGui::DragFloat(EditorWidgets::fieldId("##Near Plane"), &nearPlane, 0.01f, 0.001f, FLT_MAX);
    projectionChanged |=
        ImGui::DragFloat(EditorWidgets::fieldId("##Far Plane"), &farPlane, 0.1f, 0.001f, FLT_MAX);

    if (projectionChanged) {
        if (projection ==
            static_cast<int>(Scene::CameraProjectionType::Orthographic)) {
            component->setOrthographic(orthoSize, nearPlane, farPlane);
        } else {
            component->setPerspective(fov, nearPlane, farPlane);
        }
        changed = true;
    }

    ImGui::BeginDisabled(app && app->hasSceneTransformKeys(prim.getPath()));
    glm::vec3 position = component->position();
    glm::vec3 forward = component->forward();
    glm::vec3 up = component->up();
    if (EditorWidgets::vector3("Position", &position.x, 0.01f, false)) {
        prim.setWorldTranslation(position);
        changed = true;
    }
    if (EditorWidgets::vector3("Forward", &forward.x, 0.01f, false)) {
        changed |= setCameraWorldOrientation(prim, forward, up);
    }
    if (EditorWidgets::vector3("Up", &up.x, 0.01f, false)) {
        changed |= setCameraWorldOrientation(prim, forward, up);
    }
    ImGui::EndDisabled();

    if (!editable)
        ImGui::EndDisabled();
    ImGui::PopID();
    return changed;
}

const char* materialTypeLabel(const Material* material) {
    if (!material)
        return "None";
    if (dynamic_cast<const PBRMaterial*>(material))
        return "PBRMaterial";
    if (dynamic_cast<const PhongMaterial*>(material))
        return "PhongMaterial";
    if (dynamic_cast<const ColorMaterial*>(material))
        return "ColorMaterial";
    return "Material";
}

void drawTextureStatus(const char* label, const Backend::Texture* texture) {
    if (editorTheme().brand)
        EditorWidgets::fieldLabel(label, 4 * ImGui::GetFontSize(), false);
    else {
        ImGui::TextDisabled("%s", label);
        ImGui::SameLine();
    }
    if (texture)
        ImGui::TextColored(editorTheme().success, "Bound");
    else
        ImGui::TextDisabled("None");
}

void drawSharedMaterialHint() {
    ImGui::TextWrapped(
        "Editing this material changes every Prim that shares the same "
        "Material*.");
}

void componentDetails(const Scene::ComponentBase& component, const char* label = "Component") {
    const auto version = static_cast<unsigned long long>(component.version());
    if (editorTheme().brand) {
        EditorWidgets::fieldLabel(label, 8 * ImGui::GetFontSize(), false);
        ImGui::TextWrapped("%s  /  Version %llu", component.isAttached() ? "Attached" : "Detached", version);
    } else {
        ImGui::Text("%s: attached=%s version=%llu", label, component.isAttached() ? "true" : "false", version);
    }
}

void drawMeshInspector(Scene::Prim& prim, bool collapsible = false) {
    const auto mesh = prim.resolveMeshData();
    if (!mesh)
        return;
    if (collapsible) {
        char summary[48];
        ImFormatString(summary, sizeof(summary), "%zu vertices", mesh->vertices.size());
        if (!EditorWidgets::disclosure("Mesh", summary))
            return;
    } else {
        ImGui::SeparatorText("Mesh");
    }
    const auto count = [](const char* label, size_t value) {
        if (editorTheme().brand) {
            EditorWidgets::fieldLabel(label, 5 * ImGui::GetFontSize(), false);
            ImGui::Text("%zu", value);
        } else {
            ImGui::Text("%s: %zu", label, value);
        }
    };
    if (const auto component = prim.getMeshComponent()) {
        componentDetails(*component);
        if (component->resourceHandle() != Scene::InvalidResourceHandle)
            count("Resource Handle", component->resourceHandle());
        if (!component->meshSourcePath().empty())
            EditorWidgets::propertyRow("Source", component->meshSourcePath().c_str());
    }
    count("Vertices", mesh->vertices.size());
    count("Indices", mesh->indices.size());
    count("Triangles", mesh->indices.size() / 3);
}

void drawMaterialInspector(Scene::Prim& prim) {
    auto binding = prim.getMaterialBindingComponent();
    Material* material = prim.getMaterial();

    const bool brand = editorTheme().brand;
    if (!brand)
        ImGui::SeparatorText("Material");
    if (!binding || !binding->isAttached()) {
        ImGui::TextDisabled("No MaterialBindingComponent");
        return;
    }

    EditorWidgets::propertyRow("Source", "MaterialBindingComponent");
    EditorWidgets::fieldLabel("Version", 5 * ImGui::GetFontSize(), false);
    ImGui::Text("%llu", static_cast<unsigned long long>(binding->version()));
    EditorWidgets::propertyRow("Type", materialTypeLabel(material));
    EditorWidgets::fieldLabel("Material*", 9 * ImGui::GetFontSize(), false);
    ImGui::Text("%p", static_cast<void*>(material));

    if (!material) {
        ImGui::TextDisabled("No material bound");
        return;
    }

    drawSharedMaterialHint();

    if (auto* phong = dynamic_cast<PhongMaterial*>(material)) {
        ImGui::SeparatorText("Phong Parameters");
        ImGui::ColorEdit3(EditorWidgets::fieldId("##Ambient", 11), &phong->ambient.x);
        ImGui::ColorEdit3(EditorWidgets::fieldId("##Diffuse", 11), &phong->diffuse.x);
        ImGui::ColorEdit3(EditorWidgets::fieldId("##Specular", 11), &phong->specular.x);
        ImGui::DragFloat(EditorWidgets::fieldId("##Shininess"), &phong->shininess, 0.25f, 1.0f, 512.0f);
        drawTextureStatus("Diffuse Map", phong->diffuseMap);
        drawTextureStatus("Specular Map", phong->specularMap);
        drawTextureStatus("Alpha Map", phong->alphaMap);
        drawTextureStatus("Normal Map", phong->normalMap);
    } else if (auto* pbr = dynamic_cast<PBRMaterial*>(material)) {
        ImGui::SeparatorText("PBR Parameters");
        SceneWidgets::pbr(&pbr->baseColor.x, pbr->metallic, pbr->roughness,
                          &pbr->emissiveColor.x, &pbr->emissiveStrength);
        drawTextureStatus("Base Color Map", pbr->baseColorTexture);
        drawTextureStatus("Normal Map", pbr->normalTexture);
        drawTextureStatus("MetallicRoughness Map",
                          pbr->metallicRoughnessTexture);
        drawTextureStatus("Metallic Map", pbr->metallicTexture);
        drawTextureStatus("Roughness Map", pbr->roughnessTexture);
        drawTextureStatus("AO Map", pbr->aoTexture);
        drawTextureStatus("ORM Map", pbr->ormTexture);
        drawTextureStatus("Emissive Map", pbr->emissiveTexture);
        drawTextureStatus("Opacity Map", pbr->opacityTexture);
    } else if (dynamic_cast<ColorMaterial*>(material)) {
        ImGui::TextWrapped(
            "Compatibility wrapper for legacy shader-only renderables. "
            "Surface color comes from per-instance display/base color.");
    }
}

void drawResourceComponentEditor(App* app, Scene::Prim& prim) {
    auto resource = prim.getResourceComponent();
    if (!resource) {
        ImGui::TextDisabled("No ResourceComponent");
        return;
    }
    ImGui::BeginDisabled();
    ImGui::Text("Component: attached=%s version=%llu",
                resource->isAttached() ? "true" : "false",
                static_cast<unsigned long long>(resource->version()));
    ImGui::Text("Handle: %u", resource->handle());

    const char* kindLabels[] = {"Unknown", "Mesh",          "Material",
                                "Texture", "Shader Source", "Pipeline"};
    int kind = static_cast<int>(resource->type());
    if (ImGui::Combo("Kind", &kind, kindLabels,
                     static_cast<int>(std::size(kindLabels)))) {
        resource->setType(static_cast<Scene::ResourceType>(kind));
    }

    char displayName[256] = {};
    std::snprintf(displayName, sizeof(displayName), "%s",
                  resource->displayName().c_str());
    if (ImGui::InputText("Display Name", displayName, sizeof(displayName)))
        resource->setDisplayName(displayName);

    char uri[512] = {};
    std::snprintf(uri, sizeof(uri), "%s", resource->uri().c_str());
    if (ImGui::InputText("URI", uri, sizeof(uri)))
        resource->setUri(uri);
    ImGui::EndDisabled();

    if (app && resource->handle() != Scene::InvalidResourceHandle) {
        const auto& manager = app->getSceneResourceManager();
        if (const auto* shader = manager.shaderSource(resource->handle())) {
            const char* stage = "Vertex";
            switch (shader->stage) {
            case Backend::ShaderType::Vertex:
                stage = "Vertex";
                break;
            case Backend::ShaderType::Fragment:
                stage = "Fragment";
                break;
            case Backend::ShaderType::Geometry:
                stage = "Geometry";
                break;
            case Backend::ShaderType::Compute:
                stage = "Compute";
                break;
            }
            ImGui::SeparatorText("Shader Source");
            ImGui::Text("Language: %s",
                        shader->language == Scene::ShaderLanguage::WGSL
                            ? "WGSL"
                            : "GLSL");
            ImGui::Text("Stage: %s", stage);
            ImGui::Text("Entry point: %s", shader->entryPoint.c_str());
            if (ImGui::CollapsingHeader("Source"))
                ImGui::TextUnformatted(shader->source.c_str());
        } else if (const auto* pipeline =
                       manager.pipeline(resource->handle())) {
            ImGui::SeparatorText("Pipeline");
            ImGui::Text("Type: %s",
                        pipeline->type == Scene::AuthoredPipelineType::Compute
                            ? "Compute"
                            : "Graphics");
            ImGui::Text("Shader stages: %zu", pipeline->shaderSources.size());
            if (!pipeline->shaderSources.empty() &&
                ImGui::CollapsingHeader(
                    ("Shader Sources (" +
                     std::to_string(pipeline->shaderSources.size()) + ")")
                        .c_str())) {
                for (Scene::ResourceHandle handle : pipeline->shaderSources) {
                    const auto* entry = manager.entry(handle);
                    ImGui::BulletText("%s", entry ? entry->name.c_str()
                                                  : "<missing>");
                }
            }
            if (!pipeline->stateSummary.empty())
                ImGui::TextWrapped("State: %s", pipeline->stateSummary.c_str());
            if (!pipeline->variants.empty() &&
                ImGui::CollapsingHeader(
                    ("Variants (" + std::to_string(pipeline->variants.size()) +
                     ")")
                        .c_str())) {
                for (const std::string& variant : pipeline->variants)
                    ImGui::BulletText("%s", variant.c_str());
            }
        }
    }

    ImGui::SeparatorText("Usage");
    if (!app || resource->handle() == Scene::InvalidResourceHandle) {
        ImGui::TextDisabled("No resource manager handle");
        return;
    }

    const auto& manager = app->getSceneResourceManager();
    const auto& paths = manager.usagePaths(resource->handle());
    ImGui::Text("Usage count: %zu", paths.size());
    if (paths.empty()) {
        ImGui::TextDisabled("Unused");
        return;
    }

    if (ImGui::BeginTable("ResourceUsagePaths", 1,
                          ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_BordersInnerH |
                              ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Used By");
        ImGui::TableHeadersRow();
        for (const std::string& path : paths) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(path.c_str());
        }
        ImGui::EndTable();
    }
}

void drawAttributeValue(Scene::Prim& prim, const Scene::Token& token,
                        const Scene::AttributeValue& attribute, bool editable) {
    if (!editable)
        ImGui::BeginDisabled();

    std::visit(
        [&](const auto& stored) {
            using T = std::decay_t<decltype(stored)>;
            if constexpr (std::is_same_v<T, std::string>) {
                ImGui::TextWrapped("%s", stored.c_str());
            } else if constexpr (std::is_same_v<T, glm::mat4>) {
                for (int row = 0; row < 4; ++row) {
                    ImGui::Text("%.3f  %.3f  %.3f  %.3f", stored[0][row],
                                stored[1][row], stored[2][row], stored[3][row]);
                }
            } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
                if (stored.empty())
                    ImGui::TextDisabled("(empty)");
                for (const auto& item : stored)
                    ImGui::TextUnformatted(item.c_str());
            } else {
                // ImGui edits a local scalar or vector. Only committed changes notify the scene.
                T value = stored;
                bool changed = false;
                if constexpr (!std::is_same_v<T, bool>)
                    ImGui::SetNextItemWidth(-FLT_MIN);
                if constexpr (std::is_same_v<T, bool>) {
                    changed = ImGui::Checkbox("##Value", &value);
                } else if constexpr (std::is_same_v<T, int>) {
                    changed = ImGui::DragInt("##Value", &value, 1.0f);
                } else if constexpr (std::is_same_v<T, float>) {
                    changed = ImGui::DragFloat("##Value", &value, 0.01f);
                } else if constexpr (std::is_same_v<T, glm::vec3>) {
                    changed = token.str().find("color") != std::string::npos
                        ? ImGui::ColorEdit3("##Value", &value.x)
                        : ImGui::DragFloat3("##Value", &value.x, 0.01f);
                } else if constexpr (std::is_same_v<T, glm::vec4>) {
                    changed = token.str().find("color") != std::string::npos
                        ? ImGui::ColorEdit4("##Value", &value.x)
                        : ImGui::DragFloat4("##Value", &value.x, 0.01f);
                } else if constexpr (std::is_same_v<T, glm::quat>) {
                    float components[4] = {value.x, value.y, value.z, value.w};
                    if (ImGui::DragFloat4("##Value", components, 0.01f)) {
                        const glm::quat candidate(components[3], components[0],
                                                  components[1], components[2]);
                        if (glm::length(candidate) > 1e-6f) {
                            value = glm::normalize(candidate);
                            changed = true;
                        }
                    }
                }
                if (changed)
                    prim.setAttribute(token, value);
            }
        },
        attribute);

    if (!editable)
        ImGui::EndDisabled();
}

bool setCameraWorldOrientation(Scene::Prim& prim, const glm::vec3& forward,
                               const glm::vec3& up) {
    if (glm::length2(forward) < 1.0e-8f || glm::length2(up) < 1.0e-8f)
        return false;

    const glm::vec3 safeForward = glm::normalize(forward);
    const glm::vec3 right = glm::cross(safeForward, glm::normalize(up));
    if (glm::length2(right) < 1.0e-8f)
        return false;

    const glm::vec3 safeUp =
        glm::normalize(glm::cross(glm::normalize(right), safeForward));
    prim.setWorldRotation(glm::quatLookAt(safeForward, safeUp));
    return true;
}

} // namespace

PerformancePanel::PerformancePanel(App* app)
    : Panel(PanelLayout::PANEL_PERFORMANCE), _app(app) {}

PerformancePanel::~PerformancePanel() {}

void PerformancePanel::buildTimingPlot() {
    if (!ImGui::CollapsingHeader("Performance Profiler",
                                 ImGuiTreeNodeFlags_DefaultOpen))
        return;
    if (!_profileTargetInitialized) {
        // Timing can be configured after the panel is constructed.
        const float hz = _app->getRenderHz();
        _profileTargetFps = std::isfinite(hz) && hz > 0.0f ? hz : 0.0f;
        _profileTargetInitialized = true;
    }
    constexpr size_t capacity = RendererProfiler::HistoryCapacity;
    struct Series {
        const char* label;
        ColorType color;
        const char* tooltip;
        std::array<double, capacity> values;
        double sum = 0;
        size_t valid = 0, latest = 0;
    };
    std::array<Series, 5> series{
        {{"Total", ColorType::GOLD,
          "Interval between frame starts, including pacing and present."},
         {"CPU", ColorType::SKY_BLUE,
          "CPU frame wall time, including present; excludes pacing outside the "
          "frame."},
         {"GPU", ColorType::ORCHID,
          "Latest available GPU frame interval; includes idle gaps, excludes "
          "present/CUDA. Results arrive several frames later."},
         {"Update", ColorType::LIME_GREEN,
          "Sum of pre-update, fixed-update and pre-render callbacks."},
         {"Present", ColorType::ORANGE,
          "CPU time in buffer swap. This is not a measurement of GPU-only "
          "waiting."}}};
    for (auto& s : series)
        s.values.fill(std::numeric_limits<double>::quiet_NaN());
    std::array<double, capacity> frames{};
    const auto history = _app->getRenderer().frameProfileHistory();
    size_t count = 0;
    if (!history.empty()) {
        const auto& latest = history.back();
        for (const auto& frame : history) {
            if (frame->captureId != latest->captureId ||
                latest->frameIndex - frame->frameIndex >= capacity ||
                count == capacity)
                continue;
            frames[count] =
                -static_cast<double>(latest->frameIndex - frame->frameIndex);
            const auto interval = frame->metadata.find("frame_interval_ms");
            if (interval != frame->metadata.end()) {
                double value = 0;
                const auto& text = interval->second;
                const auto parsed = std::from_chars(
                    text.data(), text.data() + text.size(), value);
                if (parsed.ec == std::errc{} &&
                    parsed.ptr == text.data() + text.size() &&
                    std::isfinite(value) && value > 0)
                    series[0].values[count] = value;
            }
            double update = 0;
            bool preUpdate = false, preRender = false, updateComplete = true;
            for (const auto& sample : frame->samples) {
                const bool ready = sample.available() && sample.durationMs &&
                                   std::isfinite(*sample.durationMs);
                if (sample.domain == Backend::ProfileTimingDomain::Cpu) {
                    if (sample.path == "frame" && ready)
                        series[1].values[count] = *sample.durationMs;
                    if (sample.path == "present" && ready)
                        series[4].values[count] = *sample.durationMs;
                    if (sample.path == "simulation/pre_update" ||
                        sample.path == "simulation/fixed_update" ||
                        sample.path == "simulation/pre_render") {
                        preUpdate |= sample.path == "simulation/pre_update";
                        preRender |= sample.path == "simulation/pre_render";
                        if (ready)
                            update += *sample.durationMs;
                        else
                            updateComplete = false;
                    }
                } else if (sample.path == "frame" && ready) {
                    series[2].values[count] = *sample.durationMs;
                }
            }
            if (preUpdate && preRender && updateComplete &&
                !frame->droppedSamples)
                series[3].values[count] = update;
            for (auto& s : series) {
                if (std::isfinite(s.values[count])) {
                    s.sum += s.values[count];
                    ++s.valid;
                    s.latest = count;
                }
            }
            ++count;
        }
    }
    const auto color = [](ColorType type) {
        const auto& c = ColorLibrary::get(type);
        return ImVec4(c.r, c.g, c.b, c.a);
    };
    const bool sideBySide =
        ImGui::GetContentRegionAvail().x >= ImGui::GetFontSize() * 32;
    const bool layout =
        sideBySide && ImGui::BeginTable("Timing layout", 2,
                                        ImGuiTableFlags_SizingStretchProp);
    if (layout) {
        ImGui::TableSetupColumn("Summary", ImGuiTableColumnFlags_WidthStretch,
                                0.57f);
        ImGui::TableSetupColumn("History", ImGuiTableColumnFlags_WidthStretch,
                                0.43f);
        ImGui::TableNextColumn();
    }
    if (ImGui::BeginTable("Timing values", 2,
                          ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Timing", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Current / average");
        for (const auto& s : series) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextColored(color(s.color), "%s", s.label);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s", s.tooltip);
            ImGui::TableNextColumn();
            if (s.valid) {
                ImGui::TextColored(color(s.color), "%.2f ms (Avg: %.2f ms)",
                                   s.values[s.latest], s.sum / s.valid);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip(
                        "%zu valid samples; latest is %.0f frames behind. %s",
                        s.valid, -frames[s.latest], s.tooltip);
            } else {
                ImGui::TextDisabled("N/A (Avg: N/A)");
            }
        }
        ImGui::EndTable();
    }
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 4);
    ImGui::DragFloat("Target FPS", &_profileTargetFps, 1.0f, 0.0f, 1000.0f,
                     "%.2f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Initially uses render Hz. Visual budget only; zero "
                          "disables the target.");
    const double targetMs =
        _profileTargetFps > 0 ? 1000.0 / _profileTargetFps : 0.0;
    ImGui::SameLine();
    if (targetMs > 0)
        ImGui::TextColored(color(ColorType::SALMON), "%.2f ms", targetMs);
    else
        ImGui::TextDisabled("Unlimited");
    if (layout)
        ImGui::TableNextColumn();
    ImPlot::PushStyleVar(ImPlotStyleVar_FitPadding, ImVec2(0.0f, 0.2f));
    if (ImPlot::BeginPlot("##Frame timings",
                          ImVec2(-1, ImGui::GetTextLineHeightWithSpacing() * 8),
                          ImPlotFlags_NoLegend | ImPlotFlags_NoTitle)) {
        ImPlot::SetupAxes("Recent frames", "ms", ImPlotAxisFlags_NoInitialFit,
                          ImPlotAxisFlags_AutoFit);
        ImPlot::SetupAxisLimits(ImAxis_X1, -static_cast<double>(capacity - 1),
                                0, ImPlotCond_Always);
        ImPlot::SetupAxisLimitsConstraints(ImAxis_Y1, 0, DBL_MAX);
        for (const auto& s : series) {
            ImPlot::SetNextLineStyle(color(s.color));
            // NaNs leave gaps, while asynchronous revisions retain the original
            // frame position.
            ImPlot::PlotLine(s.label, frames.data(), s.values.data(),
                             static_cast<int>(count));
        }
        if (targetMs > 0) {
            const double x[] = {-static_cast<double>(capacity - 1), 0};
            const double y[] = {targetMs, targetMs};
            ImPlot::SetNextLineStyle(color(ColorType::SALMON), 2);
            ImPlot::PlotLine("Target", x, y, 2);
        }
        ImPlot::EndPlot();
    }
    ImPlot::PopStyleVar();
    if (layout)
        ImGui::EndTable();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled(
        "Recent 240 frames; timings overlap. GPU results are delayed.");
    ImGui::PopTextWrapPos();
}

void PerformancePanel::buildMemoryUsage(const char* label,
                                        const std::string& key,
                                        std::optional<uint64_t> system,
                                        std::optional<uint64_t> process,
                                        std::optional<uint64_t> capacity,
                                        const char* tooltip) {
    ImGui::PushID(key.c_str());
    ImGui::SeparatorText(label);
    auto& peaks = _memoryPeaks[key];
    const auto row = [&](const char* name, std::optional<uint64_t> used,
                         std::optional<uint64_t>& peak, ColorType type) {
        constexpr double gib = 1024.0 * 1024.0 * 1024.0;
        if (used)
            peak = std::max(peak.value_or(0), *used);
        ImGui::TextUnformatted(name);
        ImGui::SameLine();
        if (used && capacity)
            ImGui::Text("%.2f / %.2f GiB", *used / gib, *capacity / gib);
        else
            ImGui::TextDisabled("N/A");
        ImGui::SameLine();
        if (peak)
            ImGui::Text("(Peak: %.2f GiB)", *peak / gib);
        const auto& color = ColorLibrary::get(type);
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram,
                              ImVec4(color.r, color.g, color.b, color.a));
        const float fraction = used && capacity && *capacity
                                   ? static_cast<float>(std::clamp(
                                         double(*used) / *capacity, 0.0, 1.0))
                                   : 0.0f;
        ImGui::ProgressBar(fraction, ImVec2(-1, ImGui::GetFontSize() * 0.45f),
                           "");
        ImGui::PopStyleColor();
        if (peak && capacity && *capacity) {
            const auto lo = ImGui::GetItemRectMin();
            const auto hi = ImGui::GetItemRectMax();
            const float x =
                lo.x + (hi.x - lo.x) *
                           static_cast<float>(
                               std::clamp(double(*peak) / *capacity, 0.0, 1.0));
            const auto& marker = ColorLibrary::get(ColorType::ORANGE);
            ImGui::GetWindowDrawList()->AddLine(
                ImVec2(x, lo.y), ImVec2(x, hi.y),
                ImGui::ColorConvertFloat4ToU32(
                    ImVec4(marker.r, marker.g, marker.b, marker.a)),
                2);
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "%s\nUsed / physical capacity, not a process budget.\n"
                "Orange marker: peak observed while this panel is "
                "sampling.\n%s",
                name, tooltip);
    };
    row("System", system, peaks.system, ColorType::SKY_BLUE);
    row("This process", process, peaks.process, ColorType::LIME_GREEN);
    ImGui::PopID();
}

void PerformancePanel::buildResourceUsage() {
    if (!ImGui::CollapsingHeader("Resources", ImGuiTreeNodeFlags_DefaultOpen))
        return;
    auto& renderer = _app->getRenderer();
    _resourceMonitor.requestSample();
    const auto usage = _resourceMonitor.snapshot();
    if (!usage.sequence) {
        ImGui::TextDisabled("Waiting for resource measurements...");
    } else {
        const double age =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          usage.sampledAt)
                .count();
        if (age > 2.5)
            ImGui::TextDisabled("Refresh pending (%.1f s old)", age);
        if (ImGui::BeginTable("CPU usage", 3,
                              ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Resource",
                                    ImGuiTableColumnFlags_WidthFixed);
            ImGui::TableSetupColumn("System");
            ImGui::TableSetupColumn("This process");
            ImGui::TableHeadersRow();
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted("CPU");
            ImGui::TableNextColumn();
            if (usage.systemCpuPercent)
                ImGui::Text("%.2f%%", *usage.systemCpuPercent);
            else
                ImGui::TextDisabled("N/A");
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip(
                    "Total host CPU usage. Sampled about once per "
                    "second; needs two samples.\n%s",
                    usage.status.c_str());
            ImGui::TableNextColumn();
            if (usage.processCpuPercent && usage.logicalCpuCount)
                ImGui::Text("%.2f%%",
                            *usage.processCpuPercent / usage.logicalCpuCount);
            else
                ImGui::TextDisabled("N/A");
            if (ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                ImGui::TextUnformatted(
                    "This PID only, normalized to total host CPU capacity.");
                if (usage.processCpuPercent)
                    ImGui::Text("Per core: %.2f%% (100%% = one logical CPU)",
                                *usage.processCpuPercent);
                ImGui::TextUnformatted(
                    "Sampled about once per second; needs two samples.");
                if (!usage.status.empty())
                    ImGui::TextWrapped("%s", usage.status.c_str());
                ImGui::EndTooltip();
            }
            ImGui::EndTable();
        }
        if (usage.gpus.empty()) {
            ImGui::TextDisabled("GPU / VRAM: N/A");
            if (ImGui::IsItemHovered() && !usage.gpuStatus.empty())
                ImGui::SetTooltip("%s", usage.gpuStatus.c_str());
        }
        for (const auto& gpu : usage.gpus) {
            const auto label = "VRAM " + std::to_string(gpu.index);
            const auto key =
                "gpu/" +
                (gpu.uuid.empty() ? std::to_string(gpu.index) : gpu.uuid);
            std::string note =
                gpu.memoryIncludesReserved
                    ? "Legacy device counter includes driver reservations. "
                    : "Device counter excludes driver reservations. ";
            note += gpu.processMemoryStatus;
            if (!gpu.status.empty())
                note += "\n" + gpu.status;
            buildMemoryUsage(label.c_str(), key, gpu.memoryUsedBytes,
                             gpu.processMemoryBytes, gpu.memoryTotalBytes,
                             note.c_str());
            if (gpu.utilizationPercent)
                ImGui::Text("GPU %u total activity: %.2f%%", gpu.index,
                            double(*gpu.utilizationPercent));
            else
                ImGui::TextDisabled("GPU %u total activity: N/A", gpu.index);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s; includes all applications.\n%s",
                                  gpu.name.c_str(), gpu.status.c_str());
        }
        const auto ramUsed =
            usage.ramTotalBytes && usage.ramAvailableBytes
                ? std::optional<uint64_t>(*usage.ramTotalBytes -
                                          *usage.ramAvailableBytes)
                : std::nullopt;
        const std::string ramNote =
            "System = total - available; process = RSS (may include shared "
            "pages). Host RAM is not a container budget.\n" +
            usage.status;
        buildMemoryUsage("RAM Usage", "ram", ramUsed, usage.processRssBytes,
                         usage.ramTotalBytes, ramNote.c_str());
    }

    if (ImGui::TreeNode("Hardware details")) {
        if (const auto* device = renderer.device()) {
            const auto backend = device->getBackendType();
            ImGui::Text("Render backend: %s",
                        backend == Backend::BackendType::OpenGL   ? "OpenGL"
                        : backend == Backend::BackendType::WebGPU ? "WebGPU"
                                                                  : "Vulkan");
            const auto& metadata = device->profileContext()->deviceMetadata();
            auto deviceText = [&](const char* label, const char* key) {
                const auto found = metadata.find(key);
                ImGui::TextWrapped(
                    "%s: %s", label,
                    found == metadata.end() ? "N/A" : found->second.c_str());
            };
            deviceText("Render device", "gpu");
            deviceText("Vendor", "vendor");
            deviceText("Driver / GL version", "driver_gl_version");
        }
        ImGui::TextWrapped("OS: %s",
                           usage.os.empty() ? "N/A" : usage.os.c_str());
        ImGui::TextWrapped(
            "CPU: %s", usage.cpuModel.empty() ? "N/A" : usage.cpuModel.c_str());
        if (usage.logicalCpuCount)
            ImGui::Text("Logical CPUs: %u", usage.logicalCpuCount);
        if (!usage.gpuDriver.empty())
            ImGui::Text("NVIDIA driver: %s", usage.gpuDriver.c_str());
        for (const auto& gpu : usage.gpus)
            ImGui::TextWrapped("GPU %u: %s", gpu.index, gpu.name.c_str());
        ImGui::TextWrapped("GPU indices above are not automatically "
                           "matched to the render device.");
        ImGui::TreePop();
    }
}

void PerformancePanel::buildPanel() {
    if (!EditorWidgets::beginPanel(windowName(), openPtr(), ImGuiWindowFlags_NoFocusOnAppearing)) {
        ImGui::End();
        return;
    }
    if (_app) {
        bool vsync = _app->getVSync();
        if (ImGui::Checkbox("VSync", &vsync))
            _app->setVSync(vsync);
        ImGui::SameLine();
        ImGui::Text("Displayed FPS: %.2f", _app->getMeasuredRenderFPS());
        buildProfiler();
    }
    ImGui::End();
}

void PerformancePanel::buildProfiler() {
    RendererWidgets::performance(
        _app->getRenderer(), _profileStatistic, _profileWindow,
        [this] { buildTimingPlot(); }, [this] { buildResourceUsage(); });
}

RendererDebugPanel::RendererDebugPanel(App* app)
    : Panel(PanelLayout::PANEL_RENDERER_DEBUG), _app(app) {}

RendererDebugPanel::~RendererDebugPanel() {}

void RendererDebugPanel::buildPanel() {
    if (!_app)
        return;

    if (!EditorWidgets::beginPanel(windowName(), openPtr(), ImGuiWindowFlags_NoFocusOnAppearing)) {
        ImGui::End();
        return;
    }

    using RendererWidgets::debugField;
    const auto interaction = [this] {
        if (editorTheme().brand)
            EditorWidgets::heading("Interaction", 1.f);
        else
            ImGui::SeparatorText("Interaction");
        const char* interactionLabels[] = {"Inspect", "Edit", "Force"};
        int interactionMode = static_cast<int>(_app->getInteractionMode());
        if (ImGui::Combo(debugField("##Interaction Mode"), &interactionMode,
                         interactionLabels, 3)) {
            _app->setInteractionMode(
                static_cast<InteractionMode>(interactionMode));
        }
        RendererWidgets::cameraMoveSpeed(_app->inputController().moveSpeed,
                                         nullptr, _app->editorNavigation());
    };

    const auto lighting = [this] {
        if (!EditorWidgets::disclosure("Lighting", "", true))
            return;

        auto* scene = _app->getScene();
        Scene::Prim* defaultLight =
            scene ? scene->getPrimAtPath("/lights/default_directional")
                  : nullptr;
        DirectionalLight light = defaultLight
                                     ? defaultLight->getDirectionalLight()
                                     : _app->getRenderer().light();

        if (_app->hasLinkedStage()) {
            EditorWidgets::hint("Select an authored light or use View > Lighting.");
            return;
        }
        if (ImGui::DragFloat3(debugField("##Sun local ray direction", 12.f),
                              &light.direction.x, 0.02f))
            _app->setLightDirection(light.direction);
        if (ImGui::ColorEdit3(debugField("##Light Color", 12.f), &light.color.x))
            _app->setLightColor(light.color);
        if (ImGui::SliderFloat(debugField("##Light Intensity"), &light.intensity, 0.0f, 10.0f))
            _app->setLightIntensity(light.intensity);
        if (ImGui::ColorEdit3(debugField("##Ambient", 12.f), &light.ambient.x))
            _app->setLightAmbient(light.ambient);
    };
    auto& layout = _app->panelLayout();
    const bool separateSettings = layout.findPanel("Render Settings") != nullptr;
    RendererWidgets::debug(_app->getRenderer(), _app->presentedImageTopDown(),
                           &_app->_renderWireframe, interaction, lighting,
                           separateSettings);
    if (separateSettings && EditorWidgets::disclosure("Draw calls and GPU resources")) {
        if (auto* performance = dynamic_cast<PerformancePanel*>(
                layout.findPanel(PanelLayout::PANEL_PERFORMANCE)))
            performance->buildProfiler();
    }
    ImGui::End();
}

InspectorPanel::InspectorPanel(App* app)
    : Panel(PanelLayout::PANEL_INSPECTOR), _app(app) {}

InspectorPanel::~InspectorPanel() {}

static const char* sceneCaption(const Scene::Prim& prim, bool transient) {
    // Motion Editor stages carry a document UUID so two previews can coexist.
    // Keep the unique path for search, selection and the tooltip.
    const auto& name = prim.getName();
    if (transient && name.size() == 37 && name.compare(0, 5, "Edit_") == 0 &&
        name.find_first_not_of("0123456789abcdef", 5) == std::string::npos)
        return "Motion Edit";
    return name.c_str();
}

void InspectorPanel::buildPanel() {
    if (!EditorWidgets::beginPanel(windowName(), openPtr(), ImGuiWindowFlags_NoFocusOnAppearing)) {
        if (_app)
            _app->_colliders.clearInspection();
        ImGui::End();
        return;
    }

    const bool brand = editorTheme().brand;
    const bool appDetails = brand && !drawPreviewInspector;
    const bool classicApp = !brand && !drawPreviewInspector;
    if (!_app || !_app->hasSelection()) {
        if (_app)
            _app->_colliders.clearInspection();
        if (drawPreviewInspector && drawPreviewInspector(nullptr)) {
            ImGui::End();
            return;
        }
        if (drawPreviewInspector) {
            EditorWidgets::section("Selection");
            ImGui::TextWrapped("Select an object in the viewport or Scene Graph to edit its properties.");
            ImGui::Spacing();
            EditorWidgets::hint(_app && _app->hasLinkedStage()
                ? "Select a USD prim to edit its layout, lens or light in the project layer."
                : "Use Add to create geometry, a camera or a light.");
        } else if (appDetails) {
            EditorWidgets::heading("No selection", EditorTheme::sectionScale);
            ImGui::TextWrapped("Select an object in the viewport or Scene Graph to inspect it.");
        } else {
            EditorWidgets::hint("No selection");
        }
        ImGui::End();
        return;
    }

    const RayPickResult& selection = _app->getSelection();
    Scene::Prim* prim = selection.prim;
    if (prim && drawPreviewInspector && _app->isPreviewPrim(prim) &&
        drawPreviewInspector(prim)) {
        _app->_colliders.clearInspection();
        ImGui::End();
        return;
    }
    if (!prim) {
        _app->_colliders.clearInspection();
        ImGui::SeparatorText("Selection");
        ImGui::TextColored(editorTheme().primary,
                           ICON_FA_LOCK "  ExternalBuffer");
        ImGui::Text("Handle: %u", static_cast<unsigned>(selection.handle));
        ImGui::Text("Instance: %d", selection.instanceIndex);
        ImGui::End();
        return;
    }

    TransformSource source = selection.transformSource;
    _app->getPrimTransformSource(prim, source);
    const auto selectionComponent = prim->getSelectionComponent();
    // Intermediate model frames may have no render handle of their own.
    auto batchCount =
        selectionComponent ? selectionComponent->batchInstanceCount() : 0;
    for (auto* parent = prim->getParent(); parent && !batchCount;
         parent = parent->getParent()) {
        if (const auto metadata = parent->getSelectionComponent())
            batchCount = metadata->batchInstanceCount();
    }
    const bool external = batchCount || source == TransformSource::ExternalBuffer;
    const bool resourceMirror = isResourceNamespacePrim(prim);
    const bool preview = _app->_physicsPreview.active();
    const bool transient = _app->isPreviewPrim(prim);
    const bool linked = _app->hasLinkedStage() && !transient;
    const bool stateLocked = external || resourceMirror || preview ||
        (linked && !_app->canEditScenePrim(prim->getPath(), false));
    const bool locked = stateLocked || transient || linked;
    const bool authoring = _app->_sceneAuthoring && !transient && !linked;
    const bool headerVisibility = brand && drawPreviewInspector && !authoring && !external;
    const auto setVisible = [&](bool visible) {
        if (transient || !_app->_editorAction || _app->_editorAction("state", prim->getPath()))
            prim->setVisible(visible);
    };

    const auto transform = prim->getTransformComponent();
    const auto drawWorldTransform = [&] {
        if (external) {
            ImGui::TextColored(editorTheme().primary,
                               ICON_FA_LOCK "  Owned by ExternalBuffer");
        } else if (!transform) {
            EditorWidgets::hint("No transform data");
        } else {
            glm::vec3 translation(0.0f);
            glm::vec3 rotationDegrees(0.0f);
            glm::vec3 scale(1.0f);
            if (SceneWidgets::decomposeTransform(transform->computeWorldMatrix(),
                                                 translation, rotationDegrees,
                                                 scale)) {
                if (!classicApp) {
                    SceneWidgets::transformFields(translation, rotationDegrees, scale, true);
                } else {
                    ImGui::BeginDisabled();
                    SceneWidgets::transform(translation, rotationDegrees, scale);
                    ImGui::EndDisabled();
                }
            } else {
                EditorWidgets::hint("Transform decomposition unavailable");
            }
        }
    };

    if (!classicApp) {
        if (brand) {
            SceneWidgets::inspectorHeader(sceneCaption(*prim, transient), prim->getPath().c_str(),
                                          SceneWidgets::sceneRole(*prim), resourceMirror);
            if (headerVisibility) {
                const bool visible = prim->isVisible();
                const float side = ImGui::GetFrameHeight();
                EditorWidgets::alignEnd(side);
                if (ImGui::GetCursorScreenPos().y == ImGui::GetItemRectMin().y)
                    ImGui::SetCursorPosY(ImGui::GetCursorPosY() +
                                         (BrandStyle::detailRowHeight * panelScale() - side) * .5f);
                ImGui::BeginDisabled(stateLocked);
                if (EditorWidgets::lineButton("##visibility", visible ? EditorWidgets::Icon::Eye :
                        EditorWidgets::Icon::Hidden, nullptr, {side, side}, false))
                    setVisible(!visible);
                EditorWidgets::itemTooltip(visible ? "Hide object" : "Show object");
                ImGui::EndDisabled();
            }
        } else {
            EditorWidgets::heading(prim->getName().c_str());
            EditorWidgets::propertyRow("Type", primTypeLabel(prim->getType()));
        }
        if (linked)
            EditorWidgets::hint(stateLocked ? "Read-only USD prim" :
                "USD layer editing is limited to static layout, lens and light settings.");
        const bool editable = drawPreviewInspector && !stateLocked && !transient &&
                              _app->_sceneAuthoring && transform && _app->_editorAction &&
                              _app->canEditScenePrim(prim->getPath(), true);
        if (editable && brand)
            SceneWidgets::transformSpace(_showWorld);
        if (editable && !(brand && _showWorld)) {
            EditorWidgets::section(_app->sceneAutoKey() ? "Local transform  /  Auto Key" : "Local transform");
            InspectorTransform local;
            const bool rigid = _app->_colliders.requiresRigidTransform(prim);
            if (readLocalTransform(*prim, *_app, local)) {
                auto rotation = Animation::rotationDegrees(local.rotation);
                auto scale = local.scale;
                try {
                    const bool moved = EditorWidgets::vector3(
                        "Translation", &local.translation.x, SceneWidgets::positionSpeed, false);
                    const bool rotated = EditorWidgets::vector3(
                        "Rotation (degrees)", &rotation.x, SceneWidgets::rotationSpeed, false);
                    const bool scaled = EditorWidgets::vector3(
                        "Scale", &scale.x, SceneWidgets::scaleSpeed, rigid);
                    const bool collapsed = glm::any(glm::equal(scale, glm::vec3(0)));
                    if ((moved || rotated || scaled) && !(local.hasShear && collapsed) &&
                        _app->_editorAction("transform", prim->getPath())) {
                        if (local.sampled) {
                            if (rotated)
                                local.rotation = Animation::rotationFromDegrees(rotation);
                            local.scale = scale;
                            local.writeTRS(*transform);
                        } else if (local.hasShear) {
                            // Reparenting under nonuniform scale can skew the local basis.
                            // Rotate the whole basis or resize its columns without losing shear.
                            auto matrix = prim->computeLocalMatrix();
                            if (rotated) {
                                const auto delta = Animation::rotationFromDegrees(rotation) *
                                                   glm::conjugate(glm::normalize(local.rotation));
                                matrix = glm::mat4_cast(delta) * matrix;
                            }
                            if (scaled)
                                matrix = glm::scale(matrix, scale / local.scale);
                            matrix[3] = glm::vec4(local.translation, 1);
                            prim->setLocalMatrix(matrix);
                        } else if (moved)
                            prim->setLocalTranslation(local.translation);
                        else if (rotated)
                            prim->setLocalRotation(Animation::rotationFromDegrees(rotation));
                        else if (scaled)
                            prim->setLocalScale(scale);
                    }
                    if (prim->hasRigidBodyComponent())
                        EditorWidgets::hint("Use Edit colliders to resize this rigid body.");
                    else if (rigid)
                        EditorWidgets::hint("Rigid bodies require unit scale. Scale a visual child instead.");
                    else if (local.hasShear)
                        EditorWidgets::hint("Local edits preserve shear. Scale must stay nonzero.");
                    else if (collapsed)
                        EditorWidgets::hint("Set each scale axis to a nonzero value to enable the gizmo.");
                } catch (const std::invalid_argument& error) {
                    EditorWidgets::hint(error.what());
                }
            } else {
                using Ops = Scene::XformTokens;
                const auto order = prim->getAttribute<std::vector<std::string>>(Ops::opOrder);
                const auto authored = prim->getAttribute(Ops::scale, glm::vec3(1));
                const auto zeros = glm::equal(authored, glm::vec3(0));
                if (!rigid && glm::any(zeros) &&
                    std::find(order.begin(), order.end(), Ops::scale.str()) != order.end()) {
                    // Repair the active scale op without rewriting the imported order.
                    EditorWidgets::hint("A zero scale axis prevents transform editing.");
                    if (ImGui::Button("Set zero scale axes to 1") &&
                        _app->_editorAction("transform", prim->getPath()))
                        prim->setAttribute(Ops::scale, glm::mix(authored, glm::vec3(1), zeros));
                } else if (!rigid && order.size() == 1 && order.front() == Ops::transform.str() &&
                           transform->computeLocalMatrix()[3][3] == 1.f) {
                    // A collapsed matrix alone cannot recover the authored rotation.
                    EditorWidgets::hint("Cannot separate rotation and scale. Reset keeps the position.");
                    if (ImGui::Button("Reset rotation and scale") &&
                        _app->_editorAction("transform", prim->getPath()))
                        prim->setLocalMatrix(glm::translate(glm::mat4(1), prim->getLocalTranslation()));
                } else
                    EditorWidgets::hint("Transform decomposition unavailable");
            }
            if (auto* parent = prim->getParent();
                parent && !GizmoController::hasUsableBasis(parent->computeWorldMatrix())) {
                EditorWidgets::hint("Restore the parent scale to enable the gizmo.");
            }
        } else {
            SceneWidgets::worldTransformHeader();
            if (drawPreviewInspector && !editable && !linked && _app->hasSceneTransformKeys(prim->getPath()))
                EditorWidgets::hint("Transform keys control this object. Enable Auto Key in Timeline to edit this frame.");
            drawWorldTransform();
        }
    }
    const auto objectDetails = [&] {
        SceneWidgets::primSummary(
            prim->getName().c_str(), prim->getPath().c_str(),
            primTypeLabel(prim->getType()), external,
            prim->getParent() ? prim->getParent()->getPath().c_str() : "None",
            prim->isRenderable() ? "Yes" : "No");
        if (!classicApp && transform)
            componentDetails(*transform, "Transform");
    };
    if (classicApp || (drawPreviewInspector && (!brand || batchCount) &&
                       EditorWidgets::disclosure("Object details")))
        objectDetails();

    if (external) {
        // A batch prim represents the group, not any one body's live state.
        _app->_colliders.clearInspection();
        if (batchCount)
            ImGui::Text("Instances: %u", batchCount);
        if (batchCount && !appDetails) {
            drawMeshInspector(*prim);
            if (prim->hasMaterialBindingComponent()) {
                ImGui::BeginDisabled();
                drawMaterialInspector(*prim);
                ImGui::EndDisabled();
            }
            ImGui::End();
            return;
        }
        if (!batchCount && selection.instanceIndex >= 0)
            ImGui::Text("Instance: %d", selection.instanceIndex);
    } else {
        if (prim->hasRigidBodyComponent()) {
            ImGui::BeginDisabled(linked);
            SceneWidgets::inspectSceneBody(_app->_colliders, *prim,
                                           _app->_physicsPreview.world());
            ImGui::EndDisabled();
        } else if (_app->_inspectSelection) {
            auto [body, motion] = _app->_inspectSelection();
            if (!_app->hasSelection()) {
                ImGui::End();
                return;
            }
            if (body)
                _app->_colliders.inspect(*prim, std::move(body), motion);
            else
                _app->_colliders.clearInspection();
        }
    }

    // Keep the inspected body and its overlays in sync even with Physics collapsed.
    const auto drawPhysics = [&] {
        std::function<void()> editColliders;
        if (authoring && _app->_editorAction)
            editColliders = [&] { _app->_editorAction("colliders", prim->getPath()); };
        SceneWidgets::runtimeDetails(*prim);
        SceneWidgets::physicsSummary(
            *prim, &_app->_colliders.showSelected,
            _app->_colliders.pickedShapeIdx, locked || !authoring, [&] {
                return !_app->_editorAction || _app->_editorAction("velocity", prim->getPath());
            }, editColliders);
    };
    if (!appDetails && !external)
        drawPhysics();

    if (!headerVisibility && EditorWidgets::disclosure("State", "", true)) {
        const bool showPolicies = authoring || !drawPreviewInspector;
        ImGui::BeginDisabled(stateLocked);
        if (showPolicies) {
            bool active = prim->isActive();
            if (SceneWidgets::activeOption(active, authoring) &&
                (!_app->_editorAction || _app->_editorAction("state", prim->getPath())))
                prim->setActive(active);
        }

        // Preview visibility is local to the viewer and bypasses scene history.
        bool visible = prim->isVisible();
        if (SceneWidgets::visibleOption(visible))
            setVisible(visible);

        if (showPolicies) {
            int policy = static_cast<int>(prim->getManipulationPolicy());
            if (SceneWidgets::manipulationOption(policy, authoring) &&
                (!_app->_editorAction || _app->_editorAction("state", prim->getPath())))
                prim->setManipulationPolicy(static_cast<Scene::ManipulationPolicy>(policy));
        }
        ImGui::EndDisabled();
    }
    if (resourceMirror) {
        ImGui::TextDisabled(
            "Resource mirrors are managed by SceneResourceManager.");
    }

    const auto selectionDetails = [&] {
        if (classicApp)
            ImGui::SeparatorText("Selection");
        if (appDetails && selection.handle != InvalidHandle) {
            EditorWidgets::fieldLabel("Renderable handle", 5 * ImGui::GetFontSize(), false);
            ImGui::Text("%u", static_cast<unsigned>(selection.handle));
        }
        if (selectionComponent) {
            componentDetails(*selectionComponent);
            if (SceneWidgets::beginDetails("SelectionPolicy")) {
                const auto yesNo = [](bool value) { return value ? "Yes" : "No"; };

                SceneWidgets::detailLabel("Pickable");
                ImGui::TextUnformatted(yesNo(selectionComponent->isPickable()));
                SceneWidgets::detailLabel("Selectable");
                ImGui::TextUnformatted(yesNo(selectionComponent->isSelectable()));
                SceneWidgets::detailLabel("Manipulatable");
                ImGui::TextUnformatted(
                    yesNo(selectionComponent->isManipulatable()));
                SceneWidgets::detailLabel("Force Draggable");
                ImGui::TextUnformatted(
                    yesNo(selectionComponent->isForceDraggable()));
                SceneWidgets::detailLabel("Interaction Kind");
                ImGui::TextUnformatted(Scene::interactionKindLabel(
                    selectionComponent->interactionKind()));
                SceneWidgets::detailLabel("Metadata");
                ImGui::TextWrapped("env=%d obj=%d body=%d", selectionComponent->envId(),
                                   selectionComponent->objId(), selectionComponent->bodyId());
                if (!selectionComponent->userTag().empty()) {
                    SceneWidgets::detailLabel("Tag");
                    ImGui::TextWrapped("%s", selectionComponent->userTag().c_str());
                }
                ImGui::EndTable();
            }
        } else {
            ImGui::TextDisabled("No SelectionComponent");
        }
    };
    if (classicApp || (!brand && ImGui::CollapsingHeader("Selection details")))
        selectionDetails();

    if (auto articulationRoot = prim->getArticulationComponent();
        articulationRoot && !articulationRoot->hasJointTree() &&
        (!brand || EditorWidgets::disclosure("Articulation"))) {
        if (!brand)
            ImGui::SeparatorText("Articulation");
        componentDetails(*articulationRoot);
        if (SceneWidgets::beginDetails("ArticulationComponent")) {
            SceneWidgets::detailLabel("Root");
            ImGui::TextWrapped("%s",
                               articulationRoot->rootPath().empty()
                                   ? "<none>"
                                   : articulationRoot->rootPath().c_str());
            SceneWidgets::detailLabel("Asset");
            ImGui::TextWrapped("%s",
                               articulationRoot->assetPath().empty()
                                   ? "<none>"
                                   : articulationRoot->assetPath().c_str());
            SceneWidgets::detailLabel("Mesh Assets");
            ImGui::TextWrapped(
                "%s", articulationRoot->meshAssetBasePath().empty()
                          ? "<none>"
                          : articulationRoot->meshAssetBasePath().c_str());
            SceneWidgets::detailLabel("Bodies");
            ImGui::Text("%d", articulationRoot->bodyCount());
            SceneWidgets::detailLabel("Render Prims");
            ImGui::Text("%d", articulationRoot->renderPrimCount());
            SceneWidgets::detailLabel("Split Visual Geoms");
            ImGui::TextUnformatted(articulationRoot->splitVisualGeoms() ? "Yes"
                                                                        : "No");
            ImGui::EndTable();
        }
    }

    if (auto articulation = prim->getArticulationBindingComponent(); articulation &&
        (!brand || EditorWidgets::disclosure("Articulation binding", articulation->bodyName().c_str()))) {
        if (!brand)
            ImGui::SeparatorText("Articulation Binding");
        componentDetails(*articulation);
        if (SceneWidgets::beginDetails("ArticulationBinding")) {
            SceneWidgets::detailLabel("Role");
            ImGui::TextUnformatted(
                Scene::articulationPrimRoleLabel(articulation->role()));
            SceneWidgets::detailLabel("Body Index");
            ImGui::Text("%d", articulation->bodyIndex());
            SceneWidgets::detailLabel("Body Name");
            ImGui::TextWrapped("%s", articulation->bodyName().empty()
                                       ? "<none>"
                                       : articulation->bodyName().c_str());
            SceneWidgets::detailLabel("Root");
            ImGui::TextWrapped(
                "%s", articulation->articulationRootPath().empty()
                          ? "<none>"
                          : articulation->articulationRootPath().c_str());
            ImGui::EndTable();
        }
    }

    if (auto collisionShape = prim->getCollisionShapeComponent(); collisionShape &&
        (!brand || EditorWidgets::disclosure("Collision shape",
                       Scene::collisionShapeTypeLabel(collisionShape->shapeType())))) {
        if (!brand)
            ImGui::SeparatorText("Collision Shape");
        componentDetails(*collisionShape);
        if (SceneWidgets::beginDetails("CollisionShape")) {
            SceneWidgets::detailLabel("Shape");
            ImGui::TextUnformatted(
                Scene::collisionShapeTypeLabel(collisionShape->shapeType()));
            SceneWidgets::detailLabel("Source Geom");
            if (collisionShape->sourceGeomIndex() >= 0)
                ImGui::Text("%d", collisionShape->sourceGeomIndex());
            else
                ImGui::TextUnformatted("Fallback");
            SceneWidgets::detailLabel("Size");
            const glm::vec3& size = collisionShape->size();
            ImGui::TextWrapped("%.4f, %.4f, %.4f", size.x, size.y, size.z);
            SceneWidgets::detailLabel("Local Pos");
            const glm::vec3& localPos = collisionShape->localPosition();
            ImGui::TextWrapped("%.4f, %.4f, %.4f", localPos.x, localPos.y, localPos.z);
            SceneWidgets::detailLabel("Local Rot");
            const glm::quat& localRot = collisionShape->localRotation();
            ImGui::TextWrapped("w %.4f, x %.4f, y %.4f, z %.4f", localRot.w,
                        localRot.x, localRot.y, localRot.z);
            SceneWidgets::detailLabel("From/To");
            ImGui::TextUnformatted(collisionShape->hasFromTo() ? "Yes" : "No");
            if (collisionShape->hasFromTo()) {
                SceneWidgets::detailLabel("From");
                const glm::vec3& from = collisionShape->fromPosition();
                ImGui::TextWrapped("%.4f, %.4f, %.4f", from.x, from.y, from.z);
                SceneWidgets::detailLabel("To");
                const glm::vec3& to = collisionShape->toPosition();
                ImGui::TextWrapped("%.4f, %.4f, %.4f", to.x, to.y, to.z);
            }
            SceneWidgets::detailLabel("Friction");
            ImGui::TextWrapped("static %.4f, dynamic %.4f",
                        collisionShape->staticFriction(),
                        collisionShape->dynamicFriction());
            SceneWidgets::detailLabel("Restitution");
            ImGui::Text("%.4f", collisionShape->restitution());
            SceneWidgets::detailLabel("Condim (unused)");
            if (collisionShape->condim() >= 0)
                ImGui::Text("%d", collisionShape->condim());
            else
                ImGui::TextUnformatted("<none>");
            SceneWidgets::detailLabel("Margin");
            if (collisionShape->margin() >= 0.0f)
                ImGui::Text("%.4f", collisionShape->margin());
            else
                ImGui::TextUnformatted("<none>");
            ImGui::EndTable();
        }
    }

    if (classicApp) {
        ImGui::SeparatorText("Transform");
        if (transform)
            componentDetails(*transform);
        else
            ImGui::TextColored(editorTheme().danger, "Missing TransformComponent");
        drawWorldTransform();
    }

    if (!brand)
        drawMeshInspector(*prim);

    const bool hasMaterial = prim->hasMaterialBindingComponent();
    const bool appearance = !brand ||
        ((prim->hasRenderComponent() || (hasMaterial && !appDetails)) &&
         EditorWidgets::disclosure("Appearance", appDetails ? "Tint" : materialTypeLabel(prim->getMaterial())));
    if (appearance && prim->hasRenderComponent()) {
        if (!brand)
            EditorWidgets::section("Display color");
        auto color = prim->getDisplayColorAlpha().value_or(glm::vec4(1.0f));
        ImGui::BeginDisabled(locked);
        if (ImGui::ColorEdit4(EditorWidgets::fieldId("##Tint", 13), &color.x) &&
            (!_app->_editorAction || _app->_editorAction("tint", prim->getPath())))
            prim->setDisplayColorAlpha(color);
        ImGui::EndDisabled();
    }

    if (appDetails)
        drawMeshInspector(*prim, true);
    if (hasMaterial && (appDetails ? EditorWidgets::disclosure("Material", materialTypeLabel(prim->getMaterial()))
                                   : appearance)) {
        ImGui::BeginDisabled(locked);
        drawMaterialInspector(*prim);
        ImGui::EndDisabled();
    }

    if (appDetails && !external &&
        (prim->hasPhysicsInspectionComponent() || prim->hasRigidBodyComponent() ||
         (prim->hasArticulationComponent() && prim->getArticulationComponent()->hasJointTree())) &&
        EditorWidgets::disclosure("Physics"))
        drawPhysics();

#ifdef KANGENGINE_USE_USD
    if (linked && (prim->hasLightComponent() || prim->hasCameraComponent())) {
        const auto& path = prim->getPath();
        const bool editable = !stateLocked && _app->_editorAction &&
            Scene::USDSceneIO::canEditSettings(_app->linkedStage(), path);
        if (!editable)
            EditorWidgets::hint("USD settings require a static, unconnected camera or light.");
        ImGui::BeginDisabled(!editable);
        if (const auto light = prim->getLightComponent()) {
            ImGui::SeparatorText("Light");
            auto value = light->colorIntensity();
            if (SceneWidgets::light(&value.x, value.w) && _app->_editorAction("light", path))
                light->setColorIntensity(value);
        } else if (const auto camera = prim->getCameraComponent()) {
            ImGui::SeparatorText("Camera");
            float fov = camera->verticalFovDegrees();
            float nearPlane = camera->nearPlane();
            float farPlane = camera->farPlane();
            bool changed = ImGui::SliderFloat("Vertical FOV", &fov, 1.f, 179.f, "%.1f deg");
            changed |= ImGui::DragFloat("Near Plane", &nearPlane, 0.01f, 0.001f, FLT_MAX);
            changed |= ImGui::DragFloat("Far Plane", &farPlane, 0.1f, 0.001f, FLT_MAX);
            if (changed && _app->_editorAction("lens", path))
                camera->setPerspective(fov, nearPlane, farPlane);
        }
        ImGui::EndDisabled();
    } else
#endif
    if (prim->getType() == Scene::PrimType::Light) {
        ImGui::SeparatorText("Light");
        drawLightComponentEditor(
            *prim, !locked && (authoring || prim->hasLightComponent()));
    } else if (prim->getType() == Scene::PrimType::Camera) {
        ImGui::SeparatorText("Camera");
        drawCameraComponentEditor(
            _app, *prim, !locked && (authoring || prim->hasCameraComponent()));
        if (authoring && !locked && !_app->hasSceneTransformKeys(prim->getPath()) &&
            ImGui::Button("Apply Viewport Camera"))
            applyViewportCamera(*prim, _app->getCamera());
    }

    if (prim->getType() == Scene::PrimType::Resource) {
        ImGui::SeparatorText("Resource");
        ImGui::BeginDisabled(linked);
        drawResourceComponentEditor(_app, *prim);
        ImGui::EndDisabled();
    }

    // The raw component dump and attribute sort are only needed on demand.
    if (brand) {
        if (EditorWidgets::disclosure("Object details")) {
            objectDetails();
            if (!appDetails) {
                drawMeshInspector(*prim);
                if (EditorWidgets::disclosure("Selection details"))
                    selectionDetails();
            }
        }
        if (appDetails && EditorWidgets::disclosure("Selection details"))
            selectionDetails();
        if (!EditorWidgets::disclosure("Attributes")) {
            ImGui::End();
            return;
        }
    } else {
        ImGui::SeparatorText("Attributes");
    }
    // Cache only names. Values and xform operations can change during playback.
    const auto& custom = prim->customAttributes();
    const size_t count = custom.size() + (transform ? transform->localOps().size() : 0);
    if (_attributeNames.size() != count ||
        !std::all_of(_attributeNames.begin(), _attributeNames.end(),
                     [&](const auto& name) { return prim->hasAttribute(name); })) {
        _attributeNames.clear();
        _attributeNames.reserve(count);
        for (const auto& entry : custom)
            _attributeNames.push_back(entry.first);
        if (transform)
            for (const auto& entry : transform->localOps())
                _attributeNames.push_back(entry.first);
        std::sort(_attributeNames.begin(), _attributeNames.end(),
                  [](const auto& a, const auto& b) { return a.str() < b.str(); });
    }
    const auto* order = prim->findAttribute(Scene::XformTokens::opOrder);
    const auto activeOp = [&](const Scene::Token& token) {
        if (order) {
            const auto& ops = std::get<std::vector<std::string>>(*order);
            return std::find(ops.begin(), ops.end(), token.str()) != ops.end();
        }
        const auto& ops = Scene::XformTokens::defaultOpOrder;
        return std::find(ops.begin(), ops.end(), token) != ops.end();
    };
    if (_attributeNames.empty()) {
        ImGui::TextDisabled("No attributes");
    } else if (ImGui::BeginTable("PrimAttributes", 2,
                                 ImGuiTableFlags_BordersInnerH |
                                     ImGuiTableFlags_Resizable |
                                     ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Property", ImGuiTableColumnFlags_WidthStretch,
                                0.42f);
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch,
                                0.58f);
        ImGui::TableHeadersRow();
        for (const auto& token : _attributeNames) {
            ImGui::PushID(static_cast<int>(token.id()));
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            const bool inactiveXform =
                Scene::XformTokens::isXformAttribute(token) &&
                token != Scene::XformTokens::opOrder &&
                !activeOp(token);
            if (inactiveXform)
                ImGui::TextDisabled("%s  (inactive)", token.str().c_str());
            else
                ImGui::TextWrapped("%s", token.str().c_str());
            ImGui::TableSetColumnIndex(1);
            const bool editable =
                authoring && !locked &&
                !Scene::XformTokens::isXformAttribute(token);
            if (const auto* value = prim->findAttribute(token))
                drawAttributeValue(*prim, token, *value, editable);
            ImGui::PopID();
        }
        ImGui::EndTable();
    }

    ImGui::End();
}

MenuBarPanel::MenuBarPanel(App* app) : Panel("Menu Bar"), _app(app) {}

MenuBarPanel::~MenuBarPanel() {}

std::string MenuBarPanel::addScenePrim(App& app, const std::string& kind) {
    if (app.hasLinkedStage())
        throw std::invalid_argument("Cannot add prims to a linked USD scene");
    if (app._editorAction && !app._editorAction("can_add", ""))
        return {};
    const char* parent = kind == "Camera" ? "/cameras" : "/lights";
    const bool newParent = !app.getScene()->getPrimAtPath(parent);
    Scene::Prim* prim = nullptr;
    if (kind == "Camera")
        prim = addCameraPrim(&app);
    else if (kind == "Directional")
        prim = addLightPrim(&app, Scene::LightType::Directional);
    else if (kind == "Point")
        prim = addLightPrim(&app, Scene::LightType::Point);
    else if (kind == "Spot")
        prim = addLightPrim(&app, Scene::LightType::Spot);
    else if (kind == "Rect")
        prim = addLightPrim(&app, Scene::LightType::Rect);
    else if (kind == "Dome")
        prim = addLightPrim(&app, Scene::LightType::Dome);
    else
        throw std::invalid_argument("Unknown scene object type");
    if (prim && app._editorAction)
        app._editorAction("created", newParent ? parent : prim->getPath());
    return prim ? prim->getPath() : "";
}

void MenuBarPanel::saveSceneFile(const std::string& path) {
    try {
        _app->saveScene(path);
    } catch (const std::exception& error) {
        _app->_sceneFileError = error.what();
    }
}

namespace {
#ifdef KANGENGINE_USE_USD
constexpr auto sceneFilters = ".kscene,.usd,.usda,.usdc";
#else
constexpr auto sceneFilters = ".kscene";
#endif
} // namespace

void MenuBarPanel::openSceneDialog() {
    _sceneDialog = "OpenScene";
    FileDialogService::instance().openFile(
        _sceneDialog, "Open scene", sceneFilters,
        std::filesystem::path(_app->_scenePath).parent_path().string());
}

namespace {

// Small vector previews stay sharp at the editor's current DPI.
void samplePreview(ImDrawList& draw, std::string_view id, ImVec2 center, float em) {
    const auto point = [&](float x, float y) {
        return ImVec2(center.x + x * em, center.y + y * em);
    };
    const auto accent = ImGui::GetColorU32(ImGuiCol_CheckMark);
    const auto guide = ImGui::GetColorU32(ImGuiCol_Text, 0.45f);
    const auto line = [&](ImVec2 a, ImVec2 b, ImU32 color) {
        draw.AddLine(a, b, color, 0.12f * em);
    };
    if (id == "physics") {
        line(point(-1.25f, 1), point(1.25f, 1), guide);
        auto ball = editorTheme().warning;
        for (int i = 0; i < 3; ++i) {
            ball.w = 0.25f + 0.375f * i;
            draw.AddCircleFilled(point(-0.64f, i * 0.72f - 0.9f), 0.4f * em,
                                 ImGui::GetColorU32(ball));
        }
        draw.AddRectFilled(point(0, 0), point(1, 1), accent, 0.12f * em);
    } else if (id == "walk") {
        draw.AddCircleFilled(point(0.28f, -1.1f), 0.29f * em, accent);
        const auto hip = point(-0.14f, 0.14f);
        const auto chest = point(0.12f, -0.65f);
        line(chest, hip, accent);
        line(chest, point(-0.87f, 0), guide);
        line(chest, point(0.87f, -0.23f), accent);
        line(hip, point(-0.97f, 1.05f), guide);
        line(hip, point(0.58f, 0.38f), accent);
        line(point(0.58f, 0.38f), point(0.83f, 1.05f), accent);
    } else {
        for (int side : {-1, 1}) {
            const auto color = side < 0 ? guide : accent;
            const float x = side * 0.82f;
            const auto joint = point(x * 0.65f, 0);
            line(point(x, -1), joint, color);
            line(joint, point(x, 1), color);
            for (auto p : {point(x, -1), joint, point(x, 1)})
                draw.AddCircleFilled(p, 0.22f * em, color);
        }
    }
}

} // namespace

void MenuBarPanel::loadLogo() {
    constexpr auto path = "branding/favicon-512.png";
    if (!_logo && assetExists(path))
        _logo = _app->getGraphicsDevice()->createTexture(getAssetPath(path));
}

std::pair<std::string, std::string> MenuBarPanel::welcome() {
    constexpr auto title = "Welcome to KangEngine";
    const auto* viewport = ImGui::GetMainViewport();
    const float em = ImGui::GetFontSize();
    const float width = std::min(52 * em, viewport->WorkSize.x * 0.94f);
    const bool compact = width < 42 * em;
    std::string motion;
    if (!ImGui::IsPopupOpen(title)) {
        _recentFiles = _app->preferences().recentFiles();
        loadLogo();
        ImGui::OpenPopup(title);
    }
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, {0.5f, 0.5f});
    ImGui::SetNextWindowSize({width, 0});
    ImGui::SetNextWindowSizeConstraints({0, 0}, {width, viewport->WorkSize.y * 0.94f});
    ImGui::SetNextWindowBgAlpha(1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,
                        {std::floor(1.4f * em), std::floor(1.2f * em)});
    ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, em * 0.7f);
    std::string action;
    if (ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_NoTitleBar |
                               ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize)) {
        if (_logo) {
            ImGui::Image(_app->uiTextureId(_logo.get()), {3 * em, 3 * em});
            ImGui::SameLine();
        }
        ImGui::BeginGroup();
        EditorWidgets::heading("KangEngine", EditorTheme::titleScale);
        ImGui::TextDisabled("Scene & Motion Editor");
        ImGui::EndGroup();
        ImGui::Spacing();

        // Each row is one hit target, including its format or task hint.
        const auto row = [&](const char* id, const char* icon, const char* label,
                             const char* hint) {
            const auto pos = ImGui::GetCursorScreenPos();
            const float w = ImGui::GetContentRegionAvail().x;
            const float h = 4.2f * em;
            if (ImGui::InvisibleButton(id, {w, h}, ImGuiButtonFlags_EnableNav))
                action = id;
            auto* draw = ImGui::GetWindowDrawList();
            const bool hovered = ImGui::IsItemHovered() || ImGui::IsItemFocused();
            const auto bg = ImGui::IsItemActive() ? ImGuiCol_ButtonActive :
                            hovered ? ImGuiCol_ButtonHovered : ImGuiCol_FrameBg;
            const ImVec2 end{pos.x + w, pos.y + h};
            draw->AddRectFilled(pos, end, ImGui::GetColorU32(bg), em * 0.45f);
            const auto accent = ImGui::GetColorU32(ImGuiCol_CheckMark);
            draw->AddRect(pos, end, hovered ? accent : ImGui::GetColorU32(ImGuiCol_Border),
                          em * 0.45f);
            if (icon)
                draw->AddText({pos.x + em, pos.y + (h - em) / 2}, accent, icon);
            else
                samplePreview(*draw, id, {pos.x + 2.1f * em, pos.y + h / 2}, em);
            const float x = pos.x + (icon ? 2.65f : 4.2f) * em;
            draw->PushClipRect(pos, end, true);
            draw->AddText({x, pos.y + 0.92f * em}, ImGui::GetColorU32(ImGuiCol_Text), label);
            draw->AddText({x, pos.y + 2.26f * em}, ImGui::GetColorU32(ImGuiCol_Text, 0.68f), hint);
            draw->PopClipRect();
        };
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {em, std::floor(em * 0.55f)});
        if (ImGui::BeginTable("Start", compact ? 1 : 2, ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableNextColumn();
            EditorWidgets::section("Start");
            row("empty", ICON_FA_CUBE, "New Project", "Empty 3D workspace");
            row("project", ICON_FA_FOLDER_OPEN, "Open Project", "Continue editing a .kproj");
            row("scene", ICON_FA_FOLDER_OPEN, "Open Scene", "Browse scene files");
            row("edit", ICON_FA_FILE, "Open Motion", "Preview BVH / FBX or import NPZ");
            ImGui::TableNextColumn();
            EditorWidgets::section("Explore");
            row("walk", nullptr, "Edit a Walk", "Pose a character with IK");
            row("physics", nullptr, "Ball Drop", "Simulate rigid bodies");
            row("retarget", nullptr, "Retarget Motion", "Character or robot");
            ImGui::EndTable();
        }
        if (!_recentFiles.empty()) {
            EditorWidgets::section("Recent files");
            ImGui::SameLine();
            if (ImGui::SmallButton("Clear")) {
                _app->preferences().clearRecentFiles();
                _recentFiles.clear();
            }
            for (const auto& file : _recentFiles) {
                const std::filesystem::path path(file);
                ImGui::PushID(file.c_str());
                if (ImGui::Selectable(path.filename().string().c_str())) {
                    motion = file;
                    action = "recent";
                }
                ImGui::SetItemTooltip("%s", file.c_str());
                ImGui::PopID();
            }
        }
        ImGui::Spacing();
        ImGui::TextDisabled("Esc   Start empty");
        if (!compact)
            ImGui::SameLine();
        ImGui::TextDisabled("?   Keyboard and mouse help");
        ImGui::PopStyleVar();
        // Keep the modal open on key-down so the same Escape cannot request exit.
        if (ImGui::IsKeyReleased(ImGuiKey_Escape))
            action = "empty";
        if (!action.empty())
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    ImGui::PopStyleVar(2);
    return {action, motion};
}

void MenuBarPanel::buildPanel() {
    auto& dialog = FileDialogService::instance();
    const bool brand = _app && editorTheme().brand;
    if (EditorWidgets::beginToolbar(brand)) {
        if (brand) {
#ifdef __APPLE__
            if (const auto& native = _app->_panelManager.macEditor)
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + native->layoutTitlebar(ImGui::GetWindowHeight()));
#endif
            loadLogo();
        }
        const bool authoring = _app && _app->_sceneAuthoring;
        const bool editable = authoring && !_app->_physicsPreview.active();
        const bool menus = !brand || EditorWidgets::beginApplicationMenu(
            _logo ? _app->uiTextureId(_logo.get()) : 0);
        bool exitRequested = false;
        if (menus && ImGui::BeginMenu("File")) {
            if (authoring && drawFileTools) {
                drawFileTools();
                ImGui::Separator();
            } else if (authoring) {
                const bool native = _app->getWindow() && _app->getScene() &&
                                    _app->getScene()->getBackendType() ==
                                        Scene::BackendType::Native;
                const std::filesystem::path file = native ? _app->_scenePath : "";
                if (ImGui::MenuItem("Open...", nullptr,
                                    false, native && _app->getRasterizer()))
                    openSceneDialog();
                const bool save =
                    ImGui::MenuItem("Save", nullptr,
                                    false, native && editable);
                const bool saveAs =
                    ImGui::MenuItem("Save As...",
                                    nullptr, false, native && editable);
                if (saveAs || (save && file.empty())) {
                    _sceneDialog = "SaveScene";
                    dialog.openSave(_sceneDialog, "Save scene", sceneFilters,
                                    file.parent_path().string(),
                                    file.empty() ? "scene.kscene"
                                                 : file.filename().string());
                } else if (save) {
                    saveSceneFile(_app->_scenePath);
                }
                ImGui::Separator();
            }
            exitRequested = ImGui::MenuItem("Exit");
            ImGui::EndMenu();
        }
        const auto& io = ImGui::GetIO();
        const bool available = !io.WantTextInput && !ImGui::IsAnyItemActive() &&
                               !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup);
#ifdef __APPLE__
        if (_app) {
            auto& layout = _app->_panelManager;
            if (auto& native = layout.macEditor) {
                const auto action = native->takeCommand(available, editable);
                if (action == "exit")
                    exitRequested = true;
                else if (action == "preferences")
                    _app->_preferences->openWindow();
                else if (action == "help")
                    _app->_showShortcutHelp = !_app->_showShortcutHelp;
                else if (action == "reset")
                    layout.resetLayout();
                else if (!action.empty() && editable && _app->_editorAction)
                    _app->_editorAction(action, "");
            }
        }
#endif
        if (exitRequested && _app && (!_app->_editorAction || !_app->_editorAction("exit", "")))
            _app->requestClose();
        if (_app && _app->_editorAction) {
            const bool shortcut = io.KeyCtrl || (io.ConfigMacOSXBehaviors && io.KeySuper);
            if (available && !io.KeyMods && ImGui::IsKeyPressed(ImGuiKey_F, false) &&
                !ImGui::IsAnyMouseDown() && !_app->_gizmo.isUsing())
                _app->_editorAction("frame_selection", "");
            if (editable && shortcut && available) {
                if (ImGui::IsKeyPressed(ImGuiKey_Z, false))
                    _app->_editorAction(io.KeyShift ? "redo" : "undo", "");
                else if (ImGui::IsKeyPressed(ImGuiKey_Y, false))
                    _app->_editorAction("redo", "");
                else if (!io.KeyAlt && ImGui::IsKeyPressed(ImGuiKey_S, false))
                    _app->_editorAction(io.KeyShift ? "save_as" : "save", "");
            }
            if (menus && ImGui::BeginMenu("Edit")) {
                _app->_editorAction("menu", "");
                ImGui::EndMenu();
            }
        }
        if (menus && authoring) {
            auto drawShapes = [&] {
                if (_app->_editorAction && _app->_editorAction("add_menu", ""))
                    ImGui::Separator();
            };
            if (const auto* kind = SceneWidgets::addMenu(
                    editable && !_app->hasLinkedStage(), false, drawShapes))
                addScenePrim(*_app, kind);
        }
        if (menus && _app)
            _app->_preferences->menu();
        if (menus && _app)
            _app->_panelManager.viewMenu();
        if (menus && ImGui::BeginMenu("Help")) {
            const bool shortcutHelpOpen = _app && _app->_showShortcutHelp;
            if (ImGui::MenuItem("Keyboard & Mouse Help", "?", shortcutHelpOpen,
                                _app != nullptr)) {
                _app->_showShortcutHelp = !shortcutHelpOpen;
            }
            ImGui::EndMenu();
        }
        if (brand && menus)
            ImGui::EndPopup();
        if (_app && _app->_editorAction)
            _app->_editorAction("title", "");
        if (_app && _app->getUILayoutMode() != UILayoutMode::Editor) {
            if (auto* target = _app->manipulationTarget(_app->getSelection()))
                _app->setInteractionMode(RendererWidgets::transformMenuBar(
                    _app->getInteractionMode(), _app->_gizmo,
                    !_app->_colliders.requiresRigidTransform(target)));
        }
        if (_app) {
            const auto mode = _app->playbackMode();
            auto& panels = _app->_panelManager;
            panels.layoutButtons([this, mode, &panels](float right) {
#ifdef KANGENGINE_USE_PHYSX
                using Action = Scene::ScenePhysicsPreview::Action;
                auto* gap = &panels.toolbarGaps.playback;
                if (mode == App::PlaybackMode::Simulation) {
                    const bool running = !_app->isSimulationPaused();
                    const auto action = SceneWidgets::physicsControls(
                        right, running, std::nullopt, nullptr, gap);
                    if (action == Action::Toggle)
                        _app->setSimulationPaused(running);
                    else if (action == Action::Step) {
                        _app->setSimulationPaused(true);
                        _app->requestSimulationStep();
                    }
                } else if (mode == App::PlaybackMode::Preview) {
                    auto& preview = _app->_physicsPreview;
                    if (auto action = SceneWidgets::physicsControls(
                            right, preview.running(), preview.active(),
                            preview.error().c_str(), gap))
                        preview.apply(*action, *_app->getScene()->getRootPrim(),
                                      _app->_upAxis);
                }
#endif
            }, _app->_preferences->showFPS(),
               mode == App::PlaybackMode::Simulation || mode == App::PlaybackMode::Preview);
#ifdef __APPLE__
            if (auto& native = panels.macEditor) {
                const bool enabled = brand && !ImGui::IsAnyItemActive() &&
                                     !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup);
                native->setDragAreas(panels.toolbarGaps, ImGui::GetWindowHeight(),
                                     EditorWidgets::toolbarInset(), enabled);
            }
#endif
        }

        ImGui::EndMainMenuBar();
    }

    if (_app) {
        _app->_panelManager.workspaceBar();
        _app->_preferences->draw();
    }

    if (!_sceneDialog.empty()) {
        const auto result = dialog.display(_sceneDialog);
        if (result.path) {
            if (_sceneDialog == "OpenScene")
                _sceneToOpen = *result.path;
            else
                saveSceneFile(*result.path);
        }
        if (result.finished)
            _sceneDialog.clear();
    }
    if (!_sceneToOpen.empty()) {
        const auto warning = _app->sceneOpenWarning();
        bool open = warning.empty();
        if (!open) {
            constexpr auto title = "Open another scene?";
            if (!ImGui::IsPopupOpen(title))
                ImGui::OpenPopup(title);
            if (ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
                ImGui::TextUnformatted(warning.c_str());
                const bool cancel = ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape);
                ImGui::SetItemDefaultFocus();
                ImGui::SameLine();
                open = !cancel && ImGui::Button("Discard and Open");
                if (cancel)
                    _sceneToOpen.clear();
                if (cancel || open)
                    ImGui::CloseCurrentPopup();
                ImGui::EndPopup();
            }
        }
        if (open)
            _app->_pendingScenePath = std::exchange(_sceneToOpen, {});
    }
    if (_app && !_app->_sceneFileError.empty()) {
        ImGui::OpenPopup("Scene file error");
        if (ImGui::BeginPopupModal("Scene file error", nullptr,
                                   ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted(_app->_sceneFileError.c_str());
            if (ImGui::Button("OK")) {
                _app->_sceneFileError.clear();
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
    }
}

ViewportPanel::ViewportPanel(App* app, Camera* camera, std::string name,
                             std::string cameraLabel)
    : Panel(std::move(name)), _app(app), _camera(camera),
      _cameraLabel(std::move(cameraLabel)) {
    setOpen(false);
}

ViewportPanel::~ViewportPanel() {}

void ViewportPanel::setCameraLabel(std::string cameraLabel) {
    _cameraLabel = std::move(cameraLabel);
}

std::pair<ImVec2, ImVec2> ViewportPanel::toolBounds() const {
    if (!_app || !_app->_sceneAuthoring || !editorTheme().brand)
        return {_imageMin, _imageSize};
    // Anchor the mode switcher to the panel. Keep the bottom toolbar aligned
    // with the image so preview actions and ghost labels can reserve its space.
    const float bottom = _imageMin.y + _imageSize.y;
    return {_contentMin, ImVec2(_contentSize.x, bottom - _contentMin.y)};
}

void ViewportPanel::buildPanel() {
    _hovered = false;
    _focused = false;
    _viewGuizmoCapturesMouse = false;
    const bool brand = editorTheme().brand;
    if (brand)
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    const bool visible = EditorWidgets::beginPanel(windowName(), openPtr());
    if (brand)
        ImGui::PopStyleVar();
    if (!visible) {
        _contentSize = {0.0f, 0.0f};
        ImGui::End();
        return;
    }

    _focused = ImGui::IsWindowFocused();
    if (drawHeader && brand) {
        const auto start = ImGui::GetCursorPos();
        const auto& style = ImGui::GetStyle();
        ImGui::Indent(style.WindowPadding.x);
        ImGui::SetCursorPosY(start.y + style.ItemSpacing.y);
        drawHeader();
        ImGui::Unindent(style.WindowPadding.x);
        if (ImGui::GetCursorPosY() <= start.y + style.ItemSpacing.y)
            ImGui::SetCursorPos(start);
    } else if (drawHeader)
        drawHeader();
    const bool backdrop = _app && _app->getRasterizer() && _app->getRenderer().native().viewportGradient &&
                          _app->getRenderer().viewSettings().mode == RenderViewMode::RGB;
    {
        EditorWidgets::ScopedColors colors;
        if (backdrop) {
            const auto& settings = _app->getRenderer().settings();
            const auto rgb = glm::pow(glm::vec3(defaultBackground) * settings.exposure,
                                      glm::vec3(1.f / ImMax(.01f, settings.gamma)));
            colors.push(ImGuiCol_WindowBg, {rgb.r, rgb.g, rgb.b, 1.f});
            colors.push(ImGuiCol_Border, {0, 0, 0, 0});
        }
        RendererWidgets::viewport(_app ? _app->getPresentedTexture() : nullptr,
                                  _app && _app->presentedImageTopDown(),
                                  _contentMin, _contentSize, _imageMin, _imageSize);
    }

    if (_app) {
        _app->renderSceneColliders(_imageMin, _imageSize,
                                   ImGui::GetWindowDrawList());
        const bool picking = _app->getRenderer().capabilities().screenPicking;
        auto* target = _app->manipulationTarget(_app->getSelection());
        const auto [origin, size] = toolBounds();
        const auto mode = RendererWidgets::viewportToolbox(
            origin, size, _app->getInteractionMode(), _app->_gizmo,
            {picking, picking && !_app->_physicsPreview.active(), picking,
             !_app->_colliders.requiresRigidTransform(target)},
            _cameraLabel.c_str(), &_bottomToolSize);
        if (mode != _app->getInteractionMode())
            _app->setInteractionMode(mode);

        _viewGuizmoCapturesMouse =
            _camera && _app->_preferences->showAxes() &&
            RendererWidgets::viewGizmo(*_camera, origin, size,
                                       panelScale());
    }

    const ImVec2 imageMax(_imageMin.x + _imageSize.x,
                          _imageMin.y + _imageSize.y);
    _hovered = ImGui::IsWindowHovered() &&
               ImGui::IsMouseHoveringRect(_imageMin, imageMax);
    if (_app && _camera)
        _app->renderSelectionGizmo(*_camera, _imageMin, _imageSize,
                                   ImGui::GetWindowDrawList());
    if (drawOverlay && _imageSize.x > 0 && _imageSize.y > 0)
        drawOverlay();
    if (_app && _hovered && !hoverLabel.empty() && !_viewGuizmoCapturesMouse &&
        !ImGui::IsAnyMouseDown() && !_app->_gizmo.isOver()) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        if (_app->_panelManager.showTooltips)
            ImGui::SetTooltip("%s", hoverLabel.c_str());
    }
    ImGui::End();
}

CameraViewPanel::CameraViewPanel(App* app, std::string name)
    : Panel(std::move(name)), _app(app) {
    setOpen(false);
}

CameraViewPanel::~CameraViewPanel() {}

void CameraViewPanel::configureOutput(int width, int height, bool includeDebug) {
    constexpr int minPixels = 2, maxPixels = 8192;
    if (width < minPixels || height < minPixels ||
        width > maxPixels || height > maxPixels)
        throw std::invalid_argument("Output dimensions must be " +
            std::to_string(minPixels) + " to " + std::to_string(maxPixels) + " pixels");
    _outputWidth = width;
    _outputHeight = height;
    _includeDebug = includeDebug;
}

const Camera& CameraViewPanel::currentView() const {
    return _app->syncActiveSceneCameraView() ? _app->_sceneCamera : _app->getCamera();
}

Backend::Texture* CameraViewPanel::renderPreview(int width, int height,
                                                float aspect, bool transparent,
                                                RenderImage* capture) {
    if (!_outputWidth)
        return _app->renderActiveSceneCameraPreview(width, height, aspect, capture);
    return _app->renderCameraPreview(_locked ? _locked->camera : currentView(),
                                     width, height, aspect, _includeDebug,
                                     transparent, capture);
}

RenderImage CameraViewPanel::captureOutput(bool transparent) {
    RenderImage image;
    if (!_outputWidth ||
        !renderPreview(_outputWidth, _outputHeight, 0, transparent, &image))
        throw std::runtime_error("Camera output unavailable");
    return image;
}

void CameraViewPanel::drawFraming(Scene::Prim*& activeCamera) {
    ImGui::BeginDisabled(!_app->_sceneAuthoring || _app->physicsPreviewActive() ||
                         _app->hasLinkedStage() || _locked.has_value());
    const bool brand = editorTheme().brand;
    const float width = ImGui::GetContentRegionAvail().x;
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const bool pair = activeCamera && width >= 2 * EditorWidgets::buttonWidth("New from View") + gap;
    const float cell = !brand ? 0.f : pair ? (width - gap) * .5f : -1.f;
    if (EditorWidgets::button("New from View", "neutral", cell)) {
        auto path = MenuBarPanel::addScenePrim(*_app, "Camera");
        if (auto* camera = path.empty() ? nullptr : _app->getScene()->getPrimAtPath(path)) {
            _app->setActiveSceneCamera(camera);
            activeCamera = camera;
        }
    }
    ImGui::EndDisabled();
    if (activeCamera) {
        if (!brand || pair)
            ImGui::SameLine();
        if (EditorWidgets::button("Inspect", "neutral", cell)) {
            _app->selectPrim(activeCamera);
            auto& layout = _app->panelLayout();
            layout.setPanelOpen(PanelLayout::PANEL_INSPECTOR, true);
            if (auto* inspector = layout.findPanel(PanelLayout::PANEL_INSPECTOR))
                ImGui::SetWindowFocus(inspector->windowName());
        }
        ImGui::SetItemTooltip("Edit the lens or apply the viewport in Inspector.");
    }
    bool locked = _locked.has_value();
    if (EditorWidgets::checkbox("Lock view", &locked)) {
        if (locked)
            _locked = LockedView{currentView(), _app->activeSceneCameraPath()};
        else
            unlock();
    }
    EditorWidgets::sameLineIfFits(EditorWidgets::checkboxWidth("Thirds"));
    EditorWidgets::checkbox("Thirds", &_thirds);
    EditorWidgets::checkbox("Match output", &_matchOutput);
    if (brand)
        EditorWidgets::alignEnd(ImGui::CalcTextSize("0000 x 0000").x);
    else
        ImGui::SameLine();
    ImGui::TextDisabled("%d x %d", _outputWidth, _outputHeight);
}

void CameraViewPanel::buildPanel() {
    if (!EditorWidgets::beginPanel(windowName(), openPtr(), ImGuiWindowFlags_NoFocusOnAppearing)) {
        ImGui::End();
        return;
    }

    if (!_app || !_app->getScene()) {
        ImGui::TextDisabled("No scene");
        ImGui::End();
        return;
    }

    auto* scene = _app->getScene();
    Scene::Prim* activeCamera = _locked
        ? (_locked->path.empty() ? nullptr : scene->getPrimAtPath(_locked->path))
        : _app->activeSceneCameraPrim();
    if (!isCameraPrim(activeCamera))
        activeCamera = nullptr;

    std::string currentLabel = _outputWidth ? "Viewport Camera" : "No active scene camera";
    if (activeCamera)
        currentLabel = cameraDisplayName(activeCamera);
    else if (_locked && !_locked->path.empty())
        currentLabel = _locked->path + " (snapshot)";
    bool hasCamera = activeCamera != nullptr;
    ImGui::BeginDisabled(_locked.has_value());
    ImGui::SetNextItemWidth(_outputWidth ? -1.f : std::min(360.f, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo(_outputWidth ? "##Camera" : "Camera", currentLabel.c_str())) {
        const auto cameras = collectCameraPrims(scene);
        hasCamera = !cameras.empty();
        if (_outputWidth && ImGui::Selectable("Viewport Camera", !activeCamera)) {
            _app->clearActiveSceneCamera();
            activeCamera = nullptr;
        }
        for (Scene::Prim* camera : cameras) {
            const bool selected = camera == activeCamera;
            const std::string label = cameraDisplayName(camera);
            if (ImGui::Selectable(label.c_str(), selected)) {
                _app->setActiveSceneCamera(camera);
                activeCamera = camera;
            }
            if (selected)
                ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    } else if (!_outputWidth && !activeCamera) {
        // The standalone panel distinguishes an empty scene from no selection.
        hasCamera = hasCameraPrim(scene->getRootPrim());
    }

    ImGui::EndDisabled();
    // Reserve the same space for both framing modes so toggling Match output
    // never moves its own controls into or out of the popup.
    const bool compact = _outputWidth && editorTheme().brand &&
        ImGui::GetContentRegionAvail().y < 9 * ImGui::GetFrameHeightWithSpacing();
    bool screenshotRequested = false;
    if (compact) {
        if (EditorWidgets::button("Framing...", "neutral", -1.f,
                                  "Camera, composition guides and capture size"))
            ImGui::OpenPopup("##Framing");
        ImGui::SetNextWindowSizeConstraints({18 * ImGui::GetFontSize(), 0}, {FLT_MAX, FLT_MAX});
        if (ImGui::BeginPopup("##Framing")) {
            drawFraming(activeCamera);
            if (!_matchOutput)
                screenshotRequested = _controls.draw();
            ImGui::EndPopup();
        }
    } else if (_outputWidth) {
        drawFraming(activeCamera);
    } else if (!hasCamera) {
        ImGui::TextDisabled("No CameraComponent in scene");
        ImGui::End();
        return;
    }

    const bool match = _outputWidth && _matchOutput;
    if (!compact && !match)
        screenshotRequested = _controls.draw();

    if (!activeCamera && !_outputWidth) {
        ImGui::TextDisabled("Select a camera to preview");
        ImGui::End();
        return;
    }

    ImVec2 imageMin, imageSize;
    const float aspectOverride = match ? float(_outputWidth) / _outputHeight
                                       : _controls.aspect();
    _controls.fit(imageMin, imageSize, aspectOverride);

    const int width = std::max(1, static_cast<int>(imageSize.x));
    const int height = std::max(1, static_cast<int>(imageSize.y));
    Backend::Texture* texture =
        renderPreview(width, height, aspectOverride);
    if (!texture || texture->getWidth() <= 0 || texture->getHeight() <= 0) {
        ImGui::TextDisabled("Camera preview unavailable");
        ImGui::End();
        return;
    }
    if (screenshotRequested) {
        const ImVec2 captureSize = _controls.captureSize(imageSize);
        const int captureWidth = std::max(1, static_cast<int>(captureSize.x));
        const int captureHeight = std::max(1, static_cast<int>(captureSize.y));
        RenderImage image;
        const bool saved = renderPreview(captureWidth, captureHeight,
                                         aspectOverride, false, &image) &&
                           _app->writeScreenshotFrame(&image);
        _lastSaveStatus = saved ? "Saved Camera View screenshot"
                                : "Failed to save screenshot";
    }

    _imageMin = imageMin;
    _imageSize = imageSize;
    ImGui::SetCursorScreenPos(_imageMin);
    ImGui::Image(_app->uiTextureId(texture), _imageSize,
                 _app->presentedImageTopDown() ? ImVec2(0, 0) : ImVec2(0, 1),
                 _app->presentedImageTopDown() ? ImVec2(1, 1) : ImVec2(1, 0));

    ImGui::SetCursorScreenPos(
        ImVec2(_imageMin.x + ImGui::GetStyle().ItemSpacing.x,
               _imageMin.y + ImGui::GetStyle().ItemSpacing.y));
    if (_thirds) {
        auto* draw = ImGui::GetWindowDrawList();
        const auto color = ImGui::GetColorU32(ImGuiCol_Text, 0.55f);
        const float x = _imageMin.x, y = _imageMin.y;
        const float w = _imageSize.x, h = _imageSize.y;
        for (int i = 1; i <= 2; ++i) {
            const float u = x + w * i / 3.f, v = y + h * i / 3.f;
            draw->AddLine({u, y}, {u, y + h}, color);
            draw->AddLine({x, v}, {x + w, v}, color);
        }
    }
    if (!_outputWidth)
        ImGui::TextDisabled("%s", activeCamera->getPath().c_str());
    if (!_lastSaveStatus.empty()) {
        ImGui::SetCursorScreenPos(
            ImVec2(_imageMin.x + ImGui::GetStyle().ItemSpacing.x,
                   _imageMin.y + ImGui::GetStyle().ItemSpacing.y +
                       ImGui::GetTextLineHeightWithSpacing()));
        ImGui::TextDisabled("%s", _lastSaveStatus.c_str());
    }

    ImGui::End();
}

ScenePanel::ScenePanel(App* app) : Panel(PanelLayout::PANEL_SCENE), _app(app) {}

ScenePanel::~ScenePanel() {}

// Check only the row itself here. Deleting a parent also requires a subtree
// check, which is deferred until the context menu is open.
static const char* hierarchyLockReason(const Scene::Prim& prim, bool transient,
                                       bool batch, bool external) {
    if (isResourceNamespacePrim(&prim))
        return "The scene manages this resource.\nEdit the object that uses it instead.";
    if (transient) {
        if (prim.getPath().find("/Subjects/") != std::string::npos)
            return "This object belongs to a motion clip.\nUse Unload in Motion Tools to remove the clip.";
        return "The motion preview manages this hierarchy.";
    }
    if (batch)
        return "This object belongs to a visual batch.";
    if (external)
        return "An external buffer controls this object.";
    if (isEngineOwnedPrim(&prim))
        return "The engine manages the default light.";
    return nullptr;
}

void ScenePanel::buildPanel() {
    if (!EditorWidgets::beginPanel(windowName(), openPtr(), ImGuiWindowFlags_NoFocusOnAppearing)) {
        ImGui::End();
        return;
    }
    auto* root = _app->getScene()->getRootPrim();
    const bool preview = _app->_physicsPreview.active();
    const char* sceneLock = nullptr;
    if (preview)
        sceneLock = "Stop the physics preview to edit the hierarchy.";
    else if (_app->hasLinkedStage())
        sceneLock = "The linked USD stage defines this hierarchy.";
    else if (!_app->_sceneAuthoring)
        sceneLock = "The running app controls the scene hierarchy.";
    const bool allowMove = !sceneLock && _app->_editorReparent;
    const bool brand = editorTheme().brand;
    if (root && _tree.begin(nullptr, allowMove, brand)) {
        if (brand) {
            const auto* selected = _app->getSelection().prim;
            _tree.revealSelection(selected ? std::string_view(selected->getPath()) : std::string_view{});
        }
        auto draw = [&](auto& self, Scene::Prim* prim, bool inBatch, bool parentVisible) -> void {
            const auto& path = prim->getPath();
            const auto selection = prim->getSelectionComponent();
            const auto count = selection ? selection->batchInstanceCount() : 0;
            const bool batch = inBatch || count;
            const bool active = parentVisible && prim->isActive();
            bool open = false;
            if (_tree.matches(path)) {
                TransformSource source = TransformSource::SceneGraph;
                const bool external =
                    batch || (_app->getPrimTransformSource(prim, source) &&
                              source == TransformSource::ExternalBuffer);
                const auto resource = prim->getResourceComponent();
                const bool unused =
                    resource &&
                    resource->handle() != Scene::InvalidResourceHandle &&
                    _app->getSceneResourceManager().usageCount(
                        resource->handle()) == 0;
                const bool transient = _app->isPreviewPrim(prim);
                const char* lock = sceneLock ? sceneLock : hierarchyLockReason(*prim, transient, batch, external);
                const auto action = SceneWidgets::drawRow(
                    _tree,
                    {path, brand ? SceneWidgets::sceneRole(*prim) : primTypeLabel(prim->getType()),
                     prim->hasChildren(),
                     _app->isPrimSelected(prim), prim->isVisible(),
                     active && prim->isVisible(),
                     !inBatch && !preview &&
                         (transient || _app->canEditScenePrim(prim->getPath(), false)),
                     external, unused, count,
                     allowMove && !lock && prim->hasTransformComponent(),
                     brand ? sceneCaption(*prim, transient) : nullptr},
                    [&]() -> const char* {
                        if (subtreeHasEngineOwnedPrim(prim))
                            return "Subtree contains engine-owned default "
                                   "light.";
                        if (subtreeHasResourceNamespacePrim(prim))
                            return "Resource mirrors are managed by "
                                   "SceneResourceManager.";
                        if (subtreeHasExternalPrim(_app, prim))
                            return "Subtree contains ExternalBuffer prims.";
                        return nullptr;
                    }, lock);
                if (action.toggleVisibility &&
                    (transient || !_app->_editorAction || _app->_editorAction("state", prim->getPath())))
                    prim->setVisible(!prim->isVisible());
                if (action.select)
                    _app->selectPrim(prim);
                open = action.open;
            }
            // Filtering also visits descendants of closed branches.
            if (open || _tree.filtering()) {
                const bool visible = active && prim->isVisible();
                prim->forEachChild([&](Scene::Prim& child) { self(self, &child, batch, visible); });
            }
            if (open)
                ImGui::TreePop();
        };
        const bool rootVisible = root->isActive() && root->isVisible();
        root->forEachChild([&](Scene::Prim& child) { draw(draw, &child, false, rootVisible); });
        ImGui::EndTable();
    }
    // A drop can change the children and paths of rows already being drawn.
    const auto [source, parent] = _tree.takeMove();
    if (allowMove && !source.empty()) {
        _moveError = _app->_editorReparent(source, parent);
        if (_moveError.empty())
            _tree.revealParent(parent);
        else
            ImGui::OpenPopup("Cannot move object");
    }
    if (ImGui::BeginPopup("Cannot move object")) {
        ImGui::TextUnformatted(_moveError.c_str());
        ImGui::EndPopup();
    }
    const auto path = _tree.confirmDelete([&](const std::string& target) {
        // Include inactive descendants in the confirmation count.
        size_t count = 0;
        auto visit = [&](auto& self, const Scene::Prim& prim) -> void {
            prim.forEachChild([&](const Scene::Prim& child) {
                ++count;
                self(self, child);
            });
        };
        if (const auto* prim = _app->getScene()->getPrimAtPath(target))
            visit(visit, *prim);
        return count;
    }, bool(_app->_editorAction));
    if (!path.empty() && _app->_sceneAuthoring && !preview && !_app->hasLinkedStage()) {
        if (_app->_editorAction)
            _app->_editorAction("delete", path);
        else
            _app->removePrim(path);
    }
    ImGui::End();
}

} // namespace KE
