// Exchange perspective cameras and light emitters with USD.
#ifdef KANGENGINE_USE_USD
#include "usd_scene_data.hpp"
#include "usd_reader.hpp"

#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/light_component.hpp"
#include <pxr/base/gf/quatd.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/xform.h>
#include <pxr/usd/usdLux/distantLight.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdLux/rectLight.h>
#include <pxr/usd/usdLux/shapingAPI.h>
#include <pxr/usd/usdLux/sphereLight.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <glm/gtx/quaternion.hpp>
#include <cmath>
#include <iostream>

namespace KE::Scene::USDSceneIO {
using namespace pxr;
namespace {

std::string lightTexture(const UsdAttribute& attr) {
    if (attr && attr.HasAuthoredConnections())
        reject(attr.GetPrim(), "expected a light texture file");
    const auto file = value(attr, SdfAssetPath{});
    if (file.GetAssetPath().empty())
        return {};
    const auto path = USDReader::texturePath(file, {});
    if (path.empty() || !std::filesystem::is_regular_file(path))
        reject(attr.GetPrim(), "missing light texture " + file.GetAssetPath());
    return path;
}

void writeEmission(const UsdPrim& prim, const LightEmission& light) {
    const UsdLuxLightAPI api(prim);
    api.CreateColorAttr().Set(vector(light.color));
    api.CreateIntensityAttr().Set(light.intensity);
    api.CreateExposureAttr().Set(light.exposure);
    api.CreateNormalizeAttr().Set(light.normalize);
    api.CreateEnableColorTemperatureAttr().Set(light.enableColorTemperature);
    api.CreateColorTemperatureAttr().Set(light.colorTemperature);
    api.CreateDiffuseAttr().Set(light.diffuse);
    api.CreateSpecularAttr().Set(light.specular);
}

void writePointSource(const UsdPrim& prim, float range) {
    UsdLuxSphereLight(prim).CreateTreatAsPointAttr().Set(true);
    custom(prim, "KE:range", SdfValueTypeNames->Float, range);
}

} // namespace

void readCamera(const UsdPrim& source, Prim& target) {
    const UsdGeomCamera camera(source);
    if (value(camera.GetProjectionAttr(), TfToken()) !=
            UsdGeomTokens->perspective ||
        value(camera.GetHorizontalApertureOffsetAttr(), 0.f) != 0 ||
        value(camera.GetVerticalApertureOffsetAttr(), 0.f) != 0)
        reject(source, "expected a centered perspective camera");
    float fov;
    GfVec2f clip, aperture;
    if (!USDReader::readLens(camera, fov, clip, &aperture) ||
        !(fov >= 1 && fov <= 179 && clip[0] >= 0.001f &&
          clip[1] >= clip[0] + 0.001f && std::isfinite(clip[1])))
        reject(source, "invalid perspective lens or clipping range");
    const auto component = target.addCameraComponent();
    component->setPerspective(fov, clip[0], clip[1]);
    component->setFilmAperture({aperture[0], aperture[1]});
}

UsdPrim writeCamera(const Prim& source, const UsdStageRefPtr& stage,
                    const SdfPath& path) {
    const auto component = source.getCameraComponent();
    if (!component ||
        component->projectionType() != CameraProjectionType::Perspective)
        throw std::invalid_argument(source.getPath() +
                                    ": expected perspective camera");
    const auto camera = UsdGeomCamera::Define(stage, path);
    const auto aperture = component->filmAperture();
    camera.CreateProjectionAttr().Set(UsdGeomTokens->perspective);
    camera.CreateVerticalApertureAttr().Set(aperture.y);
    camera.CreateHorizontalApertureAttr().Set(aperture.x);
    camera.CreateFocalLengthAttr().Set(
        0.5f * aperture.y /
        std::tan(glm::radians(0.5f * component->verticalFovDegrees())));
    camera.CreateClippingRangeAttr().Set(
        GfVec2f(component->nearPlane(), component->farPlane()));
    return camera.GetPrim();
}

void readLight(const UsdPrim& source, Prim& target, glm::vec3 direction) {
    const UsdLuxLightAPI api(source);
    const bool shaping = source.HasAPI<UsdLuxShapingAPI>();
    if (shaping && !source.IsA<UsdLuxSphereLight>())
        reject(source, "only sphere lights support spot shaping");
    if (const UsdLuxRectLight rect(source); rect) {
        RectLight light;
        USDReader::readLight(rect, light);
        light.texturePath = lightTexture(rect.GetTextureFileAttr());
        target.setRectLight(light);
        return;
    }
    if (const UsdLuxDomeLight dome(source); dome) {
        DomeLight light;
        USDReader::readLight(dome, light);
        light.texturePath = lightTexture(dome.GetTextureFileAttr());
        target.setDomeLight(light);
        return;
    }

    const auto color = vector(value(api.GetColorAttr(), GfVec3f(1)));
    const float intensity = value(api.GetIntensityAttr(), 1.f) *
                            std::exp2(value(api.GetExposureAttr(), 0.f));
    if (!std::isfinite(intensity) || intensity < 0 ||
        value(api.GetEnableColorTemperatureAttr(), false))
        reject(source, "unsupported light emission");
    if (source.IsA<UsdLuxDistantLight>()) {
        DirectionalLight light;
        light.color = color;
        light.intensity = intensity;
        light.ambient = vector(
            value(source.GetAttribute(TfToken("KE:ambient")), GfVec3f(0)));
        light.direction = direction;
        target.setDirectionalLight(light);
        return;
    }
    if (!source.IsA<UsdLuxSphereLight>())
        reject(source, "unsupported light " + source.GetTypeName().GetString());
    if (!value(UsdLuxSphereLight(source).GetTreatAsPointAttr(), false))
        std::cerr << source.GetPath()
                  << ": approximating sphere light as a point source\n";
    const float range = value(source.GetAttribute(TfToken("KE:range")), 10.f);
    if (shaping) {
        const UsdLuxShapingAPI cone(source);
        SpotLight light;
        light.color = color;
        light.intensity = intensity;
        light.range = range;
        light.direction = direction;
        light.outerConeAngle =
            glm::radians(value(cone.GetShapingConeAngleAttr(), 90.f));
        light.innerConeAngle =
            light.outerConeAngle *
            (1.f - value(cone.GetShapingConeSoftnessAttr(), 0.f));
        target.setSpotLight(light);
    } else {
        PointLight light;
        light.color = color;
        light.intensity = intensity;
        light.range = range;
        target.setPointLight(light);
    }
}

UsdPrim Exporter::writeLight(const Prim& source, const SdfPath& path) {
    const auto component = source.getLightComponent();
    if (!component)
        throw std::invalid_argument(source.getPath() + ": missing light");
    const auto writeTexture = [&](const auto& target, const std::string& file) {
        if (file.empty())
            return;
        auto [it, inserted] = lightTextures.try_emplace(file);
        if (inserted)
            it->second = stageTexture({file});
        target.CreateTextureFileAttr().Set(SdfAssetPath(it->second));
    };
    if (component->type() == LightType::Rect) {
        const auto light = component->rectLight();
        const auto rect = UsdLuxRectLight::Define(stage, path);
        writeTexture(rect, light.texturePath);
        rect.CreateWidthAttr().Set(light.width);
        rect.CreateHeightAttr().Set(light.height);
        writeEmission(rect.GetPrim(), light);
        return rect.GetPrim();
    }
    if (component->type() == LightType::Dome) {
        const auto light = component->domeLight();
        const auto dome = UsdLuxDomeLight::Define(stage, path);
        writeTexture(dome, light.texturePath);
        dome.CreateTextureFormatAttr().Set(TfToken(light.textureFormat));
        writeEmission(dome.GetPrim(), light);
        return dome.GetPrim();
    }

    // Children inherit the Prim pose without the emitter's local rotation.
    UsdPrim pose;
    const auto defineEmitter = [&](const auto& light, glm::vec3 direction) {
        auto lightPath = path;
        if (direction != glm::vec3(0, 0, -1)) {
            pose = UsdGeomXform::Define(stage, path).GetPrim();
            const TfToken name("KangEmitter");
            custom(pose, "KE:emitter", SdfValueTypeNames->Token, name);
            lightPath = path.AppendChild(name);
        }

        UsdPrim prim;
        if (component->type() == LightType::Directional)
            prim = UsdLuxDistantLight::Define(stage, lightPath).GetPrim();
        else
            prim = UsdLuxSphereLight::Define(stage, lightPath).GetPrim();
        if (pose) {
            // Avoid accumulating direction error across repeated USD saves.
            const auto q = glm::rotation(glm::dvec3(0, 0, -1),
                                         glm::normalize(glm::dvec3(direction)));
            UsdGeomXformable(prim)
                .AddOrientOp(UsdGeomXformOp::PrecisionDouble)
                .Set(GfQuatd(q.w, q.x, q.y, q.z));
        } else {
            pose = prim;
        }
        const UsdLuxLightAPI api(prim);
        api.CreateColorAttr().Set(vector(light.color));
        api.CreateIntensityAttr().Set(light.intensity);
        return prim;
    };

    if (component->type() == LightType::Directional) {
        const auto light = component->directionalLight();
        const auto prim = defineEmitter(light, light.direction);
        custom(prim, "KE:ambient", SdfValueTypeNames->Float3,
               vector(light.ambient));
    } else if (component->type() == LightType::Spot) {
        const auto light = component->spotLight();
        const auto prim = defineEmitter(light, light.direction);
        writePointSource(prim, light.range);
        const auto cone = UsdLuxShapingAPI::Apply(prim);
        cone.CreateShapingConeAngleAttr().Set(
            glm::degrees(light.outerConeAngle));
        cone.CreateShapingConeSoftnessAttr().Set(
            light.outerConeAngle > 0
                ? 1.f - light.innerConeAngle / light.outerConeAngle
                : 0.f);
    } else {
        const auto light = component->pointLight();
        writePointSource(defineEmitter(light, {0, 0, -1}), light.range);
    }
    return pose;
}

} // namespace KE::Scene::USDSceneIO
#endif
