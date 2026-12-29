#include "light_component.hpp"

#include "engine/scene/native/prim.hpp"

#include <algorithm>
#include <cmath>
#include <glm/geometric.hpp>
#include <stdexcept>

namespace KE {
namespace Scene {

namespace {
glm::vec3 safeDirection(glm::vec3 direction, glm::vec3 fallback) {
    if (glm::length(direction) < 1e-4f)
        return glm::normalize(fallback);
    return glm::normalize(direction);
}

void validateEmission(const LightEmission& light) {
    if (!std::isfinite(light.intensity) || light.intensity < 0 ||
        !std::isfinite(light.exposure) || !std::isfinite(std::exp2(light.exposure) * light.intensity) ||
        !std::isfinite(light.colorTemperature) || light.colorTemperature <= 0 ||
        !std::isfinite(light.diffuse) || light.diffuse < 0 ||
        !std::isfinite(light.specular) || light.specular < 0 ||
        !std::isfinite(light.color.r) || !std::isfinite(light.color.g) ||
        !std::isfinite(light.color.b) || glm::any(glm::lessThan(light.color, glm::vec3(0))))
        throw std::invalid_argument("Light emission must be finite and nonnegative; temperature must be positive");
}
} // namespace

LightComponent::LightComponent(Prim* owner)
    : ComponentBase(owner, "LightComponent") {}

void LightComponent::detach() {
    if (!_owner)
        return;
    detachBase();
}

LightType LightComponent::type() const {
    requireAttached();
    return _type;
}

glm::vec4 LightComponent::colorIntensity() const {
    requireAttached();
    if (_type == LightType::Rect)
        return {_rect.color, _rect.intensity};
    if (_type == LightType::Dome)
        return {_dome.color, _dome.intensity};
    return {_color, _intensity};
}

void LightComponent::setColorIntensity(glm::vec4 value) {
    requireAttached();
    if (colorIntensity() == value)
        return;
    if (_type == LightType::Rect || _type == LightType::Dome) {
        LightEmission& emission = _type == LightType::Rect
            ? static_cast<LightEmission&>(_rect) : static_cast<LightEmission&>(_dome);
        auto next = emission;
        next.color = glm::vec3(value);
        next.intensity = value.w;
        validateEmission(next);
        emission = next;
    } else {
        _color = glm::vec3(value);
        _intensity = std::max(0.f, value.w);
    }
    markChanged();
    _owner->notifyEdit();
}

void LightComponent::setDirectionalLight(const DirectionalLight& light) {
    requireAttached();
    _type = LightType::Directional;
    _direction = safeDirection(light.direction, glm::vec3(0.0f, 0.0f, -1.0f));
    _color = light.color;
    _intensity = std::max(0.0f, light.intensity);
    _ambient = light.ambient;
    markChanged();
    _owner->notifyEdit();
}

DirectionalLight LightComponent::directionalLight() const {
    requireAttached();
    DirectionalLight light;
    light.direction = _direction;
    light.color = _color;
    light.intensity = std::max(0.0f, _intensity);
    light.ambient = _ambient;
    return light;
}

void LightComponent::setPointLight(const PointLight& light) {
    requireAttached();
    _type = LightType::Point;
    // Preserve existing matrix/xform ops when only emission values change.
    if (light.position != _owner->getLocalTranslation())
        _owner->setLocalTranslation(light.position);
    _color = light.color;
    _intensity = std::max(0.0f, light.intensity);
    _range = std::max(0.0f, light.range);
    markChanged();
    _owner->notifyEdit();
}

PointLight LightComponent::pointLight() const {
    requireAttached();
    PointLight light;
    light.position = _owner->getLocalTranslation();
    light.color = _color;
    light.intensity = std::max(0.0f, _intensity);
    light.range = std::max(0.0f, _range);
    return light;
}

void LightComponent::setSpotLight(const SpotLight& light) {
    requireAttached();
    _type = LightType::Spot;
    if (light.position != _owner->getLocalTranslation())
        _owner->setLocalTranslation(light.position);
    _direction = safeDirection(light.direction, glm::vec3(0.0f, 0.0f, -1.0f));
    _color = light.color;
    _intensity = std::max(0.0f, light.intensity);
    _range = std::max(0.0f, light.range);
    _innerConeAngle = std::max(0.0f, light.innerConeAngle);
    _outerConeAngle = std::max(_innerConeAngle, light.outerConeAngle);
    markChanged();
    _owner->notifyEdit();
}

SpotLight LightComponent::spotLight() const {
    requireAttached();
    SpotLight light;
    light.position = _owner->getLocalTranslation();
    light.direction = _direction;
    light.color = _color;
    light.intensity = std::max(0.0f, _intensity);
    light.range = std::max(0.0f, _range);
    light.innerConeAngle = std::max(0.0f, _innerConeAngle);
    light.outerConeAngle = std::max(light.innerConeAngle, _outerConeAngle);
    return light;
}

void LightComponent::setRectLight(const RectLight& light) {
    requireAttached();
    validateEmission(light);
    if (!std::isfinite(light.width) || !std::isfinite(light.height) ||
        light.width <= 0 || light.height <= 0)
        throw std::invalid_argument("RectLight dimensions must be finite and positive");
    _type = LightType::Rect;
    _rect = light;
    markChanged();
    _owner->notifyEdit();
}

RectLight LightComponent::rectLight() const {
    requireAttached();
    return _rect;
}

void LightComponent::setDomeLight(const DomeLight& light) {
    requireAttached();
    validateEmission(light);
    _type = LightType::Dome;
    _dome = light;
    markChanged();
    _owner->notifyEdit();
}

DomeLight LightComponent::domeLight() const {
    requireAttached();
    return _dome;
}

} // namespace Scene
} // namespace KE
