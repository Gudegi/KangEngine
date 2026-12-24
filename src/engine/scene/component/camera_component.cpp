#include "camera_component.hpp"

#include "engine/scene/native/prim.hpp"

#include <algorithm>
#include <cmath>
#include <glm/geometric.hpp>
#include <stdexcept>

namespace KE {
namespace Scene {
namespace {

float sanitizeNear(float value) { return std::max(0.001f, value); }

float sanitizeFar(float nearPlane, float farPlane) {
    return std::max(nearPlane + 0.001f, farPlane);
}

glm::vec3 safeDirection(glm::vec3 direction, glm::vec3 fallback) {
    if (glm::dot(direction, direction) < 1.0e-8f)
        return glm::normalize(fallback);
    return glm::normalize(direction);
}

} // namespace

CameraComponent::CameraComponent(Prim* owner)
    : ComponentBase(owner, "CameraComponent") {}

void CameraComponent::detach() {
    if (!_owner)
        return;
    detachBase();
}

CameraProjection CameraComponent::projection() const {
    requireAttached();
    return _projection;
}

CameraProjectionType CameraComponent::projectionType() const {
    requireAttached();
    return _projection.type;
}

void CameraComponent::setPerspective(float verticalFovDegrees, float nearPlane,
                                     float farPlane) {
    requireAttached();
    _projection.type = CameraProjectionType::Perspective;
    _projection.verticalFovDegrees = std::clamp(verticalFovDegrees, 1.0f, 179.0f);
    _projection.nearPlane = sanitizeNear(nearPlane);
    _projection.farPlane = sanitizeFar(_projection.nearPlane, farPlane);
    markChanged();
    _owner->notifyEdit();
}

void CameraComponent::setOrthographic(float verticalSize, float nearPlane,
                                      float farPlane) {
    requireAttached();
    _projection.type = CameraProjectionType::Orthographic;
    _projection.orthographicSize = std::max(0.001f, verticalSize);
    _projection.nearPlane = sanitizeNear(nearPlane);
    _projection.farPlane = sanitizeFar(_projection.nearPlane, farPlane);
    markChanged();
    _owner->notifyEdit();
}

void CameraComponent::setFilmAperture(glm::vec2 aperture) {
    requireAttached();
    if (!std::isfinite(aperture.x) || !std::isfinite(aperture.y) ||
        aperture.x <= 0 || aperture.y <= 0)
        throw std::invalid_argument(_owner->getPath() +
                                    ": invalid camera film aperture");
    _filmAperture = aperture;
    markChanged();
    _owner->notifyEdit();
}

glm::vec2 CameraComponent::filmAperture() const {
    requireAttached();
    return _filmAperture;
}

float CameraComponent::verticalFovDegrees() const {
    requireAttached();
    return _projection.verticalFovDegrees;
}

float CameraComponent::orthographicSize() const {
    requireAttached();
    return _projection.orthographicSize;
}

float CameraComponent::nearPlane() const {
    requireAttached();
    return _projection.nearPlane;
}

float CameraComponent::farPlane() const {
    requireAttached();
    return _projection.farPlane;
}

glm::vec3 CameraComponent::position() const {
    requireAttached();
    return glm::vec3(_owner->computeWorldMatrix()[3]);
}

glm::vec3 CameraComponent::forward() const {
    requireAttached();
    return safeDirection(glm::mat3(_owner->computeWorldMatrix()) *
                             glm::vec3(0.0f, 0.0f, -1.0f),
                         glm::vec3(0.0f, 0.0f, -1.0f));
}

glm::vec3 CameraComponent::up() const {
    requireAttached();
    return safeDirection(glm::mat3(_owner->computeWorldMatrix()) *
                             glm::vec3(0.0f, 1.0f, 0.0f),
                         glm::vec3(0.0f, 1.0f, 0.0f));
}

glm::mat4 CameraComponent::viewMatrix() const {
    requireAttached();
    return glm::inverse(_owner->computeWorldMatrix());
}

glm::mat4 CameraComponent::projectionMatrix(float aspect) const {
    requireAttached();
    return _projection.matrix(aspect);
}

glm::mat4 CameraComponent::viewProjectionMatrix(float aspect) const {
    requireAttached();
    return projectionMatrix(aspect) * viewMatrix();
}

} // namespace Scene
} // namespace KE
