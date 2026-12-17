#ifndef _SCENE_CAMERA_COMPONENT_HPP_
#define _SCENE_CAMERA_COMPONENT_HPP_

#include "engine/scene/component/component.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

namespace KE {
namespace Scene {

enum class CameraProjectionType {
    Perspective,
    Orthographic,
};

// Owns projection settings. The Prim supplies the camera pose.
class CameraComponent : public ComponentBase {
  public:
    CameraProjectionType projectionType() const;

    void setPerspective(float verticalFovDegrees, float nearPlane,
                        float farPlane);
    void setOrthographic(float verticalSize, float nearPlane, float farPlane);

    // Film dimensions in tenths of a scene unit. The viewport sets render
    // aspect.
    static constexpr glm::vec2 defaultFilmAperture{36.0f, 24.0f};
    void setFilmAperture(glm::vec2 aperture);
    glm::vec2 filmAperture() const;
    float verticalFovDegrees() const;
    float orthographicSize() const;
    float nearPlane() const;
    float farPlane() const;

    glm::vec3 position() const;
    glm::vec3 forward() const;
    glm::vec3 up() const;
    glm::mat4 viewMatrix() const;
    glm::mat4 projectionMatrix(float aspect) const;
    glm::mat4 viewProjectionMatrix(float aspect) const;

  private:
    friend class Prim;

    explicit CameraComponent(Prim* owner);
    void detach();

    CameraProjectionType _projectionType = CameraProjectionType::Perspective;
    glm::vec2 _filmAperture = defaultFilmAperture;
    float _verticalFovDegrees = 45.0f;
    float _orthographicSize = 5.0f;
    float _nearPlane = 0.1f;
    float _farPlane = 100.0f;
};

} // namespace Scene
} // namespace KE

#endif
