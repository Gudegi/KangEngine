#pragma once

#include <glm/mat4x4.hpp>

namespace KE::Scene {

enum class CameraProjectionType {
    Perspective,
    Orthographic,
};

// The image extent supplies the aspect ratio, independently of the lens.
struct CameraProjection {
    CameraProjectionType type = CameraProjectionType::Perspective;
    float verticalFovDegrees = 45.0f;
    float orthographicSize = 5.0f;
    float nearPlane = 0.1f;
    float farPlane = 100.0f;

    glm::mat4 matrix(float aspect) const;
};

} // namespace KE::Scene
