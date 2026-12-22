// Shadow slices must cover the same authored view as the camera image.
#include "engine/scene/types/camera.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <iostream>
#include <stdexcept>

namespace {
void checkCorner(glm::vec3 actual, glm::vec3 expected) {
    if (glm::length(actual - expected) > 1e-4f)
        throw std::runtime_error("Shadow slice does not match camera projection");
}
} // namespace

int main() {
    KE::Camera camera;
    KE::Scene::CameraProjection lens;
    lens.type = KE::Scene::CameraProjectionType::Orthographic;
    lens.orthographicSize = 4.0f;
    const auto world = glm::rotate(glm::mat4(1.f), glm::radians(90.f), glm::vec3(0, 0, 1));
    camera.setSceneView(world, lens, 2.0f);
    const auto ortho = camera.getFrustumPos(1.f, 5.f);
    checkCorner(ortho.nearRT, {-2.f, 4.f, -1.f});
    checkCorner(ortho.farRT, {-2.f, 4.f, -5.f});
    camera.setAspectRatio(1.f);
    checkCorner(camera.getFrustumPos(2.f, 4.f).farLB, {2.f, -2.f, -4.f});

    // Authored FOVs may exceed the interactive viewport's 90 degree limit.
    lens.type = KE::Scene::CameraProjectionType::Perspective;
    lens.verticalFovDegrees = 120.f;
    camera.setSceneView(glm::mat4(1.f), lens, 1.f);
    const auto perspective = camera.getFrustumPos(1.f, 5.f);
    const float slope = glm::sqrt(3.f);
    checkCorner(perspective.nearRT, {slope, slope, -1.f});
    checkCorner(perspective.farRT, {5 * slope, 5 * slope, -5.f});
    std::cout << "PASS: orthographic and perspective camera slices\n";
}
