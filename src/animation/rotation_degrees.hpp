#pragma once

#include <glm/gtc/quaternion.hpp>

namespace KE::Animation {

// Local XYZ degrees shared by pose editing and the headless curve evaluator.
inline glm::vec3 rotationDegrees(const glm::quat& rotation) {
    return glm::degrees(glm::eulerAngles(glm::normalize(rotation)));
}

inline glm::quat rotationFromDegrees(const glm::vec3& degrees) {
    return glm::normalize(glm::quat(glm::radians(degrees)));
}

} // namespace KE::Animation
