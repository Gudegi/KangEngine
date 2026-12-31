#pragma once

#include <glm/gtc/quaternion.hpp>
#include <yaml-cpp/yaml.h>

namespace KE::Web {

// Each embedded viewer runs one example. The loader mounts only that entry
// from the Python export, leaving standalone viewers independent of the docs.
inline const YAML::Node& gallery() {
    static const auto settings = YAML::LoadFile("/example.json");
    return settings;
}

inline glm::vec3 vec3(const YAML::Node& node) {
    return {node[0].as<float>(), node[1].as<float>(), node[2].as<float>()};
}

inline glm::vec4 rgba(const YAML::Node& node) {
    return {vec3(node), node[3].as<float>()};
}

inline glm::quat xyzw(const YAML::Node& node) {
    return {node[3].as<float>(), vec3(node)};
}

} // namespace KE::Web
