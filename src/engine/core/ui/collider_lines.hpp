#pragma once

#include "asset/geometry_desc.hpp"
#include "geometry/primitive_mesh.hpp"
#include <array>
#include <glm/gtc/constants.hpp>
#include <set>
#include <stdexcept>
#include <tuple>

namespace KE::ColliderLines {

using Type = Asset::CollisionGeomDesc::Type;
using Edge = std::array<glm::vec3, 2>;
using Lines = std::vector<Edge>;

// Merge shared edges, including vertices split at face normals or UV seams.
// Unit meshes use the same tessellation as the Python physics inspector.
inline Lines meshEdges(const Scene::MeshData& mesh) {
    std::set<std::array<float, 6>> seen;
    Lines lines;
    for (size_t i = 0; i < mesh.indices.size(); i += 3) {
        for (int j = 0; j < 3; ++j) {
            auto a = mesh.vertices[mesh.indices[i + j]];
            auto b = mesh.vertices[mesh.indices[i + (j + 1) % 3]];
            if (a == b)
                continue;
            if (std::tie(a.x, a.y, a.z) > std::tie(b.x, b.y, b.z))
                std::swap(a, b);
            if (seen.insert({a.x, a.y, a.z, b.x, b.y, b.z}).second)
                lines.push_back({a, b});
        }
    }
    return lines;
}

inline Lines boxOutline() {
    Lines lines;
    // Each bit selects the sign of one axis.
    glm::vec3 corners[8];
    for (int i = 0; i < 8; ++i) {
        corners[i] = {i & 1 ? 1.f : -1.f, i & 2 ? 1.f : -1.f,
                      i & 4 ? 1.f : -1.f};
        for (int bit : {1, 2, 4})
            if (i & bit)
                lines.push_back({corners[i ^ bit], corners[i]});
    }
    return lines;
}

inline Lines roundOutline(bool capsule) {
    Lines lines;
    // Three great circles for a sphere. Stretch the axial arcs for a
    // capsule and draw a ring at each end of the cylinder.
    constexpr int segments = 32;
    for (int axis = 0; axis < 3; ++axis) {
        auto point = [axis](int i) {
            const float angle = glm::two_pi<float>() * (i % segments) / segments;
            glm::vec3 p(0);
            p[axis] = std::cos(angle);
            p[(axis + 1) % 3] = std::sin(angle);
            return p;
        };
        for (int i = 0; i < segments; ++i) {
            const auto a = point(i), b = point(i + 1);
            if (!capsule)
                lines.push_back({a, b});
            else if (axis == 1) {
                for (float x : {-1.f, 1.f})
                    lines.push_back({glm::vec3(x, a.y, a.z),
                                     glm::vec3(x, b.y, b.z)});
            } else {
                const glm::vec3 end(a.x + b.x > 0 ? 1.f : -1.f, 0, 0);
                lines.push_back({a + end, b + end});
            }
        }
    }
    if (capsule)
        for (const glm::vec3 p : {glm::vec3(0, 1, 0), glm::vec3(0, 0, 1)})
            for (float sign : {-1.f, 1.f})
                lines.push_back({sign * p - glm::vec3(1, 0, 0),
                                 sign * p + glm::vec3(1, 0, 0)});
    return lines;
}

inline const Lines& unitLines(Type type, bool simple) {
    if (type == Type::Box) {
        if (simple) {
            static const auto lines = boxOutline();
            return lines;
        }
        static const auto lines = meshEdges(Geometry::createBox(2, 2, 2));
        return lines;
    }
    if (type == Type::Capsule) {
        if (simple) {
            static const auto lines = roundOutline(true);
            return lines;
        }
        static const auto lines =
            meshEdges(Geometry::createCapsule(1, 2, UpAxis::X, 12));
        return lines;
    }
    if (type != Type::Sphere)
        throw std::invalid_argument("Expected a box, sphere, or capsule");
    if (simple) {
        static const auto lines = roundOutline(false);
        return lines;
    }
    static const auto lines = meshEdges(Geometry::createSphere(1, 12, 8));
    return lines;
}

inline glm::vec3 scale(glm::vec3 point, Type type, glm::vec3 size) {
    if (type == Type::Box)
        return point * size;
    // A unit capsule has radius 1 and cap centers at X = +/-1.
    auto scaled = point * size.x;
    if (type == Type::Capsule)
        scaled.x += glm::sign(point.x) * (size.y - size.x);
    return scaled;
}

} // namespace KE::ColliderLines
