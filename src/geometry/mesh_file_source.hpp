#pragma once

// Describe a file-backed mesh without retaining a second copy of its arrays.
#include "geometry/mesh_data.hpp"

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace KE::Scene {

struct MeshFileSource {
    std::string path;
    std::optional<std::string> subset;

    MeshFileSource(const MeshData& mesh, std::string path,
                   std::optional<std::string> subset = std::nullopt)
        : path(std::move(path)), subset(std::move(subset)),
          _original(fingerprint(mesh)) {}

    bool matches(const MeshData& mesh) const {
        return _original == fingerprint(mesh);
    }

  private:
    // Only compared in this process. Never persist platform-dependent hashes.
    using Fingerprint = std::array<size_t, 6>;
    static Fingerprint fingerprint(const MeshData& mesh) {
        auto hash = [](const auto& values) -> size_t {
            if (values.empty())
                return 0;
            return std::hash<std::string_view>{}(
                {reinterpret_cast<const char*>(values.data()),
                 values.size() * sizeof(values.front())});
        };
        return {hash(mesh.vertices), hash(mesh.normals),  hash(mesh.uvs),
                hash(mesh.colors),   hash(mesh.tangents), hash(mesh.indices)};
    }

    Fingerprint _original;
};

} // namespace KE::Scene
