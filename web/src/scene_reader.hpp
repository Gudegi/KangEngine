#pragma once

#include "geometry/mesh_data.hpp"
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace KE::Web {

inline constexpr size_t maxPacketBytes = 64 * 1024 * 1024;
inline constexpr size_t minPacketBytes = 68;

// KSCN packets and KEDT archives use little-endian words and padded byte
// strings.
class Reader {
  public:
    Reader(const uint8_t* data, size_t size) : _data(data), _size(size) {
        if (!data || size > maxPacketBytes)
            throw std::invalid_argument(
                "Scene packet exceeds 64 MiB or has no data");
    }
    size_t remaining() const { return _size - _offset; }
    void require(size_t count) const {
        if (count > remaining())
            throw std::invalid_argument("Truncated scene packet");
    }
    uint32_t u32() {
        require(4);
        const auto* p = _data + _offset;
        _offset += 4;
        return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 |
               uint32_t(p[3]) << 24;
    }
    uint64_t u64() {
        const uint64_t low = u32();
        return low | uint64_t(u32()) << 32;
    }
    uint64_t id() {
        const auto value = u64();
        if (!value)
            throw std::invalid_argument("Scene identity must be nonzero");
        return value;
    }
    float number() {
        const auto bits = u32();
        float value;
        std::memcpy(&value, &bits, 4);
        if (!std::isfinite(value))
            throw std::invalid_argument("Scene numbers must be finite");
        return value;
    }
    glm::vec3 vec3() {
        glm::vec3 value;
        for (int i = 0; i < 3; ++i)
            value[i] = number();
        return value;
    }
    glm::vec4 vec4() {
        glm::vec4 value;
        for (int i = 0; i < 4; ++i)
            value[i] = number();
        return value;
    }
    glm::mat4 matrix() {
        glm::mat4 value;
        for (int col = 0; col < 4; ++col)
            value[col] = vec4();
        return value;
    }
    std::vector<uint8_t> bytes(size_t count) {
        require(count);
        std::vector<uint8_t> result(_data + _offset, _data + _offset + count);
        _offset += count;
        const size_t padding = (4 - count % 4) % 4;
        require(padding);
        _offset += padding;
        return result;
    }
    std::string string(size_t limit = SIZE_MAX) {
        const auto size = u32();
        if (size > limit)
            throw std::invalid_argument("Scene name is too long");
        const auto data = bytes(size);
        return {data.begin(), data.end()};
    }

    std::shared_ptr<Scene::MeshData> mesh() {
        const auto vertices = u32(), indices = u32();
        if (!vertices || !indices || indices % 3 ||
            vertices > remaining() / 32 || indices > remaining() / 4)
            throw std::invalid_argument("Invalid scene mesh");
        require(size_t(vertices) * 32 + size_t(indices) * 4);
        auto mesh = std::make_shared<Scene::MeshData>();
        mesh->vertices.resize(vertices);
        mesh->normals.resize(vertices);
        mesh->uvs.resize(vertices);
        for (auto& value : mesh->vertices)
            value = vec3();
        for (auto& value : mesh->normals)
            value = vec3();
        for (auto& value : mesh->uvs) {
            value.x = number();
            value.y = number();
        }
        mesh->indices.resize(indices);
        for (auto& index : mesh->indices) {
            index = u32();
            if (index >= vertices)
                throw std::invalid_argument(
                    "Scene mesh index exceeds vertex count");
        }
        return mesh;
    }

  private:
    const uint8_t* _data;
    size_t _size, _offset = 0;
};

// Clip indexing only needs this prefix. The full decoder reads the remaining
// counts and payload when the frame is applied.
struct PacketHeader {
    uint32_t version;
    bool full, hasLights;
    uint64_t sequence, baseline;
};

inline PacketHeader readPacketHeader(Reader& reader) {
    constexpr uint32_t magic = 0x4e43534b;
    constexpr uint32_t full = 1u << 0, lights = 1u << 1;
    const auto signature = reader.u32(), version = reader.u32();
    if (signature != magic || (version != 1 && version != 2))
        throw std::invalid_argument("Unsupported scene packet magic/version");
    const auto flags = reader.u32();
    if (flags & ~(full | lights))
        throw std::invalid_argument("Unknown scene packet flags");
    return {version, bool(flags & full), bool(flags & lights), reader.id(),
            reader.u64()};
}

} // namespace KE::Web
