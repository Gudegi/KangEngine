#include "asset/fbx_loader.hpp"
#include "asset/loader_readers.hpp"
#include "geometry/mesh_utils.hpp"

#include <fmt/core.h>
#include <ufbx.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace KE {
namespace Asset {

using Animation::SkeletonMotion;
using Animation::SkeletonTree;
using detail::LoadControl;

namespace {

enum class LoadContent { Skeleton, Motion, StaticMeshes, Meshes, Character };

using ScenePtr = std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)>;

ufbx_coordinate_axes targetAxes(UpAxis upAxis) {
    switch (upAxis) {
    case UpAxis::Y:
        return ufbx_axes_right_handed_y_up;
    case UpAxis::Z:
        return ufbx_axes_right_handed_z_up;
    case UpAxis::X:
        // Match upAxisRotation(): rotate Y-up by -90 degrees about Z.
        return {UFBX_COORDINATE_AXIS_NEGATIVE_Y,
                UFBX_COORDINATE_AXIS_POSITIVE_X,
                UFBX_COORDINATE_AXIS_POSITIVE_Z};
    }
    throw std::invalid_argument("Invalid FBX up axis");
}

float importScale(const ufbx_scene& scene, std::optional<float> scale) {
    if (scale)
        return *scale;
    const float meters = static_cast<float>(scene.settings.unit_meters);
    if (!std::isfinite(meters) || meters <= 0.0f)
        throw std::runtime_error(
            "Invalid FBX unit size. Specify an explicit scale.");
    return meters;
}

ScenePtr loadSceneOrThrow(const std::string& fbxPath, LoadContent content,
                          std::optional<UpAxis> upAxis,
                          ImportDiagnostics* diagnostics = nullptr,
                          const detail::LoadControl& control = {}) {
    ufbx_load_opts opts{};
    opts.file_format = UFBX_FILE_FORMAT_FBX;
    opts.ignore_geometry =
        content == LoadContent::Skeleton || content == LoadContent::Motion;
    opts.ignore_embedded = opts.ignore_geometry;
    opts.retain_vertex_attrib_w = !opts.ignore_geometry;
    opts.skip_skin_vertices =
        opts.ignore_geometry || content == LoadContent::StaticMeshes;
    opts.clean_skin_weights = true;
    opts.ignore_animation =
        content != LoadContent::Motion && content != LoadContent::Character;

    // The synthetic scene root is absent from SkeletonTree. Apply the basis
    // change to the authored nodes and bind matrices instead. Unit conversion
    // stays in the shared vertex/translation path, including manual overrides.
    if (upAxis) {
        opts.target_axes = targetAxes(*upAxis);
        opts.space_conversion = UFBX_SPACE_CONVERSION_MODIFY_GEOMETRY;
        opts.handedness_conversion_axis = UFBX_MIRROR_AXIS_X;
    }

    // Signal cancellation through ufbx's C callback. Throw only after it returns.
    auto cancel = [&control](const ufbx_progress*) {
        return control.shouldCancel() ? UFBX_PROGRESS_CANCEL
                                      : UFBX_PROGRESS_CONTINUE;
    };
    if (control.shouldCancel)
        opts.progress_cb = &cancel;
    ufbx_error error{};
    ScenePtr scene(ufbx_load_file(fbxPath.c_str(), &opts, &error),
                   ufbx_free_scene);
    control.check();
    if (!scene) {
        throw std::runtime_error(fmt::format("Failed to load FBX file '{}': {}",
                                             fbxPath, error.description.data));
    }

    if (upAxis && !ufbx_coordinate_axes_valid(scene->settings.axes)) {
        const auto message = fmt::format(
            "'{}' has incomplete axis metadata. Keeping the source axes.",
            fbxPath);
        if (diagnostics)
            diagnostics->warnings.push_back(message);
        else
            fmt::print(stderr, "FBX warning: {}\n", message);
    }

    if (diagnostics) {
        // A single exporter issue may produce the same warning for every node.
        std::map<std::string, size_t> counts;
        for (const auto& warning : scene->metadata.warnings)
            counts[warning.description.data] += warning.count;
        for (const auto& [message, count] : counts) {
            auto warning = fmt::format("'{}': {}", fbxPath, message);
            if (count > 1)
                warning += fmt::format(" ({} occurrences)", count);
            diagnostics->warnings.push_back(std::move(warning));
        }
    }
    return scene;
}

std::string nodeName(const ufbx_node& node) {
    // ASCII FBX skeletons expose the Model:: prefix in existing joint maps.
    if (node.element.scene->metadata.ascii)
        return std::string("Model::") + node.name.data;
    if (!node.name.length)
        return fmt::format("fbx_node_{}", node.typed_id);
    return node.name.data;
}

struct SkeletonNodes {
    std::vector<const ufbx_node*> nodes;
    std::vector<int> parents;
};

SkeletonNodes orderedImportNodes(const ufbx_scene& scene) {
    // Keep transform groups and bones. Camera rigs must not become motion
    // roots.
    SkeletonNodes result;
    std::vector<std::pair<const ufbx_node*, int>> pending{
        {scene.root_node, -1}};
    while (!pending.empty()) {
        auto [node, parent] = pending.back();
        pending.pop_back();
        const bool joint = node->bone ||
                           node->attrib_type == UFBX_ELEMENT_EMPTY ||
                           node->attrib_type == UFBX_ELEMENT_UNKNOWN;
        if (!node->is_root && joint) {
            result.parents.push_back(parent);
            parent = static_cast<int>(result.nodes.size());
            result.nodes.push_back(node);
        }
        for (size_t i = node->children.count; i > 0; --i)
            pending.emplace_back(node->children[i - 1], parent);
    }
    return result;
}

Eigen::Vector3f translationFromFbx(const ufbx_vec3& v, float scale) {
    return Eigen::Vector3f(v.x, v.y, v.z) * scale;
}

Eigen::Quaternionf rotationFromFbx(const ufbx_quat& q) {
    return Eigen::Quaternionf(q.w, q.x, q.y, q.z).normalized();
}

std::vector<ufbx_transform> bindTransforms(const ufbx_scene& scene,
                                           const SkeletonNodes& joints) {
    // Match the matrices used by skinning, even when the default take is posed.
    std::vector<const ufbx_matrix*> clusters(scene.nodes.count, nullptr);
    for (const auto* cluster : scene.skin_clusters) {
        const auto* node = cluster->bone_node;
        const auto& matrix = cluster->bind_to_world;
        // ufbx leaves missing TransformLink data zeroed.
        if (!node || std::all_of(std::begin(matrix.v), std::end(matrix.v),
                                 [](double v) { return v == 0.0; }))
            continue;
        auto& bind = clusters[node->typed_id];
        if (bind) {
            for (size_t i = 0; i < 12; ++i) {
                const double a = bind->v[i], b = matrix.v[i];
                if (std::abs(a - b) > 1e-5 * std::max(1.0, std::abs(a)))
                    throw std::runtime_error(fmt::format(
                        "Conflicting FBX bind matrices for '{}'", nodeName(*node)));
            }
        }
        bind = &matrix;
    }

    std::vector<ufbx_matrix> world(joints.nodes.size());
    std::vector<ufbx_transform> local(joints.nodes.size());
    for (size_t i = 0; i < joints.nodes.size(); ++i) {
        const auto* node = joints.nodes[i];
        const int parent = joints.parents[i];
        const auto& parentWorld = parent < 0 ? ufbx_identity_matrix : world[parent];
        const auto* bind = clusters[node->typed_id];
        if (!bind && node->bind_pose) {
            if (const auto* pose = ufbx_get_bone_pose(node->bind_pose, node))
                bind = &pose->bone_to_world;
        }
        // Unweighted ends and helpers inherit their recovered parent.
        world[i] = bind ? *bind : ufbx_matrix_mul(&parentWorld, &node->node_to_parent);
        const double determinant = ufbx_matrix_determinant(&world[i]);
        if (!std::isfinite(determinant) || determinant == 0.0 ||
            !std::isfinite(world[i].m03) || !std::isfinite(world[i].m13) ||
            !std::isfinite(world[i].m23))
            throw std::runtime_error(fmt::format(
                "Invalid FBX bind transform for '{}'", nodeName(*node)));
        if (!bind) {
            local[i] = node->local_transform;
            continue;
        }
        const auto inverse = ufbx_matrix_invert(&parentWorld);
        const auto relative = ufbx_matrix_mul(&inverse, bind);
        local[i] = ufbx_matrix_to_transform(&relative);
    }
    return local;
}

template <typename LocalTransform>
SkeletonTree skeletonFromNodes(SkeletonNodes& joints,
                               const std::string& fbxPath, float scale,
                               LocalTransform localTransform) {
    if (joints.nodes.empty()) {
        throw std::runtime_error(fmt::format(
            "FBX file '{}' has no importable transform nodes", fbxPath));
    }
    std::vector<std::string> names;
    names.reserve(joints.nodes.size());
    std::vector<Eigen::Vector3f> translations;
    std::vector<Eigen::Quaternionf> rotations;
    translations.reserve(joints.nodes.size());
    rotations.reserve(joints.nodes.size());
    for (size_t i = 0; i < joints.nodes.size(); ++i) {
        const auto transform = localTransform(i);
        names.push_back(nodeName(*joints.nodes[i]));
        translations.push_back(
            translationFromFbx(transform.translation, scale));
        rotations.push_back(rotationFromFbx(transform.rotation));
    }
    return SkeletonTree(std::move(names), std::move(joints.parents),
                        std::move(translations), std::move(rotations),
                        std::vector<int>(joints.nodes.size(), 0));
}

SkeletonTree bindSkeletonFromNodes(const ufbx_scene& scene, SkeletonNodes joints,
                                   const std::string& path, float scale) {
    const auto bind = bindTransforms(scene, joints);
    return skeletonFromNodes(joints, path, scale, [&](size_t i) { return bind[i]; });
}

struct AnimationClips {
    std::vector<FBXAnimationClipInfo> infos;
    std::vector<const ufbx_anim_stack*> stacks;
    size_t animatedCount = 0;
};

AnimationClips clipsFromScene(const ufbx_scene& scene) {
    AnimationClips clips;
    for (const ufbx_anim_stack* stack : scene.anim_stacks)
        clips.stacks.push_back(stack);

    // Some exporters put an empty default take before the authored clips.
    const auto emptyBegin = std::stable_partition(
        clips.stacks.begin(), clips.stacks.end(),
        [](const ufbx_anim_stack* stack) {
            for (const ufbx_anim_layer* layer : stack->layers) {
                if (layer->anim_props.count)
                    return true;
            }
            return false;
        });
    clips.animatedCount = emptyBegin - clips.stacks.begin();
    for (const ufbx_anim_stack* stack : clips.stacks) {
        clips.infos.push_back({stack->name.data, stack->time_begin,
                               stack->time_end,
                               scene.settings.frames_per_second});
    }
    return clips;
}

int resolveClipIndex(const AnimationClips& takes, int requestedClipIndex) {
    const auto& clips = takes.infos;
    if (clips.empty()) {
        throw std::runtime_error("FBX file has no animation clips");
    }

    if (requestedClipIndex >= 0) {
        if (requestedClipIndex >= static_cast<int>(clips.size())) {
            throw std::runtime_error(fmt::format(
                "FBX clip index {} is out of range [0, {})", requestedClipIndex,
                static_cast<int>(clips.size())));
        }
        return requestedClipIndex;
    }

    // Static takes remain selectable, including files without animation curves.
    const size_t count = takes.animatedCount ? takes.animatedCount : clips.size();
    int longestIndex = 0;
    double longestDuration = clips[0].endTime - clips[0].startTime;
    for (int i = 1; i < static_cast<int>(count); ++i) {
        const double duration = clips[i].endTime - clips[i].startTime;
        if (duration > longestDuration) {
            longestDuration = duration;
            longestIndex = i;
        }
    }
    return longestIndex;
}

glm::vec3 glmVec3FromFbx(const ufbx_vec3& v, float scale) {
    return glm::vec3(static_cast<float>(v.x) * scale,
                     static_cast<float>(v.y) * scale,
                     static_cast<float>(v.z) * scale);
}

glm::vec3 glmNormalFromFbx(const ufbx_vec3& v) {
    return glm::vec3(static_cast<float>(v.x), static_cast<float>(v.y),
                     static_cast<float>(v.z));
}

glm::vec2 glmVec2FromFbx(const ufbx_vec2& v) {
    return glm::vec2(static_cast<float>(v.x), static_cast<float>(v.y));
}

const ufbx_skin_deformer* skinForMesh(const ufbx_mesh& mesh) {
    return mesh.skin_deformers.count ? mesh.skin_deformers[0] : nullptr;
}

std::string normalizeTexturePathString(std::string path) {
    std::replace(path.begin(), path.end(), '\\',
                 std::filesystem::path::preferred_separator);
    return path;
}

std::string embeddedTextureExtension(const uint8_t* data, size_t size,
                                     const std::string& sourceName) {
    if (size >= 8 && std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0)
        return ".png";
    if (size >= 3 && data[0] == 0xff && data[1] == 0xd8 && data[2] == 0xff)
        return ".jpg";
    if (size >= 4 && std::memcmp(data, "DDS ", 4) == 0)
        return ".dds";

    std::string extension =
        std::filesystem::path(sourceName).extension().string();
    std::transform(
        extension.begin(), extension.end(), extension.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (extension == ".png" || extension == ".jpg" || extension == ".jpeg" ||
        extension == ".tga" || extension == ".bmp" || extension == ".dds")
        return extension;
    return ".bin";
}

std::string embeddedTextureCacheStem(const std::string& sourceName) {
    std::string stem = std::filesystem::path(sourceName).stem().string();
    for (char& ch : stem) {
        const unsigned char value = static_cast<unsigned char>(ch);
        if (!std::isalnum(value) && ch != '_' && ch != '-' && ch != '.')
            ch = '_';
    }
    while (!stem.empty() && (stem.front() == '.' || stem.front() == '_'))
        stem.erase(stem.begin());
    if (stem.empty())
        stem = "embedded_texture";
    constexpr size_t MaxStemLength = 80;
    if (stem.size() > MaxStemLength)
        stem.resize(MaxStemLength);
    return stem;
}

// Only the writer which created the staging file may clean it up.
struct PendingTexture {
    std::filesystem::path path;
    std::FILE* file = nullptr;

    ~PendingTexture() {
        if (file)
            std::fclose(file);
        if (!path.empty()) {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    }
};

std::string extractEmbeddedTexture(const ufbx_texture& texture,
                                   const std::string& sourceName,
                                   const LoadControl& control) {
    const auto* data = static_cast<const uint8_t*>(texture.content.data);
    const size_t byteCount = texture.content.size;
    if (!byteCount)
        return {};

    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < byteCount; ++i) {
        if (i % (1024 * 1024) == 0)
            control.check();
        hash ^= data[i];
        hash *= 1099511628211ull;
    }

    std::error_code error;
    const std::filesystem::path cacheDir =
        std::filesystem::temp_directory_path(error) / "kangengine" /
        "fbx_embedded_textures";
    if (error) {
        fmt::print(stderr,
                   "FBX warning: cannot locate temporary directory for "
                   "embedded texture '{}': {}\n",
                   sourceName, error.message());
        return {};
    }
    std::filesystem::create_directories(cacheDir, error);
    if (error) {
        fmt::print(stderr,
                   "FBX warning: cannot create embedded texture cache '{}': "
                   "{}\n",
                   cacheDir.string(), error.message());
        return {};
    }

    const std::filesystem::path output =
        cacheDir / (embeddedTextureCacheStem(sourceName) + "_" +
                    fmt::format("{:016x}", hash) +
                    embeddedTextureExtension(data, byteCount, sourceName));
    const auto cached = [&] {
        std::error_code ec;
        return std::filesystem::is_regular_file(output, ec) &&
               std::filesystem::file_size(output, ec) == byteCount && !ec;
    };
    if (cached())
        return output.string();

    // Exclusive creation also handles simultaneous imports in other processes.
    PendingTexture pending;
    for (size_t attempt = 0;; ++attempt) {
        control.check();
        auto path = output;
        path += ".tmp." + std::to_string(attempt);
        pending.file = std::fopen(path.string().c_str(), "wbx");
        if (pending.file) {
            pending.path = std::move(path);
            break;
        }
        if (errno != EEXIST) {
            fmt::print(stderr, "FBX warning: cannot create '{}'.\n",
                       path.string());
            return {};
        }
    }

    for (size_t offset = 0; offset < byteCount;) {
        control.check();
        const auto chunk = std::min<size_t>(1024 * 1024, byteCount - offset);
        if (std::fwrite(data + offset, 1, chunk, pending.file) != chunk) {
            fmt::print(stderr, "FBX warning: cannot write '{}'.\n",
                       output.string());
            return {};
        }
        offset += chunk;
    }
    if (std::fclose(std::exchange(pending.file, nullptr)) != 0) {
        fmt::print(stderr, "FBX warning: cannot close '{}'.\n",
                   output.string());
        return {};
    }

    control.check();
    std::filesystem::rename(pending.path, output, error);
    if (!error)
        pending.path.clear();
    else if (!cached()) {
        fmt::print(stderr, "FBX warning: cannot publish '{}': {}\n",
                   output.string(), error.message());
        return {};
    }
    return output.string();
}

// A video blob may back multiple texture objects. Its address is valid only
// within the current ufbx scene. External files still take precedence.
struct TextureResolver {
    const std::string& fbxPath;
    ImportDiagnostics* diagnostics;
    const LoadControl& control;
    std::unordered_map<const void*, std::string> embedded{};
    std::unordered_map<std::filesystem::path, bool> files{};

    bool exists(const std::filesystem::path& path) {
        auto [it, inserted] = files.try_emplace(path);
        if (inserted)
            it->second = std::filesystem::exists(path);
        return it->second;
    }

    std::string resolve(const ufbx_texture& texture);
};

std::string TextureResolver::resolve(const ufbx_texture& texture) {
    std::string relative =
        normalizeTexturePathString(texture.relative_filename.data);
    std::string file =
        normalizeTexturePathString(texture.absolute_filename.data);

    const std::filesystem::path fbxFile(fbxPath);
    const std::filesystem::path fbxDir = fbxFile.parent_path();
    const std::filesystem::path fbxCompanionDir =
        fbxDir / (fbxFile.stem().string() + ".fbm");
    std::string fallback;
    auto tryResolveCandidate = [&](const std::string& value) -> std::string {
        if (value.empty())
            return {};
        std::filesystem::path path(value);
        if (path.is_absolute() && exists(path))
            return path.string();

        const std::filesystem::path filename = path.filename();
        const std::filesystem::path searchPath =
            path.is_absolute() ? filename : path;
        const std::filesystem::path parentDir = fbxDir.parent_path();
        const std::filesystem::path candidates[] = {
            fbxDir / searchPath,
            parentDir / searchPath,
            fbxCompanionDir / filename,
            parentDir / "textures" / filename,
            parentDir / "Textures" / filename,
            fbxDir / "textures" / filename,
            fbxDir / "Textures" / filename,
        };
        for (const std::filesystem::path& candidate : candidates) {
            if (exists(candidate))
                return candidate.string();
        }

        if (fallback.empty())
            fallback = (fbxDir / path).lexically_normal().string();
        return {};
    };

    std::string resolved = tryResolveCandidate(relative);
    if (!resolved.empty())
        return resolved;
    resolved = tryResolveCandidate(file);
    if (!resolved.empty())
        return resolved;
    if (texture.content.size) {
        auto [it, inserted] = embedded.try_emplace(texture.content.data);
        if (inserted)
            it->second = extractEmbeddedTexture(
                texture, relative.empty() ? file : relative, control);
        if (!it->second.empty())
            return it->second;
    }
    if (diagnostics && !fallback.empty())
        diagnostics->warnings.push_back(
            fmt::format("Texture not found: '{}'", fallback));
    return fallback;
}

FBXMaterialInfo materialInfoFromMaterial(TextureResolver& textures,
                                         const ufbx_material& material) {
    FBXMaterialInfo info;
    info.name = material.name.data;
    const auto& maps = material.fbx;
    if (maps.diffuse_color.has_value) {
        const auto color = maps.diffuse_color.value_vec3;
        const auto factor = maps.diffuse_factor.value_real;
        info.diffuseColor = {static_cast<float>(color.x * factor),
                             static_cast<float>(color.y * factor),
                             static_cast<float>(color.z * factor), 1.0f};
    }

    const auto& pbr = material.pbr;
    const auto enabled = [](const ufbx_material_map& map) {
        return map.texture_enabled && !map.feature_disabled ? map.texture : nullptr;
    };
    const auto resolve = [&](const ufbx_material_map& map) -> std::string {
        const auto* texture = enabled(map);
        return texture ? textures.resolve(*texture) : std::string{};
    };
    if (!maps.diffuse_color.has_value && pbr.base_color.has_value) {
        const auto color = pbr.base_color.value_vec3;
        info.diffuseColor = {float(color.x), float(color.y), float(color.z), 1.f};
    }
    const auto* base = enabled(pbr.base_color);
    if (const auto* texture = base ? base : maps.diffuse_color.texture) {
        info.diffuseTexturePath = textures.resolve(*texture);
        info.hasDiffuseTexture = !info.diffuseTexturePath.empty();
        info.hasEmbeddedDiffuseTexture = texture->content.size > 0;
    }

    const auto* normal = enabled(pbr.normal_map);
    if (const auto* texture = normal ? normal : maps.normal_map.texture) {
        info.normalTexturePath = textures.resolve(*texture);
        info.hasNormalTexture = !info.normalTexturePath.empty();
        info.hasEmbeddedNormalTexture = texture->content.size > 0;
    }
    info.metallicTexturePath = resolve(pbr.metalness);
    info.roughnessTexturePath = resolve(pbr.roughness);
    info.aoTexturePath = resolve(pbr.ambient_occlusion);
    info.emissiveTexturePath = resolve(pbr.emission_color);
    info.opacityTexturePath = resolve(pbr.opacity);
    if (pbr.metalness.has_value)
        info.metallic = float(pbr.metalness.value_real);
    if (pbr.roughness.has_value)
        info.roughness = float(pbr.roughness.value_real);
    if (pbr.opacity.has_value)
        info.diffuseColor[3] = float(pbr.opacity.value_real);
    if (pbr.emission_color.has_value) {
        const auto e = pbr.emission_color.value_vec3;
        const auto gain = pbr.emission_factor.has_value ? pbr.emission_factor.value_real : 1.;
        info.emissiveColor = {float(e.x * gain), float(e.y * gain), float(e.z * gain)};
    }
    return info;
}

FBXMeshMetadata meshMetadata(TextureResolver& textures, const ufbx_node& node) {
    FBXMeshMetadata metadata;
    metadata.name = nodeName(node);
    metadata.hasNormals = node.mesh->vertex_normal.exists;
    metadata.hasUVs = node.mesh->vertex_uv.exists;
    metadata.materialCount = static_cast<int>(node.materials.count);
    for (const ufbx_material* material : node.materials)
        metadata.materials.push_back(
            materialInfoFromMaterial(textures, *material));
    if (!metadata.materials.empty())
        metadata.primaryMaterialIndex = 0;

    if (const auto* skin = skinForMesh(*node.mesh)) {
        metadata.hasSkin = true;
        for (const ufbx_skin_cluster* cluster : skin->clusters)
            metadata.skinClusterNames.push_back(nodeName(*cluster->bone_node));
    }
    return metadata;
}

std::string safeNameFragment(std::string value, const std::string& fallback) {
    for (char& ch : value) {
        if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_'))
            ch = '_';
    }
    while (!value.empty() && value.front() == '_')
        value.erase(value.begin());
    while (!value.empty() && value.back() == '_')
        value.pop_back();
    return value.empty() ? fallback : value;
}

Eigen::Matrix4f eigenMatrixFromFbx(const ufbx_matrix& transform, float scale) {
    // ufbx stores the first three rows of an affine transform by column.
    Eigen::Matrix4f out = Eigen::Matrix4f::Identity();
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 3; ++row)
            out(row, col) = static_cast<float>(transform.cols[col].v[row]);
    out.block<3, 1>(0, 3) *= scale;
    return out;
}

std::array<float, 16> rowMajorArrayFromEigen(const Eigen::Matrix4f& m) {
    std::array<float, 16> out{};
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col)
            out[static_cast<size_t>(row * 4 + col)] = m(row, col);
    }
    return out;
}

glm::mat4 glmMat4FromRowMajorArray(const std::array<float, 16>& a) {
    glm::mat4 out(1.0f);
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col)
            out[col][row] = a[static_cast<size_t>(row * 4 + col)];
    }
    return out;
}

struct MeshVertexKey {
    uint32_t controlPoint;
    glm::uvec3 normal;
    glm::uvec4 tangent;
    glm::uvec2 uv;

    bool operator==(const MeshVertexKey& other) const {
        return controlPoint == other.controlPoint && normal == other.normal &&
               tangent == other.tangent && uv == other.uv;
    }
};

struct MeshVertexKeyHash {
    size_t operator()(const MeshVertexKey& key) const {
        size_t h = key.controlPoint;
        auto mix = [&](uint32_t bits) { h = (h ^ bits) * 16777619u; };
        for (int i = 0; i < 3; ++i) {
            mix(key.normal[i]);
            mix(key.tangent[i]);
        }
        mix(key.tangent.w);
        mix(key.uv.x);
        mix(key.uv.y);
        return h;
    }
};

void triangulateMeshGeometry(
    const ufbx_mesh& mesh, float scale, Scene::MeshData& meshData,
    const LoadControl& control,
    std::vector<uint32_t>* renderToControlPoint = nullptr,
    const ufbx_mesh_part* partition = nullptr) {
    const bool hasNormals = mesh.vertex_normal.exists;
    const bool hasTangents = mesh.vertex_tangent.exists;
    const bool hasUVs = mesh.vertex_uv.exists;
    const bool hasFrame =
        hasNormals && hasTangents && mesh.vertex_bitangent.exists;
    const bool needsTangents = hasTangents || hasUVs;
    const size_t indexCount =
        (partition ? partition->num_triangles : mesh.num_triangles) * 3;
    if (!indexCount)
        return;

    const size_t vertexCount =
        hasNormals ? std::min(mesh.num_vertices, indexCount) : indexCount;
    meshData.indices.reserve(indexCount);
    meshData.vertices.reserve(vertexCount);
    if (hasNormals)
        meshData.normals.reserve(vertexCount);
    if (needsTangents)
        meshData.tangents.reserve(vertexCount);
    if (hasUVs)
        meshData.uvs.reserve(vertexCount);
    if (renderToControlPoint)
        renderToControlPoint->reserve(vertexCount);

    // Bound the direct lookup to this part. Seams and sparse control point
    // IDs use the hash table, preserving distinct skin weights at equal
    // positions.
    std::vector<uint32_t> firstVertex(hasNormals ? vertexCount : 0,
                                      UFBX_NO_INDEX);
    std::unordered_map<MeshVertexKey, uint32_t, MeshVertexKeyHash> seams;
    auto matches = [&](uint32_t i, const MeshVertexKey& key) {
        return glm::floatBitsToUint(meshData.normals[i]) == key.normal &&
               (!hasUVs || glm::floatBitsToUint(meshData.uvs[i]) == key.uv) &&
               (!needsTangents ||
                glm::floatBitsToUint(meshData.tangents[i]) == key.tangent);
    };
    auto appendCorner = [&](uint32_t src, float uvSign) {
        const uint32_t point = mesh.vertex_indices[src];
        const auto normal = hasNormals
                                ? glmNormalFromFbx(mesh.vertex_normal[src])
                                : glm::vec3(0.0f);
        // Split mirrored seams even when MikkTSpace will generate tangents.
        glm::vec4 tangent(0.0f, 0.0f, 0.0f, uvSign);
        if (hasTangents) {
            const auto t = glmNormalFromFbx(mesh.vertex_tangent[src]);
            double sign = 0.0;
            if (hasFrame) {
                const auto b = glmNormalFromFbx(mesh.vertex_bitangent[src]);
                sign = glm::dot(glm::cross(normal, t), b);
            }
            if (sign == 0.0) {
                sign = ufbx_get_vertex_w_vec3(&mesh.vertex_tangent, src);
                if (mesh.reversed_winding)
                    sign = -sign;
            }
            tangent = glm::vec4(t, sign == 0.0 ? uvSign
                                               : (sign < 0.0 ? -1.0f : 1.0f));
        }
        const auto uv =
            hasUVs ? glmVec2FromFbx(mesh.vertex_uv[src]) : glm::vec2(0.0f);

        // Without normals each triangle needs its own flat-shaded corners.
        const auto dst = static_cast<uint32_t>(meshData.vertices.size());
        if (hasNormals) {
            const MeshVertexKey key{point, glm::floatBitsToUint(normal),
                                    glm::floatBitsToUint(tangent),
                                    glm::floatBitsToUint(uv)};
            const bool direct = point < firstVertex.size();
            if (direct && firstVertex[point] == UFBX_NO_INDEX) {
                firstVertex[point] = dst;
            } else if (direct && matches(firstVertex[point], key)) {
                meshData.indices.push_back(firstVertex[point]);
                return;
            } else {
                auto [it, inserted] = seams.emplace(key, dst);
                if (!inserted) {
                    meshData.indices.push_back(it->second);
                    return;
                }
            }
        }

        meshData.indices.push_back(dst);
        meshData.vertices.push_back(
            glmVec3FromFbx(mesh.vertices[point], scale));
        if (hasNormals)
            meshData.normals.push_back(normal);
        if (needsTangents)
            meshData.tangents.push_back(tangent);
        if (hasUVs)
            meshData.uvs.push_back(uv);
        if (renderToControlPoint)
            renderToControlPoint->push_back(point);
    };

    auto appendTriangle = [&](uint32_t a, uint32_t b, uint32_t c) {
        float sign = 1.0f;
        if (hasUVs && !hasFrame) {
            const auto uv = glmVec2FromFbx(mesh.vertex_uv[a]);
            const auto u = glmVec2FromFbx(mesh.vertex_uv[b]) - uv;
            const auto v = glmVec2FromFbx(mesh.vertex_uv[c]) - uv;
            if (u.x * v.y < u.y * v.x)
                sign = -1.0f;
        }
        appendCorner(a, sign);
        appendCorner(b, sign);
        appendCorner(c, sign);
    };

    std::vector<uint32_t> corners(mesh.max_face_triangles * 3);
    const auto* parts = partition ? partition : mesh.material_parts.data;
    const size_t partCount = partition ? 1 : mesh.material_parts.count;
    for (size_t partIdx = 0; partIdx < partCount; ++partIdx) {
        const auto& part = parts[partIdx];
        for (uint32_t faceIdx : part.face_indices) {
            control.check();
            const auto face = mesh.faces[faceIdx];
            if (face.num_indices < 3)
                continue;
            if (face.num_indices == 3) {
                appendTriangle(face.index_begin, face.index_begin + 1,
                               face.index_begin + 2);
                continue;
            }
            const size_t triangles = ufbx_triangulate_face(
                corners.data(), corners.size(), &mesh, face);
            for (size_t i = 0; i < triangles * 3; i += 3)
                appendTriangle(corners[i], corners[i + 1], corners[i + 2]);
        }
    }

    if (meshData.vertices.empty())
        return;
    control.check();
    meshData.fillMissingAttributes();
    if (hasTangents)
        Geometry::orthonormalizeTangents(meshData);
    else
        Geometry::computeTangents(meshData);
}

SkeletonMotion loadMotionFromScene(const std::string& fbxPath,
                                   const ufbx_scene& scene,
                                   const AnimationClips& clips, int clipIndex,
                                   float fps, float scale,
                                   const detail::LoadControl& control,
                                   std::shared_ptr<SkeletonTree>* bindSkeleton = nullptr) {
    clipIndex = resolveClipIndex(clips, clipIndex);

    const FBXAnimationClipInfo& clip = clips.infos[clipIndex];
    if (fps <= 0.0f)
        fps = static_cast<float>(clip.frameRate);
    if (fps <= 0.0f)
        throw std::runtime_error("FBX motion fps must be positive or available "
                                 "from the source clip");

    const double start = clip.startTime;
    const double end = clip.endTime;
    if (end < start)
        throw std::runtime_error("FBX clip end time is before start time");

    const double lastFrame = std::floor((end - start) * fps);
    if (!std::isfinite(lastFrame) ||
        lastFrame >= std::numeric_limits<int>::max())
        throw std::runtime_error("FBX motion frame count is out of range");
    const size_t frameCount = static_cast<size_t>(lastFrame) + 1;

    // Evaluate the whole stack, including layer weights and FBX pivot
    // rotations.
    const ufbx_anim* anim = clips.stacks[clipIndex]->anim;
    auto joints = orderedImportNodes(scene);
    if (bindSkeleton)
        *bindSkeleton = std::make_shared<SkeletonTree>(
            bindSkeletonFromNodes(scene, joints, fbxPath, scale));
    auto tree = std::make_shared<SkeletonTree>(skeletonFromNodes(
        joints, fbxPath, scale, [&](size_t i) {
            return ufbx_evaluate_transform(anim, joints.nodes[i], start);
        }));

    // The first sample already contains all static joints. Only the root
    // needs a full transform after that, including animated pivot offsets.
    // Check before multiplying frame and joint counts on 32-bit targets.
    if (frameCount > std::vector<float>().max_size() / 4 / joints.nodes.size())
        throw std::runtime_error(
            "FBX motion exceeds the addressable buffer size");
    control.progress("sampling", 0, frameCount);
    const size_t stride = joints.nodes.size() * 4;
    std::vector<float> rootTranslations(frameCount * 3);
    std::vector<float> localRotationsWxyz(stride * frameCount);
    std::vector<size_t> animated;
    auto writeRotation = [](float* dst, const Eigen::Quaternionf& q) {
        dst[0] = q.w();
        dst[1] = q.x();
        dst[2] = q.y();
        dst[3] = q.z();
    };
    const auto& firstRoot = tree->localTranslation(0);
    std::copy_n(firstRoot.data(), 3, rootTranslations.data());
    for (int i = 0; i < tree->numJoints(); ++i) {
        writeRotation(localRotationsWxyz.data() + 4 * i,
                      tree->localRotation(i));
        // ufbx counts connected properties as well as direct animation curves.
        if (i > 0 && joints.nodes[i]->props.num_animated)
            animated.push_back(i);
    }

    constexpr uint32_t rotationOnly = UFBX_TRANSFORM_FLAG_EXPLICIT_INCLUDES |
                                      UFBX_TRANSFORM_FLAG_INCLUDE_ROTATION;
    for (size_t f = 1; f < frameCount; ++f) {
        control.step("sampling", f, frameCount);
        const double time = start + static_cast<double>(f) / fps;
        float* rotations = localRotationsWxyz.data() + f * stride;
        std::copy_n(localRotationsWxyz.data(), stride, rotations);
        const auto root = ufbx_evaluate_transform(anim, joints.nodes[0], time);
        const auto translation = translationFromFbx(root.translation, scale);
        std::copy_n(translation.data(), 3, rootTranslations.data() + f * 3);
        writeRotation(rotations, rotationFromFbx(root.rotation));
        for (size_t i : animated) {
            const auto pose = ufbx_evaluate_transform_flags(
                anim, joints.nodes[i], time, rotationOnly);
            writeRotation(rotations + 4 * i, rotationFromFbx(pose.rotation));
        }
    }

    control.progress("sampling", frameCount, frameCount);
    return SkeletonMotion(std::move(tree), fps, clip.name,
                          std::move(rootTranslations),
                          std::move(localRotationsWxyz));
}

void remapSkinnedMeshesByName(std::vector<FBXSkinnedMeshInfo>& meshes,
                              const SkeletonTree& tree) {
    std::unordered_map<std::string, int> sourceIndexByName;
    const std::vector<std::string>& sourceNames = tree.nodeNames();
    sourceIndexByName.reserve(sourceNames.size());
    for (int i = 0; i < static_cast<int>(sourceNames.size()); ++i) {
        if (!sourceIndexByName.emplace(sourceNames[static_cast<size_t>(i)], i).second)
            throw std::runtime_error("FBX target skeleton has duplicate joint names");
    }

    for (FBXSkinnedMeshInfo& mesh : meshes) {
        mesh.skinnedMeshData.boneNodeIndices.clear();
        mesh.skinnedMeshData.boneNodeIndices.reserve(mesh.boneNames.size());
        for (const std::string& boneName : mesh.boneNames) {
            auto it = sourceIndexByName.find(boneName);
            if (it == sourceIndexByName.end()) {
                throw std::runtime_error(fmt::format(
                    "FBX skin bone '{}' is missing from target skeleton",
                    boneName));
            }
            mesh.skinnedMeshData.boneNodeIndices.push_back(it->second);
        }
    }
}

void transformMeshData(Scene::MeshData& meshData, const glm::mat4& transform) {
    if (transform == glm::mat4(1.0f))
        return;

    const glm::mat3 linear(transform);
    const bool reflected = glm::determinant(linear) < 0.0f;
    if (reflected) {
        for (size_t i = 0; i + 2 < meshData.indices.size(); i += 3)
            std::swap(meshData.indices[i + 1], meshData.indices[i + 2]);
    }

    // Cofactors give the inverse transpose up to scale and also handle
    // a flattened axis without dividing by a zero determinant.
    const float sign = reflected ? -1.0f : 1.0f;
    const glm::mat3 normalTransform(sign * glm::cross(linear[1], linear[2]),
                                    sign * glm::cross(linear[2], linear[0]),
                                    sign * glm::cross(linear[0], linear[1]));

    for (glm::vec3& position : meshData.vertices) {
        const glm::vec4 p = transform * glm::vec4(position, 1.0f);
        position = glm::vec3(p);
    }

    for (glm::vec3& normal : meshData.normals) {
        const glm::vec3 n = normalTransform * normal;
        const float len = glm::length(n);
        normal = (len > 0.0f) ? (n / len) : glm::vec3(0.0f, 1.0f, 0.0f);
    }

    for (glm::vec4& tangent : meshData.tangents)
        tangent = glm::vec4(linear * glm::vec3(tangent), sign * tangent.w);
    Geometry::orthonormalizeTangents(meshData);
}

void bakeStaticTransform(Scene::MeshData& mesh, const ufbx_node& node,
                         float scale) {
    // Vertex positions already use the requested units. Scale only the
    // translation of the combined geometry, node and parent transform.
    const auto& world = node.geometry_to_world;
    glm::mat4 transform(1.0f);
    for (int col = 0; col < 3; ++col)
        transform[col] = glm::vec4(glmVec3FromFbx(world.cols[col], 1.0f), 0.0f);
    transform[3] = glm::vec4(glmVec3FromFbx(world.cols[3], scale), 1.0f);
    transformMeshData(mesh, transform);
}

void bakeBindMeshTransforms(std::vector<FBXSkinnedMeshInfo>& meshes) {
    for (FBXSkinnedMeshInfo& mesh : meshes) {
        if (mesh.bindMeshMatrices.empty() || mesh.bindBoneMatrices.empty())
            continue;
        // Recover one common mesh transform; slot zero is not necessarily root.
        const glm::mat4 boneBind =
            glmMat4FromRowMajorArray(mesh.bindBoneMatrices[0]);
        const glm::mat4 meshToBoneBind =
            glmMat4FromRowMajorArray(mesh.bindMeshMatrices[0]);
        const glm::mat4 meshBindWorld = boneBind * meshToBoneBind;
        if (mesh.bindBoneMatrices.size() != mesh.bindMeshMatrices.size())
            throw std::runtime_error("FBX cluster bind matrix count mismatch");
        for (size_t slot = 0; slot < mesh.bindBoneMatrices.size(); ++slot) {
            const glm::mat4 candidate =
                glmMat4FromRowMajorArray(mesh.bindBoneMatrices[slot]) *
                glmMat4FromRowMajorArray(mesh.bindMeshMatrices[slot]);
            for (int col = 0; col < 4; ++col)
                for (int row = 0; row < 4; ++row) {
                    const float expected = meshBindWorld[col][row];
                    const float actual = candidate[col][row];
                    if (!std::isfinite(expected) || !std::isfinite(actual) ||
                        std::abs(actual - expected) > 1e-4f * (1.0f + std::abs(expected)))
                        throw std::runtime_error(fmt::format(
                            "FBX mesh '{}' has inconsistent bind transforms at bone '{}'",
                            mesh.metadata.name, mesh.boneNames[slot]));
                }
        }
        transformMeshData(mesh.skinnedMeshData.mesh, meshBindWorld);
    }
}

std::vector<FBXSkinnedMeshInfo> loadSkinnedMeshesFromScene(
    const std::string& fbxPath, const ufbx_scene& scene, float scale,
    ImportDiagnostics* diagnostics = nullptr, const LoadControl& control = {},
    bool splitMaterials = false) {
    TextureResolver textures{fbxPath, diagnostics, control};
    const auto joints = orderedImportNodes(scene);
    std::vector<int> jointIds(scene.nodes.count, -1);
    for (size_t i = 0; i < joints.nodes.size(); ++i)
        jointIds[joints.nodes[i]->typed_id] = static_cast<int>(i);

    std::vector<FBXSkinnedMeshInfo> result;
    size_t visited = 0;
    for (const ufbx_node* node : scene.nodes) {
        control.step("nodes", visited++, scene.nodes.count);
        if (!node->mesh)
            continue;

        const auto metadata = meshMetadata(textures, *node);
        const bool split = splitMaterials && metadata.materialCount > 1 &&
                           node->mesh->material_parts.count > 1;
        const size_t parts = split ? node->mesh->material_parts.count : 1;
        for (size_t part = 0; part < parts; ++part) {
            FBXSkinnedMeshInfo info;
            info.metadata = metadata;
            if (split)
                info.metadata.primaryMaterialIndex = static_cast<int>(part);
            auto& data = info.skinnedMeshData;
            std::vector<uint32_t> renderToControlPoint;
            triangulateMeshGeometry(*node->mesh, scale, data.mesh, control,
                                    &renderToControlPoint,
                                    split ? &node->mesh->material_parts[part] : nullptr);
            if (data.mesh.vertices.empty())
                continue;
            info.metadata.vertexCount = static_cast<int>(data.mesh.vertices.size());
            info.metadata.indexCount = static_cast<int>(data.mesh.indices.size());
            data.boneIndices.assign(data.mesh.vertices.size(), glm::ivec4(-1));
            data.boneWeights.assign(data.mesh.vertices.size(), glm::vec4(0.0f));

            const auto* skin = skinForMesh(*node->mesh);
            if (!skin) {
                bakeStaticTransform(data.mesh, *node, scale);
                info.unweightedVertexCount = info.metadata.vertexCount;
                result.push_back(std::move(info));
                continue;
            }
            if (skin->clusters.count > Scene::MaxSkinningBones) {
                throw std::runtime_error(
                    fmt::format("FBX mesh '{}' has {} skin bones, but GPU skinning "
                                "supports at most {}",
                                info.metadata.name, skin->clusters.count,
                                Scene::MaxSkinningBones));
            }

            // Geometry-to-bone includes the mesh's non-inherited geometric
            // transform.
            info.boneNames = info.metadata.skinClusterNames;
            for (const ufbx_skin_cluster* cluster : skin->clusters) {
                data.boneNodeIndices.push_back(
                    jointIds[cluster->bone_node->typed_id]);
                const auto bindMesh =
                    eigenMatrixFromFbx(cluster->geometry_to_bone, scale);
                const auto bindBone =
                    eigenMatrixFromFbx(cluster->bind_to_world, scale);
                info.bindMeshMatrices.push_back(rowMajorArrayFromEigen(bindMesh));
                info.bindBoneMatrices.push_back(rowMajorArrayFromEigen(bindBone));
                data.inverseBindMatrices.push_back(glmMat4FromRowMajorArray(
                    rowMajorArrayFromEigen(bindBone.inverse())));
            }

            // ufbx sorts each control point's influences by decreasing weight.
            for (size_t i = 0; i < renderToControlPoint.size(); ++i) {
                if (i % 1024 == 0)
                    control.check();
                const auto vertex = skin->vertices[renderToControlPoint[i]];
                if (vertex.num_weights > 4)
                    ++info.overweightVertexCount;
                float sum = 0.0f;
                const uint32_t count = std::min(vertex.num_weights, 4u);
                for (uint32_t j = 0; j < count; ++j) {
                    const auto weight = skin->weights[vertex.weight_begin + j];
                    data.boneIndices[i][j] = static_cast<int>(weight.cluster_index);
                    data.boneWeights[i][j] = static_cast<float>(weight.weight);
                    sum += data.boneWeights[i][j];
                }
                if (sum > 1e-8f)
                    data.boneWeights[i] /= sum;
                else
                    ++info.unweightedVertexCount;
            }
            if (diagnostics && info.overweightVertexCount)
                diagnostics->warnings.push_back(fmt::format(
                    "Mesh '{}': kept the four largest skin weights on {} vertices",
                    info.metadata.name, info.overweightVertexCount));
            if (diagnostics && info.unweightedVertexCount)
                diagnostics->warnings.push_back(fmt::format(
                    "Mesh '{}': {} vertices have no usable skin weights",
                    info.metadata.name, info.unweightedVertexCount));
            result.push_back(std::move(info));
        }
    }

    control.check();
    bakeBindMeshTransforms(result);
    control.progress("nodes", visited, visited);
    return result;
}

} // namespace

SkeletonTree FBXLoader::loadSkeleton(const std::string& fbxPath,
                                     std::optional<float> scale,
                                     std::optional<UpAxis> upAxis, bool bindPose) {
    return detail::readFbxSkeleton(fbxPath, scale, upAxis, bindPose, {});
}

SkeletonTree detail::readFbxSkeleton(const std::string& fbxPath,
                                     std::optional<float> scale,
                                     std::optional<UpAxis> upAxis,
                                     bool bindPose,
                                     const LoadControl& control) {
    auto scene = loadSceneOrThrow(fbxPath, LoadContent::Skeleton, upAxis,
                                  nullptr, control);
    auto joints = orderedImportNodes(*scene);
    const float unitScale = importScale(*scene, scale);
    if (bindPose)
        return bindSkeletonFromNodes(*scene, std::move(joints), fbxPath, unitScale);
    return skeletonFromNodes(joints, fbxPath, unitScale, [&](size_t i) {
        return joints.nodes[i]->local_transform;
    });
}

std::vector<FBXAnimationClipInfo>
FBXLoader::loadAnimationClipInfos(const std::string& fbxPath) {
    return detail::readFbxClips(fbxPath, {});
}

std::vector<FBXAnimationClipInfo>
detail::readFbxClips(const std::string& fbxPath, const LoadControl& control) {
    auto scene = loadSceneOrThrow(fbxPath, LoadContent::Motion, std::nullopt,
                                  nullptr, control);
    return clipsFromScene(*scene).infos;
}

SkeletonMotion FBXLoader::loadMotion(const std::string& fbxPath, int clipIndex,
                                     float fps, std::optional<float> scale,
                                     std::optional<UpAxis> upAxis) {
    return detail::readFbxMotion(fbxPath, clipIndex, fps, scale, upAxis, {});
}

SkeletonMotion detail::readFbxMotion(const std::string& fbxPath, int clipIndex,
                                    float fps, std::optional<float> scale,
                                    std::optional<UpAxis> upAxis,
                                    const LoadControl& control) {
    control.progress("reading");
    auto scene = loadSceneOrThrow(fbxPath, LoadContent::Motion, upAxis, nullptr,
                                  control);
    return loadMotionFromScene(fbxPath, *scene, clipsFromScene(*scene),
                               clipIndex, fps, importScale(*scene, scale), control);
}

std::vector<FBXStaticMeshInfo>
FBXLoader::loadMeshes(const std::string& fbxPath, std::optional<float> scale,
                      std::optional<UpAxis> upAxis) {
    return detail::readFbxMeshes(fbxPath, scale, upAxis, {});
}

std::vector<FBXStaticMeshInfo>
detail::readFbxMeshes(const std::string& fbxPath, std::optional<float> scale,
                      std::optional<UpAxis> upAxis, const LoadControl& control) {
    control.progress("reading");
    auto scene = loadSceneOrThrow(fbxPath, LoadContent::StaticMeshes, upAxis,
                                  nullptr, control);
    const float factor = importScale(*scene, scale);
    TextureResolver textures{fbxPath, nullptr, control};
    std::vector<FBXStaticMeshInfo> result;
    size_t visited = 0;
    for (const ufbx_node* node : scene->nodes) {
        control.step("nodes", visited++, scene->nodes.count);
        if (!node->mesh)
            continue;
        const auto metadata = meshMetadata(textures, *node);
        const bool split =
            metadata.materialCount > 1 && node->mesh->material_parts.count > 1;
        const int count =
            split ? std::min(metadata.materialCount,
                             static_cast<int>(node->mesh->material_parts.count))
                  : 1;
        for (int i = 0; i < count; ++i) {
            FBXStaticMeshInfo info;
            info.metadata = metadata;
            if (split) {
                info.metadata.name +=
                    "_" + safeNameFragment(metadata.materials[i].name,
                                           "material_" + std::to_string(i));
                info.metadata.primaryMaterialIndex = i;
            }
            triangulateMeshGeometry(
                *node->mesh, factor, info.meshData, control, nullptr,
                split ? &node->mesh->material_parts[i] : nullptr);
            if (info.meshData.vertices.empty())
                continue;
            bakeStaticTransform(info.meshData, *node, factor);
            info.metadata.vertexCount =
                static_cast<int>(info.meshData.vertices.size());
            info.metadata.indexCount =
                static_cast<int>(info.meshData.indices.size());
            result.push_back(std::move(info));
        }
    }

    control.progress("nodes", visited, visited);
    return result;
}

std::vector<FBXSkinnedMeshInfo> FBXLoader::loadSkinnedMeshes(
    const std::string& fbxPath, std::optional<float> scale,
    const SkeletonTree* skeletonTree, std::optional<UpAxis> upAxis) {
    return detail::readFbxSkins(fbxPath, scale, skeletonTree, upAxis, {});
}

std::vector<FBXSkinnedMeshInfo>
detail::readFbxSkins(const std::string& fbxPath, std::optional<float> scale,
                     const SkeletonTree* skeletonTree,
                     std::optional<UpAxis> upAxis, const LoadControl& control) {
    auto scene = loadSceneOrThrow(fbxPath, LoadContent::Meshes, upAxis, nullptr,
                                  control);
    auto meshes = loadSkinnedMeshesFromScene(
        fbxPath, *scene, importScale(*scene, scale), nullptr, control);
    if (skeletonTree)
        remapSkinnedMeshesByName(meshes, *skeletonTree);
    return meshes;
}

FBXImportResult FBXLoader::parse(const std::string& fbxPath, int clipIndex,
                                 float fps, std::optional<float> scale,
                                 std::optional<UpAxis> upAxis) {
    return detail::readFbx(fbxPath, fbxPath, clipIndex, fps, scale, upAxis, {});
}

FBXImportResult FBXLoader::parseWithBind(const std::string& motionFbxPath,
                                         const std::string& bindFbxPath,
                                         int clipIndex, float fps,
                                         std::optional<float> scale,
                                         std::optional<UpAxis> upAxis) {
    return detail::readFbx(motionFbxPath, bindFbxPath, clipIndex, fps, scale,
                           upAxis, {});
}

detail::FbxClip detail::readFbxClip(const std::string& path, float scale,
                                    std::optional<int> clipIndex, bool skin,
                                    const LoadControl& control) {
    FbxClip result;
    ImportDiagnostics diagnostics;
    control.progress("reading");
    const auto content = !clipIndex ? LoadContent::Meshes
                                    : skin ? LoadContent::Character : LoadContent::Motion;
    auto scene = loadSceneOrThrow(path, content, UpAxis::Y, &diagnostics, control);
    const float unitScale = importScale(*scene, scale);
    if (clipIndex) {
        result.motion = loadMotionFromScene(path, *scene, clipsFromScene(*scene),
                                            *clipIndex, -1.f, unitScale, control,
                                            &result.bindTree);
    } else {
        result.bindTree = std::make_shared<SkeletonTree>(bindSkeletonFromNodes(
            *scene, orderedImportNodes(*scene), path, unitScale));
    }

    if (skin) {
        auto meshes = loadSkinnedMeshesFromScene(path, *scene, unitScale, &diagnostics, control);
        result.meshes.reserve(meshes.size());
        for (auto& mesh : meshes)
            result.meshes.push_back(std::make_shared<FBXSkinnedMeshInfo>(std::move(mesh)));
    }
    control.check();
    diagnostics.printWarnings("FBXLoader " + path);
    return result;
}

FBXImportResult detail::readFbx(const std::string& motionFbxPath,
                                const std::string& bindFbxPath, int clipIndex,
                                float fps, std::optional<float> scale,
                                std::optional<UpAxis> upAxis,
                                const LoadControl& control, bool splitMaterials) {
    FBXImportResult result;
    const bool split = motionFbxPath != bindFbxPath;
    control.progress("reading");
    auto scene = loadSceneOrThrow(
        motionFbxPath, split ? LoadContent::Motion : LoadContent::Character,
        upAxis, &result.diagnostics, control);
    auto clips = clipsFromScene(*scene);
    result.character.motion =
        loadMotionFromScene(motionFbxPath, *scene, clips, clipIndex, fps,
                            importScale(*scene, scale), control);
    result.clips = std::move(clips.infos);

    // Reuse a combined file, or release the motion scene before loading skin.
    if (split) {
        scene.reset();
        control.progress("reading_bind");
        scene = loadSceneOrThrow(bindFbxPath, LoadContent::Meshes, upAxis,
                                 &result.diagnostics, control);
    }
    result.character.skinnedMeshes = loadSkinnedMeshesFromScene(
        bindFbxPath, *scene, importScale(*scene, scale), &result.diagnostics,
        control, splitMaterials);
    if (split)
        remapSkinnedMeshesByName(result.character.skinnedMeshes,
                                 result.character.motion.skeletonTree());
    control.check();
    result.diagnostics.printWarnings("FBXLoader " + motionFbxPath);
    return result;
}

FBXCharacterData FBXLoader::loadCharacter(const std::string& fbxPath,
                                          int clipIndex, float fps,
                                          std::optional<float> scale,
                                          std::optional<UpAxis> upAxis) {
    return std::move(parse(fbxPath, clipIndex, fps, scale, upAxis).character);
}

FBXCharacterData
FBXLoader::loadCharacterWithBind(const std::string& motionFbxPath,
                                 const std::string& bindFbxPath, int clipIndex,
                                 float fps, std::optional<float> scale,
                                 std::optional<UpAxis> upAxis) {
    return std::move(
        parseWithBind(motionFbxPath, bindFbxPath, clipIndex, fps, scale, upAxis)
            .character);
}

namespace FBXDebug {

std::vector<SkinClusterInfo>
loadSkinClusterInfos(const std::string& fbxPath, std::optional<float> scale,
                     std::optional<UpAxis> upAxis) {
    auto scene = loadSceneOrThrow(fbxPath, LoadContent::Meshes, upAxis);
    const float factor = importScale(*scene, scale);
    std::vector<SkinClusterInfo> result;
    for (const ufbx_node* node : scene->nodes) {
        if (!node->mesh)
            continue;
        const auto* skin = skinForMesh(*node->mesh);
        if (!skin)
            continue;
        for (const ufbx_skin_cluster* cluster : skin->clusters) {
            SkinClusterInfo info;
            info.meshName = nodeName(*node);
            info.clusterName = cluster->name.data;
            info.linkName = nodeName(*cluster->bone_node);
            info.indexCount = static_cast<int>(cluster->vertices.count);
            info.weightCount = static_cast<int>(cluster->weights.count);
            if (info.indexCount) {
                const auto bounds = std::minmax_element(
                    cluster->vertices.begin(), cluster->vertices.end());
                info.minIndex = static_cast<int>(*bounds.first);
                info.maxIndex = static_cast<int>(*bounds.second);
            }
            if (info.weightCount) {
                info.minWeight = info.maxWeight = cluster->weights[0];
                for (double weight : cluster->weights) {
                    info.minWeight = std::min(info.minWeight, weight);
                    info.maxWeight = std::max(info.maxWeight, weight);
                    info.weightSum += weight;
                }
            }
            for (int i = 0; i < 3; ++i) {
                info.transformTranslation[i] =
                    cluster->geometry_to_bone.cols[3].v[i] * factor;
                info.transformLinkTranslation[i] =
                    cluster->bind_to_world.cols[3].v[i] * factor;
            }
            result.push_back(std::move(info));
        }
    }
    return result;
}

} // namespace FBXDebug

} // namespace Asset
} // namespace KE
