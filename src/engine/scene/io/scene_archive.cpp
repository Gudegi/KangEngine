#include "scene_archive.hpp"
#include "scene_validation.hpp"

#include "animation/skeleton_math.hpp"
#include "asset/mesh_loader.hpp"
#include "asset/rigid_desc.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/light_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/native/xform_token.hpp"
#include "engine/scene/component/articulation_component.hpp"
#include "engine/scene/render/material_texture_slots.hpp"
#include "engine/scene/render/scene_render_bridge.hpp"
#include "geometry/mesh_file_source.hpp"
#include "geometry/primitive_mesh.hpp"

#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>

namespace KE::Scene::SceneArchive {
namespace {
using YAML::Node;
using namespace SceneValidation;
namespace fs = std::filesystem;

void checkMap(const Node& node, const std::string& path,
              std::initializer_list<std::string_view> keys = {}) {
    if (!node.IsMap())
        throw std::invalid_argument(path + ": expected a mapping");

    std::unordered_set<std::string> names;
    for (const auto& pair : node) {
        const auto key = pair.first.as<std::string>();
        if (key.empty() || !names.insert(key).second)
            throw std::invalid_argument(path + ": empty or duplicate key '" +
                                        key + "'");
        if (keys.size() &&
            std::find(keys.begin(), keys.end(), key) == keys.end())
            throw std::invalid_argument(path + ": unsupported key " + key);
    }
}

float finiteValue(float value) {
    if (!std::isfinite(value))
        throw std::invalid_argument("Non-finite scene value");
    return value;
}

float number(const Node& node) { return finiteValue(node.as<float>()); }

template <class V> V readVector(const Node& node) {
    if (!node.IsSequence() || node.size() != V::length())
        throw std::invalid_argument("Invalid scene vector length");
    V value;
    for (int i = 0; i < V::length(); ++i)
        if constexpr (std::is_same_v<typename V::value_type, int>)
            value[i] = node[i].as<int>();
        else
            value[i] = number(node[i]);
    return value;
}

template <class V> Node writeVector(const V& value) {
    Node result(YAML::NodeType::Sequence);
    result.SetStyle(YAML::EmitterStyle::Flow);
    for (int i = 0; i < V::length(); ++i)
        if constexpr (std::is_same_v<typename V::value_type, int>)
            result.push_back(value[i]);
        else
            result.push_back(finiteValue(value[i]));
    return result;
}

glm::mat4 readMatrix(const Node& value, const std::string& path) {
    if (!value.IsSequence() || value.size() != 4)
        throw std::invalid_argument(path + ": invalid matrix");
    glm::mat4 matrix;
    for (int col = 0; col < 4; ++col)
        matrix[col] = readVector<glm::vec4>(value[col]);
    return matrix;
}

Node writeMatrix(const glm::mat4& matrix) {
    Node value;
    for (int col = 0; col < 4; ++col)
        value.push_back(writeVector(matrix[col]));
    return value;
}

// The file keeps authored operations, including inactive ones. Matrices are
// four columns, quaternions are XYZW, and rotateXYZ uses degrees.
struct Operation {
    const char* name;
    const Token& token;
};

const Operation operations[] = {
    {"translate", XformTokens::translate},
    {"rotateQuaternion", XformTokens::rotateQuat},
    {"rotateXYZ", XformTokens::rotateXYZ},
    {"scale", XformTokens::scale},
    {"matrix", XformTokens::transform},
};

std::string convertOrder(const std::string& name, bool toFile) {
    for (const auto& op : operations) {
        if (toFile && name == op.token.str())
            return op.name;
        if (!toFile && name == op.name)
            return op.token.str();
    }
    throw std::invalid_argument("Unsupported transform operation: " + name);
}

void readTransform(const Node& node, Prim& prim) {
    checkMap(node, prim.getPath(),
             {"translate", "rotateQuaternion", "rotateXYZ", "scale", "matrix",
              "order"});
    for (const auto& [op, token] : operations) {
        const auto value = node[op];
        if (!value)
            continue;
        if (token == XformTokens::rotateQuat) {
            const auto q = readVector<glm::vec4>(value);
            prim.setAttribute(token, glm::quat(q.w, q.x, q.y, q.z));
        } else if (token == XformTokens::transform) {
            prim.setAttribute(token, readMatrix(value, prim.getPath()));
        } else {
            prim.setAttribute(token, readVector<glm::vec3>(value));
        }
    }

    if (node["order"]) {
        auto order = node["order"].as<std::vector<std::string>>();
        for (auto& op : order)
            op = convertOrder(op, false);
        prim.setXformOpOrder(order);
    } else if (node["matrix"] || node["rotateXYZ"])
        throw std::invalid_argument(prim.getPath() +
                                    ": missing transform order");
}

Node writeTransform(const Prim& prim) {
    Node node(YAML::NodeType::Map);
    for (const auto& [op, token] : operations) {
        if (!prim.hasAttribute(token))
            continue;
        if (token == XformTokens::rotateQuat) {
            const auto q = prim.getAttribute<glm::quat>(token);
            node[op] = writeVector(glm::vec4(q.x, q.y, q.z, q.w));
        } else if (token == XformTokens::transform) {
            node[op] = writeMatrix(prim.getAttribute<glm::mat4>(token));
        } else {
            node[op] = writeVector(prim.getAttribute<glm::vec3>(token));
        }
    }

    if (prim.hasAttribute(XformTokens::opOrder)) {
        auto order =
            prim.getAttribute<std::vector<std::string>>(XformTokens::opOrder);
        for (auto& op : order)
            op = convertOrder(op, true);
        node["order"] = order;
        node["order"].SetStyle(YAML::EmitterStyle::Flow);
    } else if (prim.hasAttribute(XformTokens::transform) ||
               prim.hasAttribute(XformTokens::rotateXYZ)) {
        // Without an explicit order, only the engine's default TRS is active.
        node["order"] = YAML::Node(YAML::NodeType::Sequence);
        for (const auto& token : XformTokens::defaultOpOrder)
            node["order"].push_back(convertOrder(token.str(), true));
        node["order"].SetStyle(YAML::EmitterStyle::Flow);
    }
    return node;
}

void readPrimState(const Node& node, Prim& prim) {
    if (node["active"])
        prim.setActive(node["active"].as<bool>());
    if (node["visible"])
        prim.setVisible(node["visible"].as<bool>());
    if (node["transform"])
        readTransform(node["transform"], prim);
    if (node["pickable"])
        prim.getSelectionComponent()->setPickable(node["pickable"].as<bool>());
    if (node["manipulationGroup"].as<bool>(false))
        prim.setManipulationPolicy(ManipulationPolicy::Root);
    if (const auto strings = node["stringAttributes"]) {
        checkMap(strings, prim.getPath());
        for (const auto& item : strings)
            setStringAttribute(prim, item.first.as<std::string>(),
                               item.second.as<std::string>());
    }
}

void writePrimState(const Prim& prim, Node node) {
    if (!prim.isActive())
        node["active"] = false;
    if (!prim.isVisible())
        node["visible"] = false;
    if (prim.getParent() && !prim.getSelectionComponent()->isPickable())
        node["pickable"] = false;
    if (prim.getManipulationPolicy() == ManipulationPolicy::Root)
        node["manipulationGroup"] = true;
    const auto transform = writeTransform(prim);
    if (transform.size())
        node["transform"] = transform;
    writeStringAttributes(prim, [&](const auto& name, const auto& value) {
        node["stringAttributes"][name] = value;
    });
}

bool isObj(const fs::path& path) {
    auto ext = path.extension().string();
    for (auto& c : ext)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".obj";
}

bool relativeSource(const std::string& path) {
    return !path.empty() && path.front() != '/' &&
           path.find_first_of(":\\") == std::string::npos &&
           path.find('\0') == std::string::npos;
}

// Bound sphere allocation before multiplying the subdivision counts.
bool validSphere(int longitudes, int latitudes) {
    constexpr int maxVertices = 4 * 1024 * 1024;
    return longitudes >= 3 && latitudes >= 3 &&
           longitudes <= maxVertices / latitudes;
}

MeshData readPrimitive(const Node& node, const std::string& name) {
    const auto type = node["type"].as<std::string>();
    if (type == "Cube") {
        checkMap(node, name, {"type", "size"});
        return Geometry::createCube(number(node["size"]));
    }
    if (type == "Box") {
        checkMap(node, name, {"type", "size"});
        const auto size = readVector<glm::vec3>(node["size"]);
        return Geometry::createBox(size.x, size.y, size.z);
    }
    if (type == "Sphere") {
        checkMap(node, name, {"type", "radius", "longitudes", "latitudes"});
        const int lon = node["longitudes"].as<int>();
        const int lat = node["latitudes"].as<int>();
        if (!validSphere(lon, lat))
            throw std::invalid_argument(name + ": invalid sphere resolution");
        return Geometry::createSphere(number(node["radius"]), lon, lat);
    }
    throw std::invalid_argument(name + ": unknown primitive " + type);
}

bool sameGeometry(const MeshData& mesh, const MeshData& generated) {
    return mesh.vertices == generated.vertices &&
           mesh.indices == generated.indices &&
           mesh.normals == generated.normals && mesh.uvs == generated.uvs &&
           mesh.colors == generated.colors &&
           mesh.tangents == generated.tangents;
}

// Check for direct array edits once per mesh at save time.
bool writePrimitive(const MeshData& mesh, Node node) {
    if (const auto* cube = std::get_if<CubeSource>(&mesh.source)) {
        if (!sameGeometry(mesh, Geometry::createCube(cube->size)))
            return false;
        node["type"] = "Cube";
        node["size"] = finiteValue(cube->size);
    } else if (const auto* box = std::get_if<BoxSource>(&mesh.source)) {
        const auto s = box->size;
        if (!sameGeometry(mesh, Geometry::createBox(s.x, s.y, s.z)))
            return false;
        node["type"] = "Box";
        node["size"] = writeVector(s);
    } else if (const auto* sphere = std::get_if<SphereSource>(&mesh.source)) {
        if (!validSphere(sphere->longitudes, sphere->latitudes) ||
            !sameGeometry(mesh, Geometry::createSphere(sphere->radius,
                                                       sphere->longitudes,
                                                       sphere->latitudes)))
            return false;
        node["type"] = "Sphere";
        node["radius"] = finiteValue(sphere->radius);
        node["longitudes"] = sphere->longitudes;
        node["latitudes"] = sphere->latitudes;
    } else {
        return false;
    }
    return true;
}

template <class V> void readVectors(const Node& values, std::vector<V>& data) {
    if (!values.IsSequence())
        throw std::invalid_argument("Expected a sequence of mesh vectors");
    data.reserve(values.size());
    for (const auto& value : values)
        data.push_back(readVector<V>(value));
}

// Scope the import cache to one load, including OBJ material subsets.
struct MeshFiles {
    using Mesh = std::shared_ptr<MeshData>;
    struct Object {
        Mesh combined;
        std::unordered_map<std::string, Mesh> subsets;
    };

    const MeshLoader& loadMesh;
    fs::path directory;
    std::unordered_map<fs::path, Object> objects;

    Mesh load(const std::string& source, const Node& subset) {
        if (!relativeSource(source))
            throw std::invalid_argument("Expected a relative mesh path: " +
                                        source);
        if (loadMesh && !subset) {
            auto mesh = std::make_shared<MeshData>(loadMesh(source));
            mesh->source = std::make_shared<MeshFileSource>(*mesh, source);
            return mesh;
        }
        if (directory.empty())
            throw std::invalid_argument("Cannot resolve mesh " + source);

        const auto path = (directory / source).lexically_normal();
        if (!isObj(path))
            throw std::invalid_argument("Expected an OBJ mesh: " + source);
        auto [it, inserted] = objects.try_emplace(path);
        auto& object = it->second;
        if (inserted) {
            auto obj = Asset::loadObjWithMaterials(path.string());
            object.combined =
                std::make_shared<MeshData>(std::move(obj.meshData));
            for (auto& part : obj.subsets) {
                auto [item, unique] = object.subsets.try_emplace(part.name);
                if (unique)
                    item->second =
                        std::make_shared<MeshData>(std::move(part.meshData));
                else
                    item->second.reset();
            }
        }

        const Mesh* selected = &object.combined;
        if (subset) {
            const auto name = subset.as<std::string>();
            const auto part = object.subsets.find(name);
            if (part == object.subsets.end())
                throw std::invalid_argument(source + ": missing OBJ subset " +
                                            name);
            if (!part->second)
                throw std::invalid_argument(source + ": ambiguous OBJ subset " +
                                            name);
            selected = &part->second;
        }
        // Two declarations of the same file still own independent edits.
        if (selected->use_count() > 1)
            return std::make_shared<MeshData>(**selected);
        return *selected;
    }
};

ResourceHandle readMesh(const Node& node, const std::string& name,
                        SceneResourceManager& resources, MeshFiles& files,
                        std::shared_ptr<MeshData> mesh) {
    if (node["source"]) {
        checkMap(node, name, {"source", "subset"});
        const auto source = node["source"].as<std::string>();
        mesh = files.load(source, node["subset"]);
        checkMesh(*mesh, name);
        return resources.registerMesh(name, std::move(mesh), source);
    }

    if (!mesh)
        mesh = std::make_shared<MeshData>();
    if (node["type"]) {
        *mesh = readPrimitive(node, name);
    } else {
        checkMap(
            node, name,
            {"vertices", "normals", "uvs", "colors", "tangents", "indices"});
        readVectors(node["vertices"], mesh->vertices);
        if (node["normals"])
            readVectors(node["normals"], mesh->normals);
        if (node["uvs"])
            readVectors(node["uvs"], mesh->uvs);
        if (node["colors"])
            readVectors(node["colors"], mesh->colors);
        if (node["tangents"])
            readVectors(node["tangents"], mesh->tangents);
        mesh->indices = node["indices"].as<std::vector<unsigned>>();
    }
    checkMesh(*mesh, name);
    if (mesh->normals.empty())
        mesh->fillMissingAttributes();
    return resources.registerMesh(name, std::move(mesh));
}

template <class V>
void writeVectors(Node node, const char* key, const std::vector<V>& data) {
    if (data.empty())
        return;
    Node values(YAML::NodeType::Sequence);
    for (const auto& v : data)
        values.push_back(writeVector(v));
    node[key] = values;
}

// Emit dense arrays directly. A YAML node per coordinate can take many times
// the memory of the mesh and the resulting text combined.
template <class V>
void emitVectors(YAML::Emitter& out, const char* key,
                 const std::vector<V>& data) {
    if (data.empty())
        return;
    out << YAML::Key << key << YAML::Value << YAML::BeginSeq;
    for (const auto& v : data) {
        out << YAML::Flow << YAML::BeginSeq;
        for (int i = 0; i < V::length(); ++i)
            out << finiteValue(v[i]);
        out << YAML::EndSeq;
    }
    out << YAML::EndSeq;
}

void writeMesh(YAML::Emitter& out, const SceneResourceManager::Entry& entry,
               const fs::path& directory) {
    Node node(YAML::NodeType::Map);
    const auto& mesh = *entry.mesh;
    checkMesh(mesh, entry.name);
    if (writePrimitive(mesh, node)) {
        out << node;
        return;
    }

    // A display URI alone cannot identify the geometry or an OBJ subset.
    const auto* file =
        std::get_if<std::shared_ptr<const MeshFileSource>>(&mesh.source);
    if (file && *file && (*file)->matches(mesh)) {
        const auto& origin = **file;
        fs::path path = origin.path;
        if (path.is_absolute() && !directory.empty())
            path = path.lexically_relative(directory);

        // A moved OBJ can still be saved from the mesh in memory.
        const auto source = path.generic_string();
        if (relativeSource(source) &&
            (directory.empty() ||
             (isObj(path) && fs::is_regular_file(directory / path)))) {
            node["source"] = source;
            if (origin.subset)
                node["subset"] = *origin.subset;
            out << node;
            return;
        }
    }

    out << YAML::BeginMap;
    emitVectors(out, "vertices", mesh.vertices);
    emitVectors(out, "normals", mesh.normals);
    emitVectors(out, "uvs", mesh.uvs);
    emitVectors(out, "colors", mesh.colors);
    emitVectors(out, "tangents", mesh.tangents);
    out << YAML::Key << "indices" << YAML::Value << YAML::Flow << mesh.indices;
    out << YAML::EndMap;
}

std::string resolveTexturePath(const std::string& file,
                               const fs::path& directory) {
    if (!relativeSource(file) || directory.empty())
        throw std::invalid_argument("Expected relative texture file: " + file);
    const auto path = fs::absolute(directory / file).lexically_normal();
    if (!fs::is_regular_file(path))
        throw std::invalid_argument("Missing texture " + file);
    return path.string();
}

std::string relativeTexturePath(const std::string& source,
                                const fs::path& directory) {
    const auto path = fs::absolute(source).lexically_normal();
    const auto file = path.lexically_relative(directory).generic_string();
    if (!relativeSource(file) || !fs::is_regular_file(path))
        throw std::invalid_argument("Cannot reference texture " + source);
    return file;
}

template <class T>
T readLight(const Node& node, const fs::path& directory = {}) {
    T light;
    light.color = readVector<glm::vec3>(node["color"]);
    light.intensity = number(node["intensity"]);
    if constexpr (std::is_base_of_v<LightEmission, T>) {
        light.exposure = number(node["exposure"]);
        light.normalize = node["normalize"].as<bool>();
        light.enableColorTemperature =
            node["enableColorTemperature"].as<bool>();
        light.colorTemperature = number(node["colorTemperature"]);
        light.diffuse = number(node["diffuse"]);
        light.specular = number(node["specular"]);
        if (node["texture"])
            light.texturePath = resolveTexturePath(
                node["texture"].as<std::string>(), directory);
    }
    return light;
}

void bindLight(Prim& prim, const Node& node, const fs::path& directory) {
    const auto kind = node["kind"].as<std::string>();
    const auto& path = prim.getPath();
    if (kind == "Directional") {
        checkMap(node, path,
                 {"kind", "color", "intensity", "direction", "ambient"});
        auto light = readLight<DirectionalLight>(node);
        light.direction = readVector<glm::vec3>(node["direction"]);
        light.ambient = readVector<glm::vec3>(node["ambient"]);
        prim.setDirectionalLight(light);
    } else if (kind == "Point") {
        checkMap(node, path, {"kind", "color", "intensity", "range"});
        auto light = readLight<PointLight>(node);
        light.range = number(node["range"]);
        prim.setPointLight(light);
    } else if (kind == "Spot") {
        checkMap(node, path,
                 {"kind", "color", "intensity", "range", "direction",
                  "innerConeRadians", "outerConeRadians"});
        auto light = readLight<SpotLight>(node);
        light.range = number(node["range"]);
        light.direction = readVector<glm::vec3>(node["direction"]);
        light.innerConeAngle = number(node["innerConeRadians"]);
        light.outerConeAngle = number(node["outerConeRadians"]);
        prim.setSpotLight(light);
    } else if (kind == "Rect") {
        checkMap(node, path,
                 {"kind", "color", "intensity", "exposure", "normalize",
                  "enableColorTemperature", "colorTemperature", "diffuse",
                  "specular", "width", "height", "texture"});
        auto light = readLight<RectLight>(node, directory);
        light.width = number(node["width"]);
        light.height = number(node["height"]);
        prim.setRectLight(light);
    } else if (kind == "Dome") {
        checkMap(node, path,
                 {"kind", "color", "intensity", "exposure", "normalize",
                  "enableColorTemperature", "colorTemperature", "diffuse",
                  "specular", "textureFormat", "texture"});
        auto light = readLight<DomeLight>(node, directory);
        light.textureFormat = node["textureFormat"].as<std::string>();
        prim.setDomeLight(light);
    } else {
        throw std::invalid_argument(path + ": unsupported light " + kind);
    }
}

Node writeLight(const Prim& prim, const fs::path& directory) {
    const auto component = prim.getLightComponent();
    if (!component)
        throw std::invalid_argument(prim.getPath() + ": missing light");

    Node node;
    auto emission = [&](const char* kind, const auto& light) {
        node["kind"] = kind;
        node["color"] = writeVector(light.color);
        node["intensity"] = finiteValue(light.intensity);
        if constexpr (std::is_base_of_v<LightEmission,
                                        std::decay_t<decltype(light)>>) {
            if (!light.texturePath.empty())
                node["texture"] =
                    relativeTexturePath(light.texturePath, directory);
            node["exposure"] = light.exposure;
            node["normalize"] = light.normalize;
            node["enableColorTemperature"] = light.enableColorTemperature;
            node["colorTemperature"] = light.colorTemperature;
            node["diffuse"] = light.diffuse;
            node["specular"] = light.specular;
        }
    };
    switch (component->type()) {
    case LightType::Directional: {
        const auto light = component->directionalLight();
        emission("Directional", light);
        node["direction"] = writeVector(light.direction);
        node["ambient"] = writeVector(light.ambient);
        break;
    }
    case LightType::Point: {
        const auto light = component->pointLight();
        emission("Point", light);
        node["range"] = finiteValue(light.range);
        break;
    }
    case LightType::Spot: {
        const auto light = component->spotLight();
        emission("Spot", light);
        node["direction"] = writeVector(light.direction);
        node["range"] = finiteValue(light.range);
        node["innerConeRadians"] = finiteValue(light.innerConeAngle);
        node["outerConeRadians"] = finiteValue(light.outerConeAngle);
        break;
    }
    case LightType::Rect: {
        const auto light = component->rectLight();
        emission("Rect", light);
        node["width"] = light.width;
        node["height"] = light.height;
        break;
    }
    case LightType::Dome: {
        const auto light = component->domeLight();
        emission("Dome", light);
        node["textureFormat"] = light.textureFormat;
        break;
    }
    }
    return node;
}

ResourceHandle readTexture(const Node& node, const std::string& name,
                           SceneResourceManager& resources,
                           const fs::path& directory) {
    TextureSourceResource source;
    if (node["source"]) {
        checkMap(node, name, {"source", "srgb", "flip"});
        source.path =
            resolveTexturePath(node["source"].as<std::string>(), directory);
    } else {
        checkMap(node, name,
                 {"width", "height", "channels", "pixels", "srgb", "flip"});
        source.width = node["width"].as<int>();
        source.height = node["height"].as<int>();
        source.channels = node["channels"].as<int>();
        const auto binary = node["pixels"].as<YAML::Binary>();
        if (binary.size())
            source.pixels.assign(binary.data(), binary.data() + binary.size());
    }
    source.srgb = node["srgb"].as<bool>();
    source.flip = node["flip"].as<bool>();
    return resources.registerTextureSource(name, std::move(source));
}

Node writeTexture(const TextureSourceResource& source,
                  const fs::path& directory) {
    checkSampler(source);

    Node node;
    if (source.path.empty()) {
        node["width"] = source.width;
        node["height"] = source.height;
        node["channels"] = source.channels;
        node["pixels"] =
            YAML::Binary(source.pixels.data(), source.pixels.size());
    } else {
        node["source"] = relativeTexturePath(source.path, directory);
    }
    node["srgb"] = source.srgb;
    node["flip"] = source.flip;
    return node;
}

Material*
readMaterial(const Node& node, const std::string& name, SceneDocument& doc,
             const std::unordered_map<std::string, ResourceHandle>& textures) {
    const auto type = node["type"].as<std::string>();
    std::unique_ptr<Material> material;
    if (type == "PBR") {
        checkMap(node, name,
                 {"type", "baseColor", "metallic", "roughness", "emissiveColor",
                  "emissiveStrength", "unlit", "baseColorTexture",
                  "normalTexture", "metallicRoughnessTexture",
                  "metallicTexture", "roughnessTexture", "aoTexture",
                  "ormTexture", "emissiveTexture", "opacityTexture"});
        auto pbr = std::make_unique<PBRMaterial>();
        if (node["baseColor"])
            pbr->baseColor = readVector<glm::vec4>(node["baseColor"]);
        if (node["metallic"])
            pbr->metallic = number(node["metallic"]);
        if (node["roughness"])
            pbr->roughness = number(node["roughness"]);
        if (node["emissiveColor"])
            pbr->emissiveColor = readVector<glm::vec3>(node["emissiveColor"]);
        if (node["emissiveStrength"])
            pbr->emissiveStrength = number(node["emissiveStrength"]);
        material = std::move(pbr);
    } else if (type == "Phong") {
        checkMap(node, name,
                 {"type", "ambient", "diffuse", "specular", "shininess",
                  "unlit", "diffuseMap", "specularMap", "alphaMap",
                  "normalMap"});
        auto phong = std::make_unique<PhongMaterial>();
        if (node["ambient"])
            phong->ambient = readVector<glm::vec3>(node["ambient"]);
        if (node["diffuse"])
            phong->diffuse = readVector<glm::vec3>(node["diffuse"]);
        if (node["specular"])
            phong->specular = readVector<glm::vec3>(node["specular"]);
        if (node["shininess"])
            phong->shininess = number(node["shininess"]);
        material = std::move(phong);
    } else if (type == "Color") {
        checkMap(
            node, name,
            {"type", "style", "unlit", "baseColorTexture", "normalTexture"});
        material = std::make_unique<ColorMaterial>(
            parseColorStyle(node["style"].as<std::string>("untextured")));
    } else {
        throw std::invalid_argument(name + ": unsupported material " + type);
    }
    if (node["unlit"])
        material->setUnlit(node["unlit"].as<bool>());

    visitMaterialTextures(*material, [&](const char* slot, const char* key,
                                         auto) {
        const auto ref = node[key];
        if (!ref)
            return;
        const auto texture = ref.as<std::string>();
        const auto found = textures.find(texture);
        if (found == textures.end())
            throw std::invalid_argument(name + ": unknown texture " + texture);
        material->textureResources[slot] = found->second;
    });

    doc.materials.push_back(std::move(material));
    auto* result = doc.materials.back().get();
    doc.resources.registerMaterial(name, result);
    return result;
}

Node writeMaterial(const SceneResourceManager::Entry& entry) {
    Node node;
    if (const auto* pbr = dynamic_cast<const PBRMaterial*>(entry.material)) {
        node["type"] = "PBR";
        node["baseColor"] = writeVector(pbr->baseColor);
        node["metallic"] = finiteValue(pbr->metallic);
        node["roughness"] = finiteValue(pbr->roughness);
        if (pbr->emissiveColor != glm::vec3(0))
            node["emissiveColor"] = writeVector(pbr->emissiveColor);
        if (pbr->emissiveStrength != 0)
            node["emissiveStrength"] = finiteValue(pbr->emissiveStrength);
    } else if (const auto* phong =
                   dynamic_cast<const PhongMaterial*>(entry.material)) {
        node["type"] = "Phong";
        node["ambient"] = writeVector(phong->ambient);
        node["diffuse"] = writeVector(phong->diffuse);
        node["specular"] = writeVector(phong->specular);
        node["shininess"] = finiteValue(phong->shininess);
    } else if (const auto* color =
                   dynamic_cast<const ColorMaterial*>(entry.material)) {
        node["type"] = "Color";
        node["style"] = colorStyleName(color->colorStyle());
    } else {
        throw std::invalid_argument(entry.name + ": unsupported material");
    }
    if (entry.material->isUnlit())
        node["unlit"] = true;
    return node;
}

std::vector<ArticulationJoint> readArticulation(const Node& nodes,
                                                const std::string& path) {
    using JointType = Asset::JointDesc::Type;
    if (!nodes.IsSequence())
        throw std::invalid_argument(path + ": expected a joint list");
    std::vector<ArticulationJoint> joints;
    joints.reserve(nodes.size());
    for (const auto& node : nodes) {
        auto& edge = joints.emplace_back();
        auto& joint = edge.joint;
        const auto type = node["type"].as<std::string>();
        if (type == "Fixed") {
            checkMap(node, path,
                     {"name", "type", "parent", "child", "localPos0",
                      "localRot0", "localPos1", "localRot1"});
            joint.type = JointType::Fixed;
        } else {
            checkMap(node, path,
                     {"name", "type", "parent", "child", "localPos0",
                      "localRot0", "localPos1", "localRot1", "axis",
                      "lowerLimit", "upperLimit", "kp", "kd", "armature",
                      "effortLimit", "velocityLimit", "position", "velocity"});
            if (type != "Revolute" && type != "Prismatic")
                throw std::invalid_argument(path + ": unsupported joint " +
                                            type);
            joint.type =
                type == "Revolute" ? JointType::Revolute : JointType::Prismatic;
            const auto axis = node["axis"].as<std::string>();
            edge.axis = axis == "X"   ? 0
                        : axis == "Y" ? 1
                        : axis == "Z" ? 2
                                      : -1;
            joint.loLimit = number(node["lowerLimit"]);
            joint.hiLimit = number(node["upperLimit"]);
            if (node["position"])
                edge.position = number(node["position"]);
            if (node["velocity"])
                edge.velocity = number(node["velocity"]);
            if (node["kp"])
                joint.kp = number(node["kp"]);
            if (node["kd"])
                joint.kd = number(node["kd"]);
            if (node["armature"])
                joint.armature = number(node["armature"]);
            if (node["effortLimit"])
                joint.effortLimit = number(node["effortLimit"]);
            if (node["velocityLimit"])
                joint.velocityLimit = number(node["velocityLimit"]);
        }
        joint.name = node["name"].as<std::string>();
        edge.parent = node["parent"].as<std::string>();
        edge.child = node["child"].as<std::string>();
        edge.pos0 =
            Animation::fromGlm(readVector<glm::vec3>(node["localPos0"]));
        edge.pos1 =
            Animation::fromGlm(readVector<glm::vec3>(node["localPos1"]));
        edge.rot0 =
            Animation::fromGlm(readVector<glm::quat>(node["localRot0"]));
        edge.rot1 =
            Animation::fromGlm(readVector<glm::quat>(node["localRot1"]));
    }
    return joints;
}

Node writeArticulation(const ArticulationComponent& component) {
    using JointType = Asset::JointDesc::Type;
    Node nodes(YAML::NodeType::Sequence);
    for (const auto& edge : component.joints()) {
        const auto& joint = edge.joint;
        Node node;
        node["name"] = joint.name;
        node["parent"] = edge.parent;
        node["child"] = edge.child;
        node["localPos0"] = writeVector(Animation::toGlm(edge.pos0));
        node["localRot0"] = writeVector(Animation::toGlm(edge.rot0));
        node["localPos1"] = writeVector(Animation::toGlm(edge.pos1));
        node["localRot1"] = writeVector(Animation::toGlm(edge.rot1));
        if (joint.type == JointType::Fixed) {
            node["type"] = "Fixed";
        } else {
            node["type"] =
                joint.type == JointType::Revolute ? "Revolute" : "Prismatic";
            node["axis"] = std::string(1, "XYZ"[edge.axis]);
            node["lowerLimit"] = joint.loLimit;
            node["upperLimit"] = joint.hiLimit;
            if (edge.position)
                node["position"] = edge.position;
            if (edge.velocity)
                node["velocity"] = edge.velocity;
            if (joint.kp)
                node["kp"] = joint.kp;
            if (joint.kd)
                node["kd"] = joint.kd;
            if (joint.armature)
                node["armature"] = joint.armature;
            if (joint.effortLimit != FLT_MAX)
                node["effortLimit"] = joint.effortLimit;
            if (joint.velocityLimit != FLT_MAX)
                node["velocityLimit"] = joint.velocityLimit;
        }
        nodes.push_back(node);
    }
    return nodes;
}

void readRigidBody(const Node& node, Prim& prim) {
    using Type = Asset::CollisionGeomDesc::Type;
    const auto& path = prim.getPath();
    checkMap(node, path,
             {"dynamic", "name", "inertia", "colliders", "linearVelocity",
              "angularVelocity"});
    Asset::RigidDesc data;
    data.name = node["name"].as<std::string>(prim.getName());
    if (const auto inertia = node["inertia"]) {
        checkMap(inertia, path,
                 {"mass", "centerOfMass", "diagonalInertia", "principalAxes"});
        auto& body = data.inertial.emplace();
        body.mass = number(inertia["mass"]);
        body.diagInertia = Animation::fromGlm(
            readVector<glm::vec3>(inertia["diagonalInertia"]));
        if (inertia["centerOfMass"])
            body.com = Animation::fromGlm(
                readVector<glm::vec3>(inertia["centerOfMass"]));
        if (inertia["principalAxes"])
            body.quat = Animation::fromGlm(
                readVector<glm::quat>(inertia["principalAxes"]));
    }
    const auto shapes = node["colliders"];
    if (!shapes.IsSequence())
        throw std::invalid_argument(path + ": expected a collider list");
    for (const auto& item : shapes) {
        checkMap(item, path,
                 {"type", "name", "position", "rotation", "halfExtents",
                  "radius", "halfHeight", "material"});
        auto& shape = data.collisionGeoms.emplace_back();
        shape.name = item["name"].as<std::string>("");
        const auto type = item["type"].as<std::string>();
        if (type == "Box" && !item["radius"] && !item["halfHeight"]) {
            shape.type = Type::Box;
            const auto size = readVector<glm::vec3>(item["halfExtents"]);
            for (int i = 0; i < 3; ++i)
                shape.size[i] = size[i];
        } else if (type == "Capsule" && !item["halfExtents"]) {
            shape.type = Type::Capsule;
            shape.size[0] = number(item["radius"]);
            shape.size[1] = number(item["halfHeight"]);
        } else if (type == "Sphere" && !item["halfExtents"] &&
                   !item["halfHeight"]) {
            shape.type = Type::Sphere;
            shape.size[0] = number(item["radius"]);
        } else {
            throw std::invalid_argument(path + ": invalid collider " + type);
        }
        if (item["position"])
            shape.pos =
                Animation::fromGlm(readVector<glm::vec3>(item["position"]));
        if (item["rotation"])
            shape.quat =
                Animation::fromGlm(readVector<glm::quat>(item["rotation"]));
        if (const auto material = item["material"]) {
            checkMap(material, path,
                     {"staticFriction", "dynamicFriction", "restitution",
                      "frictionCombine", "restitutionCombine"});
            auto& m = shape.physicsMaterial;
            m.staticFriction = number(material["staticFriction"]);
            m.dynamicFriction = number(material["dynamicFriction"]);
            m.restitution = number(material["restitution"]);
            if (material["frictionCombine"])
                m.frictionCombineMode = combineMode(
                    material["frictionCombine"].as<std::string>(), path);
            if (material["restitutionCombine"])
                m.restitutionCombineMode = combineMode(
                    material["restitutionCombine"].as<std::string>(), path);
            shape.friction = m.dynamicFriction;
        }
    }
    prim.setRigidBody(data, node["dynamic"].as<bool>());
    if (node["linearVelocity"] || node["angularVelocity"]) {
        auto velocity = [&](const char* key) {
            return node[key] ? readVector<glm::vec3>(node[key]) : glm::vec3(0);
        };
        prim.getRigidBodyComponent()->setInitialVelocity(
            velocity("linearVelocity"), velocity("angularVelocity"));
    }
}

Node writeRigidBody(const RigidBodyComponent& body) {
    const auto& data = body.data();
    Node node;
    node["dynamic"] = body.isDynamic();
    if (body.linearVelocity() != glm::vec3(0))
        node["linearVelocity"] = writeVector(body.linearVelocity());
    if (body.angularVelocity() != glm::vec3(0))
        node["angularVelocity"] = writeVector(body.angularVelocity());
    node["name"] = data.name;
    if (data.inertial) {
        const auto& body = *data.inertial;
        auto inertia = node["inertia"];
        inertia["mass"] = body.mass;
        inertia["centerOfMass"] = writeVector(Animation::toGlm(body.com));
        inertia["diagonalInertia"] =
            writeVector(Animation::toGlm(body.diagInertia));
        inertia["principalAxes"] = writeVector(Animation::toGlm(body.quat));
    }
    for (const auto& shape : data.collisionGeoms) {
        Node item;
        if (!shape.name.empty())
            item["name"] = shape.name;
        if (shape.type == Asset::CollisionGeomDesc::Type::Box) {
            item["type"] = "Box";
            item["halfExtents"] = writeVector(
                glm::vec3(shape.size[0], shape.size[1], shape.size[2]));
        } else {
            const bool capsule =
                shape.type == Asset::CollisionGeomDesc::Type::Capsule;
            item["type"] = capsule ? "Capsule" : "Sphere";
            if (capsule)
                item["halfHeight"] = shape.size[1];
            item["radius"] = shape.size[0];
        }
        item["position"] = writeVector(Animation::toGlm(shape.pos));
        item["rotation"] = writeVector(Animation::toGlm(shape.quat));
        const auto& m = shape.physicsMaterial;
        auto material = item["material"];
        material["staticFriction"] = m.staticFriction;
        material["dynamicFriction"] = m.dynamicFriction;
        material["restitution"] = m.restitution;
        material["frictionCombine"] = combineName(m.frictionCombineMode);
        material["restitutionCombine"] = combineName(m.restitutionCombineMode);
        node["colliders"].push_back(item);
    }
    return node;
}

// Resolve file-local names only after all source resources are registered.
struct Reader {
    SceneDocument& doc;
    const fs::path& directory;
    std::unordered_map<std::string, ResourceHandle> meshes, textures;
    std::unordered_map<std::string, Material*> materials;
    std::unordered_set<int> primOffsets;
    std::unordered_map<std::string, std::shared_ptr<SkinnedMeshData>>
        bindMeshes;
    std::vector<std::pair<Prim*, Node>> pendingMeshes;

    void readResources(const Node& node, MeshFiles& files) {
        checkMap(node, "resources", {"meshes", "materials", "textures"});
        if (const auto entries = node["textures"]) {
            checkMap(entries, "textures");
            for (const auto& item : entries) {
                const auto name = item.first.as<std::string>();
                textures.emplace(name,
                                 readTexture(item.second, name, doc.resources,
                                             files.directory));
            }
        }
        if (const auto entries = node["meshes"]) {
            checkMap(entries, "meshes");
            for (const auto& item : entries) {
                const auto name = item.first.as<std::string>();
                std::shared_ptr<MeshData> mesh;
                if (const auto bind = bindMeshes.find(name);
                    bind != bindMeshes.end())
                    mesh = {bind->second, &bind->second->mesh};
                meshes.emplace(name, readMesh(item.second, name, doc.resources,
                                              files, std::move(mesh)));
            }
        }
        if (const auto entries = node["materials"]) {
            checkMap(entries, "materials");
            for (const auto& item : entries) {
                const auto name = item.first.as<std::string>();
                materials.emplace(
                    name, readMaterial(item.second, name, doc, textures));
            }
        }
    }

    void queueMesh(Prim& prim, const Node& node) {
        pendingMeshes.emplace_back(&prim, node);
        const auto skin = doc.editor.skins.find(prim.getPath());
        if (skin == doc.editor.skins.end())
            return;

        // Clones can share bind geometry and weights, but never the pose.
        auto& source = skin->second.source;
        const auto [it, first] =
            bindMeshes.try_emplace(node["mesh"].as<std::string>(), source);
        if (!first && source->boneIndices == it->second->boneIndices &&
            source->boneWeights == it->second->boneWeights)
            source = it->second;
    }

    void bindMesh(Prim& prim, const Node& node) const {
        const auto meshName = node["mesh"].as<std::string>();
        const auto materialName = node["material"].as<std::string>();
        const auto mesh = meshes.find(meshName);
        const auto material = materials.find(materialName);
        if (mesh == meshes.end())
            throw std::invalid_argument(prim.getPath() + ": unknown mesh " +
                                        meshName);
        if (material == materials.end())
            throw std::invalid_argument(prim.getPath() + ": unknown material " +
                                        materialName);

        const auto handle = mesh->second;
        prim.setMeshData(doc.resources.mesh(handle));
        prim.getMeshComponent()->setResourceHandle(handle);
        prim.setMaterial(material->second);

        auto render = prim.addRenderComponent();
        if (node["displayColor"])
            render->setDisplayColor(
                readVector<glm::vec4>(node["displayColor"]));
        if (node["doubleSided"])
            render->setDoubleSided(node["doubleSided"].as<bool>());
        if (node["castsShadow"])
            render->setCastsShadow(node["castsShadow"].as<bool>());
        if (node["alphaMode"] || node["alphaCutoff"]) {
            const auto mode = node["alphaMode"].as<std::string>("opaque");
            const float cutoff =
                node["alphaCutoff"] ? node["alphaCutoff"].as<float>() : 0.5f;
            checkAlphaCutoff(cutoff, prim.getPath());
            render->setAlphaMode(parseAlphaMode(mode), cutoff);
        }
    }

    void readChildren(Prim& parent, const Node& children) {
        checkMap(children, parent.getPath());
        for (const auto& child : children) {
            const auto name = child.first.as<std::string>();
            checkName(parent, name);
            const auto node = child.second;
            // YAML aliases cannot create cycles or duplicate a prim subtree.
            if (!primOffsets.insert(node.Mark().pos).second)
                throw std::invalid_argument(name + ": aliased prim");

            const auto type = node["type"].as<std::string>();
            Prim* prim = nullptr;
            if (type == "Xform") {
                checkMap(node, name,
                         {"type", "active", "visible", "transform", "children",
                          "stringAttributes", "pickable", "manipulationGroup",
                          "rigidBody", "joints"});
                prim = parent.addChild(name, PrimType::Xform);
            } else if (type == "Mesh") {
                checkMap(node, name,
                         {"type", "active", "visible", "transform", "children",
                          "stringAttributes", "pickable", "manipulationGroup",
                          "rigidBody", "mesh", "material", "displayColor",
                          "doubleSided", "castsShadow", "alphaMode",
                          "alphaCutoff"});
                prim = parent.addChild(name, PrimType::Mesh);
                if (doc.editor.skins.empty())
                    bindMesh(*prim, node);
                else
                    queueMesh(*prim, node);
            } else if (type == "Light") {
                checkMap(node, name,
                         {"type", "active", "visible", "transform", "children",
                          "stringAttributes", "pickable", "manipulationGroup",
                          "light"});
                prim = parent.addChild(name, PrimType::Light);
                bindLight(*prim, node["light"], directory);
            } else if (type == "Camera") {
                checkMap(node, name,
                         {"type", "active", "visible", "transform", "children",
                          "stringAttributes", "pickable", "manipulationGroup",
                          "verticalFovDegrees", "nearPlane", "farPlane",
                          "filmAperture"});
                prim = parent.addChild(name, PrimType::Camera);
                const auto camera = prim->addCameraComponent();
                camera->setPerspective(number(node["verticalFovDegrees"]),
                                       number(node["nearPlane"]),
                                       number(node["farPlane"]));
                if (node["filmAperture"])
                    camera->setFilmAperture(
                        readVector<glm::vec2>(node["filmAperture"]));
            } else {
                throw std::invalid_argument(name + ": unsupported prim type " +
                                            type);
            }

            readPrimState(node, *prim);
            if (node["rigidBody"]) {
                try {
                    readRigidBody(node["rigidBody"], *prim);
                } catch (const YAML::Exception& error) {
                    throw std::invalid_argument(prim->getPath() + ": " +
                                                error.what());
                }
                prim->computeRigidBodyPose();
            }
            if (node["children"])
                readChildren(*prim, node["children"]);
            if (node["joints"]) {
                if (doc.upAxis != UpAxis::Z || doc.metersPerUnit != 1.)
                    throw std::invalid_argument(
                        prim->getPath() +
                        ": articulations require Z-up meters");
                try {
                    ArticulationComponent::setJointTree(
                        *prim,
                        readArticulation(node["joints"], prim->getPath()));
                } catch (const YAML::Exception& error) {
                    throw std::invalid_argument(prim->getPath() + ": " +
                                                error.what());
                }
            }
        }
    }
};

struct Writer {
    const SceneResourceManager& resources;
    const SceneEditorState& editor;
    bool zUpMeters;
    fs::path directory;
    std::vector<ResourceHandle> meshes;
    Node textures{YAML::NodeType::Map};
    Node materials{YAML::NodeType::Map};
    std::unordered_map<ResourceHandle, std::string> names;
    std::unordered_map<std::string, unsigned> suffixes;

    // Distinct resources can share a display name.
    std::string reference(const SceneResourceManager::Entry& entry) {
        auto [it, inserted] = names.try_emplace(entry.handle);
        if (!inserted)
            return it->second;

        const bool mesh = entry.type == ResourceType::Mesh;
        const auto base =
            entry.name.empty() ? (mesh ? "mesh" : "material") : entry.name;
        auto& name = it->second;
        name = base;
        auto [counter, first] = suffixes.try_emplace(base, 0);
        if (!first) {
            do {
                name = base + "_" + std::to_string(++counter->second);
            } while (suffixes.count(name));
            suffixes.emplace(name, 0);
        }
        if (mesh) {
            meshes.push_back(entry.handle);
        } else if (entry.type == ResourceType::Texture) {
            textures.force_insert(
                name, writeTexture(*entry.textureSource, directory));
        } else {
            auto node = writeMaterial(entry);
            const auto source =
                SceneRenderBridge::materialSource(*entry.material, &resources);
            if (source.values.hasNativeTextures)
                throw std::invalid_argument(name +
                                            ": unresolved texture source");
            size_t count = 0;
            visitMaterialTextures(
                *entry.material, [&](auto slot, auto key, auto) {
                    const auto it = source.textures.find(slot);
                    if (it == source.textures.end())
                        return;
                    node[key] = reference(*resources.entry(it->second.first));
                    ++count;
                });
            if (count != source.textures.size())
                throw std::invalid_argument(name +
                                            ": unsupported material texture");
            materials.force_insert(name, node);
        }
        return name;
    }

    void writeResources(YAML::Emitter& out) const {
        if (meshes.empty() && !textures.size() && !materials.size())
            return;
        out << YAML::Key << "resources" << YAML::Value << YAML::BeginMap;
        if (!meshes.empty()) {
            out << YAML::Key << "meshes" << YAML::Value << YAML::BeginMap;
            for (auto handle : meshes) {
                out << YAML::Key << names.at(handle) << YAML::Value;
                writeMesh(out, *resources.entry(handle), directory);
            }
            out << YAML::EndMap;
        }
        if (textures.size())
            out << YAML::Key << "textures" << YAML::Value << textures;
        if (materials.size())
            out << YAML::Key << "materials" << YAML::Value << materials;
        out << YAML::EndMap;
    }

    void writeBinding(const Prim& prim, Node node) {
        const auto [mesh, material] = checkedBinding(prim, resources);
        const auto render = prim.getRenderComponent();

        node["mesh"] = reference(*mesh);
        node["material"] = reference(*material);
        if (const auto color = render->displayColor())
            node["displayColor"] = writeVector(*color);
        if (render->isDoubleSided())
            node["doubleSided"] = true;
        if (!render->castsShadow())
            node["castsShadow"] = false;
        if (render->alphaMode() != AlphaMode::Opaque)
            node["alphaMode"] = alphaModeName(render->alphaMode());
        if (render->alphaCutoff() != 0.5f)
            node["alphaCutoff"] = finiteValue(render->alphaCutoff());
    }

    Node writeChildren(const Prim& parent) {
        Node children(YAML::NodeType::Map);
        for (const auto* prim : parent.getChildren()) {
            if (prim->getPath() == "/.Resources" || editor.isPreview(prim->getPath()))
                continue;

            const auto& name = prim->getName();
            checkName(parent, name);
            checkComponents(*prim);
            if (parent.getChild(name) != prim)
                throw std::invalid_argument(prim->getPath() +
                                            ": duplicate prim");
            Node node;
            if (prim->getType() == PrimType::Mesh) {
                node["type"] = "Mesh";
                writeBinding(*prim, node);
            } else if (prim->getType() == PrimType::Xform) {
                node["type"] = "Xform";
            } else if (prim->getType() == PrimType::Light) {
                node["type"] = "Light";
                node["light"] = writeLight(*prim, directory);
            } else if (prim->getType() == PrimType::Camera) {
                const auto camera = prim->getCameraComponent();
                if (!camera || camera->projectionType() !=
                                   CameraProjectionType::Perspective)
                    throw std::invalid_argument(
                        prim->getPath() + ": expected perspective camera");
                node["type"] = "Camera";
                node["verticalFovDegrees"] = camera->verticalFovDegrees();
                const auto aperture = camera->filmAperture();
                if (aperture != CameraComponent::defaultFilmAperture)
                    node["filmAperture"] = writeVector(aperture);
                node["nearPlane"] = camera->nearPlane();
                node["farPlane"] = camera->farPlane();
            } else {
                throw std::invalid_argument(prim->getPath() +
                                            ": unsupported prim type");
            }
            writePrimState(*prim, node);
            if (const auto component = prim->getArticulationComponent()) {
                if (!zUpMeters)
                    throw std::invalid_argument(
                        prim->getPath() +
                        ": articulations require Z-up meters");
                node["joints"] = writeArticulation(*component);
            }
            if (const auto body = prim->getRigidBodyComponent())
                node["rigidBody"] = writeRigidBody(*body);
            const auto nested = writeChildren(*prim);
            if (nested.size())
                node["children"] = nested;
            children.force_insert(name, node);
        }
        return children;
    }
};

void checkKey(int frame, const glm::quat& rotation) {
    if (frame < 0 || frame > SceneTimeline::lastFrame ||
        std::abs(glm::length(rotation) - 1.f) > 0.001f)
        throw std::invalid_argument("Invalid transform key");
}

void readTrack(const Node& values, const std::string& path,
               SceneTimeline::Track& track) {
    checkMap(values, path);
    if (values.size() == 0)
        throw std::invalid_argument(path + ": empty transform track");

    for (const auto& key : values) {
        const auto frame = key.first.as<int>();
        const auto pose = key.second;
        checkMap(pose, path, {"translate", "scale", "rotateQuaternion"});
        const auto q = readVector<glm::vec4>(pose["rotateQuaternion"]);
        TransformKey value{readVector<glm::vec3>(pose["translate"]),
                           readVector<glm::vec3>(pose["scale"]),
                           glm::quat(q.w, q.x, q.y, q.z)};
        checkKey(frame, value.rotation);
        if (!track.emplace(frame, value).second)
            throw std::invalid_argument(path + ": duplicate keyframe");
    }
}

void writeTrack(Node values, const SceneTimeline::Track& track) {
    for (const auto& [frame, pose] : track) {
        const auto& q = pose.rotation;
        checkKey(frame, q);
        auto key = values[std::to_string(frame)];
        key["translate"] = writeVector(pose.translation);
        key["rotateQuaternion"] = writeVector(glm::vec4(q.x, q.y, q.z, q.w));
        key["scale"] = writeVector(pose.scale);
    }
}

void readSkeletons(const Node& root, SceneEditorState& editor) {
    if (const auto roots = root["skeletonRoots"])
        for (const auto& path : roots.as<std::vector<std::string>>())
            editor.skeletonRoots.insert(path);
    if (const auto skeletons = root["skeletons"]) {
        checkMap(skeletons, "skeletons");
        for (const auto& item : skeletons) {
            const auto path = item.first.as<std::string>();
            auto& skeleton = editor.skeletons[path];
            if (!item.second.IsSequence() ||
                item.second.size() > MaxSkinningBones)
                throw std::invalid_argument(path + ": invalid joints");
            for (const auto& node : item.second) {
                checkMap(node, path,
                         {"name", "parent", "bind", "rest", "keys"});
                auto& joint = skeleton.joints.emplace_back();
                joint.name = node["name"].as<std::string>();
                joint.parent = node["parent"].as<int>();
                joint.bind = readMatrix(node["bind"], path);
                joint.rest = readMatrix(node["rest"], path);
                if (node["keys"])
                    readTrack(node["keys"], path, joint.keys);
            }
        }
    }
    if (const auto skins = root["skins"]) {
        checkMap(skins, "skins");
        for (const auto& item : skins) {
            const auto path = item.first.as<std::string>();
            const auto node = item.second;
            checkMap(
                node, path,
                {"skeleton", "geometryBind", "jointIndices", "jointWeights"});
            auto& skin = editor.skins[path];
            skin.skeleton = node["skeleton"].as<std::string>();
            skin.geometryBind = readMatrix(node["geometryBind"], path);
            skin.source = std::make_shared<SkinnedMeshData>();
            readVectors(node["jointIndices"], skin.source->boneIndices);
            readVectors(node["jointWeights"], skin.source->boneWeights);
        }
    }
}

void writeSkeletons(Node root, const SceneEditorState& editor) {
    for (const auto& path : editor.skeletonRoots)
        root["skeletonRoots"].push_back(path);
    for (const auto& [path, skeleton] : editor.skeletons) {
        auto joints = root["skeletons"][path];
        for (const auto& joint : skeleton.joints) {
            Node node;
            node["name"] = joint.name;
            node["parent"] = joint.parent;
            node["bind"] = writeMatrix(joint.bind);
            node["rest"] = writeMatrix(joint.rest);
            if (!joint.keys.empty())
                writeTrack(node["keys"], joint.keys);
            joints.push_back(node);
        }
    }
    for (const auto& [path, skin] : editor.skins) {
        auto node = root["skins"][path];
        node["skeleton"] = skin.skeleton;
        node["geometryBind"] = writeMatrix(skin.geometryBind);
        writeVectors(node, "jointIndices", skin.jointIndices());
        writeVectors(node, "jointWeights", skin.source->boneWeights);
    }
}

void readEditor(const Node& root, SceneDocument& doc) {
    if (const auto view = root["viewport"]) {
        checkMap(view, "viewport",
                 {"position", "target", "scale", "verticalFovDegrees",
                  "nearPlane", "farPlane"});
        doc.editor.viewport = SceneViewport{
            readVector<glm::vec3>(view["position"]),
            readVector<glm::vec3>(view["target"]), number(view["scale"])};
        auto& camera = *doc.editor.viewport;
        if (view["verticalFovDegrees"])
            camera.verticalFovDegrees = number(view["verticalFovDegrees"]);
        if (view["nearPlane"])
            camera.nearPlane = number(view["nearPlane"]);
        if (view["farPlane"])
            camera.farPlane = number(view["farPlane"]);
        checkViewport(camera);
    }
    const auto node = root["timeline"];
    if (!node)
        return;
    checkMap(node, "timeline",
             {"frame", "endFrame", "loop", "speed", "tracks"});
    auto& timeline = doc.editor.timeline.emplace();
    timeline.frame = node["frame"].as<int>();
    timeline.endFrame = node["endFrame"].as<int>();
    timeline.loop = node["loop"].as<bool>();
    timeline.speed = number(node["speed"]);
    checkTimeline(timeline);

    const auto tracks = node["tracks"];
    if (!tracks)
        return;
    checkMap(tracks, "tracks");
    for (const auto& item : tracks) {
        const auto path = item.first.as<std::string>();
        auto* prim = doc.scene.getPrimAtPath(path);
        if (!prim || !prim->getParent() || path != prim->getPath() ||
            path == "/.Resources" || path.rfind("/.Resources/", 0) == 0)
            throw std::invalid_argument(path + ": invalid track target");
        auto track = std::make_shared<SceneTimeline::Track>();
        readTrack(item.second, path, *track);
        SceneTimeline::apply(*prim, *track, timeline.frame);
        timeline.tracks.emplace(path, std::move(track));
    }
}

void writeEditor(Node root, const std::optional<SceneViewport>& view,
                 const std::optional<SceneTimeline>& tracks, SceneBackend& scene) {
    if (view) {
        checkViewport(*view);
        auto node = root["viewport"];
        node["position"] = writeVector(view->position);
        node["target"] = writeVector(view->target);
        node["scale"] = view->scale;
        node["verticalFovDegrees"] = finiteValue(view->verticalFovDegrees);
        node["nearPlane"] = finiteValue(view->nearPlane);
        node["farPlane"] = finiteValue(view->farPlane);
    }
    if (!tracks)
        return;
    const auto& timeline = *tracks;
    checkTimeline(timeline);
    auto node = root["timeline"];
    node["frame"] = timeline.frame;
    node["endFrame"] = timeline.endFrame;
    node["loop"] = timeline.loop;
    node["speed"] = timeline.speed;
    for (const auto& [path, track] : timeline.tracks) {
        if (!scene.getPrimAtPath(path))
            throw std::invalid_argument(path + ": missing track target");
        if (!track)
            throw std::invalid_argument(path + ": missing transform keys");
        writeTrack(node["tracks"][path], *track);
    }
}

std::unique_ptr<SceneDocument> readDocument(std::string_view text,
                                            MeshFiles files) {
    if (text.substr(0, 4) == "KSCN")
        throw std::invalid_argument(
            "KSCN is a render packet, not an editable scene");

    const auto documents = YAML::LoadAll(std::string(text));
    if (documents.size() != 1)
        throw std::invalid_argument("Expected one .kscene document");
    const auto& root = documents.front();
    checkMap(root, ".kscene",
             {"version", "upAxis", "metersPerUnit", "resources", "root",
              "scene", "viewport", "timeline", "skeletonRoots", "skeletons",
              "skins"});
    if (root["version"].as<int>() != 1)
        throw std::invalid_argument("Unsupported .kscene version");

    auto doc = std::make_unique<SceneDocument>();
    const auto axis = root["upAxis"].as<std::string>();
    if (axis != "Y" && axis != "Z")
        throw std::invalid_argument("Expected Y or Z upAxis");
    doc->upAxis = axis == "Y" ? UpAxis::Y : UpAxis::Z;
    doc->metersPerUnit = root["metersPerUnit"].as<double>();
    checkUnits(doc->metersPerUnit);

    readSkeletons(root, doc->editor);
    Reader reader{*doc, files.directory};
    auto& sceneRoot = *doc->scene.getRootPrim();
    if (const auto state = root["root"]) {
        checkMap(state, "root",
                 {"active", "visible", "transform", "stringAttributes"});
        readPrimState(state, sceneRoot);
    }
    // Resolve bind mesh owners before allocating inline vertex arrays.
    const bool skinned = !doc->editor.skins.empty();
    if (skinned)
        reader.readChildren(sceneRoot, root["scene"]);
    if (root["resources"])
        reader.readResources(root["resources"], files);
    if (!skinned) {
        reader.readChildren(sceneRoot, root["scene"]);
    } else {
        for (const auto& [prim, node] : reader.pendingMeshes)
            reader.bindMesh(*prim, node);
        for (auto& [path, skin] : doc->editor.skins) {
            auto* prim = doc->scene.getPrimAtPath(path);
            const auto mesh = prim ? prim->getMeshData() : nullptr;
            if (!mesh)
                throw std::invalid_argument(path + ": missing skin mesh");
            // File-backed meshes and different weights need a separate payload.
            if (skin.source->mesh.vertices.empty())
                skin.source->mesh = *mesh;
        }
    }
    readEditor(root, *doc);
    prepareSkeletons(doc->scene, doc->editor);
    return doc;
}

} // namespace

std::unique_ptr<SceneDocument> read(std::string_view text,
                                    const MeshLoader& loadMesh) {
    return readDocument(text, MeshFiles{loadMesh, {}});
}

std::unique_ptr<SceneDocument> read(std::string_view text,
                                    const fs::path& directory) {
    return readDocument(text, MeshFiles{{}, directory});
}

std::string write(const SceneResourceManager& resources, UpAxis upAxis,
                  double metersPerUnit, const fs::path& directory,
                  const SceneEditorState& editor,
                  const std::optional<SceneViewport>& viewport) {
    if (!resources.scene() || !resources.scene()->getRootPrim())
        throw std::invalid_argument("Expected a scene with a root prim");
    if (upAxis != UpAxis::Y && upAxis != UpAxis::Z)
        throw std::invalid_argument("Expected Y or Z upAxis");
    checkUnits(metersPerUnit);

    Writer writer{resources, editor, upAxis == UpAxis::Z && metersPerUnit == 1.,
                  directory.empty()
                      ? fs::path{}
                      : fs::absolute(directory).lexically_normal()};
    const auto& sceneRoot = *resources.scene()->getRootPrim();
    checkComponents(sceneRoot);
    Node state(YAML::NodeType::Map);
    writePrimState(sceneRoot, state);
    const auto scene = writer.writeChildren(sceneRoot);

    YAML::Emitter out;
    out << YAML::BeginMap;
    out << YAML::Key << "version" << YAML::Value << 1;
    out << YAML::Key << "upAxis" << YAML::Value
        << (upAxis == UpAxis::Y ? "Y" : "Z");
    out << YAML::Key << "metersPerUnit" << YAML::Value << metersPerUnit;
    writer.writeResources(out);

    Node root;
    if (state.size())
        root["root"] = state;
    root["scene"] = scene;
    writeEditor(root, viewport ? viewport : editor.viewport, editor.timeline,
                *resources.scene());
    writeSkeletons(root, editor);
    for (const auto& item : root)
        out << YAML::Key << item.first << YAML::Value << item.second;
    out << YAML::EndMap << YAML::Newline;
    if (!out.good())
        throw std::runtime_error(out.GetLastError());
    return {out.c_str(), out.size()};
}

} // namespace KE::Scene::SceneArchive
