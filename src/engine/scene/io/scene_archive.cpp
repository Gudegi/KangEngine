#include "scene_archive.hpp"

#include "asset/mesh_loader.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/light_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/native/xform_token.hpp"
#include "engine/scene/render/scene_render_bridge.hpp"
#include "geometry/mesh_file_source.hpp"
#include "geometry/primitive_mesh.hpp"

#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <stdexcept>
#include <unordered_set>

namespace KE::Scene::SceneArchive {
namespace {
using YAML::Node;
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

void checkUnits(double metersPerUnit) {
    if (!std::isfinite(metersPerUnit) || metersPerUnit <= 0)
        throw std::invalid_argument("Expected positive metersPerUnit");
}

void checkName(const Prim& parent, const std::string& name) {
    if (name.empty() || name.find('/') != std::string::npos ||
        name.find('\0') != std::string::npos ||
        (parent.getType() == PrimType::Root && name == ".Resources"))
        throw std::invalid_argument("Invalid prim name: " + name);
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
        value[i] = number(node[i]);
    return value;
}

template <class V> Node writeVector(const V& value) {
    Node result(YAML::NodeType::Sequence);
    result.SetStyle(YAML::EmitterStyle::Flow);
    for (int i = 0; i < V::length(); ++i)
        result.push_back(finiteValue(value[i]));
    return result;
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
            if (!value.IsSequence() || value.size() != 4)
                throw std::invalid_argument(prim.getPath() +
                                            ": invalid matrix");
            glm::mat4 matrix;
            for (int col = 0; col < 4; ++col)
                matrix[col] = readVector<glm::vec4>(value[col]);
            prim.setAttribute(token, matrix);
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
            const auto matrix = prim.getAttribute<glm::mat4>(token);
            for (int col = 0; col < 4; ++col)
                node[op].push_back(writeVector(matrix[col]));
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
}

void writePrimState(const Prim& prim, Node node) {
    if (!prim.isActive())
        node["active"] = false;
    if (!prim.isVisible())
        node["visible"] = false;
    const auto transform = writeTransform(prim);
    if (transform.size())
        node["transform"] = transform;
}

void checkMesh(const MeshData& mesh, const std::string& name) {
    const auto count = mesh.vertices.size();
    auto mismatch = [count](size_t size) { return size && size != count; };
    if (!count || mesh.indices.empty() || mesh.indices.size() % 3 ||
        mismatch(mesh.normals.size()) || mismatch(mesh.uvs.size()) ||
        mismatch(mesh.colors.size()) || mismatch(mesh.tangents.size()) ||
        std::any_of(mesh.indices.begin(), mesh.indices.end(),
                    [count](unsigned i) { return i >= count; }))
        throw std::invalid_argument(name + ": invalid triangle mesh");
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
                        SceneResourceManager& resources, MeshFiles& files) {
    if (node["source"]) {
        checkMap(node, name, {"source", "subset"});
        const auto source = node["source"].as<std::string>();
        auto mesh = files.load(source, node["subset"]);
        checkMesh(*mesh, name);
        return resources.registerMesh(name, std::move(mesh), source);
    }

    auto mesh = std::make_shared<MeshData>();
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

Node writeMesh(const SceneResourceManager::Entry& entry,
               const fs::path& directory) {
    Node node(YAML::NodeType::Map);
    const auto& mesh = *entry.mesh;
    checkMesh(mesh, entry.name);
    if (writePrimitive(mesh, node))
        return node;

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
            return node;
        }
    }

    writeVectors(node, "vertices", mesh.vertices);
    writeVectors(node, "normals", mesh.normals);
    writeVectors(node, "uvs", mesh.uvs);
    writeVectors(node, "colors", mesh.colors);
    writeVectors(node, "tangents", mesh.tangents);
    node["indices"] = mesh.indices;
    node["indices"].SetStyle(YAML::EmitterStyle::Flow);
    return node;
}

template <class T> T readLight(const Node& node) {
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
    }
    return light;
}

void bindLight(Prim& prim, const Node& node) {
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
                  "specular", "width", "height"});
        auto light = readLight<RectLight>(node);
        light.width = number(node["width"]);
        light.height = number(node["height"]);
        prim.setRectLight(light);
    } else if (kind == "Dome") {
        checkMap(node, path,
                 {"kind", "color", "intensity", "exposure", "normalize",
                  "enableColorTemperature", "colorTemperature", "diffuse",
                  "specular", "textureFormat"});
        auto light = readLight<DomeLight>(node);
        light.textureFormat = node["textureFormat"].as<std::string>();
        prim.setDomeLight(light);
    } else {
        throw std::invalid_argument(path + ": unsupported light " + kind);
    }
}

Node writeLight(const Prim& prim) {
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
                throw std::invalid_argument(prim.getPath() +
                                            ": unsupported light texture");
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
        const auto file = node["source"].as<std::string>();
        if (!relativeSource(file) || directory.empty())
            throw std::invalid_argument(name +
                                        ": expected relative texture file");
        const auto path = fs::absolute(directory / file).lexically_normal();
        if (!fs::is_regular_file(path))
            throw std::invalid_argument(name + ": missing texture " + file);
        source.path = path.string();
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
    const Backend::SamplerDesc defaults;
    const auto& sampler = source.sampler;
    if (sampler.wrapU != defaults.wrapU || sampler.wrapV != defaults.wrapV ||
        sampler.minFilter != defaults.minFilter ||
        sampler.magFilter != defaults.magFilter)
        throw std::invalid_argument("Unsupported texture sampler");

    Node node;
    if (source.path.empty()) {
        node["width"] = source.width;
        node["height"] = source.height;
        node["channels"] = source.channels;
        node["pixels"] =
            YAML::Binary(source.pixels.data(), source.pixels.size());
    } else {
        const auto path = fs::absolute(source.path).lexically_normal();
        const auto file = path.lexically_relative(directory).generic_string();
        if (!relativeSource(file) || !fs::is_regular_file(path))
            throw std::invalid_argument("Cannot reference texture " +
                                        source.path);
        node["source"] = file;
    }
    node["srgb"] = source.srgb;
    node["flip"] = source.flip;
    return node;
}

Material*
readMaterial(const Node& node, const std::string& name, SceneDocument& doc,
             const std::unordered_map<std::string, ResourceHandle>& textures) {
    checkMap(node, name,
             {"type", "baseColor", "metallic", "roughness", "emissiveColor",
              "emissiveStrength", "unlit", "baseColorTexture"});
    if (node["type"].as<std::string>() != "PBR")
        throw std::invalid_argument(name + ": expected PBR material");

    auto material = std::make_unique<PBRMaterial>();
    if (node["baseColor"])
        material->baseColor = readVector<glm::vec4>(node["baseColor"]);
    if (node["metallic"])
        material->metallic = number(node["metallic"]);
    if (node["roughness"])
        material->roughness = number(node["roughness"]);
    if (node["emissiveColor"])
        material->emissiveColor = readVector<glm::vec3>(node["emissiveColor"]);
    if (node["emissiveStrength"])
        material->emissiveStrength = number(node["emissiveStrength"]);
    if (node["unlit"])
        material->setUnlit(node["unlit"].as<bool>());

    if (node["baseColorTexture"]) {
        const auto texture = node["baseColorTexture"].as<std::string>();
        const auto found = textures.find(texture);
        if (found == textures.end())
            throw std::invalid_argument(name + ": unknown texture " + texture);
        material->textureResources["base_color_texture"] = found->second;
    }

    doc.materials.push_back(std::move(material));
    auto* result = doc.materials.back().get();
    doc.resources.registerMaterial(name, result);
    return result;
}

Node writeMaterial(const SceneResourceManager::Entry& entry) {
    const auto* pbr = dynamic_cast<const PBRMaterial*>(entry.material);
    if (!pbr)
        throw std::invalid_argument(entry.name + ": expected PBR material");

    Node node;
    node["type"] = "PBR";
    node["baseColor"] = writeVector(pbr->baseColor);
    node["metallic"] = finiteValue(pbr->metallic);
    node["roughness"] = finiteValue(pbr->roughness);
    if (pbr->emissiveColor != glm::vec3(0))
        node["emissiveColor"] = writeVector(pbr->emissiveColor);
    if (pbr->emissiveStrength != 0)
        node["emissiveStrength"] = finiteValue(pbr->emissiveStrength);
    if (pbr->isUnlit())
        node["unlit"] = true;
    return node;
}

// Resolve file-local names only after all source resources are registered.
struct Reader {
    SceneDocument& doc;
    std::unordered_map<std::string, ResourceHandle> meshes, textures;
    std::unordered_map<std::string, Material*> materials;
    std::unordered_set<int> primOffsets;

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
                meshes.emplace(
                    name, readMesh(item.second, name, doc.resources, files));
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
                checkMap(
                    node, name,
                    {"type", "active", "visible", "transform", "children"});
                prim = parent.addChild(name, PrimType::Xform);
            } else if (type == "Mesh") {
                checkMap(node, name,
                         {"type", "active", "visible", "transform", "children",
                          "mesh", "material", "displayColor", "doubleSided",
                          "castsShadow"});
                prim = parent.addChild(name, PrimType::Mesh);
                bindMesh(*prim, node);
            } else if (type == "Light") {
                checkMap(node, name,
                         {"type", "active", "visible", "transform", "children",
                          "light"});
                prim = parent.addChild(name, PrimType::Light);
                bindLight(*prim, node["light"]);
            } else if (type == "Camera") {
                checkMap(node, name,
                         {"type", "active", "visible", "transform", "children",
                          "verticalFovDegrees", "nearPlane", "farPlane"});
                prim = parent.addChild(name, PrimType::Camera);
                prim->addCameraComponent()->setPerspective(
                    number(node["verticalFovDegrees"]),
                    number(node["nearPlane"]), number(node["farPlane"]));
            } else {
                throw std::invalid_argument(name + ": unsupported prim type " +
                                            type);
            }

            readPrimState(node, *prim);
            if (node["children"])
                readChildren(*prim, node["children"]);
        }
    }
};

void checkComponents(const Prim& prim) {
    const auto type = prim.getType();
    if (prim.hasCustomAttributes() || prim.hasArticulationComponent() ||
        prim.hasArticulationBindingComponent() ||
        prim.hasCollisionShapeComponent() || prim.hasResourceComponent() ||
        (prim.hasLightComponent() && type != PrimType::Light) ||
        (prim.hasCameraComponent() && type != PrimType::Camera) ||
        (type != PrimType::Mesh &&
         (prim.hasMeshComponent() || prim.hasRenderComponent() ||
          prim.hasMaterialBindingComponent())))
        throw std::invalid_argument(prim.getPath() +
                                    ": unsupported scene data");

    const auto selection = prim.getSelectionComponent();
    const bool interactive = type != PrimType::Root;
    const auto kind =
        interactive ? InteractionKind::ScenePrim : InteractionKind::Helper;
    if (!selection || selection->isPickable() != interactive ||
        selection->isSelectable() != interactive ||
        selection->isManipulatable() != interactive ||
        selection->isForceDraggable() != interactive ||
        selection->interactionKind() != kind || selection->envId() != -1 ||
        selection->objId() != -1 || selection->bodyId() != -1 ||
        !selection->userTag().empty() ||
        prim.getManipulationPolicy() != ManipulationPolicy::Inherit)
        throw std::invalid_argument(prim.getPath() +
                                    ": unsupported interaction settings");
}

struct Writer {
    const SceneResourceManager& resources;
    fs::path directory;
    Node meshes{YAML::NodeType::Map};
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
            meshes.force_insert(name, writeMesh(entry, directory));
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
            for (const auto& [slot, texture] : source.textures) {
                if (slot != "base_color_texture")
                    throw std::invalid_argument(
                        name + ": unsupported texture " + slot);
                node["baseColorTexture"] =
                    reference(*resources.entry(texture.first));
            }
            materials.force_insert(name, node);
        }
        return name;
    }

    void writeBinding(const Prim& prim, Node node) {
        const auto component = prim.getMeshComponent();
        const auto render = prim.getRenderComponent();
        if (!component || !render ||
            render->transformSource() != TransformSource::SceneGraph ||
            render->alphaMode() != AlphaMode::Opaque ||
            !component->meshSourcePath().empty())
            throw std::invalid_argument(prim.getPath() +
                                        ": expected a static opaque mesh");

        const auto* mesh = resources.entry(component->resourceHandle());
        const auto* material =
            resources.entry(resources.materialHandle(prim.getMaterial()));
        if (!mesh || !mesh->mesh || mesh->mesh != component->meshData() ||
            !material)
            throw std::invalid_argument(prim.getPath() +
                                        ": unregistered mesh or material");

        node["mesh"] = reference(*mesh);
        node["material"] = reference(*material);
        if (const auto color = render->displayColor())
            node["displayColor"] = writeVector(*color);
        if (render->isDoubleSided())
            node["doubleSided"] = true;
        if (!render->castsShadow())
            node["castsShadow"] = false;
    }

    Node writeChildren(const Prim& parent) {
        Node children(YAML::NodeType::Map);
        for (const auto* prim : parent.getChildren()) {
            if (prim->getPath() == "/.Resources")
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
                node["light"] = writeLight(*prim);
            } else if (prim->getType() == PrimType::Camera) {
                const auto camera = prim->getCameraComponent();
                if (!camera || camera->projectionType() !=
                                   CameraProjectionType::Perspective)
                    throw std::invalid_argument(
                        prim->getPath() + ": expected perspective camera");
                node["type"] = "Camera";
                node["verticalFovDegrees"] = camera->verticalFovDegrees();
                node["nearPlane"] = camera->nearPlane();
                node["farPlane"] = camera->farPlane();
            } else {
                throw std::invalid_argument(prim->getPath() +
                                            ": unsupported prim type");
            }
            writePrimState(*prim, node);
            const auto nested = writeChildren(*prim);
            if (nested.size())
                node["children"] = nested;
            children.force_insert(name, node);
        }
        return children;
    }
};

void checkViewport(const SceneViewport& view) {
    const auto offset = view.position - view.target;
    if (view.scale <= 0 || !std::isfinite(view.scale * 100) ||
        view.verticalFovDegrees < 10 || view.verticalFovDegrees > 90 ||
        view.nearPlane <= 0 || view.farPlane <= view.nearPlane ||
        !std::isfinite(glm::length(offset) / view.scale) ||
        offset == glm::vec3(0))
        throw std::invalid_argument("Invalid scene viewport");
}

void checkTimeline(const SceneTimeline& timeline) {
    if (timeline.frame < 0 || timeline.endFrame < 1 ||
        timeline.frame > timeline.endFrame ||
        timeline.endFrame > SceneTimeline::lastFrame ||
        !std::isfinite(timeline.speed) || timeline.speed < 0.1f ||
        timeline.speed > 4)
        throw std::invalid_argument("Invalid scene timeline");
}

void checkKey(int frame, const glm::quat& rotation) {
    if (frame < 0 || frame > SceneTimeline::lastFrame ||
        std::abs(glm::length(rotation) - 1.f) > 0.001f)
        throw std::invalid_argument("Invalid transform key");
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
        const auto* prim = doc.scene.getPrimAtPath(path);
        if (!prim || !prim->getParent() || path != prim->getPath() ||
            path == "/.Resources" || path.rfind("/.Resources/", 0) == 0)
            throw std::invalid_argument(path + ": invalid track target");
        checkMap(item.second, path);
        if (item.second.size() == 0)
            throw std::invalid_argument(path + ": empty transform track");
        auto& track = timeline.tracks[path];
        for (const auto& key : item.second) {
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
}

void writeEditor(Node root, const SceneEditorState& editor,
                 SceneBackend& scene) {
    if (const auto& view = editor.viewport) {
        checkViewport(*view);
        auto node = root["viewport"];
        node["position"] = writeVector(view->position);
        node["target"] = writeVector(view->target);
        node["scale"] = view->scale;
        node["verticalFovDegrees"] = finiteValue(view->verticalFovDegrees);
        node["nearPlane"] = finiteValue(view->nearPlane);
        node["farPlane"] = finiteValue(view->farPlane);
    }
    if (!editor.timeline)
        return;
    const auto& timeline = *editor.timeline;
    checkTimeline(timeline);
    auto node = root["timeline"];
    node["frame"] = timeline.frame;
    node["endFrame"] = timeline.endFrame;
    node["loop"] = timeline.loop;
    node["speed"] = timeline.speed;
    for (const auto& [path, track] : timeline.tracks) {
        if (!scene.getPrimAtPath(path))
            throw std::invalid_argument(path + ": missing track target");
        for (const auto& [frame, pose] : track) {
            const auto& q = pose.rotation;
            checkKey(frame, q);
            auto key = node["tracks"][path][std::to_string(frame)];
            key["translate"] = writeVector(pose.translation);
            key["rotateQuaternion"] =
                writeVector(glm::vec4(q.x, q.y, q.z, q.w));
            key["scale"] = writeVector(pose.scale);
        }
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
              "scene", "viewport", "timeline"});
    if (root["version"].as<int>() != 1)
        throw std::invalid_argument("Unsupported .kscene version");

    auto doc = std::make_unique<SceneDocument>();
    const auto axis = root["upAxis"].as<std::string>();
    if (axis != "Y" && axis != "Z")
        throw std::invalid_argument("Expected Y or Z upAxis");
    doc->upAxis = axis == "Y" ? UpAxis::Y : UpAxis::Z;
    doc->metersPerUnit = root["metersPerUnit"].as<double>();
    checkUnits(doc->metersPerUnit);

    Reader reader{*doc};
    if (root["resources"])
        reader.readResources(root["resources"], files);

    auto& sceneRoot = *doc->scene.getRootPrim();
    if (const auto state = root["root"]) {
        checkMap(state, "root", {"active", "visible", "transform"});
        readPrimState(state, sceneRoot);
    }
    reader.readChildren(sceneRoot, root["scene"]);
    readEditor(root, *doc);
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
                  const SceneEditorState& editor) {
    if (!resources.scene() || !resources.scene()->getRootPrim())
        throw std::invalid_argument("Expected a scene with a root prim");
    if (upAxis != UpAxis::Y && upAxis != UpAxis::Z)
        throw std::invalid_argument("Expected Y or Z upAxis");
    checkUnits(metersPerUnit);

    Writer writer{resources, directory.empty()
                                 ? fs::path{}
                                 : fs::absolute(directory).lexically_normal()};
    const auto& sceneRoot = *resources.scene()->getRootPrim();
    checkComponents(sceneRoot);
    Node state(YAML::NodeType::Map);
    writePrimState(sceneRoot, state);
    const auto scene = writer.writeChildren(sceneRoot);

    Node root;
    root["version"] = 1;
    root["upAxis"] = upAxis == UpAxis::Y ? "Y" : "Z";
    root["metersPerUnit"] = metersPerUnit;
    if (writer.meshes.size())
        root["resources"]["meshes"] = writer.meshes;
    if (writer.textures.size())
        root["resources"]["textures"] = writer.textures;
    if (writer.materials.size())
        root["resources"]["materials"] = writer.materials;
    if (state.size())
        root["root"] = state;
    root["scene"] = scene;
    writeEditor(root, editor, *resources.scene());
    return YAML::Dump(root) + "\n";
}

} // namespace KE::Scene::SceneArchive
