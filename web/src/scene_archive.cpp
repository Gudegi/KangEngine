#include "scene_editor.hpp"
#include "scene_reader.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "geometry/mesh_utils.hpp"
#include <set>

namespace KE::Web {
namespace {
using namespace Scene;

// KEDT v1 is an editable graph. The render-only KSCN packet has no parents,
// local transforms or animation tracks. All scalars here are little-endian.
constexpr uint32_t Magic = 0x5444454b;
constexpr uint32_t Version = 1;
enum RenderFlag : uint32_t { DoubleSided = 1u, CastsShadow = 2u };
enum PrimFlag : uint32_t { Visible = 1u, Active = 2u };
enum Kind : uint32_t { Group, Mesh, CameraNode, Light };

struct Writer {
    std::vector<uint8_t> bytes;
    std::set<ResourceHandle> written;

    void append(const void* data, size_t size) {
        if (size > maxPacketBytes - bytes.size())
            throw std::runtime_error("Edited scene exceeds 64 MiB");
        const auto* first = static_cast<const uint8_t*>(data);
        bytes.insert(bytes.end(), first, first + size);
    }
    void word(uint32_t value) { append(&value, 4); }
    void number(float value) { append(&value, 4); }
    void vec(glm::vec3 value) { append(&value.x, 12); }
    void vec(glm::vec4 value) { append(&value.x, 16); }
    void string(const std::string& value) {
        word(value.size());
        append(value.data(), value.size());
        while (bytes.size() % 4)
            append("", 1);
    }
    bool first(ResourceHandle handle) {
        if (handle == InvalidResourceHandle)
            throw std::runtime_error("Unregistered scene resource");
        word(handle);
        return handle && written.insert(handle).second;
    }
    void renderable(Prim& prim, SceneResourceManager& resources) {
        const auto render = prim.getRenderComponent();
        word((render->isDoubleSided() ? DoubleSided : 0u) |
             (render->castsShadow() ? CastsShadow : 0u));
        vec(prim.getDisplayColorAlpha().value_or(glm::vec4(1)));

        if (first(prim.getMeshComponent()->resourceHandle())) {
            const auto mesh = prim.getMeshData();
            static_assert(sizeof(glm::vec3) == 12 && sizeof(glm::vec2) == 8);
            word(mesh->vertices.size());
            word(mesh->indices.size());
            append(mesh->vertices.data(), mesh->vertices.size() * 12);
            append(mesh->normals.data(), mesh->normals.size() * 12);
            append(mesh->uvs.data(), mesh->uvs.size() * 8);
            append(mesh->indices.data(), mesh->indices.size() * 4);
        }
        const auto& material =
            dynamic_cast<const PBRMaterial&>(*prim.getMaterial());
        if (!first(resources.materialHandle(&material)))
            return;
        vec(material.baseColor);
        number(material.metallic);
        number(material.roughness);
        vec(material.emissiveColor);
        number(material.emissiveStrength);
        const auto& slots = material.textureResources;
        const auto it = slots.find("base_color_texture");
        const auto texture = it == slots.end() ? 0u : it->second;
        if (!first(texture))
            return;
        const auto source = resources.textureSource(texture);
        if (!source || source->channels != 4 || source->pixels.empty())
            throw std::runtime_error("Expected embedded RGBA pixels");
        word(source->width);
        word(source->height);
        append(source->pixels.data(), source->pixels.size());
    }
};

struct Resources {
    std::map<uint32_t, ResourceHandle> meshes, textures;
    std::map<uint32_t, PBRMaterial*> materials;

    void bind(Reader& in, Prim& prim, AssetScene& assets) {
        const auto flags = in.u32();
        prim.setDisplayColorAlpha(in.vec4());
        auto render = prim.getRenderComponent();
        render->setDoubleSided(flags & DoubleSided);
        render->setCastsShadow(flags & CastsShadow);
        const auto& path = prim.getPath();
        auto& resources = assets.resources;
        const auto meshId = in.u32();
        if (!meshId)
            throw std::invalid_argument("Missing mesh");
        auto& handle = meshes[meshId];
        if (!handle) {
            auto mesh = in.mesh();
            Geometry::computeTangents(*mesh);
            handle = resources.registerMesh(path, mesh);
        }
        prim.setMeshData(resources.mesh(handle));
        prim.getMeshComponent()->setResourceHandle(handle);

        const auto materialId = in.u32();
        if (!materialId)
            throw std::invalid_argument("Missing material");
        auto*& material = materials[materialId];
        if (!material) {
            material = &assets.createMaterial(path);
            material->baseColor = in.vec4();
            material->metallic = in.number();
            material->roughness = in.number();
            material->emissiveColor = in.vec3();
            material->emissiveStrength = in.number();
            if (const auto id = in.u32()) {
                auto& texture = textures[id];
                if (!texture) {
                    TextureSourceResource image;
                    const auto width = in.u32(), height = in.u32();
                    if (!width || !height || width > 8192 || height > 8192)
                        throw std::invalid_argument(
                            "Invalid edited texture size");
                    image.width = width;
                    image.height = height;
                    image.srgb = true;
                    image.channels = 4;
                    image.pixels = in.bytes(size_t(width) * height * 4);
                    texture =
                        resources.registerTextureSource(path, std::move(image));
                }
                material->textureResources["base_color_texture"] = texture;
            }
        }
        prim.setMaterial(material);
    }
};

void loadLight(Reader& in, Prim& prim) {
    const auto type = in.u32();
    const auto color = in.vec4();
    switch (type) {
    case unsigned(LightType::Directional):
        prim.setDirectionalLight(DirectionalLight{});
        break;
    case unsigned(LightType::Point):
        prim.setPointLight(PointLight{});
        break;
    case unsigned(LightType::Spot): {
        SpotLight light;
        light.direction = in.vec3();
        prim.setSpotLight(light);
        break;
    }
    case unsigned(LightType::Rect):
        prim.setRectLight(RectLight{});
        break;
    case unsigned(LightType::Dome):
        prim.setDomeLight(DomeLight{});
        break;
    default:
        throw std::invalid_argument("Invalid edited light");
    }
    SceneEditor::setEmission(prim, color);
}
} // namespace

std::vector<uint8_t> SceneEditor::save(const Orbit& orbit) {
    Writer out;
    out.word(Magic);
    out.word(Version);
    out.vec(orbit.position);
    out.vec(orbit.target);
    out.number(orbit.scale);
    out.word(frame);
    out.word(endFrame);
    out.number(speed);
    out.word(loop);

    // Write parents first and embed each resource at its first reference.
    std::vector<std::pair<Prim*, unsigned>> nodes;
    auto visit = [&](auto& self, Prim* prim, unsigned parent,
                     int depth) -> void {
        if (prim->getPath() == "/.Resources")
            return;
        if (nodes.size() >= maxItems || depth >= maxDepth ||
            prim->getName().size() > 1024)
            throw std::runtime_error("Scene exceeds editor limits");
        nodes.emplace_back(prim, parent);
        const unsigned id = nodes.size();
        for (auto* child : prim->getChildren())
            self(self, child, id, depth + 1);
    };
    for (auto* child : assets.scene.getRootPrim()->getChildren())
        visit(visit, child, 0, 0);
    out.word(nodes.size());
    for (const auto& [prim, parent] : nodes) {
        out.word(parent);
        out.string(prim->getName());
        const Kind kind = prim->hasRenderComponent()   ? Mesh
                          : prim->hasCameraComponent() ? CameraNode
                          : prim->hasLightComponent()  ? Light
                                                       : Group;
        out.word(kind);
        out.word((prim->isVisible() ? Visible : 0u) |
                 (prim->isActive() ? Active : 0u));
        const auto local = prim->computeLocalMatrix();
        for (int col = 0; col < 4; ++col)
            out.vec(local[col]);
        if (kind == Mesh)
            out.renderable(*prim, assets.resources);
        if (kind == CameraNode)
            out.vec(projection(*prim));
        if (kind == Light) {
            out.word(unsigned(prim->getLightType()));
            out.vec(emission(*prim));
            if (prim->getLightType() == LightType::Spot)
                out.vec(prim->getSpotLight().direction);
        }
        const auto* keys = track(prim);
        out.word(keys ? keys->size() : 0);
        if (!keys)
            continue;
        for (const auto& [index, pose] : *keys) {
            out.word(index);
            out.vec(pose.translation);
            out.vec(pose.scale);
            const auto& q = pose.rotation;
            out.vec({q.x, q.y, q.z, q.w});
        }
    }
    return std::move(out.bytes);
}

std::unique_ptr<SceneEditor> SceneEditor::load(const uint8_t* data, size_t size,
                                               Orbit& orbit) {
    Reader in(data, size);
    if (in.u32() != Magic || in.u32() != Version)
        throw std::invalid_argument("Unsupported editor file");
    orbit = {in.vec3(), in.vec3(), in.number()};
    const auto offset = orbit.position - orbit.target;
    const float distance = glm::length(offset) / orbit.scale;
    if (orbit.scale <= 0 || !std::isfinite(orbit.scale * 100) ||
        !std::isfinite(distance) || distance <= 0 || !(offset.x || offset.z))
        throw std::invalid_argument("Invalid orbit camera");

    auto editor = std::make_unique<SceneEditor>();
    auto& scene = editor->assets.scene;
    scene.removePrim("/camera");
    scene.removePrim("/sun");
    const auto frame = in.u32(), end = in.u32();
    editor->speed = in.number();
    editor->loop = in.u32() != 0;
    if (!end || frame > end || end > lastFrame || editor->speed < 0.1f ||
        editor->speed > 4)
        throw std::invalid_argument("Invalid timeline");
    editor->frame = frame;
    editor->endFrame = end;

    Resources resources;
    const auto count = in.u32();
    if (count > maxItems)
        throw std::invalid_argument("Too many scene items");
    std::vector<Prim*> nodes{scene.getRootPrim()};
    std::vector<int> depths{0};
    for (unsigned i = 0; i < count; ++i) {
        const auto parent = in.u32();
        const auto name = in.string(1024);
        const auto kind = in.u32(), flags = in.u32();
        if (parent >= nodes.size() || depths[parent] >= maxDepth ||
            kind > Light || name.empty() ||
            name.find('/') != std::string::npos ||
            name.find('\0') != std::string::npos || name == ".Resources" ||
            nodes[parent]->getChild(name))
            throw std::invalid_argument("Invalid edited hierarchy");
        constexpr PrimType types[] = {PrimType::Xform, PrimType::Mesh,
                                      PrimType::Camera, PrimType::Light};
        auto* prim = nodes[parent]->addChild(name, types[kind]);
        nodes.push_back(prim);
        depths.push_back(depths[parent] + 1);
        prim->setVisible(flags & Visible);
        prim->setActive(flags & Active);
        const auto local = in.matrix();
        if (kind == Mesh)
            resources.bind(in, *prim, editor->assets);
        if (kind == CameraNode) {
            const auto p = in.vec3();
            prim->addCameraComponent()->setPerspective(p.x, p.y, p.z);
        }
        if (kind == Light)
            loadLight(in, *prim);
        prim->setLocalMatrix(local);

        const auto keys = in.u32();
        if (keys > lastFrame + 1 || keys > in.remaining() / 44)
            throw std::invalid_argument("Invalid key count");
        for (unsigned k = 0; k < keys; ++k) {
            const auto index = in.u32();
            Pose pose{in.vec3(), in.vec3(), {}};
            const auto q = in.vec4();
            if (index > lastFrame || std::abs(glm::length(q) - 1.f) > 0.001f)
                throw std::invalid_argument("Invalid transform key");
            pose.rotation = glm::quat(q.w, q.x, q.y, q.z);
            if (!editor->_tracks[prim].emplace(index, pose).second)
                throw std::invalid_argument("Duplicate transform key");
        }
    }
    const auto* camera = editor->find("/camera");
    if (in.remaining() || !camera || !camera->hasCameraComponent() ||
        !camera->isActive())
        throw std::invalid_argument(
            "Invalid editor file or missing default camera");
    return editor;
}

} // namespace KE::Web
