// Preserve shared geometry, material subsets and skin weights in USD.
#ifdef KANGENGINE_USE_USD
#include "usd_scene_data.hpp"
#include "usd_reader.hpp"

#include "engine/scene/io/scene_validation.hpp"
#include "geometry/primitive_mesh.hpp"
#include <pxr/usd/usd/references.h>
#include <pxr/usd/usdGeom/cube.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/sphere.h>
#include <pxr/base/tf/stringUtils.h>
#include <limits>
#include <utility>

namespace KE::Scene::USDSceneIO {
using namespace pxr;
namespace {

// A local override of any geometry attribute breaks sharing with its reference.
std::string geometrySource(const UsdPrim& prim,
                           const std::vector<UsdAttribute>& attributes) {
    std::string key = prim.GetTypeName().GetString();
    bool shared = false;
    for (const auto& attr : attributes) {
        const auto name = attr.GetName().GetString();
        if (name == "primvars:displayColor" &&
            prim.HasAttribute(TfToken("KE:displayColor")) &&
            UsdGeomPrimvar(attr).GetInterpolation() == UsdGeomTokens->constant)
            continue;
        if (name != "points" && name != "faceVertexCounts" &&
            name != "faceVertexIndices" && name != "orientation" &&
            name != "normals" && name != "size" && name != "radius" &&
            name != "holeIndices" && name != "subdivisionScheme" &&
            !TfStringStartsWith(name, "primvars:"))
            continue;
        const auto stack = attr.GetPropertyStack();
        if (stack.empty())
            continue;
        const auto& spec = stack.front();
        key += "\n" + spec->GetLayer()->GetIdentifier() + "#" +
               spec->GetPath().GetString();
        shared = true;
    }
    return shared ? key : prim.GetPath().GetString();
}

template <class V>
void checkChannel(const UsdPrim& prim, const USDReader::Mesh& mesh,
                  const USDReader::Channel<V>& channel) {
    if (channel.interpolation.IsEmpty())
        return;
    if (!channel.matches(mesh.points.size(), mesh.faceVertexCounts.size(),
                         mesh.faceVertexIds.size()))
        reject(prim, "invalid " + channel.interpolation.GetString() +
                         " attribute count");
    for (const auto& v : channel.data)
        for (size_t i = 0; i < V::dimension; ++i)
            if (!std::isfinite(v[i]))
                reject(prim, "non-finite mesh attribute");
}

struct MeshBuilder {
    USDReader::Mesh source;
    USDReader::Channel<GfVec3f> colors;
    USDReader::Channel<GfVec4f> tangents;
    std::vector<size_t> remap;
    size_t base = 0;
    bool split;

    explicit MeshBuilder(const UsdGeomMesh& mesh) : source(mesh) {
        const auto prim = mesh.GetPrim();
        if (!source.valid())
            reject(prim, "invalid polygon counts or point indices");
        for (const auto& point : std::as_const(source.points))
            if (!std::isfinite(point[0]) || !std::isfinite(point[1]) ||
                !std::isfinite(point[2]))
                reject(prim, "non-finite mesh point");
        if (!value(mesh.GetHoleIndicesAttr(), VtIntArray{}).empty() ||
            (mesh.GetSubdivisionSchemeAttr().HasAuthoredValue() &&
             value(mesh.GetSubdivisionSchemeAttr(), TfToken()) !=
                 UsdGeomTokens->none))
            reject(prim, "mesh holes and subdivision are unsupported");
        const UsdGeomPrimvarsAPI vars(mesh);
        colors.read(vars.GetPrimvar(TfToken("displayColor")));
        // Constant displayColor is a fallback when a material is bound.
        if (colors.interpolation == UsdGeomTokens->constant &&
            prim.HasRelationship(TfToken("material:binding")))
            colors = {};
        tangents.read(vars.GetPrimvar(TfToken("KE:tangent")));
        checkChannel(prim, source, source.normals);
        checkChannel(prim, source, source.uvs);
        checkChannel(prim, source, colors);
        checkChannel(prim, source, tangents);
        split = source.normals.requiresVertexSplit() ||
                source.uvs.requiresVertexSplit() ||
                colors.requiresVertexSplit() || tangents.requiresVertexSplit();
    }

    std::shared_ptr<MeshData> build(SceneEditorState& editor, Prim& target,
                                    SceneSkin& skin,
                                    const USDReader::FaceGroup* group) {
        if (!skin.source)
            return std::make_shared<MeshData>(geometry(group));

        auto& part = editor.skins[target.getPath()];
        part.skeleton = skin.skeleton;
        part.geometryBind = skin.geometryBind;
        if (!group && !split) {
            part.source = std::move(skin.source);
            part.source->mesh = geometry(group);
        } else {
            part.source = std::make_shared<SkinnedMeshData>();
            part.source->mesh =
                geometry(group, skin.source.get(), part.source.get());
        }
        // The scene and renderer share the same undeformed vertices.
        return std::shared_ptr<MeshData>(part.source, &part.source->mesh);
    }

    MeshData geometry(const USDReader::FaceGroup* group,
                      const SkinnedMeshData* skin = nullptr,
                      SkinnedMeshData* part = nullptr) {
        MeshData result;
        const size_t corners =
            group ? group->corners : source.faceVertexIds.size();
        const size_t count = split   ? corners
                             : group ? std::min(corners, source.points.size())
                                     : source.points.size();
        result.vertices.reserve(count);
        result.indices.reserve(source.indexCount(group));
        if (source.normals.size())
            result.normals.reserve(count);
        if (source.uvs.size())
            result.uvs.reserve(count);
        if (colors.size())
            result.colors.reserve(count);
        if (tangents.size())
            result.tangents.reserve(count);
        if (part) {
            part->boneIndices.reserve(count);
            part->boneWeights.reserve(count);
        }
        const auto add = [&](size_t point, size_t face, size_t corner) {
            result.vertices.push_back(vector(source.points[point]));
            if (part) {
                part->boneIndices.push_back(skin->boneIndices[point]);
                part->boneWeights.push_back(skin->boneWeights[point]);
            }
            if (source.normals.size())
                result.normals.push_back(
                    vector(source.normals.at(point, face, corner)));
            if (source.uvs.size()) {
                const auto& v = source.uvs.at(point, face, corner);
                result.uvs.emplace_back(v[0], v[1]);
            }
            if (colors.size())
                result.colors.push_back(vector(colors.at(point, face, corner)));
            if (tangents.size()) {
                const auto& v = tangents.at(point, face, corner);
                result.tangents.emplace_back(v[0], v[1], v[2], v[3]);
            }
        };
        // Keep source point order for unsplit meshes.
        if (!group && !split)
            for (size_t i = 0; i < source.points.size(); ++i)
                add(i, 0, 0);

        // A triangle corner with split attributes is emitted exactly once.
        const bool direct = split && source.trianglesOnly();
        if (!direct && (group || split))
            remap.resize(split ? source.faceVertexIds.size()
                               : source.points.size());

        // Disjoint ranges let parts reuse the same remap without clearing it.
        source.forEachTriangle(
            group, [&](size_t face, size_t a, size_t b, size_t c) {
                for (const auto corner : {a, b, c}) {
                    const auto point = source.faceVertexIds[corner];
                    if (direct) {
                        result.indices.push_back(result.vertices.size());
                        add(point, face, corner);
                        continue;
                    }
                    if (remap.empty()) {
                        result.indices.push_back(point);
                        continue;
                    }
                    auto& idx = remap[split ? corner : point];
                    if (idx <= base) {
                        add(point, face, corner);
                        idx = base + result.vertices.size();
                    }
                    result.indices.push_back(idx - base - 1);
                }
            });
        base += result.vertices.size();
        if (result.normals.empty())
            result.fillMissingAttributes();
        return result;
    }
};

MeshData tessellate(const UsdPrim& prim) {
    if (const UsdGeomCube cube(prim); cube) {
        const auto size = value(cube.GetSizeAttr(), 2.);
        if (!(size > 0) || !std::isfinite(size))
            reject(prim, "invalid cube size");
        return Geometry::createCube(size);
    }
    const auto radius = value(UsdGeomSphere(prim).GetRadiusAttr(), 1.);
    if (!(radius > 0) || !std::isfinite(radius))
        reject(prim, "invalid sphere radius");
    return Geometry::createSphere(radius, 32, 16);
}

MeshData readShape(const UsdPrim& source) {
    auto data = tessellate(source);
    USDReader::Channel<GfVec3f> colors;
    colors.read(UsdGeomPrimvarsAPI(source).GetPrimvar(TfToken("displayColor")));
    if (!colors.interpolation.IsEmpty()) {
        if (colors.interpolation != UsdGeomTokens->constant ||
            colors.size() != 1)
            reject(source, "expected constant displayColor");
        const auto color = vector(colors.at(0, 0, 0));
        if (!std::isfinite(color.x) || !std::isfinite(color.y) ||
            !std::isfinite(color.z))
            reject(source, "non-finite displayColor");
        data.colors.assign(data.vertices.size(), color);
    }
    return data;
}

template <class V, class T> VtArray<V> array(const std::vector<T>& data) {
    VtArray<V> values(data.size());
    for (size_t i = 0; i < data.size(); ++i)
        for (int j = 0; j < T::length(); ++j)
            values[i][j] = data[i][j];
    return values;
}

void writeGeometry(const MeshData& data, UsdGeomMesh mesh) {
    SceneValidation::checkMesh(data, mesh.GetPath().GetString());
    if (data.vertices.size() > std::numeric_limits<int>::max())
        reject(mesh.GetPrim(), "too many vertices for USD indices");
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
    mesh.CreatePointsAttr().Set(array<GfVec3f>(data.vertices));
    mesh.CreateFaceVertexCountsAttr().Set(
        VtIntArray(data.indices.size() / 3, 3));
    mesh.CreateFaceVertexIndicesAttr().Set(
        VtIntArray(data.indices.begin(), data.indices.end()));
    if (!data.normals.empty()) {
        mesh.CreateNormalsAttr().Set(array<GfVec3f>(data.normals));
        mesh.SetNormalsInterpolation(UsdGeomTokens->vertex);
    }
    const UsdGeomPrimvarsAPI vars(mesh);
    if (!data.uvs.empty())
        vars.CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray,
                           UsdGeomTokens->vertex)
            .Set(array<GfVec2f>(data.uvs));
    if (!data.colors.empty())
        vars.CreatePrimvar(TfToken("displayColor"),
                           SdfValueTypeNames->Color3fArray,
                           UsdGeomTokens->vertex)
            .Set(array<GfVec3f>(data.colors));
    if (!data.tangents.empty())
        vars.CreatePrimvar(TfToken("KE:tangent"),
                           SdfValueTypeNames->Float4Array,
                           UsdGeomTokens->vertex)
            .Set(array<GfVec4f>(data.tangents));
}

} // namespace

Prim* Importer::readMesh(const UsdPrim& source, Prim& parent,
                         const std::string& name,
                         const std::vector<UsdAttribute>& attributes) {
    const UsdGeomPrimvarsAPI vars(source);
    const auto opacity = vars.GetPrimvar(TfToken("displayOpacity"));
    if (opacity.HasValue() &&
        (opacity.GetInterpolation() != UsdGeomTokens->constant ||
         value(opacity.GetAttr(), VtFloatArray{}) != VtFloatArray{1.f}))
        reject(source, "non-opaque displayOpacity is unsupported");
    const auto attach = [&](Prim& target, const UsdPrim& owner,
                            ResourceHandle handle) {
        target.setMeshData(doc.resources.mesh(handle));
        target.getMeshComponent()->setResourceHandle(handle);
        const auto binding = readMaterial(owner);
        target.setMaterial(binding.material);
        const auto render = target.addRenderComponent();
        render->setAlphaMode(binding.mode, binding.cutoff);
        render->setDoubleSided(
            value(UsdGeomGprim(source).GetDoubleSidedAttr(), false));
        render->setCastsShadow(
            value(source.GetAttribute(TfToken("KE:castsShadow")), true));
        if (auto color = source.GetAttribute(TfToken("KE:displayColor"))) {
            const auto v = value(color, GfVec4f(1));
            render->setDisplayColor({v[0], v[1], v[2], v[3]});
        }
    };
    const UsdGeomMesh mesh(source);
    const auto key = geometrySource(source, attributes);
    const bool needsBinding =
        mesh && (skelCache ||
                 source.HasAttribute(TfToken("primvars:skel:jointIndices")) ||
                 source.HasAttribute(TfToken("primvars:skel:jointWeights")));
    if (!needsBinding && source.GetAllChildrenNames().empty()) {
        if (const auto it = meshes.find(key); it != meshes.end()) {
            auto* target = parent.addChild(name, PrimType::Mesh);
            attach(*target, source, it->second);
            return target;
        }
    }
    std::optional<MeshBuilder> builder;
    if (mesh) {
        builder.emplace(mesh);
        auto skin = needsBinding
                        ? readSkin(source, builder->source.points.size())
                        : SceneSkin{};
        const auto groups = builder->source.materialGroups(
            source, [&](const std::string& error) { reject(source, error); });
        if (!groups.empty()) {
            auto* root = parent.addChild(name, PrimType::Xform);
            for (const auto& group : groups) {
                auto part = group.owner.GetName().GetString();
                if (group.owner == source) {
                    part = "unbound";
                    while (source.GetChild(TfToken(part)))
                        part += "_";
                }
                auto* child = root->addChild(part, PrimType::Mesh);
                auto data = builder->build(doc.editor, *child, skin, &group);
                attach(*child, group.owner,
                       doc.resources.registerMesh(part, std::move(data)));
            }
            return root;
        }
        if (skin.source) {
            auto* target = parent.addChild(name, PrimType::Mesh);
            attach(
                *target, source,
                doc.resources.registerMesh(
                    name, builder->build(doc.editor, *target, skin, nullptr)));
            return target;
        }
    }
    auto [it, inserted] = meshes.try_emplace(key);
    if (inserted) {
        auto data = std::make_shared<MeshData>(mesh ? builder->geometry(nullptr)
                                                    : readShape(source));
        it->second = doc.resources.registerMesh(name, std::move(data));
    }
    auto* target = parent.addChild(name, PrimType::Mesh);
    attach(*target, source, it->second);
    return target;
}

UsdPrim Exporter::writeMesh(const Prim& source, const SdfPath& path) {
    const auto [mesh, material] =
        SceneValidation::checkedBinding(source, resources);
    auto [it, inserted] = meshes.try_emplace(mesh->handle);
    if (inserted) {
        // Reference a class so the source mesh is never drawn on its own.
        if (meshes.size() == 1)
            stage->CreateClassPrim(SdfPath("/KangMeshes"));
        it->second =
            SdfPath("/KangMeshes/Mesh_" + std::to_string(meshes.size()));
        writeGeometry(*mesh->mesh, UsdGeomMesh::Define(stage, it->second));
    }
    const auto object = UsdGeomMesh::Define(stage, path);
    const auto prim = object.GetPrim();
    prim.GetReferences().AddInternalReference(it->second);
    const auto render = source.getRenderComponent();
    object.CreateDoubleSidedAttr().Set(render->isDoubleSided());
    if (!render->castsShadow())
        custom(prim, "KE:castsShadow", SdfValueTypeNames->Bool, false);
    if (const auto color = render->displayColor()) {
        custom(prim, "KE:displayColor", SdfValueTypeNames->Float4,
               GfVec4f(color->r, color->g, color->b, color->a));
        if (material->material->shadingModel() == MaterialShadingModel::Color &&
            mesh->mesh->colors.empty())
            object.CreateDisplayColorPrimvar(UsdGeomTokens->constant)
                .Set(VtVec3fArray{vector(glm::vec3(*color))});
    }
    bindMaterial(*material, prim, render->alphaMode(), render->alphaCutoff());
    return prim;
}

} // namespace KE::Scene::USDSceneIO
#endif
