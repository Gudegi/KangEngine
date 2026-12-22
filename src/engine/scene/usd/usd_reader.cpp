// Read geometry and shading inputs shared by USD assets and editable scenes.
#ifdef KANGENGINE_USE_USD
#include "usd_reader.hpp"

#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <pxr/usd/usdLux/rectLight.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdGeom/subset.h>
#include <numeric>
#include <utility>
#include <cmath>
#include <filesystem>

namespace KE::Scene::USDReader {
using namespace pxr;

glm::vec3 transformPoint(const GfMatrix4d& matrix, const GfVec3f& point) {
    const GfVec3d world =
        matrix.Transform(GfVec3d(point[0], point[1], point[2]));
    return glm::vec3(world[0], world[1], world[2]);
}

glm::vec3 transformNormal(const GfMatrix4d& matrix, const GfVec3f& normal) {
    const GfVec3d world =
        matrix.TransformDir(GfVec3d(normal[0], normal[1], normal[2]));
    const glm::vec3 out(world[0], world[1], world[2]);
    const float len = glm::length(out);
    return len > 1e-8f ? out / len : glm::vec3(0.0f, 1.0f, 0.0f);
}

Mesh::Mesh(const UsdGeomMesh& mesh) {
    mesh.GetPointsAttr().Get(&points);
    mesh.GetFaceVertexCountsAttr().Get(&faceVertexCounts);
    mesh.GetFaceVertexIndicesAttr().Get(&faceVertexIds);
    if (points.empty() || faceVertexCounts.empty() ||
        std::any_of(faceVertexIds.cbegin(), faceVertexIds.cend(), [&](int id) {
            return id < 0 || size_t(id) >= points.size();
        }))
        return;
    triangles = faceVertexIds.size() == 3 * faceVertexCounts.size() &&
                std::all_of(faceVertexCounts.cbegin(), faceVertexCounts.cend(),
                            [](int n) { return n == 3; });
    if (!triangles) {
        offsets.reserve(faceVertexCounts.size() + 1);
        offsets.push_back(0);
        for (int count : std::as_const(faceVertexCounts)) {
            const auto start = offsets.back();
            if (count < 3 || size_t(count) > faceVertexIds.size() - start ||
                (count > 3 && faceVertexIds.cdata()[start] ==
                                  faceVertexIds.cdata()[start + count - 1])) {
                offsets.clear();
                return;
            }
            offsets.push_back(start + count);
        }
        if (offsets.back() != faceVertexIds.size()) {
            offsets.clear();
            return;
        }
    }
    TfToken orientation;
    mesh.GetOrientationAttr().Get(&orientation);
    leftHanded = orientation == UsdGeomTokens->leftHanded;

    const UsdGeomPrimvarsAPI vars(mesh);
    normals.read(vars.GetPrimvar(TfToken("normals")));
    if (normals.interpolation.IsEmpty() &&
        mesh.GetNormalsAttr().Get(&normals.data))
        normals.interpolation = mesh.GetNormalsInterpolation();

    const auto st = vars.GetPrimvar(TfToken("st"));
    uvs.read(st);
    // Some assets omit interpolation even for per-vertex or per-corner UVs.
    if (uvs.size() > 1 && !st.HasAuthoredInterpolation()) {
        if (uvs.size() == faceVertexIds.size())
            uvs.interpolation = UsdGeomTokens->faceVarying;
        else if (uvs.size() == points.size())
            uvs.interpolation = UsdGeomTokens->vertex;
    }
}

std::vector<FaceGroup> Mesh::materialGroups(const UsdPrim& prim,
                                            const ReportIssue& report) const {
    std::vector<FaceGroup> groups;
    std::vector<size_t> owners;
    for (const auto& child : prim.GetChildren()) {
        const UsdGeomSubset subset(child);
        if (!subset || !child.HasRelationship(TfToken("material:binding")))
            continue;
        TfToken type;
        VtIntArray faces;
        subset.GetElementTypeAttr().Get(&type);
        if (type != UsdGeomTokens->face ||
            subset.GetIndicesAttr().GetNumTimeSamples() ||
            !subset.GetIndicesAttr().Get(&faces)) {
            report(child.GetPath().GetString() +
                   ": expected static material faces");
            continue;
        }
        if (faces.empty())
            continue;
        if (owners.empty())
            owners.resize(faceVertexCounts.size());
        groups.push_back({child});
        groups.back().faces.reserve(faces.size());
        for (int face : std::as_const(faces)) {
            if (face < 0 || size_t(face) >= owners.size() || owners[face]) {
                report(child.GetPath().GetString() +
                       ": invalid or overlapping material faces");
                break;
            }
            owners[face] = groups.size();
        }
    }

    if (groups.empty())
        return {};
    // Visit faces in source order, once across all materials.
    groups.push_back({prim});
    for (size_t face = 0; face < owners.size(); ++face) {
        auto& group = owners[face] ? groups[owners[face] - 1] : groups.back();
        group.faces.push_back(face);
        group.corners += faceVertexCounts[face];
    }
    groups.erase(
        std::remove_if(groups.begin(), groups.end(),
                       [](const FaceGroup& g) { return g.faces.empty(); }),
        groups.end());
    return groups;
}

bool Mesh::useOtherDiagonal(size_t start) const {
    const auto& a = points[faceVertexIds[start]];
    const auto& b = points[faceVertexIds[start + 1]];
    const auto& c = points[faceVertexIds[start + 2]];
    const auto& d = points[faceVertexIds[start + 3]];
    return GfDot(GfCross(b - a, c - a), GfCross(c - a, d - a)) < 0;
}

void Mesh::triangulatePolygon(
    size_t start, size_t end,
    const std::function<void(size_t, size_t, size_t)>& emit) const {
    // Clip ears in the dominant projection, keeping original corner IDs.
    auto point = [&](size_t i) { return GfVec3d(points[faceVertexIds[i]]); };
    GfVec3d normal(0);
    for (size_t i = start + 1; i + 1 < end; ++i)
        normal += GfCross(point(i) - point(start), point(i + 1) - point(start));
    int axis = 0;
    for (int i = 1; i < 3; ++i)
        if (std::abs(normal[i]) > std::abs(normal[axis]))
            axis = i;
    auto side = [&](size_t a, size_t b, size_t c) {
        return GfCross(point(b) - point(a), point(c) - point(a))[axis] *
               normal[axis];
    };
    std::vector<size_t> ring(end - start);
    std::iota(ring.begin(), ring.end(), start);
    while (ring.size() > 3) {
        const size_t before = ring.size();
        for (size_t i = 0; i < ring.size(); ++i) {
            const auto a = ring[i], b = ring[(i + 1) % ring.size()],
                       c = ring[(i + 2) % ring.size()];
            if (side(a, b, c) <= 0)
                continue;
            if (std::any_of(ring.begin(), ring.end(), [&](size_t p) {
                    return p != a && p != b && p != c && side(a, b, p) >= 0 &&
                           side(b, c, p) >= 0 && side(c, a, p) >= 0;
                }))
                continue;
            emit(a, b, c);
            ring.erase(ring.begin() + (i + 1) % ring.size());
            break;
        }
        // Keep the remaining corner attributes on collinear or folded faces.
        if (before == ring.size()) {
            for (size_t i = 1; i + 1 < ring.size(); ++i)
                emit(ring[0], ring[i], ring[i + 1]);
            return;
        }
    }
    emit(ring[0], ring[1], ring[2]);
}

MeshData Mesh::triangulate(const GfMatrix4d& transform,
                           const FaceGroup* group,
                           const std::function<void()>& checkpoint) const {
    const auto& counts = faceVertexCounts;
    const auto& ids = faceVertexIds;
    if (!valid())
        return {};
    const auto triangleCorners = indexCount(group);
    const bool useNormals =
        normals.matches(points.size(), counts.size(), ids.size());
    const bool useUvs = uvs.matches(points.size(), counts.size(), ids.size());
    const auto normalTransform =
        useNormals ? transform.GetInverse().GetTranspose() : GfMatrix4d(1);
    MeshData result;
    result.vertices.reserve(triangleCorners);
    result.indices.reserve(triangleCorners);
    if (useNormals)
        result.normals.reserve(triangleCorners);
    if (useUvs)
        result.uvs.reserve(triangleCorners);

    forEachTriangle(group, [&](size_t face, size_t a, size_t b, size_t c) {
        if (checkpoint && result.indices.size() % (3 * 1024) == 0)
            checkpoint();
        for (size_t corner : {a, b, c}) {
            const size_t point = ids[corner];
            result.indices.push_back(result.vertices.size());
            result.vertices.push_back(transformPoint(transform, points[point]));
            if (useNormals)
                result.normals.push_back(transformNormal(
                    normalTransform, normals.at(point, face, corner)));
            if (useUvs) {
                const auto& uv = uvs.at(point, face, corner);
                result.uvs.emplace_back(uv[0], uv[1]);
            }
        }
    });
    result.fillMissingAttributes();
    return result;
}

bool readLens(const UsdGeomCamera& camera, float& verticalFovDegrees,
              GfVec2f& clipping, GfVec2f* filmAperture) {
    float focal = 0, aperture = 0;
    if (!camera.GetFocalLengthAttr().Get(&focal) ||
        !camera.GetVerticalApertureAttr().Get(&aperture) ||
        !camera.GetClippingRangeAttr().Get(&clipping) ||
        !(focal > 0 && aperture > 0 && clipping[0] > 0 &&
          clipping[1] > clipping[0]))
        return false;

    if (filmAperture) {
        float width;
        if (!camera.GetHorizontalApertureAttr().Get(&width))
            return false;
        *filmAperture = GfVec2f(width, aperture);
    }
    verticalFovDegrees = glm::degrees(2.f * std::atan2(aperture, 2.f * focal));
    return true;
}

namespace {
void readEmission(const UsdPrim& prim, LightEmission& light) {
    const UsdLuxLightAPI api(prim);
    GfVec3f color(1);
    api.GetColorAttr().Get(&color);
    light.color = {color[0], color[1], color[2]};
    api.GetIntensityAttr().Get(&light.intensity);
    api.GetExposureAttr().Get(&light.exposure);
    api.GetNormalizeAttr().Get(&light.normalize);
    api.GetEnableColorTemperatureAttr().Get(&light.enableColorTemperature);
    api.GetColorTemperatureAttr().Get(&light.colorTemperature);
    api.GetDiffuseAttr().Get(&light.diffuse);
    api.GetSpecularAttr().Get(&light.specular);
}

// Display imports can keep defaults. Editable scenes report invalid values.
auto shaderInputs(const UsdShadeShader& shader, TfToken& invalidInput) {
    return [&shader, &invalidInput](const char* name, auto& value) {
        const auto input = shader.GetInput(TfToken(name));
        if (input && !input.Get(&value) && input.GetAttr().HasValue())
            invalidInput = input.GetBaseName();
    };
}
} // namespace

void readLight(const UsdLuxRectLight& rect, RectLight& light) {
    readEmission(rect.GetPrim(), light);
    rect.GetWidthAttr().Get(&light.width);
    rect.GetHeightAttr().Get(&light.height);
}

void readLight(const UsdLuxDomeLight& dome, DomeLight& light) {
    readEmission(dome.GetPrim(), light);
    TfToken format;
    if (dome.GetTextureFormatAttr().Get(&format))
        light.textureFormat = format.GetString();
}

UsdShadeOutput connectedOutput(const UsdShadeInput& input) {
    // Follow NodeGraph forwarding to a single shader output.
    const auto sources = input.GetValueProducingAttributes(true);
    if (sources.size() != 1 || !sources.front().GetPrim().IsA<UsdShadeShader>())
        return {};
    return UsdShadeOutput(sources.front());
}

std::string texturePath(const SdfAssetPath& file, const std::string& usdPath) {
    if (!file.GetResolvedPath().empty())
        return file.GetResolvedPath();
    // Display imports also accept unresolved paths relative to the root file.
    auto path = file.GetAssetPath();
    if (path.empty() || usdPath.empty())
        return {};
    std::replace(path.begin(), path.end(), '\\', '/');
    return (std::filesystem::path(usdPath).parent_path() / path).string();
}

PreviewTexture readPreviewTexture(const UsdShadeInput& input,
                                  const std::string& usdPath,
                                  const ReportIssue& report) {
    if (!input || !input.GetAttr().HasAuthoredConnections())
        return {};
    const auto source = connectedOutput(input);
    if (!source) {
        // A stronger layer can clear a connection and supply a constant.
        SdfPathVector paths;
        input.GetAttr().GetConnections(&paths);
        if (!paths.empty())
            report("Unsupported USD texture connection on " +
                   input.GetBaseName().GetString());
        return {};
    }
    // Color materials read displayColor from geometry instead of a UV map.
    if (source.GetBaseName() == TfToken("result") &&
        input.GetAttr().GetPrim().HasAttribute(TfToken("KE:colorStyle")) &&
        (input.GetBaseName() == TfToken("diffuseColor") ||
         input.GetBaseName() == TfToken("emissiveColor"))) {
        const UsdShadeShader reader(source.GetPrim());
        TfToken id;
        std::string var;
        if (reader.GetIdAttr().Get(&id) &&
            id == TfToken("UsdPrimvarReader_float3") &&
            reader.GetInput(TfToken("varname")).Get(&var) &&
            var == "displayColor")
            return {};
    }
    return readTextureOutput(source, usdPath, report);
}

PreviewTexture readTextureOutput(const UsdShadeOutput& source,
                                 const std::string& usdPath,
                                 const ReportIssue& report) {
    const UsdShadeShader shader(source.GetPrim());
    TfToken id;
    if (!shader.GetIdAttr().Get(&id) || id != TfToken("UsdUVTexture")) {
        report("Unsupported USD texture node (expected UsdUVTexture)");
        return {};
    }

    PreviewTexture map;
    map.source = source;
    map.channel = source.GetBaseName();
    TfToken invalid;
    const auto read = shaderInputs(shader, invalid);
    SdfAssetPath file;
    read("file", file);
    read("scale", map.scale);
    read("bias", map.bias);
    read("sourceColorSpace", map.colorSpace);
    if (!invalid.IsEmpty())
        report("Invalid USD texture input " + invalid.GetString());
    // Resolve Windows separators relative to the layer that authored the file.
    if (file.GetResolvedPath().empty() &&
        file.GetAssetPath().find('\\') != std::string::npos) {
        const auto stack =
            shader.GetInput(TfToken("file")).GetAttr().GetPropertyStack();
        for (const auto& spec : stack) {
            if (spec->HasDefaultValue()) {
                map.path = texturePath(file, spec->GetLayer()->GetRealPath());
                break;
            }
        }
    }
    if (map.path.empty())
        map.path = texturePath(file, usdPath);
    if (map.path.empty() || !std::filesystem::is_regular_file(map.path)) {
        report("USD texture file missing: " + file.GetAssetPath() + " at " +
               shader.GetPath().GetString());
        return {};
    }
    return map;
}

PreviewSurface readPreviewSurface(const UsdShadeShader& shader,
                                  const std::string& usdPath,
                                  const ReportIssue& report) {
    PreviewSurface surface;
    TfToken invalid;
    const auto read = shaderInputs(shader, invalid);
    read("diffuseColor", surface.diffuse);
    read("emissiveColor", surface.emissive);
    read("metallic", surface.metallic);
    read("roughness", surface.roughness);
    read("opacity", surface.opacity);
    read("opacityThreshold", surface.opacityThreshold);
    read("useSpecularWorkflow", surface.useSpecularWorkflow);
    if (surface.useSpecularWorkflow)
        read("specularColor", surface.specular);
    if (!invalid.IsEmpty())
        report("Invalid USD material input " + invalid.GetString());

    const auto texture = [&](const char* name) {
        return readPreviewTexture(shader.GetInput(TfToken(name)), usdPath,
                                  report);
    };
    surface.diffuseMap = texture("diffuseColor");
    if (surface.useSpecularWorkflow)
        surface.specularMap = texture("specularColor");
    surface.normalMap = texture("normal");
    surface.emissiveMap = texture("emissiveColor");
    surface.metallicMap = texture("metallic");
    surface.roughnessMap = texture("roughness");
    surface.opacityMap = texture("opacity");

    const auto rgb = [](const GfVec4f& v) { return GfVec3f(v[0], v[1], v[2]); };
    const auto color = [&](const PreviewTexture& map, GfVec3f& factor) {
        if (map.path.empty())
            return;
        if (map.channel != TfToken("rgb") || map.bias != GfVec4f(0))
            report("Unsupported USD color channel or bias");
        factor = rgb(map.scale);
    };
    color(surface.diffuseMap, surface.diffuse);
    color(surface.specularMap, surface.specular);
    color(surface.emissiveMap, surface.emissive);
    const auto& normal = surface.normalMap;
    if (!normal.path.empty() && (normal.channel != TfToken("rgb") ||
                                 rgb(normal.scale) != GfVec3f(2.f) ||
                                 rgb(normal.bias) != GfVec3f(-1.f)))
        report("USD normal map requires RGB scale=2, bias=-1");

    // Scalar maps sample red, or G/B when roughness and metallic share a map.
    auto& roughness = surface.roughnessMap;
    auto& metallic = surface.metallicMap;
    if (metallic.bias != GfVec4f(0) || roughness.bias != GfVec4f(0))
        report("USD metallic/roughness texture bias is unsupported");
    surface.packedMetallicRoughness =
        !roughness.path.empty() && roughness.channel == TfToken("g") &&
        ((!metallic.path.empty() && metallic.path == roughness.path &&
          metallic.channel == TfToken("b")) ||
         (metallic.path.empty() && surface.metallic == 0.f));
    const auto scalar = [&](PreviewTexture& map, float& factor,
                            const char* name) {
        if (map.path.empty())
            return;
        if ((map.channel != TfToken("r") && map.channel != TfToken("rgb")) ||
            map.bias[0] != 0.f) {
            report(std::string("Unsupported USD channel or bias for ") + name);
            map = {};
            return;
        }
        factor = map.scale[0];
    };
    if (surface.packedMetallicRoughness) {
        surface.roughness = roughness.scale[1];
        if (!metallic.path.empty())
            surface.metallic = metallic.scale[2];
    } else {
        scalar(roughness, surface.roughness, "roughness");
        scalar(metallic, surface.metallic, "metallic");
    }
    const auto& opacity = surface.opacityMap;
    const bool unlitColor = surface.useSpecularWorkflow &&
                            surface.emissiveMap.source &&
                            shader.GetPrim().HasAttribute(TfToken("KE:unlit"));
    const auto& base = unlitColor ? surface.emissiveMap : surface.diffuseMap;
    if (opacity.channel == TfToken("a") && base.source &&
        opacity.source.GetPrim() == base.source.GetPrim())
        surface.opacity = opacity.scale[3];
    else
        scalar(surface.opacityMap, surface.opacity, "opacity");
    return surface;
}

} // namespace KE::Scene::USDReader
#endif
