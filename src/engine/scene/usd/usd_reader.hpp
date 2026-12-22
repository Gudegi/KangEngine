#pragma once

// Shared USD attributes for asset import, stage access and scene editing.
#ifdef KANGENGINE_USE_USD
#include "engine/scene/types/light.hpp"
#include "geometry/mesh_data.hpp"
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/usd/usdGeom/primvar.h>
#include <pxr/usd/usdShade/output.h>
#include <algorithm>
#include <functional>
#include <pxr/usd/usd/prim.h>

PXR_NAMESPACE_OPEN_SCOPE
class UsdGeomCamera;
class UsdGeomMesh;
class UsdLuxDomeLight;
class UsdLuxRectLight;
class UsdShadeShader;
PXR_NAMESPACE_CLOSE_SCOPE

namespace KE::Scene::USDReader {

glm::vec3 transformPoint(const pxr::GfMatrix4d& matrix,
                         const pxr::GfVec3f& point);
glm::vec3 transformNormal(const pxr::GfMatrix4d& matrix,
                          const pxr::GfVec3f& normal);

// Keep indexed primvars compact until a caller needs each value.
template <class V> struct Channel {
    pxr::VtArray<V> data;
    pxr::VtIntArray valueIds;
    pxr::TfToken interpolation;

    void read(const pxr::UsdGeomPrimvar& var) {
        if (!var || !var.HasValue())
            return;
        interpolation = var.GetInterpolation();
        if (!var.Get(&data) || !var.IsIndexed())
            return;

        if (var.GetElementSize() != 1 || !var.GetIndices(&valueIds) ||
            valueIds.empty() ||
            std::any_of(valueIds.cbegin(), valueIds.cend(), [this](int id) {
                return id < 0 || size_t(id) >= data.size();
            })) {
            valueIds.clear();
            data.clear();
        }
    }

    size_t size() const {
        return valueIds.empty() ? data.size() : valueIds.size();
    }

    bool requiresVertexSplit() const {
        return interpolation == pxr::UsdGeomTokens->faceVarying ||
               interpolation == pxr::UsdGeomTokens->uniform;
    }

    bool matches(size_t points, size_t faces, size_t corners) const {
        if (interpolation == pxr::UsdGeomTokens->constant)
            return size() == 1;
        if (interpolation == pxr::UsdGeomTokens->uniform)
            return size() == faces;
        if (interpolation == pxr::UsdGeomTokens->faceVarying)
            return size() == corners;
        return (interpolation == pxr::UsdGeomTokens->vertex ||
                interpolation == pxr::UsdGeomTokens->varying) &&
               size() == points;
    }

    const V& at(size_t point, size_t face, size_t corner) const {
        size_t idx = point;
        if (interpolation == pxr::UsdGeomTokens->faceVarying)
            idx = corner;
        else if (interpolation == pxr::UsdGeomTokens->uniform)
            idx = face;
        else if (interpolation == pxr::UsdGeomTokens->constant)
            idx = 0;
        return data[valueIds.empty() ? idx : size_t(valueIds[idx])];
    }
};

struct FaceGroup {
    pxr::UsdPrim owner;
    std::vector<size_t> faces;
    size_t corners = 0;
};

using ReportIssue = std::function<void(const std::string&)>;
struct Mesh {
    pxr::VtVec3fArray points;
    pxr::VtIntArray faceVertexCounts, faceVertexIds;
    bool leftHanded = false;
    Channel<pxr::GfVec3f> normals;
    Channel<pxr::GfVec2f> uvs;

    explicit Mesh(const pxr::UsdGeomMesh& mesh);

    // Partition only material subsets. Other subset families may overlap.
    std::vector<FaceGroup> materialGroups(const pxr::UsdPrim& prim,
                                          const ReportIssue& report) const;
    bool valid() const { return triangles || !offsets.empty(); }
    bool trianglesOnly() const { return triangles; }
    size_t indexCount(const FaceGroup* group) const {
        const size_t corners = group ? group->corners : faceVertexIds.size();
        const size_t faces =
            group ? group->faces.size() : faceVertexCounts.size();
        return (corners - 2 * faces) * 3;
    }
    template <class F>
    void forEachTriangle(const FaceGroup* group, F emit) const {
        const auto visit = [&](size_t face) {
            const auto start = triangles ? 3 * face : offsets[face];
            const auto end = triangles ? start + 3 : offsets[face + 1];
            auto triangle = [&](size_t a, size_t b, size_t c) {
                if (leftHanded)
                    std::swap(b, c);
                emit(face, a, b, c);
            };
            if (end - start == 3) {
                triangle(start, start + 1, start + 2);
                return;
            }
            if (end - start == 4) {
                if (useOtherDiagonal(start)) {
                    triangle(start, start + 1, start + 3);
                    triangle(start + 1, start + 2, start + 3);
                } else {
                    triangle(start, start + 1, start + 2);
                    triangle(start, start + 2, start + 3);
                }
            } else {
                triangulatePolygon(start, end, triangle);
            }
        };
        if (group) {
            for (auto face : group->faces)
                visit(face);
        } else {
            for (size_t face = 0; face < faceVertexCounts.size(); ++face)
                visit(face);
        }
    }

    // Display paths expand each triangle corner before optional deduplication.
    MeshData triangulate(const pxr::GfMatrix4d& transform,
                         const FaceGroup* group = nullptr,
                         const std::function<void()>& checkpoint = {}) const;

  private:
    bool triangles = false;
    std::vector<size_t> offsets;
    bool useOtherDiagonal(size_t start) const;
    void triangulatePolygon(
        size_t start, size_t end,
        const std::function<void(size_t, size_t, size_t)>& emit) const;
};

bool readLens(const pxr::UsdGeomCamera& camera, float& verticalFovDegrees,
              pxr::GfVec2f& clipping, pxr::GfVec2f* filmAperture = nullptr);
void readLight(const pxr::UsdLuxRectLight& rect, RectLight& light);
void readLight(const pxr::UsdLuxDomeLight& dome, DomeLight& light);

struct PreviewTexture {
    pxr::UsdShadeOutput source;
    std::string path;
    pxr::TfToken channel;
    pxr::GfVec4f scale{1.f};
    pxr::GfVec4f bias{0.f};
    pxr::TfToken colorSpace{"auto"};
};

struct PreviewSurface {
    pxr::GfVec3f diffuse{0.18f};
    pxr::GfVec3f specular{0.f};
    pxr::GfVec3f emissive{0.f};
    float metallic = 0.f;
    float roughness = 0.5f;
    float opacity = 1.f;
    float opacityThreshold = 0.f;
    int useSpecularWorkflow = 0;
    PreviewTexture diffuseMap, specularMap, normalMap, emissiveMap;
    PreviewTexture metallicMap, roughnessMap, opacityMap;
    bool packedMetallicRoughness = false;
};

std::string texturePath(const pxr::SdfAssetPath& file,
                        const std::string& usdPath);
PreviewTexture readPreviewTexture(const pxr::UsdShadeInput& input,
                                  const std::string& usdPath,
                                  const ReportIssue& report);
PreviewTexture readTextureOutput(const pxr::UsdShadeOutput& source,
                                 const std::string& usdPath,
                                 const ReportIssue& report);
PreviewSurface readPreviewSurface(const pxr::UsdShadeShader& shader,
                                  const std::string& usdPath,
                                  const ReportIssue& report);
pxr::UsdShadeOutput connectedOutput(const pxr::UsdShadeInput& input);

} // namespace KE::Scene::USDReader
#endif
