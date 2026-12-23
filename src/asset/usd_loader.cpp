#include "usd_loader.hpp"

#include "asset/loader_readers.hpp"
#include "asset/mesh_loader.hpp"
#include "engine/graphics/material/material.hpp"
#include "geometry/mesh_utils.hpp"
#include "geometry/primitive_mesh.hpp"

#include <algorithm>
#include <filesystem>
#include <functional>
#include <map>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

#ifdef KANGENGINE_USE_USD
#include <pxr/usd/usdPhysics/massProperties.h>
#include "engine/scene/usd/usd_reader.hpp"
#include "engine/scene/usd/usd_physics_reader.hpp"
#include <pxr/base/vt/array.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/stageCacheContext.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <pxr/usd/usdLux/rectLight.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdLux/shapingAPI.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdPhysics/rigidBodyAPI.h>
#include <pxr/usd/usdPhysics/metrics.h>
#include <pxr/usd/usdPhysics/joint.h>
#include <pxr/usd/usdPhysics/collisionAPI.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#endif

namespace KE {
namespace Asset {
namespace {

void applyScale(Scene::MeshData& mesh, float scale) {
    if (scale == 1.0f)
        return;
    for (glm::vec3& vertex : mesh.vertices)
        vertex *= scale;
}

#ifdef KANGENGINE_USE_USD
namespace USDReader = Scene::USDReader;

// Combine primitive inertias in the link frame, including offset colliders.
InertialDesc primitiveInertia(const std::vector<CollisionGeomDesc>& shapes,
                              const std::vector<float>& densities,
                              const InertialDesc& authored,
                              const std::string& path) {
    using namespace Eigen;
    using Type = CollisionGeomDesc::Type;
    double mass = 0;
    Vector3d moment = Vector3d::Zero();
    Matrix3d tensor = Matrix3d::Zero();
    auto parallelAxis = [](const Vector3d& v) -> Matrix3d {
        return v.squaredNorm() * Matrix3d::Identity() - v * v.transpose();
    };
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto& g = shapes[i];
        if (g.type != Type::Box && g.type != Type::Sphere &&
            g.type != Type::Capsule)
            throw std::runtime_error(
                "USD mesh requires explicit mass and inertia: " + path);
        const double density = densities.at(i);
        const double r = g.size[0];
        double m;
        Vector3d diagonal;
        if (g.type == Type::Box) {
            const Vector3d half(r, g.size[1], g.size[2]);
            m = 8 * density * half.prod();
            diagonal = (Vector3d::Constant(half.squaredNorm()) -
                        half.cwiseProduct(half)) *
                       (m / 3);
        } else {
            // A sphere is a capsule with zero cylinder length.
            const double h = g.type == Type::Capsule ? g.size[1] : 0;
            const double caps = density * M_PI * r * r * r * 4 / 3;
            const double cylinder = density * M_PI * r * r * 2 * h;
            m = caps + cylinder;
            const double axial = (0.4 * caps + 0.5 * cylinder) * r * r;
            const double radial = cylinder * (r * r / 4 + h * h / 3) +
                                  caps * (0.4 * r * r + h * h + 0.75 * h * r);
            diagonal = Vector3d(radial, radial, axial);
        }
        const auto rot = g.quat.cast<double>().normalized().toRotationMatrix();
        const Vector3d pos = g.pos.cast<double>();
        tensor += rot * diagonal.asDiagonal() * rot.transpose() +
                  m * parallelAxis(pos);
        moment += m * pos;
        mass += m;
    }
    if (!(mass > 0) || !std::isfinite(mass))
        throw std::runtime_error("Expected positive USD mass: " + path);
    InertialDesc result = authored;
    const Vector3d center = moment / mass;
    if (result.mass == 0)
        result.mass = mass;
    if (!result.com.allFinite())
        result.com = center.cast<float>();
    if (result.diagInertia.isZero(0)) {
        tensor += mass * (parallelAxis(center - result.com.cast<double>()) -
                          parallelAxis(center));
        tensor *= result.mass / mass;
        pxr::GfMatrix3f inertia;
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col)
                inertia[row][col] = tensor(row, col);
        pxr::GfQuatf frame;
        const auto diag =
            pxr::UsdPhysicsMassProperties::GetMassSpaceInertia(inertia, frame);
        const auto v = frame.GetImaginary();
        result.quat = Quaternionf(frame.GetReal(), v[0], v[1], v[2]);
        result.diagInertia = Vector3f(diag[0], diag[1], diag[2]);
    }
    return result;
}

pxr::UsdShadeMaterial boundMaterial(const pxr::UsdPrim& prim) {
    pxr::UsdShadeMaterialBindingAPI binding(prim);
    return binding.ComputeBoundMaterial();
}

void assignMaterial(USDMeshInfo& info, const pxr::UsdShadeMaterial& material,
                    const std::string& usdPath, ImportDiagnostics& diagnostics,
                    std::unordered_set<std::string>& inspectedMaterials) {
    if (!material)
        return;
    info.materialPath = material.GetPath().GetString();
    const bool report = inspectedMaterials.insert(info.materialPath).second;
    auto warn = [&](const std::string& message) {
        if (report)
            diagnostics.warnings.push_back(message + ": " + info.materialPath);
    };
    const auto shader = material.ComputeSurfaceSource();
    if (!shader) {
        const auto mdl = material.ComputeSurfaceSource(pxr::TfToken("mdl"));
        pxr::TfToken identifier;
        if (mdl && mdl.GetSourceAssetSubIdentifier(&identifier, pxr::TfToken("mdl")) &&
            identifier == pxr::TfToken("OmniPBR")) {
            // Read direct OmniPBR inputs without evaluating an MDL network.
            pxr::GfVec3f color(0.2f);
            if (const auto value = mdl.GetInput(pxr::TfToken("diffuse_color_constant")))
                value.Get(&color);
            if (const auto value = mdl.GetInput(pxr::TfToken("diffuse_texture"))) {
                if (value.HasConnectedSource()) {
                    warn("Connected OmniPBR diffuse textures are unsupported");
                } else {
                    pxr::SdfAssetPath file;
                    value.Get(&file);
                    const auto path = USDReader::texturePath(file, usdPath);
                    if (!path.empty() && std::filesystem::exists(path)) {
                        info.diffuseTexturePath = path;
                        const auto colorSpace = value.GetAttr().GetColorSpace();
                        info.diffuseTextureSrgb = colorSpace != pxr::TfToken("raw");
                        // The map replaces the constant; diffuse_tint multiplies it.
                        color = pxr::GfVec3f(1.f);
                        if (const auto tint = mdl.GetInput(pxr::TfToken("diffuse_tint")))
                            tint.Get(&color);
                    } else if (!path.empty()) {
                        warn("USD texture file missing: " + path);
                    }
                }
            }
            info.baseColor = glm::vec4(color[0], color[1], color[2], 1.f);
            if (const auto value = mdl.GetInput(pxr::TfToken("metallic_constant")))
                value.Get(&info.metallic);
            if (const auto value = mdl.GetInput(pxr::TfToken("reflection_roughness_constant")))
                value.Get(&info.roughness);
            return;
        }
    }
    pxr::TfToken id;
    if (!shader || !shader.GetIdAttr().Get(&id) || id != pxr::TfToken("UsdPreviewSurface")) {
        warn("Unsupported USD surface (expected UsdPreviewSurface)");
        return;
    }

    const auto surface = USDReader::readPreviewSurface(shader, usdPath, warn);
    if (surface.useSpecularWorkflow)
        warn("USD specular workflow is unsupported; using metallic workflow");
    const auto& color = surface.diffuse;
    const auto& emission = surface.emissive;
    info.baseColor = {color[0], color[1], color[2], surface.opacity};
    info.emissiveColor = {emission[0], emission[1], emission[2]};
    info.metallic = surface.metallic;
    info.roughness = surface.roughness;
    info.opacityThreshold = surface.opacityThreshold;
    info.diffuseTexturePath = surface.diffuseMap.path;
    info.normalTexturePath = surface.normalMap.path;
    info.emissiveTexturePath = surface.emissiveMap.path;
    if (surface.opacityMap.channel != pxr::TfToken("a"))
        info.opacityTexturePath = surface.opacityMap.path;
    else
        info.useBaseColorAlpha = !surface.opacityMap.path.empty() &&
                                 surface.opacityMap.path == surface.diffuseMap.path;
    info.diffuseTextureSrgb = surface.diffuseMap.colorSpace != pxr::TfToken("raw");
    info.emissiveTextureSrgb = surface.emissiveMap.colorSpace != pxr::TfToken("raw");
    const auto ao = USDReader::readPreviewTexture(
        shader.GetInput(pxr::TfToken("occlusion")), usdPath, warn);
    if (!ao.path.empty()) {
        if ((ao.channel == pxr::TfToken("r") || ao.channel == pxr::TfToken("rgb")) &&
            ao.scale[0] == 1.f && ao.bias[0] == 0.f)
            info.aoTexturePath = ao.path;
        else
            warn("USD occlusion requires unscaled red");
    }
    if (surface.packedMetallicRoughness) {
        if (info.aoTexturePath == surface.roughnessMap.path) {
            info.ormTexturePath = surface.roughnessMap.path;
            info.aoTexturePath.clear();
        } else {
            info.metallicRoughnessTexturePath = surface.roughnessMap.path;
        }
    } else {
        info.metallicTexturePath = surface.metallicMap.path;
        info.roughnessTexturePath = surface.roughnessMap.path;
    }
}

void readLight(const pxr::UsdPrim& prim, float scale,
               const std::string& usdPath, pxr::UsdGeomXformCache& cache,
               USDImportResult& result) {
    USDLightInfo info;
    info.primPath = prim.GetPath().GetString();
    const pxr::UsdLuxRectLight rect(prim);
    const pxr::UsdLuxDomeLight dome(prim);
    if (!rect && !dome) {
        result.diagnostics.warnings.push_back("Unsupported USD light type: " +
                                              info.primPath);
        return;
    }
    pxr::SdfAssetPath texture;
    if (rect) {
        info.type = Scene::LightType::Rect;
        USDReader::readLight(rect, info.rect);
        rect.GetTextureFileAttr().Get(&texture);
    } else {
        info.type = Scene::LightType::Dome;
        USDReader::readLight(dome, info.dome);
        dome.GetTextureFileAttr().Get(&texture);
    }
    auto& texturePath = rect ? info.rect.texturePath : info.dome.texturePath;
    texturePath = USDReader::texturePath(texture, usdPath);
    if (!texturePath.empty())
        result.diagnostics.warnings.push_back(
            "USD light texture retained but not rendered: " + info.primPath);
    if (prim.HasAPI<pxr::UsdLuxShapingAPI>())
        result.diagnostics.warnings.push_back(
            "USD light shaping is not rendered: " + info.primPath);

    const auto matrix = cache.GetLocalToWorldTransform(prim);
    // USD uses row vectors; GLM uses column vectors. Uniform import scale
    // applies to the emitting rectangle as well as its translated position.
    for (int column = 0; column < 4; ++column)
        for (int row = 0; row < 4; ++row)
            info.worldTransform[column][row] =
                static_cast<float>(matrix[column][row]) *
                (row < 3 ? scale : 1.0f);
    const pxr::UsdGeomImageable imageable(prim);
    const auto purpose = imageable.ComputePurpose();
    info.visible =
        imageable.ComputeVisibility() != pxr::UsdGeomTokens->invisible &&
        (purpose == pxr::UsdGeomTokens->default_ ||
         purpose == pxr::UsdGeomTokens->render);
    result.lights.push_back(std::move(info));
}

void readCamera(const pxr::UsdPrim& prim, float scale,
                pxr::UsdGeomXformCache& cache, USDImportResult& result) {
    const pxr::UsdGeomCamera camera(prim);
    // Ignore empty editor-camera placeholders with no authored lens.
    if (!camera || !camera.GetFocalLengthAttr().HasAuthoredValueOpinion())
        return;
    pxr::TfToken projection;
    camera.GetProjectionAttr().Get(&projection);
    if (projection != pxr::UsdGeomTokens->perspective)
        return;
    USDCameraInfo info;
    pxr::GfVec2f clipping;
    if (!USDReader::readLens(camera, info.verticalFov, clipping)) {
        result.diagnostics.warnings.push_back(
            "Invalid USD camera lens/clipping: " + prim.GetPath().GetString());
        return;
    }

    const auto transform = cache.GetLocalToWorldTransform(prim);
    info.primPath = prim.GetPath().GetString();
    info.position =
        USDReader::transformPoint(transform, pxr::GfVec3f(0)) * scale;
    info.target =
        info.position +
        USDReader::transformNormal(transform, pxr::GfVec3f(0, 0, -1)) * scale;
    info.nearPlane = clipping[0] * scale;
    info.farPlane = clipping[1] * scale;
    camera.GetExposureAttr().Get(&info.exposure);
    camera.GetExposureTimeAttr().Get(&info.exposureTime);
    camera.GetExposureIsoAttr().Get(&info.exposureIso);
    camera.GetExposureFStopAttr().Get(&info.exposureFStop);
    camera.GetExposureResponsivityAttr().Get(&info.exposureResponsivity);
    info.linearExposureScale = camera.ComputeLinearExposureScale();
    if (!std::isfinite(info.linearExposureScale) ||
        info.linearExposureScale < 0)
        throw std::runtime_error("Invalid USD camera exposure: " +
                                 info.primPath);
    result.cameras.push_back(info);
}
#endif

} // namespace

USDImportResult USDLoader::parse(const std::string& usdPath, float scale) {
    return detail::readUsd(usdPath, scale, {});
}

USDImportResult detail::readUsd(const std::string& usdPath, float scale,
                                const LoadControl& control) {
    USDImportResult result;

#ifndef KANGENGINE_USE_USD
    (void)scale;
    throw std::runtime_error(
        "USD support not compiled. Rebuild with -DUSE_USD=ON");
#else
    if (!std::isfinite(scale) || scale <= 0)
        throw std::runtime_error("USD mesh scale must be finite and positive");
    if (!std::filesystem::exists(usdPath)) {
        throw std::runtime_error("USD file does not exist: " + usdPath);
    }

    // A worker must not borrow a live stage from an ambient stage cache.
    control.progress("opening");
    std::optional<pxr::UsdStageCacheContext> isolation;
    if (control.shouldCancel)
        isolation.emplace(pxr::UsdBlockStageCaches);
    pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(usdPath);
    control.check();
    if (!stage) {
        throw std::runtime_error("Failed to load USD scene: " + usdPath);
    }

    result.upAxis = pxr::UsdGeomGetStageUpAxis(stage) == pxr::UsdGeomTokens->z ? UpAxis::Z : UpAxis::Y;
    result.metersPerUnit = pxr::UsdGeomGetStageMetersPerUnit(stage);
    std::unordered_set<std::string> inspectedMaterials;
    pxr::UsdGeomXformCache cache;
    size_t visited = 0;
    for (const pxr::UsdPrim& prim : pxr::UsdPrimRange(stage->GetPseudoRoot(), pxr::UsdTraverseInstanceProxies())) {
        control.step("prims", visited++, 0);
        if (prim.HasAPI<pxr::UsdLuxLightAPI>()) {
            readLight(prim, scale, usdPath, cache, result);
            continue;
        }
        const pxr::UsdGeomImageable imageable(prim);
        if (imageable) {
            const auto purpose = imageable.ComputePurpose();
            if (imageable.ComputeVisibility() == pxr::UsdGeomTokens->invisible ||
                (purpose != pxr::UsdGeomTokens->default_ && purpose != pxr::UsdGeomTokens->render))
                continue;
        }
        if (prim.IsA<pxr::UsdGeomCamera>()) {
            readCamera(prim, scale, cache, result);
            continue;
        }
        if (!prim.IsA<pxr::UsdGeomMesh>())
            continue;

        // Read geometry once, even when a mesh uses several materials.
        const pxr::UsdGeomMesh mesh(prim);
        const USDReader::Mesh source(mesh);
        const auto transform = cache.GetLocalToWorldTransform(prim);
        const auto name = prim.GetName().GetString();
        bool doubleSided = false;
        mesh.GetDoubleSidedAttr().Get(&doubleSided);

        auto appendMesh = [&](const pxr::UsdPrim& owner,
                              const std::string& meshName,
                              const pxr::UsdShadeMaterial& material,
                              const USDReader::FaceGroup* faces) {
            control.check();
            auto triangles = source.triangulate(transform, faces, [&] {
                control.check();
            });
            if (triangles.indices.empty())
                return false;

            USDMeshInfo info;
            info.primPath = owner.GetPath().GetString();
            info.name = meshName;
            info.doubleSided = doubleSided;
            info.meshData = detail::deduplicate(triangles, control);
            control.check();
            Geometry::computeTangents(info.meshData);
            control.check();
            applyScale(info.meshData, scale);
            assignMaterial(info, material, usdPath, result.diagnostics,
                           inspectedMaterials);
            result.meshes.push_back(std::move(info));
            return true;
        };

        const auto warn = [&](const std::string& message) {
            result.diagnostics.warnings.push_back(message);
        };
        const auto groups = source.materialGroups(prim, warn);
        if (groups.empty()) {
            if (!appendMesh(prim, name, boundMaterial(prim), nullptr))
                warn("Skipped unsupported or empty USD mesh: " +
                     prim.GetPath().GetString());
        }
        for (const auto& group : groups) {
            const auto& owner = group.owner;
            const auto suffix = owner == prim ? "unbound" : owner.GetName().GetString();
            if (!appendMesh(owner, name + "_" + suffix, boundMaterial(owner), &group))
                warn("Skipped unsupported or empty USD subset: " +
                     owner.GetPath().GetString());
        }
    }

    control.progress("prims", visited, visited);
    result.diagnostics.printWarnings("USDLoader " + usdPath);

    return result;
#endif
}

std::vector<USDMeshInfo> USDLoader::loadMeshes(const std::string& usdPath,
                                               float scale) {
    return parse(usdPath, scale).meshes;
}

} // namespace Asset
} // namespace KE

namespace KE {
namespace Asset {
ArticulationDesc USDLoader::loadArticulation(const std::string& usdPath,
                                             const std::string& primPath,
                                             const std::string& order) {
    auto result = parseArticulation(usdPath, primPath, order);
    result.diagnostics.printWarnings("USDLoader " + usdPath);
    return std::move(result.articulation);
}

USDArticulationImportResult
USDLoader::parseArticulation(const std::string& usdPath,
                             const std::string& primPath,
                             const std::string& order) {
    return detail::readUsdArticulation(usdPath, primPath, order, {});
}

USDArticulationImportResult detail::readUsdArticulation(
    const std::string& usdPath, const std::string& primPath,
    const std::string& order, const LoadControl& control) {
    control.progress("opening");
#ifndef KANGENGINE_USE_USD
    throw std::runtime_error("USD support not compiled");
#else
    using namespace pxr;
    // 1. Open the selected robot subtree and validate units/order supported by
    // ArticulationDesc. No stage-wide unit or axis conversion is performed.
    if (order != "DFS")
        throw std::runtime_error(
            "USD articulation currently supports DFS order only");
    auto stage = UsdStage::Open(usdPath);
    control.progress("articulation");
    if (!stage)
        throw std::runtime_error("Cannot open USD articulation: " + usdPath);
    if (UsdGeomGetStageUpAxis(stage) != TfToken("Z") ||
        std::abs(UsdGeomGetStageMetersPerUnit(stage) - 1.0) > 1e-9 ||
        std::abs(UsdPhysicsGetStageKilogramsPerUnit(stage) - 1.0) > 1e-9)
        throw std::runtime_error("USD articulation currently requires Z-up and "
                                 "meter units with kilograms");
    auto root = primPath.empty() ? stage->GetDefaultPrim()
                                 : stage->GetPrimAtPath(SdfPath(primPath));
    if (!root)
        throw std::runtime_error("USD articulation root prim is missing");
    // Attribute readers provide defaults for omitted scalar/vector/rotation data.
    auto attr = [](const UsdPrim& p, const char* name) {
        return p.GetAttribute(TfToken(name));
    };
    auto scalar = [&](const UsdPrim& p, const char* name, float fallback) {
        float v = fallback;
        auto a = attr(p, name);
        if (a && a.HasAuthoredValueOpinion() && !a.Get(&v))
            throw std::runtime_error("Invalid USD numeric attribute: " +
                                     a.GetPath().GetString());
        return v;
    };
    auto vec = [&](const UsdPrim& p, const char* name) {
        GfVec3f v(0);
        auto a = attr(p, name);
        if (a)
            a.Get(&v);
        return Eigen::Vector3f(v[0], v[1], v[2]);
    };
    auto quat = [&](const UsdPrim& p, const char* name) {
        GfQuatf v(1);
        auto a = attr(p, name);
        if (a)
            a.Get(&v);
        return Eigen::Quaternionf(v.GetReal(), v.GetImaginary()[0],
                                  v.GetImaginary()[1], v.GetImaginary()[2])
            .normalized();
    };
    // 2. Collect rigid bodies, including bodies inside USD instances.
    UsdGeomXformCache cache;
    std::map<std::string, UsdPrim> bodies, inbound;
    std::map<std::string, std::vector<std::string>> children;
    for (auto p : UsdPrimRange(root, UsdTraverseInstanceProxies())) {
        control.check();
        if (p.HasAPI<UsdPhysicsRigidBodyAPI>())
            bodies[p.GetPath().GetString()] = p;
    }
    // 3. Build the body0 -> body1 joint graph. Each child must have one parent;
    // unsupported joint types and connections outside the selection are rejected.
    for (auto p : UsdPrimRange(root, UsdTraverseInstanceProxies())) {
        control.check();
        if (!p.IsA<UsdPhysicsJoint>())
            continue;
        auto type = p.GetTypeName().GetString();
        if (type != "PhysicsFixedJoint" && type != "PhysicsRevoluteJoint" &&
            type != "PhysicsPrismaticJoint" && type != "PhysicsJoint")
            throw std::runtime_error("Unsupported USD joint: " +
                                     p.GetPath().GetString());
        bool enabled = true;
        auto en = attr(p, "physics:jointEnabled");
        if (en)
            en.Get(&enabled);
        if (!enabled)
            throw std::runtime_error(
                "Disabled joints require explicit handling: " +
                p.GetPath().GetString());
        SdfPathVector b0, b1;
        p.GetRelationship(TfToken("physics:body0")).GetTargets(&b0);
        p.GetRelationship(TfToken("physics:body1")).GetTargets(&b1);
        if (b0.size() != 1 || b1.size() != 1 ||
            !bodies.count(b0[0].GetString()) ||
            !bodies.count(b1[0].GetString()))
            throw std::runtime_error(
                "Joint must connect two bodies inside selected USD prim: " +
                p.GetPath().GetString());
        auto child = b1[0].GetString();
        if (inbound.count(child))
            throw std::runtime_error(
                "USD closed chains/multiple inbound joints unsupported");
        inbound[child] = p;
        children[b0[0].GetString()].push_back(child);
    }
    // A free-base tree has exactly one body without an inbound joint.
    std::vector<std::string> roots;
    for (auto& [name, p] : bodies)
        if (!inbound.count(name))
            roots.push_back(name);
    if (roots.size() != 1)
        throw std::runtime_error(
            "Select exactly one connected free-base articulation");

    // 4. Traverse parent-first to assign common indices to the skeleton,
    // joint descriptors, inertials, and the geometry imported below.
    USDArticulationImportResult result;
    auto& out = result.articulation;
    out.assetDir = std::filesystem::path(usdPath).parent_path().string();
    out.traversalOrder = order;
    std::vector<std::string> names;
    std::vector<int> parents, counts;
    std::vector<Eigen::Vector3f> positions;
    std::vector<Eigen::Quaternionf> rotations;
    std::map<std::string, int> indices;
    std::map<int, std::vector<float>> densities;
    std::function<void(std::string, int)> visit = [&](std::string path,
                                                      int parent) {
        if (indices.count(path))
            throw std::runtime_error("USD joint cycle");
        // Validate each body before assigning its skeleton index.
        auto p = bodies.at(path);
        const auto transform = cache.GetLocalToWorldTransform(p);
        Eigen::Matrix3d basis;
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col)
                basis(row, col) = transform[row][col];
        if (!(basis * basis.transpose())
                 .isApprox(Eigen::Matrix3d::Identity(), 1e-5) ||
            basis.determinant() < 0)
            throw std::runtime_error(
                "Scaled or reflected USD rigid body transforms unsupported: " +
                path);
        int i = names.size();
        indices[path] = i;
        bool active = true, kinematic = false;
        UsdPhysicsRigidBodyAPI(p).GetRigidBodyEnabledAttr().Get(&active);
        UsdPhysicsRigidBodyAPI(p).GetKinematicEnabledAttr().Get(&kinematic);
        if (!active || kinematic)
            throw std::runtime_error(
                "USD articulation requires enabled dynamic bodies: " + path);
        std::string name = p.GetName().GetString();
        if (const auto original = attr(p, "KE:originalName"))
            original.Get(&name);
        if (std::find(names.begin(), names.end(), name) != names.end())
            throw std::runtime_error("Duplicate USD body names");
        names.push_back(name);
        parents.push_back(parent);
        Eigen::Vector3f pos = Eigen::Vector3f::Zero();
        Eigen::Quaternionf rot = Eigen::Quaternionf::Identity();
        int n = 0;
        // Derive the zero-position child body pose from the two local joint
        // frames. The root stays at identity; its world pose is caller-owned.
        if (parent >= 0) {
            auto j = inbound.at(path);
            // Multiple angular descriptors on one child form a PhysX spherical
            // joint.
            const bool d6 = j.GetTypeName() == TfToken("PhysicsJoint");
            for (int axis = 0; axis < (d6 ? 3 : 1); ++axis) {
                auto edge = USDReader::readJoint(j, d6 ? axis : -1);
                edge.validateAndNormalize(j.GetPath().GetString());
                rot = edge.relativeRotation();
                pos = edge.relativeTranslation();
                if (edge.joint.type != JointDesc::Type::Fixed) {
                    out.joints[i].push_back(edge.childJoint());
                    ++n;
                }
            }
        }
        positions.push_back(pos);
        rotations.push_back(rot);
        counts.push_back(n);
        // Import explicit mass, COM and principal inertia in the body frame.
        InertialDesc mass;
        mass.mass = scalar(p, "physics:mass", 0);
        mass.com = vec(p, "physics:centerOfMass");
        mass.quat = quat(p, "physics:principalAxes");
        mass.diagInertia = vec(p, "physics:diagonalInertia");
        // USD sentinel values request geometry-based mass computation. Empty
        // auxiliary links have no geometry from which to derive a COM/frame.
        bool hasCollider = false;
        for (auto descendant : UsdPrimRange(p, UsdTraverseInstanceProxies())) {
            control.check();
            auto owner = descendant;
            while (owner && !owner.HasAPI<UsdPhysicsRigidBodyAPI>())
                owner = owner.GetParent();
            if (owner == p && descendant.HasAPI<UsdPhysicsCollisionAPI>()) {
                bool enabled = true;
                UsdPhysicsCollisionAPI(descendant)
                    .GetCollisionEnabledAttr()
                    .Get(&enabled);
                hasCollider |= enabled;
            }
        }
        if (!mass.com.allFinite() && !hasCollider) {
            mass.com.setZero();
            result.diagnostics.warnings.push_back(
                "USD collider-free body uses origin COM: " + path);
        }
        if (hasCollider && (mass.mass == 0 || mass.diagInertia.isZero(0) ||
                            !mass.com.allFinite())) {
            densities[i] = {};
        }
        out.inertials[i] = mass;
        for (auto child : children[path])
            visit(child, i);
    };
    // Finish the skeleton only after every collected body has been reached.
    visit(roots[0], -1);
    if (indices.size() != bodies.size())
        throw std::runtime_error("Disconnected USD bodies");
    out.skeletonTree = std::make_shared<Animation::SkeletonTree>(
        names, parents, positions, rotations, counts);
    auto validateInertia = [](InertialDesc& mass, const std::string& path) {
        if (mass.quat.squaredNorm() < 1e-12f &&
            mass.diagInertia.isApprox(
                Eigen::Vector3f::Constant(mass.diagInertia.x()))) {
            mass.quat.setIdentity();
        }
        if (!mass.quat.coeffs().allFinite() || mass.quat.squaredNorm() < 1e-12f)
            throw std::runtime_error(
                "USD automatic principal-axis computation is unsupported: " +
                path);
        if (!std::isfinite(mass.mass) || !mass.diagInertia.allFinite() ||
            !mass.com.allFinite() || mass.mass <= 0 ||
            mass.diagInertia.minCoeff() <= 0)
            throw std::runtime_error(
                "Expected positive USD mass and inertia: " + path);
    };
    std::map<std::string, std::shared_ptr<Material>> visualMaterials;
    std::unordered_set<std::string> inspectedMaterials;
    // 5. Attach mesh geometry to its nearest rigid-body ancestor. Geometry
    // outside a body is skipped; unsupported colliders fail explicitly.
    for (auto p : UsdPrimRange(root, UsdTraverseInstanceProxies())) {
        control.check();
        auto owner = p;
        while (owner && !owner.HasAPI<UsdPhysicsRigidBodyAPI>())
            owner = owner.GetParent();
        if (!owner)
            continue;
        bool collision = false;
        if (p.HasAPI<UsdPhysicsCollisionAPI>())
            UsdPhysicsCollisionAPI(p).GetCollisionEnabledAttr().Get(&collision);
        if (!p.IsA<UsdGeomMesh>()) {
            if (p.GetTypeName() == TfToken("Cube") ||
                p.GetTypeName() == TfToken("Sphere") ||
                p.GetTypeName() == TfToken("Capsule")) {
                const int i = indices.at(owner.GetPath().GetString());
                if (!collision && (p.HasAPI<UsdPhysicsCollisionAPI>() ||
                                   UsdGeomImageable(p).ComputeVisibility() ==
                                       UsdGeomTokens->invisible))
                    continue;
                const auto shape =
                    USDReader::readCollider(p, p == owner, owner);
                if (collision) {
                    out.collisionGeoms[i].push_back(shape);
                    if (densities.count(i)) {
                        float density = scalar(p, "physics:density", 0);
                        if (!density)
                            density = scalar(owner, "physics:density", 0);
                        if (density < 0 || !std::isfinite(density))
                            throw std::runtime_error("Invalid USD density: " +
                                                     p.GetPath().GetString());
                        densities[i].push_back(density ? density : 1000.f);
                    }
                } else {
                    VisualGeomDesc visual;
                    visual.bodyIndex = i;
                    visual.bodyName = names[i];
                    visual.pos = shape.pos;
                    visual.quat = shape.quat;
                    const auto& s = shape.size;
                    using Type = CollisionGeomDesc::Type;
                    visual.meshData = std::make_shared<Scene::MeshData>(
                        shape.type == Type::Box
                            ? Geometry::createBox(2 * s[0], 2 * s[1], 2 * s[2])
                        : shape.type == Type::Sphere
                            ? Geometry::createSphere(s[0], 24, 12)
                            : Geometry::createCapsule(s[0], 2 * s[1],
                                                      UpAxis::Z));
                    out.visualGeoms.push_back(std::move(visual));
                }
                continue;
            }
            if (collision)
                throw std::runtime_error(
                    "USD articulation collider type unsupported: " +
                    p.GetPath().GetString());
            if (p.IsA<UsdGeomGprim>())
                result.diagnostics.warnings.push_back(
                    "Unsupported USD visual geometry: " +
                    p.GetPath().GetString());
            continue;
        }
        int i = indices.at(owner.GetPath().GetString());
        // Undo the body pose before computing body-local tangents.
        const USDReader::Mesh geometry{UsdGeomMesh(p)};
        auto mesh = deduplicateMeshData(
            geometry.triangulate(cache.GetLocalToWorldTransform(p)));
        auto inv = cache.GetLocalToWorldTransform(owner).GetInverse();
        auto normal = inv.GetInverse().GetTranspose();
        for (auto& v : mesh.vertices) {
            auto w = inv.Transform(GfVec3d(v.x, v.y, v.z));
            v = glm::vec3(w[0], w[1], w[2]);
        }
        for (auto& n : mesh.normals) {
            auto w = normal.TransformDir(GfVec3d(n.x, n.y, n.z));
            n = glm::normalize(glm::vec3(w[0], w[1], w[2]));
        }
        if (mesh.vertices.empty() || mesh.indices.empty())
            throw std::runtime_error("Empty USD articulation mesh: " +
                                     p.GetPath().GetString());
        // Normal maps need tangent frames in the same body-local space.
        Geometry::computeTangents(mesh);
        // The same body-local mesh can serve collision and visualization.
        // Only authored convexHull colliders are accepted; no decomposition is done.
        auto data = std::make_shared<Scene::MeshData>(std::move(mesh));
        if (collision) {
            TfToken approximation;
            attr(p, "physics:approximation").Get(&approximation);
            if (approximation != TfToken("convexHull"))
                throw std::runtime_error("USD articulation requires explicit "
                                         "convexHull mesh collision");
            CollisionGeomDesc d;
            d.name = p.GetName().GetString();
            d.type = CollisionGeomDesc::Type::ConvexMesh;
            d.meshData = data;
            d.margin = scalar(p, "physxCollision:contactOffset", -1);
            out.collisionGeoms[i].push_back(d);
        }
        // Visual geometry follows USD visibility independently of collision.
        if (UsdGeomImageable(p).ComputeVisibility() !=
            UsdGeomTokens->invisible) {
            VisualGeomDesc d;
            d.bodyName = names[i];
            d.bodyIndex = i;
            d.meshData = data;
            if (const auto material = boundMaterial(p)) {
                const auto materialPath = material.GetPath().GetString();
                auto& source = visualMaterials[materialPath];
                if (!source) {
                    USDMeshInfo info;
                    assignMaterial(info, material, usdPath, result.diagnostics,
                                   inspectedMaterials);
                    auto pbr = std::make_shared<PBRMaterial>();
                    pbr->baseColor = info.baseColor;
                    pbr->metallic = info.metallic;
                    pbr->roughness = info.roughness;
                    pbr->emissiveColor = info.emissiveColor;
                    pbr->emissiveStrength = 1.f;
                    for (const auto& entry : {
                             std::make_pair("base_color_texture", info.diffuseTexturePath),
                             std::make_pair("normal_texture", info.normalTexturePath),
                             std::make_pair("ao_texture", info.aoTexturePath),
                             std::make_pair("orm_texture", info.ormTexturePath),
                             std::make_pair("metallic_roughness_texture", info.metallicRoughnessTexturePath),
                             std::make_pair("metallic_texture", info.metallicTexturePath),
                             std::make_pair("roughness_texture", info.roughnessTexturePath),
                             std::make_pair("emissive_texture", info.emissiveTexturePath)}) {
                        if (!entry.second.empty())
                            pbr->texturePaths[entry.first] = entry.second;
                    }
                    pbr->textureSrgb = {
                        {"base_color_texture", info.diffuseTextureSrgb},
                        {"emissive_texture", info.emissiveTextureSrgb},
                    };
                    source = std::move(pbr);
                }
                d.material = source;
                d.rgba = Eigen::Vector4f::Ones();
            }
            out.visualGeoms.push_back(d);
        }
    }
    for (const auto& [i, values] : densities)
        out.inertials[i] = primitiveInertia(out.collisionGeoms.at(i), values,
                                            out.inertials.at(i), names[i]);
    for (auto& [i, mass] : out.inertials)
        validateInertia(mass, names[i]);
    // 6. Report the settings left to the caller instead of silently implying
    // that the imported descriptor reproduces every USD simulation property.
    result.diagnostics.warnings.push_back(
        "USD articulation: root pose, initial joint state, drive targets, "
        "damping, solver settings and self-collision are supplied by the "
        "caller. Mesh physics material bindings, rest offsets, collision "
        "filtering, opacity maps/cutout and per-face materials are not "
        "imported.");
    return result;
#endif
}
} // namespace Asset
} // namespace KE
