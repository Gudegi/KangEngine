// Editable rigid bodies and their body-local UsdPhysics colliders.
#ifdef KANGENGINE_USE_USD
#include "usd_scene_data.hpp"
#include "usd_physics_reader.hpp"
#include "asset/rigid_desc.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/io/scene_validation.hpp"
#include <pxr/usd/usdGeom/cube.h>
#include <pxr/usd/usdGeom/capsule.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdGeom/sphere.h>
#include <pxr/usd/usdPhysics/collisionAPI.h>
#include <pxr/usd/usdPhysics/massAPI.h>
#include <pxr/usd/usdPhysics/materialAPI.h>
#include <pxr/usd/usdPhysics/metrics.h>
#include <pxr/usd/usdPhysics/rigidBodyAPI.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>

namespace KE::Scene {
using namespace pxr;
namespace {
using USDSceneIO::reject;
using USDSceneIO::value;

const TfToken physicsPurpose("physics");
const TfToken bodyName("KE:rigidName");
const TfToken colliderName("KE:colliderName");
using Shape = Asset::CollisionGeomDesc;

GfVec3f vec(const Eigen::Vector3f& v) { return {v.x(), v.y(), v.z()}; }
GfQuatf quat(const Eigen::Quaternionf& q) {
    return GfQuatf(q.w(), q.x(), q.y(), q.z());
}

void readMaterial(const UsdPrim& prim, Shape& shape) {
    const auto bound =
        UsdShadeMaterialBindingAPI(prim).ComputeBoundMaterial(physicsPurpose);
    if (!bound)
        return;
    const UsdPhysicsMaterialAPI api(bound.GetPrim());
    if (!api)
        return;
    const auto material = bound.GetPrim();
    for (const auto& attr : material.GetAuthoredAttributes())
        if (attr.GetNumTimeSamples() || attr == api.GetDensityAttr())
            reject(material, "unsupported time samples or material density");
    auto& m = shape.physicsMaterial;
    m.staticFriction = value(api.GetStaticFrictionAttr(), 0.f);
    m.dynamicFriction = value(api.GetDynamicFrictionAttr(), 0.f);
    m.restitution = value(api.GetRestitutionAttr(), 0.f);
    const auto path = material.GetPath().GetString();
    m.frictionCombineMode = SceneValidation::combineMode(
        value(material.GetAttribute(TfToken("KE:frictionCombine")),
              std::string("min")),
        path);
    m.restitutionCombineMode = SceneValidation::combineMode(
        value(material.GetAttribute(TfToken("KE:restitutionCombine")),
              std::string("average")),
        path);
    shape.friction = m.dynamicFriction;
}

} // namespace

namespace USDReader {
using USDSceneIO::reject;
using USDSceneIO::value;

Asset::CollisionGeomDesc readCollider(const UsdPrim& prim, bool onBody,
                                      const UsdPrim& owner) {
    if (!prim.IsActive() ||
        !value(UsdPhysicsCollisionAPI(prim).GetCollisionEnabledAttr(), true))
        reject(prim, "disabled collision is unsupported");
    Shape shape;
    shape.name =
        value(prim.GetAttribute(colliderName), prim.GetName().GetString());
    Eigen::Vector3f scale = Eigen::Vector3f::Ones();
    if (!onBody) {
        for (const auto& schema : prim.GetAppliedSchemas())
            if (schema != TfToken("PhysicsCollisionAPI") &&
                !(owner && (schema == TfToken("PhysicsMeshCollisionAPI") ||
                            schema == TfToken("PhysicsMassAPI"))) &&
                schema != TfToken("MaterialBindingAPI"))
                reject(prim,
                       "unsupported collider schema " + schema.GetString());
        for (const auto& attr : prim.GetAuthoredAttributes())
            if (attr.GetNumTimeSamples())
                reject(prim, "animated collider");
        for (const auto& child : prim.GetAllChildren())
            if (!child.IsA<UsdShadeMaterial>())
                reject(child, "unsupported child of collider");

        // USD transforms use row vectors. Remove scale before extracting the
        // local orientation, keeping the box dimensions in the body frame.
        GfMatrix4d local;
        bool reset = false;
        if (owner)
            local = UsdGeomXformCache().ComputeRelativeTransform(prim, owner,
                                                                 &reset);
        else if (!UsdGeomXformable(prim).GetLocalTransformation(&local, &reset))
            reject(prim, "invalid collider transform");
        if (reset)
            reject(prim, "invalid collider transform");
        Eigen::Matrix3f rotation;
        for (int i = 0; i < 3; ++i) {
            shape.pos[i] = local[3][i];
            for (int j = 0; j < 3; ++j)
                rotation(j, i) = local[i][j];
            scale[i] = rotation.col(i).norm();
            if (!(scale[i] > 0))
                reject(prim, "invalid collider scale");
            rotation.col(i) /= scale[i];
        }
        if (!rotation.isUnitary(1e-5f) || rotation.determinant() < 0)
            reject(prim, "sheared or reflected collider");
        shape.quat = Eigen::Quaternionf(rotation);
    }
    if (const UsdGeomCube box(prim); box) {
        shape.type = Shape::Type::Box;
        const double half = value(box.GetSizeAttr(), 2.) * 0.5;
        for (int i = 0; i < 3; ++i)
            shape.size[i] = half * scale[i];
    } else if (const UsdGeomSphere sphere(prim); sphere) {
        if (!scale.isConstant(scale[0], 1e-5f))
            reject(prim, "non-uniform sphere scale");
        shape.type = Shape::Type::Sphere;
        shape.size[0] = value(sphere.GetRadiusAttr(), 1.) * scale[0];
    } else {
        const UsdGeomCapsule capsule(prim);
        if (!capsule || !scale.isConstant(scale[0], 1e-5f))
            reject(prim, "expected a box, sphere or uniformly scaled capsule");
        shape.type = Shape::Type::Capsule;
        shape.size[0] = value(capsule.GetRadiusAttr(), 0.5) * scale[0];
        shape.size[1] = value(capsule.GetHeightAttr(), 1.) * scale[0] * 0.5;
        const auto axis = value(capsule.GetAxisAttr(), TfToken("Z"));
        if (axis == TfToken("X"))
            shape.quat =
                shape.quat *
                Eigen::AngleAxisf(float(M_PI_2), Eigen::Vector3f::UnitY());
        else if (axis == TfToken("Y"))
            shape.quat =
                shape.quat *
                Eigen::AngleAxisf(-float(M_PI_2), Eigen::Vector3f::UnitX());
        else if (axis != TfToken("Z"))
            reject(prim, "invalid capsule axis");
    }
    const int dimensions = shape.type == Shape::Type::Box       ? 3
                           : shape.type == Shape::Type::Capsule ? 2
                                                                : 1;
    for (int i = 0; i < dimensions; ++i)
        if (!(shape.size[i] > 0) || !std::isfinite(shape.size[i]))
            reject(prim, "invalid primitive dimensions");
    if (!owner || prim.HasAPI<UsdPhysicsCollisionAPI>())
        readMaterial(prim, shape);
    return shape;
}

} // namespace USDReader

namespace USDSceneIO {
namespace {
void writeCollider(const Shape& shape, const UsdStageWeakPtr& stage,
                   const SdfPath& path) {
    const bool box = shape.type == Shape::Type::Box;
    UsdPrim prim;
    if (box) {
        const auto cube = UsdGeomCube::Define(stage, path);
        cube.CreateSizeAttr().Set(2.);
        prim = cube.GetPrim();
    } else if (shape.type == Shape::Type::Capsule) {
        const auto capsule = UsdGeomCapsule::Define(stage, path);
        capsule.CreateAxisAttr().Set(TfToken("Z"));
        capsule.CreateRadiusAttr().Set(double(shape.size[0]));
        capsule.CreateHeightAttr().Set(2. * shape.size[1]);
        prim = capsule.GetPrim();
    } else {
        const auto sphere = UsdGeomSphere::Define(stage, path);
        sphere.CreateRadiusAttr().Set(double(shape.size[0]));
        prim = sphere.GetPrim();
    }
    custom(prim, "KE:colliderName", SdfValueTypeNames->String, shape.name);
    UsdPhysicsCollisionAPI::Apply(prim);
    UsdGeomXformable xform(prim);
    xform.CreateVisibilityAttr().Set(UsdGeomTokens->invisible);
    xform.AddTranslateOp().Set(GfVec3d(vec(shape.pos)));
    xform.AddOrientOp(UsdGeomXformOp::PrecisionFloat).Set(quat(shape.quat));
    if (box)
        xform.AddScaleOp().Set(
            GfVec3f(shape.size[0], shape.size[1], shape.size[2]));

    const auto material =
        UsdShadeMaterial::Define(stage, path.AppendChild(TfToken("Material")));
    const auto api = UsdPhysicsMaterialAPI::Apply(material.GetPrim());
    const auto& m = shape.physicsMaterial;
    api.CreateStaticFrictionAttr().Set(m.staticFriction);
    api.CreateDynamicFrictionAttr().Set(m.dynamicFriction);
    api.CreateRestitutionAttr().Set(m.restitution);
    custom(material.GetPrim(), "KE:frictionCombine", SdfValueTypeNames->String,
           std::string(SceneValidation::combineName(m.frictionCombineMode)));
    custom(material.GetPrim(), "KE:restitutionCombine",
           SdfValueTypeNames->String,
           std::string(SceneValidation::combineName(m.restitutionCombineMode)));
    if (!UsdShadeMaterialBindingAPI::Apply(prim).Bind(
            material, UsdShadeTokens->weakerThanDescendants, physicsPurpose))
        reject(prim, "cannot bind physics material");
}

} // namespace

void readRigidBody(const UsdPrim& source, Prim& target) {
    const UsdPhysicsRigidBodyAPI rigid(source);
    const bool colliderOnBody = source.HasAPI<UsdPhysicsCollisionAPI>();
    const UsdPhysicsMassAPI mass(source);
    if (!rigid && !colliderOnBody && !mass && !source.HasAttribute(bodyName))
        return;
    if (UsdPhysicsGetStageKilogramsPerUnit(source.GetStage()) != 1.)
        reject(source, "expected kilogramsPerUnit = 1");
    if (rigid && (!value(rigid.GetRigidBodyEnabledAttr(), true) ||
                  value(rigid.GetKinematicEnabledAttr(), false) ||
                  value(rigid.GetStartsAsleepAttr(), false)))
        reject(source, "unsupported rigid body state");

    Asset::RigidDesc body;
    body.name = value(source.GetAttribute(bodyName), target.getName());
    if (mass) {
        if (!rigid || mass.GetDensityAttr().HasAuthoredValueOpinion())
            reject(source, "expected explicit dynamic mass and inertia");
        auto& inertia = body.inertial.emplace();
        inertia.mass = value(mass.GetMassAttr(), 0.f);
        const auto diagonal = value(mass.GetDiagonalInertiaAttr(), GfVec3f(0));
        inertia.diagInertia = {diagonal[0], diagonal[1], diagonal[2]};
        if (mass.GetCenterOfMassAttr().HasAuthoredValueOpinion()) {
            const auto com = value(mass.GetCenterOfMassAttr(), GfVec3f(0));
            inertia.com = {com[0], com[1], com[2]};
        }
        if (mass.GetPrincipalAxesAttr().HasAuthoredValueOpinion()) {
            const auto q = value(mass.GetPrincipalAxesAttr(), GfQuatf(1.f));
            const auto v = q.GetImaginary();
            inertia.quat = Eigen::Quaternionf(q.GetReal(), v[0], v[1], v[2]);
        }
    }
    if (colliderOnBody)
        body.collisionGeoms.push_back(USDReader::readCollider(source, true));
    for (const auto& child : source.GetAllChildren())
        if (child.HasAPI<UsdPhysicsCollisionAPI>())
            body.collisionGeoms.push_back(
                USDReader::readCollider(child, false));
    target.setRigidBody(body, bool(rigid));
    if (rigid)
        target.getRigidBodyComponent()->setInitialVelocity(
            vector(value(rigid.GetVelocityAttr(), GfVec3f(0))),
            glm::radians(
                vector(value(rigid.GetAngularVelocityAttr(), GfVec3f(0)))));
    target.computeRigidBodyPose();
}

void writeRigidBody(const Prim& source, const UsdPrim& target) {
    const auto& body = *source.getRigidBody();
    custom(target, "KE:rigidName", SdfValueTypeNames->String, body.name);
    if (source.isDynamicRigidBody()) {
        const auto api = UsdPhysicsRigidBodyAPI::Apply(target);
        const auto component = source.getRigidBodyComponent();
        if (component->linearVelocity() != glm::vec3(0))
            api.CreateVelocityAttr().Set(vector(component->linearVelocity()));
        if (component->angularVelocity() != glm::vec3(0)) {
            const auto degrees = glm::degrees(component->angularVelocity());
            if (glm::any(glm::isinf(degrees)))
                reject(target, "angular velocity exceeds USD float range");
            api.CreateAngularVelocityAttr().Set(vector(degrees));
        }
    }
    if (body.inertial) {
        const auto& inertia = *body.inertial;
        const auto api = UsdPhysicsMassAPI::Apply(target);
        api.CreateMassAttr().Set(inertia.mass);
        api.CreateCenterOfMassAttr().Set(vec(inertia.com));
        api.CreateDiagonalInertiaAttr().Set(vec(inertia.diagInertia));
        api.CreatePrincipalAxesAttr().Set(quat(inertia.quat));
    }
    int index = 0;
    for (const auto& shape : body.collisionGeoms) {
        TfToken name;
        do {
            name = TfToken("Collider_" + std::to_string(index++));
        } while (target.GetChild(name));
        writeCollider(shape, target.GetStage(),
                      target.GetPath().AppendChild(name));
    }
}

} // namespace USDSceneIO
} // namespace KE::Scene
#endif
