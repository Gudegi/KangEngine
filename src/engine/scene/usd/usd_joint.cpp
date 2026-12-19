// Exchange free-base joint trees without flattening their local frames.
#ifdef KANGENGINE_USE_USD
#include "usd_physics_reader.hpp"
#include "usd_scene_data.hpp"
#include <pxr/base/tf/stringUtils.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdPhysics/articulationRootAPI.h>
#include <pxr/usd/usdPhysics/driveAPI.h>
#include <pxr/usd/usdPhysics/fixedJoint.h>
#include <pxr/usd/usdPhysics/prismaticJoint.h>
#include <pxr/usd/usdPhysics/revoluteJoint.h>
#include <pxr/usd/usdPhysics/rigidBodyAPI.h>

namespace KE::Scene {
namespace {
using namespace pxr;
using JointType = Asset::JointDesc::Type;
constexpr float radiansPerDegree = 0.017453292519943295f;
const TfToken originalName("KE:originalName");

Eigen::Vector3f position(const GfVec3f& v) { return {v[0], v[1], v[2]}; }
Eigen::Quaternionf rotation(const GfQuatf& q) {
    const auto& v = q.GetImaginary();
    return {q.GetReal(), v[0], v[1], v[2]};
}

void checkUnits(const UsdPrim& root) {
    const auto stage = root.GetStage();
    if (UsdGeomGetStageUpAxis(stage) != UsdGeomTokens->z ||
        UsdGeomGetStageMetersPerUnit(stage) != 1.)
        USDSceneIO::reject(root, "articulations require Z-up meters");
}
} // namespace

namespace USDReader {
using namespace pxr;
using USDSceneIO::value;

ArticulationJoint readJoint(const UsdPrim& prim) {
    const UsdPhysicsJoint api(prim);
    ArticulationJoint edge;
    auto& joint = edge.joint;
    joint.name =
        value(prim.GetAttribute(originalName), prim.GetName().GetString());
    edge.pos0 = position(value(api.GetLocalPos0Attr(), GfVec3f(0)));
    edge.pos1 = position(value(api.GetLocalPos1Attr(), GfVec3f(0)));
    edge.rot0 = rotation(value(api.GetLocalRot0Attr(), GfQuatf(1)));
    edge.rot1 = rotation(value(api.GetLocalRot1Attr(), GfQuatf(1)));
    if (prim.IsA<UsdPhysicsFixedJoint>()) {
        joint.type = JointType::Fixed;
        return edge;
    }
    const bool angular = prim.IsA<UsdPhysicsRevoluteJoint>();
    const auto path = prim.GetPath().GetString();
    if (!angular && !prim.IsA<UsdPhysicsPrismaticJoint>())
        throw std::runtime_error("Unsupported USD joint: " + path);
    joint.type = angular ? JointType::Revolute : JointType::Prismatic;
    const auto axis =
        value(prim.GetAttribute(TfToken("physics:axis")), TfToken("X"));
    if (axis != TfToken("X") && axis != TfToken("Y") && axis != TfToken("Z"))
        throw std::runtime_error("Invalid USD joint axis: " + path);
    edge.axis = axis == TfToken("X") ? 0 : axis == TfToken("Y") ? 1 : 2;

    // USD uses degrees for angular limits and velocity. Never scale a
    // missing limit sentinel or serialize infinity into a scene file.
    const float scale = angular ? radiansPerDegree : 1.f;
    auto scalar = [&](const std::string& name, float fallback,
                      float factor = 1.f) {
        const auto attr = prim.GetAttribute(TfToken(name));
        if (!attr || !attr.HasAuthoredValueOpinion())
            return fallback;
        const float v = value(attr, fallback);
        if (std::isinf(v) && std::copysign(FLT_MAX, v) == fallback)
            return fallback;
        if (!std::isfinite(v))
            throw std::runtime_error("Invalid USD joint value: " +
                                     attr.GetPath().GetString());
        return v * factor;
    };
    const std::string state =
        angular ? "state:angular:physics:" : "state:linear:physics:";
    edge.position = scalar(state + "position", 0, scale);
    edge.velocity = scalar(state + "velocity", 0, scale);
    joint.loLimit = scalar("physics:lowerLimit", -FLT_MAX, scale);
    joint.hiLimit = scalar("physics:upperLimit", FLT_MAX, scale);
    const std::string prefix =
        angular ? "drive:angular:physics:" : "drive:linear:physics:";
    if (value(prim.GetAttribute(TfToken(prefix + "type")), TfToken("force")) !=
        TfToken("force"))
        throw std::runtime_error("USD acceleration drives are not supported: " +
                                 path);
    if (scalar("physxJoint:jointFriction", 0) != 0)
        throw std::runtime_error("USD joint friction is unsupported: " + path);
    joint.kp = scalar(prefix + "stiffness", 0);
    joint.kd = scalar(prefix + "damping", 0);
    joint.effortLimit = scalar(prefix + "maxForce", FLT_MAX);
    joint.armature = scalar("physxJoint:armature", 0);
    joint.velocityLimit = scalar("physxJoint:maxJointVelocity", FLT_MAX, scale);
    return edge;
}
} // namespace USDReader

namespace USDSceneIO {
using namespace pxr;

void readArticulation(const UsdPrim& source, Prim& target) {
    checkUnits(source);
    std::vector<ArticulationJoint> joints;
    for (const auto& prim : source.GetAllChildren()) {
        const UsdPhysicsJoint api(prim);
        if (!api)
            continue;
        if (!prim.IsActive() || !prim.GetAllChildrenNames().empty() ||
            !value(api.GetJointEnabledAttr(), true) ||
            value(api.GetExcludeFromArticulationAttr(), false) ||
            value(api.GetCollisionEnabledAttr(), false))
            reject(prim,
                   "expected an enabled articulation joint without children");
        for (const auto& attr : prim.GetAuthoredAttributes()) {
            const auto& name = attr.GetName().GetString();
            if (attr.GetNumTimeSamples() || name == "physics:breakForce" ||
                name == "physics:breakTorque" ||
                TfStringEndsWith(name, ":targetPosition") ||
                TfStringEndsWith(name, ":targetVelocity"))
                reject(prim, "unsupported joint attribute " + name);
        }
        auto endpoint = [&](const UsdRelationship& rel) {
            SdfPathVector paths;
            if (!rel.GetTargets(&paths) || paths.size() != 1 ||
                paths[0].GetParentPath() != source.GetPath())
                reject(prim, "expected one sibling body per endpoint");
            const auto body = source.GetStage()->GetPrimAtPath(paths[0]);
            if (!body || !body.HasAPI<UsdPhysicsRigidBodyAPI>())
                reject(prim, "missing rigid link " + paths[0].GetString());
            return value(body.GetAttribute(originalName),
                         body.GetName().GetString());
        };
        auto edge = USDReader::readJoint(prim);
        edge.parent = endpoint(api.GetBody0Rel());
        edge.child = endpoint(api.GetBody1Rel());
        joints.push_back(std::move(edge));
    }
    ArticulationComponent::setJointTree(target, std::move(joints));
}

void writeArticulation(const ArticulationComponent& source,
                       const UsdPrim& target) {
    checkUnits(target);
    UsdPhysicsArticulationRootAPI::Apply(target);
    const auto stage = target.GetStage();
    std::map<std::string, SdfPath> bodies;
    for (const auto& child : target.GetAllChildren())
        if (child.HasAPI<UsdPhysicsRigidBodyAPI>())
            bodies.emplace(value(child.GetAttribute(originalName),
                                 child.GetName().GetString()),
                           child.GetPath());

    for (const auto& edge : source.joints()) {
        const auto& joint = edge.joint;
        auto name = TfMakeValidIdentifier(joint.name);
        for (int i = 0; target.GetChild(TfToken(name)); ++i)
            name = "Joint_" + std::to_string(i);
        const auto path = target.GetPath().AppendChild(TfToken(name));
        const bool angular = joint.type == JointType::Revolute;
        const bool fixed = joint.type == JointType::Fixed;
        const auto prim =
            fixed     ? UsdPhysicsFixedJoint::Define(stage, path).GetPrim()
            : angular ? UsdPhysicsRevoluteJoint::Define(stage, path).GetPrim()
                      : UsdPhysicsPrismaticJoint::Define(stage, path).GetPrim();
        if (name != joint.name)
            custom(prim, "KE:originalName", SdfValueTypeNames->String,
                   joint.name);
        const UsdPhysicsJoint api(prim);
        api.CreateBody0Rel().SetTargets({bodies.at(edge.parent)});
        api.CreateBody1Rel().SetTargets({bodies.at(edge.child)});
        api.CreateLocalPos0Attr().Set(GfVec3f(edge.pos0.data()));
        api.CreateLocalPos1Attr().Set(GfVec3f(edge.pos1.data()));
        api.CreateLocalRot0Attr().Set(
            GfQuatf(edge.rot0.w(), GfVec3f(edge.rot0.coeffs().data())));
        api.CreateLocalRot1Attr().Set(
            GfQuatf(edge.rot1.w(), GfVec3f(edge.rot1.coeffs().data())));
        if (fixed)
            continue;

        const float scale = angular ? radiansPerDegree : 1.f;
        const auto external = [&](float v) {
            if (!std::isfinite(v / scale))
                reject(prim, "joint value exceeds USD float range");
            return v / scale;
        };
        prim.GetAttribute(TfToken("physics:axis"))
            .Set(TfToken(std::string(1, "XYZ"[edge.axis])));
        const std::string state =
            angular ? "state:angular:physics:" : "state:linear:physics:";
        if (edge.position)
            custom(prim, (state + "position").c_str(), SdfValueTypeNames->Float,
                   external(edge.position));
        if (edge.velocity)
            custom(prim, (state + "velocity").c_str(), SdfValueTypeNames->Float,
                   external(edge.velocity));
        if (joint.loLimit != -FLT_MAX)
            prim.GetAttribute(TfToken("physics:lowerLimit"))
                .Set(external(joint.loLimit));
        if (joint.hiLimit != FLT_MAX)
            prim.GetAttribute(TfToken("physics:upperLimit"))
                .Set(external(joint.hiLimit));
        if (joint.kp || joint.kd || joint.effortLimit != FLT_MAX) {
            const auto drive = UsdPhysicsDriveAPI::Apply(
                prim, TfToken(angular ? "angular" : "linear"));
            drive.CreateStiffnessAttr().Set(joint.kp);
            drive.CreateDampingAttr().Set(joint.kd);
            if (joint.effortLimit != FLT_MAX)
                drive.CreateMaxForceAttr().Set(joint.effortLimit);
        }
        if (joint.armature)
            custom(prim, "physxJoint:armature", SdfValueTypeNames->Float,
                   joint.armature);
        if (joint.velocityLimit != FLT_MAX)
            custom(prim, "physxJoint:maxJointVelocity",
                   SdfValueTypeNames->Float, external(joint.velocityLimit));
    }
}
} // namespace USDSceneIO
} // namespace KE::Scene
#endif
