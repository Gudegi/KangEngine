// Exchange the editable prim hierarchy and viewport with a USD stage.
#ifdef KANGENGINE_USE_USD
#include "usd_scene_data.hpp"
#include "asset/usd_loader.hpp"
#include "animation/skeleton_math.hpp"
#include "engine/scene/component/articulation_component.hpp"

#include "engine/scene/io/scene_validation.hpp"
#include "engine/scene/native/xform_token.hpp"
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/gf/quath.h>
#include <pxr/usd/pcp/errors.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/xform.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <pxr/usd/usdPhysics/collisionAPI.h>
#include <pxr/usd/usdPhysics/articulationRootAPI.h>
#include <pxr/usd/usdPhysics/joint.h>
#include <pxr/usd/usdPhysics/rigidBodyAPI.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/shader.h>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>

namespace KE::Scene::USDSceneIO {
using namespace pxr;
namespace fs = std::filesystem;
namespace {

constexpr int version = 1;
const TfToken emitterAttr("KE:emitter");
const TfToken visualAttr("KE:rigidVisual");
const TfToken stringAttributes("KE:stringAttributes");

void checkStage(const UsdStageRefPtr& stage, TfErrorMark& mark,
                const fs::path& file) {
    if (!mark.IsClean()) {
        const auto error = mark.begin()->GetCommentary();
        mark.Clear();
        throw std::runtime_error(file.string() + ": " + error);
    }
    if (!stage)
        throw std::runtime_error("Cannot open USD stage " + file.string());
    const auto errors = stage->GetCompositionErrors();
    if (!errors.empty())
        throw std::runtime_error(file.string() + ": " +
                                 errors.front()->ToString());
}

template <class T> T opValue(const UsdAttribute& attr) {
    T result;
    if (!UsdGeomXformOp(attr).GetAs(&result, UsdTimeCode::Default()))
        throw std::invalid_argument(attr.GetPath().GetString() +
                                    ": invalid transform");
    return result;
}

void readTransform(const UsdPrim& source, Prim& target,
                   const std::vector<UsdAttribute>& attributes) {
    const UsdGeomXformable xform(source);
    if (!xform)
        return;
    const auto order = value(xform.GetXformOpOrderAttr(), VtTokenArray{});
    std::map<TfToken, std::string> names;
    for (const auto& attr : attributes) {
        const auto name = attr.GetName();
        if (!TfStringStartsWith(name.GetString(), "xformOp:"))
            continue;
        if (name == TfToken("xformOp:transform")) {
            target.setAttribute(XformTokens::transform,
                                matrix(opValue<GfMatrix4d>(attr)));
            names[name] = XformTokens::transform.str();
        } else if (name == TfToken("xformOp:orient")) {
            GfQuatf q;
            if (attr.GetTypeName() == SdfValueTypeNames->Quatd)
                q = GfQuatf(opValue<GfQuatd>(attr));
            else if (attr.GetTypeName() == SdfValueTypeNames->Quath)
                q = GfQuatf(opValue<GfQuath>(attr));
            else
                q = opValue<GfQuatf>(attr);
            target.setAttribute(
                XformTokens::rotateQuat,
                glm::quat(q.GetReal(), vector(q.GetImaginary())));
            names[name] = XformTokens::rotateQuat.str();
        } else if (name == TfToken("xformOp:rotateXYZ")) {
            // USD applies X first. Preserve the rotation as a quaternion.
            if (source.HasAttribute(TfToken("xformOp:orient")))
                reject(
                    source,
                    "rotateXYZ and orient require two quaternion operations");
            const auto q = UsdGeomXformOp(attr)
                               .GetOpTransform(UsdTimeCode::Default())
                               .ExtractRotationQuat();
            target.setAttribute(
                XformTokens::rotateQuat,
                glm::quat(q.GetReal(), vector(GfVec3f(q.GetImaginary()))));
            names[name] = XformTokens::rotateQuat.str();
            std::cerr << source.GetPath()
                      << ": converted USD rotateXYZ to quaternion\n";
        } else {
            const Token* token = nullptr;
            if (name == TfToken("xformOp:translate"))
                token = &XformTokens::translate;
            else if (name == TfToken("xformOp:scale"))
                token = &XformTokens::scale;
            else if (name == TfToken("xformOp:rotateZYX"))
                token = &XformTokens::rotateXYZ;
            else
                reject(source, "unsupported transform " + name.GetString());
            target.setAttribute(*token, vector(opValue<GfVec3f>(attr)));
            names[name] = token->str();
        }
    }

    // KangEngine pre-multiplies local operations in the reverse of USD order.
    std::vector<std::string> local;
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const auto found = names.find(*it);
        if (found == names.end())
            reject(source,
                   "unsupported or missing transform " + it->GetString());
        local.push_back(found->second);
    }
    if (!names.empty())
        target.setXformOpOrder(local);
}

void writeTransform(const Prim& source, const UsdPrim& target) {
    UsdGeomXformable xform(target);
    std::map<std::string, TfToken> names;
    if (source.hasAttribute(XformTokens::translate)) {
        auto op = xform.AddTranslateOp();
        op.Set(GfVec3d(
            vector(source.getAttribute<glm::vec3>(XformTokens::translate))));
        names[XformTokens::translate.str()] = op.GetOpName();
    }
    if (source.hasAttribute(XformTokens::scale)) {
        auto op = xform.AddScaleOp();
        op.Set(vector(source.getAttribute<glm::vec3>(XformTokens::scale)));
        names[XformTokens::scale.str()] = op.GetOpName();
    }
    if (source.hasAttribute(XformTokens::rotateQuat)) {
        auto op = xform.AddOrientOp(UsdGeomXformOp::PrecisionFloat);
        const auto q = source.getAttribute<glm::quat>(XformTokens::rotateQuat);
        op.Set(GfQuatf(q.w, q.x, q.y, q.z));
        names[XformTokens::rotateQuat.str()] = op.GetOpName();
    }
    if (source.hasAttribute(XformTokens::rotateXYZ)) {
        // Native XYZ builds Rx * Ry * Rz with column vectors.
        auto op = xform.AddRotateZYXOp();
        op.Set(vector(source.getAttribute<glm::vec3>(XformTokens::rotateXYZ)));
        names[XformTokens::rotateXYZ.str()] = op.GetOpName();
    }
    if (source.hasAttribute(XformTokens::transform)) {
        auto op = xform.AddTransformOp();
        const auto m = source.getAttribute<glm::mat4>(XformTokens::transform);
        op.Set(matrix(m));
        names[XformTokens::transform.str()] = op.GetOpName();
    }
    if (names.empty())
        return;

    auto local =
        source.getAttribute<std::vector<std::string>>(XformTokens::opOrder, {});
    if (!source.hasAttribute(XformTokens::opOrder))
        for (const auto& token : XformTokens::defaultOpOrder)
            local.push_back(token.str());
    VtTokenArray ops;
    for (auto it = local.rbegin(); it != local.rend(); ++it) {
        if (const auto found = names.find(*it); found != names.end())
            ops.push_back(found->second);
        else if (!XformTokens::isXformAttribute(Token(*it)))
            throw std::invalid_argument(source.getPath() +
                                        ": unknown transform " + *it);
    }
    xform.GetXformOpOrderAttr().Set(ops);
}

// Only scene prims can own editable bodies or animation tracks. Embedded
// visual meshes and light emitters share their owner's state.
bool checkAttributes(const UsdPrim& prim,
                     const std::vector<UsdAttribute>& attributes,
                     bool scenePrim = false) {
    for (const auto& schema : prim.GetAppliedSchemas()) {
        const auto& name = schema.GetString();
        if (scenePrim &&
            (name == "PhysicsRigidBodyAPI" || name == "PhysicsMassAPI" ||
             name == "PhysicsCollisionAPI" ||
             (name == "PhysicsArticulationRootAPI" &&
              prim.IsA<UsdGeomXform>())))
            continue;
        if (TfStringStartsWith(name, "Physics") ||
            TfStringStartsWith(name, "Physx"))
            reject(prim, "unsupported schema " + name);
    }
    bool animated = false;
    for (const auto& attr : attributes) {
        // Bounds are derived from the current geometry and joint palette.
        if (!attr.GetNumTimeSamples() || attr.GetName() == TfToken("extent") ||
            attr.GetName() == TfToken("extentsHint"))
            continue;
        if (!scenePrim ||
            !TfStringStartsWith(attr.GetName().GetString(), "xformOp:"))
            reject(prim, "time samples on " + attr.GetName().GetString());
        animated = true;
    }
    return animated;
}

glm::vec3 emitterDirection(const UsdPrim& emitter) {
    checkAttributes(emitter, emitter.GetAuthoredAttributes());
    const UsdGeomXformable xform(emitter);
    const auto order = value(xform.GetXformOpOrderAttr(), VtTokenArray{});
    if (!emitter.IsActive() || !emitter.GetAllChildrenNames().empty() ||
        value(xform.GetVisibilityAttr(), TfToken()) ==
            UsdGeomTokens->invisible ||
        order.size() != 1 || order[0] != TfToken("xformOp:orient"))
        reject(emitter, "expected an emitter with only a local orientation");
    const auto attr = emitter.GetAttribute(order[0]);
    const auto q = attr.GetTypeName() == SdfValueTypeNames->Quatd
                       ? opValue<GfQuatd>(attr)
                       : GfQuatd(opValue<GfQuatf>(attr));
    return vector(GfVec3f(q.Transform(GfVec3d(0, 0, -1))));
}

void readState(const UsdPrim& prim, Prim& target, SceneEditorState& editor,
               const std::vector<UsdAttribute>& attributes) {
    const bool animated =
        checkAttributes(prim, attributes, target.getParent() != nullptr);
    target.setVisible(value(UsdGeomImageable(prim).GetVisibilityAttr(),
                            TfToken()) != UsdGeomTokens->invisible);
    if (target.getParent()) {
        if (!value(prim.GetAttribute(TfToken("KE:pickable")), true))
            target.getSelectionComponent()->setPickable(false);
        if (value(prim.GetAttribute(TfToken("KE:manipulationGroup")), false))
            target.setManipulationPolicy(ManipulationPolicy::Root);
    }
    const auto strings = prim.GetCustomDataByKey(stringAttributes);
    if (!strings.IsEmpty()) {
        if (!strings.IsHolding<VtDictionary>())
            reject(prim, "invalid string attributes");
        for (const auto& [name, text] : strings.UncheckedGet<VtDictionary>()) {
            if (!text.IsHolding<std::string>())
                reject(prim, "invalid string attribute " + name);
            SceneValidation::setStringAttribute(
                target, name, text.UncheckedGet<std::string>());
        }
    }
    if (animated)
        readTrack(prim, target, editor);
    else
        readTransform(prim, target, attributes);
    const auto matrix = target.computeLocalMatrix();
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            if (!std::isfinite(matrix[i][j]))
                reject(prim, "non-finite local transform");
}

void writeState(const Prim& prim, const UsdPrim& target,
                const SceneEditorState& editor) {
    if (prim.getParent() && !prim.getSelectionComponent()->isPickable())
        custom(target, "KE:pickable", SdfValueTypeNames->Bool, false);
    if (prim.getManipulationPolicy() == ManipulationPolicy::Root)
        custom(target, "KE:manipulationGroup", SdfValueTypeNames->Bool, true);
    if (prim.hasCustomAttributes()) {
        VtDictionary strings;
        SceneValidation::writeStringAttributes(
            prim, [&](const auto& name, const auto& text) {
                strings[name] = VtValue(text);
            });
        target.SetCustomDataByKey(stringAttributes, VtValue(strings));
    }
    if (!prim.isVisible())
        UsdGeomImageable(target).CreateVisibilityAttr().Set(
            UsdGeomTokens->invisible);
    if (editor.timeline) {
        const auto it = editor.timeline->tracks.find(prim.getPath());
        if (it != editor.timeline->tracks.end()) {
            writeTrack(target, it->second, editor.timeline->frame);
            return;
        }
    }
    writeTransform(prim, target);
}

void readViewport(const UsdPrim& root, SceneDocument& doc) {
    if (!root.HasAttribute(TfToken("KE:view:position")))
        return;
    SceneViewport view;
    view.position = vector(
        value(root.GetAttribute(TfToken("KE:view:position")), GfVec3f(0)));
    view.target =
        vector(value(root.GetAttribute(TfToken("KE:view:target")), GfVec3f(0)));
    view.verticalFovDegrees =
        value(root.GetAttribute(TfToken("KE:view:fov")), 45.f);
    view.nearPlane = value(root.GetAttribute(TfToken("KE:view:near")), 0.01f);
    view.farPlane = value(root.GetAttribute(TfToken("KE:view:far")), 100.f);
    view.scale = view.farPlane / 100.f;
    SceneValidation::checkViewport(view);
    doc.editor.viewport = view;
}

} // namespace

void Importer::readChildren(const UsdPrim& parent, Prim& target,
                            const UsdPrim& embedded) {
    bool articulated = parent.HasAPI<UsdPhysicsArticulationRootAPI>();
    // Activation recomposes the subtree, so iterate a snapshot of its names.
    for (const auto& id : parent.GetAllChildrenNames()) {
        const auto child = parent.GetChild(id);
        if (child.IsA<UsdPhysicsJoint>()) {
            articulated = true;
            continue;
        }
        // A visible external collider doubles as a visual mesh. Only hidden
        // collision geometry is fully represented by the parent's descriptor.
        const bool collider =
            target.getRigidBody() && child.HasAPI<UsdPhysicsCollisionAPI>();
        if (collider && value(UsdGeomImageable(child).GetVisibilityAttr(),
                              TfToken()) == UsdGeomTokens->invisible)
            continue;
        if (child == embedded || child.IsAbstract() || !child.IsDefined() ||
            child.IsA<UsdShadeMaterial>() || child.IsA<UsdShadeShader>() ||
            child.GetTypeName() == TfToken("NodeGraph") ||
            (parent.GetTypeName() == TfToken("Mesh") &&
             child.GetTypeName() == TfToken("GeomSubset")))
            continue;
        const bool active = child.IsActive();
        if (!active && !child.SetActive(true))
            reject(child, "cannot inspect inactive subtree");
        if (child.IsInstance())
            reject(child, "instanceable USD prim is unsupported");

        const auto name = value(child.GetAttribute(TfToken("KE:originalName")),
                                id.GetString());
        SceneValidation::checkName(target, name);
        if (target.getChild(name))
            reject(child, "duplicate scene name " + name);

        const auto type = child.GetTypeName().GetString();
        UsdPrim part;
        Prim* prim;
        if (type == "SkelAnimation") {
            animations.insert(child.GetPath());
            continue;
        }
        const auto attributes = child.GetAuthoredAttributes();
        const bool enteringRig = type == "SkelRoot" && !skelCache;
        if (type == "SkelRoot") {
            prim = target.addChild(name, PrimType::Xform);
            readSkeletonRoot(child, *prim);
        } else if (type == "Skeleton") {
            prim = target.addChild(name, PrimType::Xform);
            readSkeleton(child, *prim);
        } else if (type == "Mesh" || type == "Cube" || type == "Sphere") {
            prim = readMesh(child, target, name, attributes);
        } else if (type == "Camera") {
            prim = target.addChild(name, PrimType::Camera);
            readCamera(child, *prim);
        } else if (child.HasAPI<UsdLuxLightAPI>()) {
            prim = target.addChild(name, PrimType::Light);
            readLight(child, *prim);
        } else if (type == "Xform" && child.HasAttribute(visualAttr)) {
            part = child.GetChild(
                value(child.GetAttribute(visualAttr), TfToken()));
            if (!part || !part.IsActive() || !part.IsA<UsdGeomMesh>() ||
                !part.GetAllChildrenNames().empty() ||
                !value(UsdGeomXformable(part).GetXformOpOrderAttr(),
                       VtTokenArray())
                     .empty() ||
                value(UsdGeomImageable(part).GetVisibilityAttr(), TfToken()) ==
                    UsdGeomTokens->invisible)
                reject(child, "expected an untransformed rigid visual mesh");
            const auto visualAttributes = part.GetAuthoredAttributes();
            checkAttributes(part, visualAttributes);
            prim = readMesh(part, target, name, visualAttributes);
        } else if (type == "Xform" && child.HasAttribute(emitterAttr)) {
            part = child.GetChild(
                value(child.GetAttribute(emitterAttr), TfToken()));
            if (!part || !part.HasAPI<UsdLuxLightAPI>())
                reject(child, "missing light emitter");
            prim = target.addChild(name, PrimType::Light);
            readLight(part, *prim, emitterDirection(part));
        } else if (type.empty() || type == "Xform" || type == "Scope") {
            prim = target.addChild(name, PrimType::Xform);
        } else {
            reject(child, "unsupported USD type " + type);
        }
        readState(child, *prim, doc.editor, attributes);
        if (doc.usd && (!doc.editor.timeline ||
                        !doc.editor.timeline->tracks.count(prim->getPath())))
            doc.usd->paths.emplace(prim->getPath(), child.GetPath());
        if (!collider)
            readRigidBody(child, *prim);
        readChildren(child, *prim, part);
        prim->setActive(active && (inactiveRigPrims.empty() ||
                                   !inactiveRigPrims.count(child.GetPath())));

        // Static meshes outside this rig can reuse cached geometry directly.
        if (enteringRig) {
            skelCache.reset();
            inactiveRigPrims.clear();
        }
    }
    if (articulated)
        readArticulation(parent, target);
}

void Exporter::writeChildren(const Prim& parent, const UsdPrim& target) {
    std::set<std::string> names;
    if (parent.getType() == PrimType::Light && target.IsA<UsdGeomXform>())
        names.insert(
            value(target.GetAttribute(emitterAttr), TfToken()).GetString());
    if (parent.getType() == PrimType::Mesh && parent.getRigidBody())
        names.insert("Visual");
    for (const auto* child : parent.getChildren()) {
        if (child->getPath() == "/.Resources" || editor.isPreview(child->getPath()))
            continue;
        const auto& name = child->getName();
        SceneValidation::checkName(parent, name);
        SceneValidation::checkComponents(*child);
        if (parent.getChild(name) != child)
            throw std::invalid_argument(child->getPath() + ": duplicate prim");
        const auto base = SdfPath::IsValidIdentifier(name)
                              ? name
                              : TfMakeValidIdentifier(name);
        auto id = base;
        for (int suffix = 1; !names.insert(id).second; ++suffix)
            id = base + "_" + std::to_string(suffix);
        const auto path = target.GetPath().AppendChild(TfToken(id));

        UsdPrim prim;
        switch (child->getType()) {
        case PrimType::Xform:
            prim = UsdGeomXform::Define(stage, path).GetPrim();
            break;
        case PrimType::Mesh:
            if (child->getRigidBody()) {
                // USD forbids nesting collider Gprims under a visual Mesh.
                if (editor.skins.count(child->getPath()))
                    throw std::invalid_argument(child->getPath() +
                                                ": skinned rigid body");
                prim = UsdGeomXform::Define(stage, path).GetPrim();
                const TfToken visual("Visual");
                writeMesh(*child, path.AppendChild(visual));
                custom(prim, "KE:rigidVisual", SdfValueTypeNames->Token,
                       visual);
            } else {
                prim = writeMesh(*child, path);
            }
            break;
        case PrimType::Camera:
            prim = writeCamera(*child, stage, path);
            break;
        case PrimType::Light:
            prim = writeLight(*child, path);
            break;
        default:
            throw std::invalid_argument(child->getPath() +
                                        ": unsupported prim type");
        }
        if (name != id)
            custom(prim, "KE:originalName", SdfValueTypeNames->String, name);
        const auto& nativePath = child->getPath();
        if (editor.skeletonRoots.count(nativePath) ||
            editor.skeletons.count(nativePath) ||
            editor.skins.count(nativePath))
            rigPrims.emplace(nativePath, prim);
        writeState(*child, prim, editor);
        writeChildren(*child, prim);
        if (const auto component = child->getArticulationComponent())
            writeArticulation(*component, prim);
        if (child->getRigidBody())
            writeRigidBody(*child, prim);
        if (!child->isActive())
            inactive.push_back(prim);
    }
}

// Standalone robot exports can place the articulation API on the base link,
// with joints and instanceable geometry in separate subtrees.
static bool readRobotAsset(const UsdStageRefPtr& stage, SceneDocument& doc) {
    const auto robot = stage->GetDefaultPrim();
    if (!robot || !robot.IsA<UsdGeomXform>() ||
        !robot.GetParent().IsPseudoRoot())
        return false;
    for (const auto& sibling : stage->GetPseudoRoot().GetChildren())
        if (sibling != robot &&
            sibling.GetTypeName() != TfToken("PhysicsScene"))
            return false;
    // Keep general scenes on the normal hierarchy-preserving path.
    for (const auto& child : robot.GetChildren()) {
        if (child.HasAPI<UsdPhysicsRigidBodyAPI>() ||
            child.IsA<UsdPhysicsJoint>())
            continue;
        if (child.GetChildrenNames().empty())
            return false;
        for (const auto& item : child.GetChildren())
            if (!item.IsA<UsdPhysicsJoint>())
                return false;
    }
    for (const auto& base : robot.GetChildren()) {
        if (!base.HasAPI<UsdPhysicsArticulationRootAPI>() ||
            !base.HasAPI<UsdPhysicsRigidBodyAPI>())
            continue;
        const auto result = Asset::USDLoader::parseArticulation(
            stage->GetRootLayer()->GetRealPath(), robot.GetPath().GetString());
        const auto& data = result.articulation;
        if (data.skeletonTree->nodeName(0) != base.GetName().GetString())
            reject(base, "articulation root must be the free base");
        auto* root = doc.scene.getRootPrim()->addChild(
            robot.GetName().GetString(), PrimType::Xform);
        root->setLocalMatrix(
            matrix(UsdGeomXformCache().GetLocalToWorldTransform(base)));
        ArticulationComponent::create(*root, data);
        int idx = 0;
        for (const auto& visual : data.visualGeoms) {
            auto* body = root->getChild(visual.bodyName);
            const auto name = "Visual_" + std::to_string(idx++);
            auto* child = body->addChild(name, PrimType::Mesh);
            auto mesh = std::make_shared<MeshData>(*visual.meshData);
            const auto handle = doc.resources.registerMesh(name, mesh);
            child->setMeshData(mesh);
            child->getMeshComponent()->setResourceHandle(handle);
            child->setLocalMatrix(
                Animation::transformToMat4(visual.quat, visual.pos));
            auto material = visual.material ? visual.material->clone()
                                            : std::make_unique<PBRMaterial>();
            doc.resources.registerMaterial(name, material.get());
            child->setMaterial(material.get());
            doc.materials.push_back(std::move(material));
            child->addRenderComponent();
        }
        return true;
    }
    return false;
}

static void importStage(const UsdStageRefPtr& stage, const fs::path& file,
                        SceneDocument& doc) {
    const auto axis = UsdGeomGetStageUpAxis(stage);
    if (axis != UsdGeomTokens->y && axis != UsdGeomTokens->z)
        throw std::invalid_argument(file.string() + ": expected Y or Z upAxis");
    doc.upAxis = axis == UsdGeomTokens->y ? UpAxis::Y : UpAxis::Z;
    doc.metersPerUnit = UsdGeomGetStageMetersPerUnit(stage);
    SceneValidation::checkUnits(doc.metersPerUnit);

    Importer reader{doc};
    auto& root = *doc.scene.getRootPrim();
    auto world = stage->GetPrimAtPath(SdfPath("/World"));
    if (world && world.HasAttribute(TfToken("KE:sceneVersion"))) {
        if (value(world.GetAttribute(TfToken("KE:sceneVersion")), 0) != version)
            reject(world, "unsupported KangEngine scene version");
        root.setActive(world.IsActive());
        if (!world.IsActive())
            world.SetActive(true);
        for (const auto& prim : stage->GetPseudoRoot().GetAllChildren()) {
            if (prim != world && !prim.IsAbstract() &&
                prim.GetPath() != SdfPath("/KangMaterials"))
                reject(prim, "expected scene objects under /World");
        }
        readTimeline(world, doc);
        readState(world, root, doc.editor, world.GetAuthoredAttributes());
        readViewport(world, doc);
        reader.readChildren(world, root);
    } else if (!readRobotAsset(stage, doc)) {
        reader.readChildren(stage->GetPseudoRoot(), root);
    }
    reader.resolveSkeletons();
    if (doc.usd)
        for (const auto& texture : reader.textures)
            doc.usd->dependencies.emplace(std::get<0>(texture.first));
    if (doc.editor.timeline)
        SceneValidation::checkTimeline(*doc.editor.timeline);
    SceneValidation::prepareSkeletons(doc.scene, doc.editor);
}

std::unique_ptr<SceneDocument> read(const fs::path& file) {
    TfErrorMark mark;
    const auto stage = UsdStage::Open(file.string());
    checkStage(stage, mark, file);
    stage->SetEditTarget(stage->GetSessionLayer());
    auto doc = std::make_unique<SceneDocument>();
    importStage(stage, file, *doc);
    checkStage(stage, mark, file);
    return doc;
}

std::unique_ptr<SceneDocument>
readLinked(const fs::path& file, const std::optional<std::string>& edits) {
    if (!fs::is_regular_file(file))
        throw std::invalid_argument("Missing USD source " + file.string());
    TfErrorMark mark;
    const auto root = SdfLayer::FindOrOpen(fs::canonical(file).string());
    if (!root)
        checkStage({}, mark, file);
    const auto session = SdfLayer::CreateAnonymous("edits.usda");
    const auto stage = UsdStage::Open(root, session);
    checkStage(stage, mark, file);
    stage->SetEditTarget(stage->GetEditTargetForLocalLayer(session));
    auto doc = std::make_unique<SceneDocument>();
    doc->usd = std::make_shared<LinkedStage>();
    doc->usd->stage = stage;
    std::set<SdfPath> targets;
    if (edits)
        targets = restoreLayer(*doc->usd, *edits);

    // Temporary activation outranks the source but never enters the saved layer.
    const auto scratch = SdfLayer::CreateAnonymous("inspection.usda");
    session->InsertSubLayerPath(scratch->GetIdentifier());
    stage->SetEditTarget(stage->GetEditTargetForLocalLayer(scratch));
    importStage(stage, file, *doc);
    checkStage(stage, mark, file);
    for (const auto& layer : stage->GetUsedLayers())
        if (!layer->IsAnonymous())
            doc->usd->dependencies.emplace(layer->GetRealPath());
    stage->SetEditTarget(stage->GetEditTargetForLocalLayer(session));
    session->RemoveSubLayerPath(0);
    checkStage(stage, mark, file);

    // Exclude generated geometry, embedded emitters and stripped roots.
    if (!targets.empty()) {
        for (const auto& item : doc->usd->paths)
            targets.erase(item.second);
        if (!targets.empty())
            throw std::invalid_argument("Unmapped USD edit target " +
                                        targets.begin()->GetString());
    }
    return doc;
}

void write(const fs::path& file, const SceneResourceManager& resources,
           UpAxis upAxis, double metersPerUnit,
           const SceneEditorState& editor,
           const std::optional<SceneViewport>& viewport) {
    if (!resources.scene() || !resources.scene()->getRootPrim())
        throw std::invalid_argument("Expected a scene with a root prim");

    if (upAxis != UpAxis::Y && upAxis != UpAxis::Z)
        throw std::invalid_argument("Expected Y or Z upAxis");
    SceneValidation::checkUnits(metersPerUnit);
    TfErrorMark mark;
    const auto stage = UsdStage::CreateInMemory();
    UsdGeomSetStageUpAxis(stage, upAxis == UpAxis::Y ? UsdGeomTokens->y
                                                     : UsdGeomTokens->z);
    UsdGeomSetStageMetersPerUnit(stage, metersPerUnit);
    const auto world = UsdGeomXform::Define(stage, SdfPath("/World")).GetPrim();
    stage->SetDefaultPrim(world);
    custom(world, "KE:sceneVersion", SdfValueTypeNames->Int, version);
    if (const auto& view = viewport ? viewport : editor.viewport) {
        SceneValidation::checkViewport(*view);
        custom(world, "KE:view:position", SdfValueTypeNames->Float3,
               vector(view->position));
        custom(world, "KE:view:target", SdfValueTypeNames->Float3,
               vector(view->target));
        custom(world, "KE:view:fov", SdfValueTypeNames->Float,
               view->verticalFovDegrees);
        custom(world, "KE:view:near", SdfValueTypeNames->Float,
               view->nearPlane);
        custom(world, "KE:view:far", SdfValueTypeNames->Float, view->farPlane);
    }

    const auto& root = *resources.scene()->getRootPrim();
    SceneValidation::checkComponents(root);
    if (editor.timeline)
        writeTimeline(world, *editor.timeline);
    writeState(root, world, editor);
    const auto staging =
        file.parent_path() / (file.filename().string() + ".tmp");
    if (!fs::create_directory(staging))
        throw std::runtime_error("Cannot stage " + file.string());
    try {
        Exporter writer{resources, stage, staging, editor};
        writer.writeChildren(root, world);
        writer.writeSkeletons();
        for (const auto& prim : writer.inactive)
            prim.SetActive(false);
        if (!root.isActive())
            world.SetActive(false);
        checkStage(stage, mark, file);

        // Select binary encoding for .usd regardless of OpenUSD defaults.
        auto temp = staging / file.filename();
        if (temp.extension() == ".usd")
            temp.replace_extension(".usdc");
        if (!stage->GetRootLayer()->Export(temp.string()))
            throw std::runtime_error("Cannot write USD " + file.string());
        checkStage(stage, mark, file);
        if (!writer.textures.empty() || !writer.lightTextures.empty()) {
            const auto directory = file.parent_path() / "textures";
            fs::create_directory(directory);
            for (const auto& item :
                 fs::directory_iterator(staging / "textures")) {
                const auto dest = directory / item.path().filename();
                if (!fs::exists(dest)) {
                    fs::rename(item.path(), dest);
                    continue;
                }
                std::ifstream a(item.path(), std::ios::binary),
                    b(dest, std::ios::binary);
                using Bytes = std::istreambuf_iterator<char>;
                if (!a || !b ||
                    !std::equal(Bytes(a), Bytes{}, Bytes(b), Bytes{}))
                    throw std::runtime_error("Texture name conflict: " +
                                             dest.string());
            }
        }
        fs::rename(temp, file);
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(staging, ignored);
        throw;
    }
    std::error_code ignored;
    fs::remove_all(staging, ignored);
}

} // namespace KE::Scene::USDSceneIO
#endif
