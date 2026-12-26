// Convert USD transforms and linear skinning to and from scene timeline tracks.
#ifdef KANGENGINE_USE_USD
#include "usd_scene_data.hpp"
#include "engine/scene/io/scene_validation.hpp"

#include <glm/gtx/matrix_decompose.hpp>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usdGeom/xformable.h>
#include <pxr/usd/usdSkel/animation.h>
#include <pxr/usd/usdSkel/bindingAPI.h>
#include <pxr/usd/usdSkel/cache.h>
#include <pxr/usd/usdSkel/root.h>
#include <pxr/usd/usdSkel/skeleton.h>
#include <pxr/usd/usdSkel/skeletonQuery.h>
#include <pxr/usd/usdSkel/skinningQuery.h>
#include <pxr/usd/usdSkel/tokens.h>
#include <pxr/base/gf/vec3h.h>

namespace KE::Scene::USDSceneIO {
using namespace pxr;

// The translation row in USD becomes the translation column in GLM.
glm::mat4 matrix(const GfMatrix4d& m) {
    glm::mat4 result;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            result[i][j] = static_cast<float>(m[i][j]);
    return result;
}

GfMatrix4d matrix(const glm::mat4& m) {
    GfMatrix4d result;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            result[i][j] = m[i][j];
    return result;
}

namespace {
TransformKey decompose(const UsdPrim& source, const glm::mat4& m) {
    TransformKey key;
    glm::vec3 skew;
    glm::vec4 perspective;
    if (!std::isfinite(glm::determinant(m)) ||
        !glm::decompose(m, key.scale, key.rotation, key.translation, skew,
                        perspective) ||
        glm::length(skew) > 1e-5f ||
        glm::length(perspective - glm::vec4(0, 0, 0, 1)) > 1e-5f)
        reject(source, "animation requires local TRS without shear");
    key.rotation = glm::normalize(key.rotation);
    return key;
}

double frameDuration(const UsdPrim& source, double start, double end,
                     double rate) {
    const auto duration = (end - start) * SceneTimeline::fps / rate;
    if (rate <= 0 || !std::isfinite(duration) || duration < 0 ||
        duration > SceneTimeline::lastFrame)
        reject(source, "time range exceeds the scene timeline");
    return duration;
}

template <class F>
void sampleTimes(const UsdPrim& source, SceneEditorState& editor,
                 const std::vector<double>& times, bool bake, F sample) {
    const auto stage = source.GetStage();
    const double rate = stage->GetTimeCodesPerSecond();
    const bool hasRange = stage->HasAuthoredTimeCodeRange();
    const double start = hasRange ? stage->GetStartTimeCode() : 0;
    const double end = hasRange ? stage->GetEndTimeCode() : times.back();
    const auto frame = [&](double t) {
        return (t - start) * SceneTimeline::fps / rate;
    };
    const auto duration = frameDuration(source, start, end, rate);
    const auto last = int(std::ceil(duration));
    if (!editor.timeline)
        editor.timeline.emplace().endFrame = 1;
    auto& timeline = *editor.timeline;
    timeline.endFrame = std::max(timeline.endFrame, last);

    // Preserve sparse keys only when their times land on the editor grid.
    const auto offGrid = [&](double time) {
        const auto f = frame(time);
        return f < 0 || f > duration || std::abs(f - std::round(f)) > 1e-6;
    };
    if (bake || std::any_of(times.begin(), times.end(), offGrid)) {
        for (int i = 0; i <= last; ++i)
            sample(i, UsdTimeCode(std::min(
                          end, start + i * rate / SceneTimeline::fps)));
    } else {
        for (const auto t : times)
            sample(int(std::round(frame(t))), UsdTimeCode(t));
    }
}

std::vector<int> jointMap(const UsdPrim& source, const VtTokenArray& names,
                          const VtTokenArray& order) {
    std::vector<int> remap;
    remap.reserve(names.size());
    for (const auto& name : names) {
        const auto it = std::find(order.begin(), order.end(), name);
        if (it == order.end())
            reject(source, "unknown joint " + name.GetString());
        remap.push_back(int(it - order.begin()));
    }
    return remap;
}

// Reordering ops can turn linear translation into an orbit around a pivot.
bool isLocalTRS(const std::vector<UsdGeomXformOp>& ops) {
    auto op = ops.begin();
    for (auto type : {UsdGeomXformOp::TypeTranslate, UsdGeomXformOp::TypeOrient,
                      UsdGeomXformOp::TypeScale})
        if (op != ops.end() && op->GetOpType() == type && !op->IsInverseOp())
            ++op;
    return op == ops.end();
}

GfQuatf quaternion(const glm::quat& q) { return {q.w, q.x, q.y, q.z}; }
} // namespace

void readTimeline(const UsdPrim& world, SceneDocument& doc) {
    const auto frame = world.GetAttribute(TfToken("KE:frame"));
    if (!frame)
        return;
    auto& timeline = doc.editor.timeline.emplace();
    timeline.frame = value(frame, 0);
    const auto stage = world.GetStage();
    timeline.endFrame = int(std::ceil(
        frameDuration(world, stage->GetStartTimeCode(), stage->GetEndTimeCode(),
                      stage->GetTimeCodesPerSecond())));
    timeline.loop = value(world.GetAttribute(TfToken("KE:loop")), true);
    timeline.speed = value(world.GetAttribute(TfToken("KE:speed")), 1.f);
    SceneValidation::checkTimeline(timeline);
}

void writeTimeline(const UsdPrim& world, const SceneTimeline& timeline) {
    SceneValidation::checkTimeline(timeline);
    const auto stage = world.GetStage();
    stage->SetTimeCodesPerSecond(SceneTimeline::fps);
    stage->SetFramesPerSecond(SceneTimeline::fps);
    stage->SetStartTimeCode(0);
    stage->SetEndTimeCode(timeline.endFrame);
    custom(world, "KE:frame", SdfValueTypeNames->Int, timeline.frame);
    custom(world, "KE:loop", SdfValueTypeNames->Bool, timeline.loop);
    custom(world, "KE:speed", SdfValueTypeNames->Float, timeline.speed);
}

void readTrack(const UsdPrim& source, Prim& target, SceneEditorState& editor) {
    UsdGeomXformable xform(source);
    bool reset = false;
    const auto ops = xform.GetOrderedXformOps(&reset);
    std::vector<double> times;
    if (reset || !xform.GetTimeSamples(&times) || times.empty())
        reject(source, "invalid animated transform stack");
    const bool bake = !isLocalTRS(ops);
    auto track = std::make_shared<SceneTimeline::Track>();
    sampleTimes(source, editor, times, bake, [&](int frame, UsdTimeCode time) {
        GfMatrix4d local;
        if (!xform.GetLocalTransformation(&local, &reset, ops, time))
            reject(source, "cannot sample local transform");
        track->emplace_hint(track->end(), frame,
                            decompose(source, matrix(local)));
    });
    SceneTimeline::apply(target, *track, editor.timeline->frame);
    editor.timeline->tracks.emplace(target.getPath(), std::move(track));
}

void writeTrack(const UsdPrim& target, const SceneTimeline::Track& track,
                int frame) {
    UsdGeomXformable xform(target);
    const auto translate = xform.AddTranslateOp();
    const auto orient = xform.AddOrientOp(UsdGeomXformOp::PrecisionFloat);
    const auto scale = xform.AddScaleOp();
    const auto write = [&](UsdTimeCode time, const TransformKey& key) {
        translate.Set(GfVec3d(vector(key.translation)), time);
        orient.Set(quaternion(key.rotation), time);
        scale.Set(vector(key.scale), time);
    };
    write(UsdTimeCode::Default(), SceneTimeline::sample(track, frame));
    for (const auto& [index, key] : track)
        write(UsdTimeCode(index), key);
}

void Importer::readSkeletonRoot(const UsdPrim& source, Prim& target) {
    // Resolve the entire rig in the session layer before caching bindings.
    // Activating a parent can reveal another inactive subtree.
    std::vector<SdfPath> pending;
    const auto collectInactive = [&](const UsdPrim& root) {
        for (const auto& prim : UsdPrimRange::AllPrims(root))
            if (!prim.IsActive())
                pending.push_back(prim.GetPath());
    };
    collectInactive(source);
    while (!pending.empty()) {
        auto prim = source.GetStage()->GetPrimAtPath(pending.back());
        pending.pop_back();
        if (!prim.SetActive(true))
            reject(prim, "cannot inspect inactive rig");
        inactiveRigPrims.insert(prim.GetPath());
        collectInactive(prim);
    }

    if (!skelCache)
        skelCache = std::make_shared<UsdSkelCache>();
    if (!skelCache->Populate(UsdSkelRoot(source), UsdPrimDefaultPredicate))
        reject(source, "cannot resolve skeleton bindings");
    doc.editor.skeletonRoots.insert(target.getPath());
}

void Importer::readSkeleton(const UsdPrim& source, Prim& target) {
    if (!skelCache || !UsdSkelRoot::Find(source))
        reject(source, "expected a parent SkelRoot");
    const auto query = skelCache->GetSkelQuery(UsdSkelSkeleton(source));
    if (!query || !query.GetTopology().Validate())
        reject(source, "invalid skeleton topology");
    const auto names = query.GetJointOrder();
    const auto& parents = query.GetTopology().GetParentIndices();
    VtMatrix4dArray bind, rest;
    if (names.empty() || names.size() > MaxSkinningBones ||
        !query.GetJointWorldBindTransforms(&bind) ||
        bind.size() != names.size())
        reject(source, "invalid bind transforms or joint count");
    const bool hasRest =
        UsdSkelSkeleton(source).GetRestTransformsAttr().HasValue();
    if (hasRest && (!query.ComputeJointLocalTransforms(
                        &rest, UsdTimeCode::Default(), true) ||
                    rest.size() != names.size()))
        reject(source, "invalid rest transforms");
    auto& joints = doc.editor.skeletons[target.getPath()].joints;
    skeletonPaths.emplace(source.GetPath().GetString(), target.getPath());
    joints.resize(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        auto& joint = joints[i];
        joint.name = names[i].GetString();
        joint.parent = parents[i];
        joint.bind = matrix(bind[i]);
        joint.rest = hasRest ? matrix(rest[i])
                     : joint.parent < 0
                         ? joint.bind
                         : glm::inverse(joints[joint.parent].bind) * joint.bind;
    }

    const auto& animation = query.GetAnimQuery();
    if (!animation)
        return;
    if (!animation.GetBlendShapeOrder().empty())
        reject(source, "blend shapes are unsupported");
    boundAnimations.insert(animation.GetPrim().GetPath());
    std::vector<double> times;
    animation.GetJointTransformTimeSamples(&times);
    // Read only authored joint channels. Other joints keep their rest pose.
    const auto remap = jointMap(source, animation.GetJointOrder(), names);
    VtVec3fArray translations;
    VtQuatfArray rotations;
    VtVec3hArray scales;
    const auto sample = [&](int frame, UsdTimeCode time) {
        if (!animation.ComputeJointLocalTransformComponents(
                &translations, &rotations, &scales, time) ||
            translations.size() != remap.size() ||
            rotations.size() != remap.size() || scales.size() != remap.size())
            reject(source, "invalid skeleton animation channels");
        for (size_t i = 0; i < remap.size(); ++i) {
            const auto& q = rotations.cdata()[i];
            TransformKey key{vector(translations.cdata()[i]),
                             vector(GfVec3f(scales.cdata()[i])),
                             glm::quat(q.GetReal(), vector(q.GetImaginary()))};
            if (!std::isfinite(glm::length(key.translation)) ||
                !std::isfinite(glm::length(key.scale)) ||
                !(std::abs(glm::length(key.rotation) - 1.f) < 0.001f))
                reject(source, "invalid skeleton pose");
            auto& keys = joints[remap[i]].keys;
            keys.emplace_hint(keys.end(), frame, key);
        }
    };
    if (times.empty()) {
        if (!doc.editor.timeline)
            doc.editor.timeline.emplace().endFrame = 1;
        sample(0, UsdTimeCode::Default());
    } else
        sampleTimes(source, doc.editor, times, false, sample);
}

SceneSkin Importer::readSkin(const UsdPrim& source, size_t points) {
    const UsdSkelBindingAPI binding(source);
    const auto query = skelCache ? skelCache->GetSkinningQuery(source)
                                 : UsdSkelSkinningQuery();
    if (!query || !query.HasJointInfluences()) {
        if (binding.GetJointIndicesAttr().HasValue() ||
            binding.GetJointWeightsAttr().HasValue())
            reject(source, "unresolved skin binding");
        return {};
    }
    const auto skeleton = binding.GetInheritedSkeleton();
    if (!skeleton || query.GetSkinningMethod() != UsdSkelTokens->classicLinear)
        reject(source, "expected linear skinning with a skeleton");

    // Mesh primvars may use a subset or permutation of the skeleton joints.
    const auto order = skelCache->GetSkelQuery(skeleton).GetJointOrder();
    VtTokenArray names;
    if (!query.GetJointOrder(&names))
        names = order;
    const auto remap = jointMap(source, names, order);
    const auto stride = query.GetNumInfluencesPerComponent();
    VtIntArray jointIds;
    VtFloatArray weights;
    if (stride < 1 ||
        !query.ComputeVaryingJointInfluences(points, &jointIds, &weights) ||
        jointIds.size() != points * stride || weights.size() != jointIds.size())
        reject(source, "invalid joint influences");
    SceneSkin skin;
    skin.skeleton = skeleton.GetPath().GetString();
    skin.geometryBind = matrix(query.GetGeomBindTransform());
    skin.source = std::make_shared<SkinnedMeshData>();
    auto& data = *skin.source;
    data.boneIndices.resize(points, glm::ivec4(0));
    data.boneWeights.resize(points, glm::vec4(0));
    for (size_t i = 0; i < points; ++i) {
        int slot = 0;
        for (int j = 0; j < stride; ++j) {
            const size_t idx = i * stride + j;
            const auto w = weights.cdata()[idx];
            if (w == 0)
                continue;
            const auto joint = size_t(jointIds.cdata()[idx]);
            if (slot == 4 || joint >= remap.size())
                reject(source,
                       "expected up to four valid joint influences per point");
            data.boneIndices[i][slot] = remap[joint];
            data.boneWeights[i][slot++] = w;
        }
    }
    return skin;
}

void Importer::resolveSkeletons() {
    for (const auto& path : animations)
        if (!boundAnimations.count(path))
            throw std::invalid_argument(path.GetString() +
                                        ": unbound SkelAnimation");
    for (auto& [path, skin] : doc.editor.skins) {
        const auto it = skeletonPaths.find(skin.skeleton);
        if (it == skeletonPaths.end())
            throw std::invalid_argument(path + ": missing skeleton");
        skin.skeleton = it->second;
    }
}

namespace {
void writeSkeleton(const UsdPrim& prim, const SceneSkeleton& source,
                   int frame) {
    prim.SetTypeName(TfToken("Skeleton"));
    UsdSkelSkeleton skeleton(prim);
    const auto count = source.joints.size();
    VtTokenArray names(count);
    VtMatrix4dArray bind(count), rest(count);
    std::set<int> frames;
    VtTokenArray animated;
    std::vector<const SceneTimeline::Track*> tracks;
    for (size_t i = 0; i < count; ++i) {
        const auto& joint = source.joints[i];
        names[i] = TfToken(joint.name);
        bind[i] = matrix(joint.bind);
        rest[i] = matrix(joint.rest);
        if (!joint.keys.empty()) {
            animated.push_back(names[i]);
            tracks.push_back(&joint.keys);
            for (const auto& key : joint.keys)
                frames.insert(key.first);
        }
    }
    skeleton.CreateJointsAttr().Set(names);
    skeleton.CreateBindTransformsAttr().Set(bind);
    skeleton.CreateRestTransformsAttr().Set(rest);
    if (frames.empty())
        return;

    std::string name = "Animation";
    while (prim.GetChild(TfToken(name)))
        name += "_";
    auto anim = UsdSkelAnimation::Define(
        prim.GetStage(), prim.GetPath().AppendChild(TfToken(name)));
    UsdSkelBindingAPI::Apply(prim).CreateAnimationSourceRel().SetTargets(
        {anim.GetPath()});
    anim.CreateJointsAttr().Set(animated);
    const auto translations = anim.CreateTranslationsAttr();
    const auto rotations = anim.CreateRotationsAttr();
    const auto scales = anim.CreateScalesAttr();
    VtVec3fArray t(tracks.size());
    VtQuatfArray r(tracks.size());
    VtVec3hArray s(tracks.size());
    const auto write = [&](int index, UsdTimeCode time) {
        for (size_t i = 0; i < tracks.size(); ++i) {
            const auto key = SceneTimeline::sample(*tracks[i], index);
            t[i] = vector(key.translation);
            r[i] = quaternion(key.rotation);
            s[i] = GfVec3h(vector(key.scale));
        }
        translations.Set(t, time);
        rotations.Set(r, time);
        scales.Set(s, time);
    };
    write(frame, UsdTimeCode::Default());
    for (const auto index : frames)
        write(index, UsdTimeCode(index));
}
} // namespace

void Exporter::writeSkeletons() {
    for (const auto& root : editor.skeletonRoots)
        rigPrims.at(root).SetTypeName(TfToken("SkelRoot"));
    for (const auto& [path, skeleton] : editor.skeletons)
        writeSkeleton(rigPrims.at(path), skeleton,
                      editor.timeline ? editor.timeline->frame : 0);
    for (const auto& [path, skin] : editor.skins) {
        const auto binding = UsdSkelBindingAPI::Apply(rigPrims.at(path));
        binding.CreateSkeletonRel().SetTargets(
            {rigPrims.at(skin.skeleton).GetPath()});
        binding.CreateGeomBindTransformAttr().Set(matrix(skin.geometryBind));
        const auto& data = *skin.source;
        const auto& joints = skin.jointIndices();
        VtIntArray ids(joints.size() * 4);
        VtFloatArray weights(ids.size());
        for (size_t i = 0; i < joints.size(); ++i)
            for (int j = 0; j < 4; ++j) {
                ids[4 * i + j] = joints[i][j];
                weights[4 * i + j] = data.boneWeights[i][j];
            }
        binding.CreateJointIndicesPrimvar(false, 4).Set(ids);
        binding.CreateJointWeightsPrimvar(false, 4).Set(weights);
    }
}
} // namespace KE::Scene::USDSceneIO
#endif
