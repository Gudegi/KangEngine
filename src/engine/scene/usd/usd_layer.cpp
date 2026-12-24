// Author static layout, camera and light overrides in a private USD session.
#ifdef KANGENGINE_USE_USD
#include "usd_scene_data.hpp"
#include <pxr/base/tf/errorMark.h>
#include <pxr/usd/sdf/attributeSpec.h>
#include <pxr/usd/sdf/changeBlock.h>
#include <pxr/usd/sdf/primSpec.h>
#include <pxr/usd/usdGeom/xformable.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <pxr/usd/usdLux/rectLight.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <cmath>
#include <set>

namespace KE::Scene::USDSceneIO {
using namespace pxr;
namespace fs = std::filesystem;
namespace {
const TfToken translate("xformOp:translate");
const TfToken transform("xformOp:transform");
const TfToken order("xformOpOrder");
const TfToken visibility("visibility");
const TfToken focalLength("focalLength");
const TfToken clippingRange("clippingRange");
const TfToken color("inputs:color");
const TfToken intensity("inputs:intensity");

UsdPrim mapped(const LinkedStage& link, const std::string& path) {
    const auto it = link.paths.find(path);
    return it == link.paths.end() ? UsdPrim{}
                                  : link.stage->GetPrimAtPath(it->second);
}

bool imageable(const UsdPrim& prim) {
    return prim && prim.IsActive() && UsdGeomImageable(prim) &&
           !prim.IsInstanceProxy() && !prim.IsInstance();
}

// Keep the source ops in order. A single matrix can be edited directly.
// Other stacks accept a final local matrix relative to the weaker ops.
struct Stack {
    VtTokenArray ops;
    GfMatrix4d basis{1};
    bool matrix = false;
    bool singleTranslate = false;
    bool floatTranslate = false;
};

bool readStack(const UsdPrim& prim, Stack& stack) {
    const UsdGeomXformable xform(prim);
    if (!xform)
        return false;
    bool reset = false;
    auto ops = xform.GetOrderedXformOps(&reset);
    if (reset)
        return false;
    const auto layer = prim.GetStage()->GetSessionLayer();
    const auto path = prim.GetPath();
    const bool appended =
        bool(layer->GetAttributeAtPath(path.AppendProperty(order)));
    if (appended) {
        if (ops.empty() || ops.back().GetOpName() != transform)
            return false;
        ops.pop_back();
    }
    for (const auto& op : ops) {
        if (op.IsInverseOp() || op.GetAttr().GetNumTimeSamples() ||
            op.GetAttr().HasAuthoredConnections())
            return false;
        stack.ops.push_back(op.GetOpName());
    }
    if (ops.size() == 1 && stack.ops.front() == transform) {
        stack.matrix = true;
        return ops.front().GetAttr().GetTypeName() ==
               SdfValueTypeNames->Matrix4d;
    }
    if (!appended && prim.HasAttribute(transform))
        return false;
    if (ops.size() == 1 && stack.ops.front() == translate) {
        const auto type = ops.front().GetAttr().GetTypeName();
        stack.floatTranslate = type == SdfValueTypeNames->Float3;
        stack.singleTranslate =
            stack.floatTranslate || type == SdfValueTypeNames->Double3;
    }
    if (!ops.empty() && !UsdGeomXformable::GetLocalTransformation(
                            &stack.basis, ops, UsdTimeCode::Default()))
        return false;
    const double det = stack.basis.GetDeterminant();
    return std::isfinite(det) && det != 0;
}

GfMatrix4d toUsd(const glm::dmat4& m) {
    GfMatrix4d result;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            result[i][j] = m[i][j];
    return result;
}

glm::dmat4 fromUsd(const GfMatrix4d& m) {
    glm::dmat4 result;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            result[i][j] = m[i][j];
    return result;
}

bool staticField(const UsdAttribute& attr, const SdfValueTypeName& type) {
    return attr && attr.GetTypeName() == type && !attr.GetNumTimeSamples() &&
           !attr.HasAuthoredConnections();
}

bool staticLens(const UsdPrim& prim) {
    const UsdGeomCamera camera(prim);
    return camera &&
           staticField(camera.GetVerticalApertureAttr(),
                       SdfValueTypeNames->Float) &&
           staticField(camera.GetFocalLengthAttr(), SdfValueTypeNames->Float) &&
           staticField(camera.GetClippingRangeAttr(),
                       SdfValueTypeNames->Float2);
}

bool staticLight(const UsdPrim& prim) {
    const UsdLuxLightAPI light(prim);
    return light &&
           staticField(light.GetColorAttr(), SdfValueTypeNames->Color3f) &&
           staticField(light.GetIntensityAttr(), SdfValueTypeNames->Float) &&
           staticField(light.GetExposureAttr(), SdfValueTypeNames->Float);
}

Opinions readValues(const SdfLayerHandle& layer, const SdfPath& path) {
    Opinions result;
    const auto field = [&](const TfToken& name) {
        const auto attr = layer->GetAttributeAtPath(path.AppendProperty(name));
        return attr ? attr->GetDefaultValue() : VtValue{};
    };
    const auto shown = field(visibility);
    if (!shown.IsEmpty()) {
        if (shown != UsdGeomTokens->inherited &&
            shown != UsdGeomTokens->invisible)
            throw std::invalid_argument("Invalid USD visibility at " +
                                        path.GetString());
        result.visible = shown == UsdGeomTokens->inherited;
    }
    const auto position = field(translate);
    if (position.IsHolding<GfVec3d>()) {
        const auto& v = position.UncheckedGet<GfVec3d>();
        result.translation = glm::dvec3(v[0], v[1], v[2]);
    } else if (position.IsHolding<GfVec3f>()) {
        result.translation = vector(position.UncheckedGet<GfVec3f>());
    }
    const auto local = field(transform);
    if (local.IsHolding<GfMatrix4d>())
        result.transform = fromUsd(local.UncheckedGet<GfMatrix4d>());
    if (auto value = field(focalLength); value.IsHolding<float>())
        result.focalLength = value.UncheckedGet<float>();
    if (auto value = field(clippingRange); value.IsHolding<GfVec2f>()) {
        const auto& v = value.UncheckedGet<GfVec2f>();
        result.clippingRange = glm::vec2(v[0], v[1]);
    }
    if (auto value = field(color); value.IsHolding<GfVec3f>())
        result.color = vector(value.UncheckedGet<GfVec3f>());
    if (auto value = field(intensity); value.IsHolding<float>())
        result.intensity = value.UncheckedGet<float>();
    return result;
}

// Sdf writes run inside one change block. Resolve every composed value first.
struct Write {
    SdfPath path;
    Stack stack;
    Opinions before, after;

    void set(const SdfLayerHandle& layer, const Opinions& values) const {
        const auto put = [&](const TfToken& name, const SdfValueTypeName& type,
                             const VtValue& value, bool uniform = false) {
            auto spec = layer->GetAttributeAtPath(path.AppendProperty(name));
            if (value.IsEmpty()) {
                if (spec)
                    layer->GetPrimAtPath(path)->RemoveProperty(spec);
                return;
            }
            if (!spec)
                spec = SdfAttributeSpec::New(
                    SdfCreatePrimInLayer(layer, path), name.GetString(), type,
                    uniform ? SdfVariabilityUniform : SdfVariabilityVarying);
            if (!spec || !spec->SetDefaultValue(value))
                throw std::runtime_error("Cannot author " + path.GetString() +
                                         "." + name.GetString());
        };
        if (before.focalLength != after.focalLength)
            put(focalLength, SdfValueTypeNames->Float,
                values.focalLength ? VtValue(*values.focalLength) : VtValue{});
        if (before.clippingRange != after.clippingRange) {
            const auto& v = values.clippingRange;
            put(clippingRange, SdfValueTypeNames->Float2,
                v ? VtValue(GfVec2f(v->x, v->y)) : VtValue{});
        }
        if (before.color != after.color) {
            const auto& v = values.color;
            put(color, SdfValueTypeNames->Color3f,
                v ? VtValue(GfVec3f(v->x, v->y, v->z)) : VtValue{});
        }
        if (before.intensity != after.intensity)
            put(intensity, SdfValueTypeNames->Float,
                values.intensity ? VtValue(*values.intensity) : VtValue{});
        if (before.visible != after.visible)
            put(visibility, SdfValueTypeNames->Token,
                values.visible
                    ? VtValue(*values.visible ? UsdGeomTokens->inherited
                                              : UsdGeomTokens->invisible)
                    : VtValue{});
        if (before.translation != after.translation) {
            VtValue position;
            if (values.translation) {
                const auto v = *values.translation;
                position = stack.floatTranslate
                               ? VtValue(GfVec3f(v.x, v.y, v.z))
                               : VtValue(GfVec3d(v.x, v.y, v.z));
            }
            put(translate,
                stack.floatTranslate ? SdfValueTypeNames->Float3
                                     : SdfValueTypeNames->Double3,
                position);
        }
        if (before.transform != after.transform) {
            put(transform, SdfValueTypeNames->Matrix4d,
                values.transform ? VtValue(toUsd(*values.transform))
                                 : VtValue{});
            if (!stack.matrix &&
                bool(before.transform) != bool(after.transform)) {
                auto names = stack.ops;
                names.push_back(transform);
                put(order, SdfValueTypeNames->TokenArray,
                    values.transform ? VtValue(names) : VtValue{}, true);
            }
        }
        if (auto prim = layer->GetPrimAtPath(path))
            layer->RemovePrimIfInert(prim);
    }
};

Write prepare(const UsdPrim& prim, const Opinions& before,
              const Opinions& after) {
    if (!imageable(prim))
        throw std::invalid_argument("Missing or unsupported USD edit target");
    Write write{prim.GetPath(), {}, before, after};
    if (before.focalLength != after.focalLength ||
        before.clippingRange != after.clippingRange) {
        const auto& f = after.focalLength;
        const auto& c = after.clippingRange;
        if (!staticLens(prim) || (f && (!std::isfinite(*f) || *f <= 0)) ||
            (c &&
             !(c->x >= 0.001f && c->y >= c->x + 0.001f && std::isfinite(c->y))))
            reject(prim, "unsupported camera lens");
    }
    if (before.color != after.color || before.intensity != after.intensity) {
        const auto& i = after.intensity;
        const auto& c = after.color;
        if (!staticLight(prim) || (i && (!std::isfinite(*i) || *i < 0)) ||
            (c && !(std::isfinite(c->x) && std::isfinite(c->y) &&
                    std::isfinite(c->z))))
            reject(prim, "unsupported light emission");
    }
    if (before.visible != after.visible) {
        const auto attr = UsdGeomImageable(prim).GetVisibilityAttr();
        if (attr.GetNumTimeSamples() || attr.HasAuthoredConnections() ||
            attr.GetTypeName() != SdfValueTypeNames->Token)
            reject(prim, "unsupported visibility");
    }
    if (before.translation != after.translation ||
        before.transform != after.transform) {
        if (!readStack(prim, write.stack) ||
            (after.translation && !write.stack.singleTranslate))
            reject(prim, "unsupported transform stack");
        if (after.translation)
            for (int i = 0; i < 3; ++i)
                if (!std::isfinite((*after.translation)[i]))
                    reject(prim, "invalid translation");
        if (after.transform) {
            const auto& m = *after.transform;
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    if (!std::isfinite(m[i][j]) ||
                        (j == 3 && m[i][j] != (i == 3)))
                        reject(prim, "expected a finite affine matrix");
        }
    }
    return write;
}

std::string serialize(const SdfLayerHandle& layer) {
    std::string text;
    if (!layer->ExportToString(&text))
        throw std::runtime_error("Cannot serialize USD edits");
    return text;
}
} // namespace

bool canEdit(const LinkedStage& link, const std::string& path, bool local) {
    const auto prim = mapped(link, path);
    if (!imageable(prim))
        return false;
    if (!local)
        return true;
    Stack stack;
    return readStack(prim, stack);
}

bool canEditSettings(const LinkedStage& link, const std::string& path) {
    const auto prim = mapped(link, path);
    return imageable(prim) && (staticLens(prim) || staticLight(prim));
}

float intensityScale(const LinkedStage& link, const std::string& path) {
    // The native reader folds exposure into punctual and distant lights.
    const auto prim = mapped(link, path);
    if (!imageable(prim) || !staticLight(prim))
        throw std::invalid_argument(path + ": unsupported light emission");
    if (prim.IsA<UsdLuxRectLight>() || prim.IsA<UsdLuxDomeLight>())
        return 1;
    float exposure = 0;
    UsdLuxLightAPI(prim).GetExposureAttr().Get(&exposure);
    return std::exp2(exposure);
}

Opinions opinions(const LinkedStage& link, const std::string& path) {
    const auto it = link.paths.find(path);
    return it == link.paths.end()
               ? Opinions{}
               : readValues(link.stage->GetSessionLayer(), it->second);
}

Opinions editTransform(const LinkedStage& link, const std::string& path,
                       const glm::mat4& local, Opinions values) {
    const auto prim = mapped(link, path);
    Stack stack;
    if (!imageable(prim) || !readStack(prim, stack))
        throw std::invalid_argument(path + ": unsupported USD transform");
    if (local[0][3] != 0 || local[1][3] != 0 || local[2][3] != 0 ||
        local[3][3] != 1)
        reject(prim, "expected an affine transform");
    // The native preview is float32. Retain the original doubles in every
    // unchanged component, especially the camera basis during a translation.
    GfMatrix4d target;
    bool reset = false;
    if (!UsdGeomXformable(prim).GetLocalTransformation(&target, &reset))
        reject(prim, "cannot evaluate local transform");
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            if (local[i][j] != static_cast<float>(target[i][j]))
                target[i][j] = local[i][j];
    if (stack.singleTranslate && glm::mat3(local) == glm::mat3(1) &&
        !values.transform) {
        values.translation =
            glm::dvec3(target[3][0], target[3][1], target[3][2]);
    } else {
        // USD uses row vectors. A local correction precedes the source basis.
        if (!stack.matrix) {
            target = target * stack.basis.GetInverse();
            // Inverting an affine basis can round its final element.
            target[3][3] = 1;
        }
        values.transform = fromUsd(target);
    }
    return values;
}

void apply(LinkedStage& link, const std::vector<Change>& changes) {
    std::vector<Write> writes;
    for (const auto& change : changes)
        writes.push_back(
            prepare(mapped(link, change.path), change.before, change.after));

    const auto layer = link.stage->GetSessionLayer();
    SdfChangeBlock block;
    size_t count = 0;
    try {
        for (const auto& write : writes) {
            ++count;
            write.set(layer, write.after);
        }
    } catch (...) {
        while (count) {
            const auto& write = writes[--count];
            write.set(layer, write.before);
        }
        throw;
    }
}

std::set<SdfPath> restoreLayer(LinkedStage& link, const std::string& text) {
    TfErrorMark mark;
    const auto parsed = SdfLayer::CreateAnonymous("project.usda");
    if (!parsed->ImportFromString(text) || !mark.IsClean()) {
        mark.Clear();
        throw std::invalid_argument("Invalid project USD edit layer");
    }

    // Never compose untrusted layer contents. Rebuild only supported fields
    // against the source, then reject any extra specs, metadata or arcs.
    const auto clean = link.stage->GetSessionLayer();
    std::set<SdfPath> targets;
    const auto restore = [&](auto&& self,
                             const SdfPrimSpecHandle& spec) -> void {
        const auto path = spec->GetPath();
        const auto values = readValues(parsed, path);
        if (values.visible || values.translation || values.transform ||
            values.focalLength || values.clippingRange || values.color ||
            values.intensity) {
            const auto prim = link.stage->GetPrimAtPath(path);
            prepare(prim, {}, values).set(clean, values);
            targets.insert(path);
        }
        for (const auto& child : spec->GetNameChildren())
            self(self, child);
    };
    for (const auto& root : parsed->GetRootPrims())
        restore(restore, root);
    if (serialize(parsed) != serialize(clean))
        throw std::invalid_argument("Unsupported USD project overrides");
    return targets;
}

std::string capture(const LinkedStage& link) {
    return serialize(link.stage->GetSessionLayer());
}

std::string source(const LinkedStage& link) {
    return link.stage->GetRootLayer()->GetRealPath();
}

void protectSource(const LinkedStage& link, const fs::path& file) {
    if (!fs::exists(file))
        return;
    for (const auto& path : link.dependencies) {
        if (fs::exists(path) && fs::equivalent(file, path))
            throw std::invalid_argument("Cannot overwrite a USD source layer");
    }
}

std::string exportLayer(const LinkedStage& link, const fs::path& file) {
    protectSource(link, file);
    const auto& stage = link.stage;
    const auto layer = SdfLayer::CreateAnonymous("layout.usda");
    layer->TransferContent(stage->GetSessionLayer());
    const auto original = source(link);
    if (!fs::is_regular_file(original))
        throw std::invalid_argument("Missing USD source " + original);
    const auto relative = fs::relative(original, file.parent_path());
    layer->InsertSubLayerPath(relative.empty() ? original
                                               : relative.generic_string());
    if (const auto root = stage->GetDefaultPrim())
        layer->SetDefaultPrim(root.GetName());
    layer->SetTimeCodesPerSecond(stage->GetTimeCodesPerSecond());
    layer->SetFramesPerSecond(stage->GetFramesPerSecond());
    if (stage->HasAuthoredTimeCodeRange()) {
        layer->SetStartTimeCode(stage->GetStartTimeCode());
        layer->SetEndTimeCode(stage->GetEndTimeCode());
    }
    const auto root = SdfPath::AbsoluteRootPath();
    layer->SetField(root, UsdGeomTokens->upAxis, UsdGeomGetStageUpAxis(stage));
    layer->SetField(root, UsdGeomTokens->metersPerUnit,
                    UsdGeomGetStageMetersPerUnit(stage));
    return serialize(layer);
}

} // namespace KE::Scene::USDSceneIO
#endif
