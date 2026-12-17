#pragma once

#include <imgui.h>
#include <IconsFontAwesome7.h>
#include "engine/scene/native/prim.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/component/articulation_component.hpp"
#include "scene_tree.hpp"
#include "panel_layout.hpp"
#include "scene_colliders.hpp"
#ifdef KANGENGINE_USE_PHYSX
#include "engine/core/app/scene_physics_preview.hpp"
#endif
#include <string_view>
#include <optional>
#ifndef GLM_ENABLE_EXPERIMENTAL
#define GLM_ENABLE_EXPERIMENTAL
#endif
#include <glm/gtx/matrix_decompose.hpp>
#include <glm/gtx/quaternion.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <cfloat>
#include <algorithm>
#include <array>
#include <cmath>

namespace KE::SceneWidgets {

inline void colliderToggle(bool* showColliders) {
    if (!showColliders)
        return;
    ImGui::SameLine();
    if (ImGui::SmallButton(*showColliders ? ICON_FA_EYE "###Colliders"
                                          : ICON_FA_EYE_SLASH "###Colliders"))
        *showColliders = !*showColliders;
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Show colliders for the current selection");
}

#ifdef KANGENGINE_USE_PHYSX
inline std::optional<Scene::ScenePhysicsPreview::Action>
physicsControls(float right, bool running,
                const Scene::ScenePhysicsPreview* preview = nullptr) {
    using Action = Scene::ScenePhysicsPreview::Action;
    std::optional<Action> action;
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const float left = ImGui::GetCursorPosX();
    // Only the editor owns a snapshot to reset or restore on Stop.
    const int count = preview ? 4 : 2;
    const float width = ImGui::GetFrameHeight() * count + spacing * (count - 1);
    const bool compact = right < left + width;
    const char* toggle = running ? ICON_FA_PAUSE : ICON_FA_PLAY;
    const char* label = running ? "Pause Physics" : "Play Physics";
    const bool failed = preview && !preview->error().empty();
    const char* icon = failed ? ICON_FA_TRIANGLE_EXCLAMATION : toggle;
    const char* tip = failed ? preview->error().c_str() : label;

    ImGui::PushID("ScenePhysics");
    if (compact) {
        if (PanelLayout::menuBarButton(icon, failed ? tip : "Physics", running))
            ImGui::OpenPopup("Physics");
        if (ImGui::BeginPopup("Physics")) {
            if (ImGui::MenuItem(label))
                action = Action::Toggle;
            if (ImGui::MenuItem("Step"))
                action = Action::Step;
            if (preview) {
                if (ImGui::MenuItem("Reset", nullptr, false, preview->active()))
                    action = Action::Reset;
                if (ImGui::MenuItem("Stop", nullptr, false, preview->active()))
                    action = Action::Stop;
            }
            ImGui::EndPopup();
        }
    } else {
        ImGui::SetCursorPosX(std::clamp((ImGui::GetWindowWidth() - width) / 2,
                                        left, right - width));
        if (PanelLayout::menuBarButton(icon, tip, running))
            action = Action::Toggle;
        ImGui::SameLine(0, spacing);
        if (PanelLayout::menuBarButton(ICON_FA_FORWARD_STEP, "Step Physics"))
            action = Action::Step;
        if (preview) {
            ImGui::BeginDisabled(!preview->active());
            ImGui::SameLine(0, spacing);
            if (PanelLayout::menuBarButton(ICON_FA_ROTATE_LEFT, "Reset Physics"))
                action = Action::Reset;
            ImGui::SameLine(0, spacing);
            if (PanelLayout::menuBarButton(ICON_FA_STOP, "Stop Physics"))
                action = Action::Stop;
            ImGui::EndDisabled();
        }
    }
    ImGui::PopID();
    return action;
}
#endif

inline bool isChildLink(const Scene::Prim& prim) {
    auto* parent = prim.getParent();
    const auto tree = parent ? parent->getArticulationComponent() : nullptr;
    return tree && std::any_of(tree->joints().begin(), tree->joints().end(),
                               [&](const auto& edge) {
                                   return edge.child == prim.getName();
                               });
}

inline void physicsSummary(const Scene::Prim& prim, bool* showColliders) {
    if (const auto body = prim.getRigidBodyComponent()) {
        ImGui::SeparatorText("Rigid Body");
        ImGui::Text("Type: %s", body->isDynamic() ? "Dynamic" : "Static");
        ImGui::Text("Colliders: %zu", body->data().collisionGeoms.size());
        colliderToggle(showColliders);
        ImGui::BeginDisabled(body->isRegistered());
        if (const auto& inertia = body->data().inertial) {
            float mass = inertia->mass;
            if (ImGui::DragFloat("Mass (kg)", &mass, 0.01f, 0.001f, FLT_MAX,
                                 "%.3f", ImGuiSliderFlags_AlwaysClamp)) {
                auto data = body->data();
                data.inertial->mass = mass;
                body->setData(data, true);
            }
        }
        if (body->isDynamic() && !isChildLink(prim)) {
            auto linear = body->linearVelocity();
            auto angular = body->angularVelocity();
            bool changed = ImGui::DragFloat3("Initial m/s", &linear.x, 0.01f);
            changed |= ImGui::DragFloat3("Initial rad/s", &angular.x, 0.01f);
            if (changed)
                body->setInitialVelocity(linear, angular);
        }
        ImGui::EndDisabled();
        ImGui::Text("Scene physics: %s",
                    body->isRegistered() ? "Registered" : "Unregistered");
    }
    if (const auto component = prim.getArticulationComponent();
        component && component->hasJointTree()) {
        ImGui::SeparatorText("Articulation");
        ImGui::Text("Links: %d   Joints: %zu", component->bodyCount(),
                    component->joints().size());
        colliderToggle(showColliders);
        ImGui::Text("Scene physics: %s",
                    component->isRegistered() ? "Registered" : "Unregistered");
        ImGui::BeginDisabled(component->isRegistered());
        const auto& joints = component->joints();
        for (size_t idx = 0; idx < joints.size(); ++idx) {
            const auto& edge = joints[idx];
            ImGui::TextWrapped("%s: %s -> %s", edge.joint.name.c_str(),
                               edge.parent.c_str(), edge.child.c_str());
            using Type = Asset::JointDesc::Type;
            if (edge.joint.type == Type::Fixed)
                continue;
            ImGui::PushID(int(idx));
            float values[] = {edge.position, edge.velocity};
            const bool changed = ImGui::DragFloat2(
                edge.joint.type == Type::Revolute ? "rad, rad/s" : "m, m/s",
                values, 0.01f);
            ImGui::PopID();
            if (changed) {
                try {
                    component->setInitialJointState(idx, values[0], values[1]);
                } catch (const std::invalid_argument& e) {
                    ImGui::TextWrapped("%s", e.what());
                }
            }
        }
        ImGui::EndDisabled();
    }
}

// Draw in clip space without creating scene objects or renderer resources.
struct ColliderPreview {
    ImDrawList* draw;
    ImVec2 origin, size;
    ImU32 color;

    ImVec2 screen(glm::vec4 v) const {
        return {origin.x + (1 + v.x / v.w) * size.x * 0.5f,
                origin.y + (1 - v.y / v.w) * size.y * 0.5f};
    }

    void line(glm::vec4 a, glm::vec4 b) const {
        // Clip against the near plane before perspective division.
        const float d0 = a.w + a.z, d1 = b.w + b.z;
        if (d0 < 0 && d1 < 0)
            return;
        if (d0 < 0)
            a = glm::mix(a, b, d0 / (d0 - d1));
        else if (d1 < 0)
            b = glm::mix(b, a, d1 / (d1 - d0));
        draw->AddLine(screen(a), screen(b), color, 2.f);
    }

    void box(const glm::mat4& clip, const float (&halfExtents)[3]) const {
        // Each bit selects the sign of one axis. Adjacent corners differ by one
        // bit.
        glm::vec4 corners[8];
        for (int i = 0; i < 8; ++i) {
            glm::vec4 point(1.f);
            for (int axis = 0; axis < 3; ++axis)
                point[axis] =
                    i & (1 << axis) ? halfExtents[axis] : -halfExtents[axis];
            corners[i] = clip * point;
            for (int bit : {1, 2, 4})
                if (i & bit)
                    line(corners[i ^ bit], corners[i]);
        }
    }

    void sphere(const glm::mat4& clip, float radius) const {
        static const auto circle = [] {
            std::array<glm::vec2, 32> points;
            for (size_t i = 0; i < points.size(); ++i) {
                const float angle = glm::two_pi<float>() * i / points.size();
                points[i] = {std::cos(angle), std::sin(angle)};
            }
            return points;
        }();
        for (int axis = 0; axis < 3; ++axis) {
            const auto x = clip[axis] * radius;
            const auto y = clip[(axis + 1) % 3] * radius;
            auto previous = clip[3] + x;
            for (size_t i = 1; i <= circle.size(); ++i) {
                const auto point = circle[i % circle.size()];
                const auto next = clip[3] + x * point.x + y * point.y;
                line(previous, next);
                previous = next;
            }
        }
    }

    void body(Scene::Prim& prim, const glm::mat4& viewProjection) const {
        const auto* rigid = prim.getRigidBody();
        if (!rigid || !prim.isActive())
            return;
        const auto bodyToClip = viewProjection * prim.computeWorldMatrix();
        for (const auto& shape : rigid->collisionGeoms) {
            const auto& p = shape.pos;
            const auto& q = shape.quat;
            const auto clip =
                glm::translate(bodyToClip, glm::vec3(p.x(), p.y(), p.z())) *
                glm::mat4_cast(glm::quat(q.w(), q.x(), q.y(), q.z()));
            if (shape.type == Asset::CollisionGeomDesc::Type::Box)
                box(clip, shape.size);
            else if (shape.type == Asset::CollisionGeomDesc::Type::Sphere)
                sphere(clip, shape.size[0]);
        }
    }
};

inline void drawColliders(SceneColliders& state, Scene::Prim& root,
                          Scene::Prim* selected,
                          const glm::mat4& viewProjection, ImVec2 origin,
                          ImVec2 size) {
    if (!state.showSelected)
        selected = nullptr;
    if ((!selected && !state.showStatic && !state.showDynamic) || size.x <= 0 ||
        size.y <= 0)
        return;

    const auto tree = selected ? selected->getArticulationComponent() : nullptr;
    const bool links = tree && tree->hasJointTree();
    ColliderPreview preview{ImGui::GetWindowDrawList(), origin, size, 0};
    preview.draw->PushClipRect(origin, {origin.x + size.x, origin.y + size.y},
                               true);
    if (state.showStatic || state.showDynamic) {
        for (auto* body : state.bodies(root)) {
            const bool dynamic = body->isDynamicRigidBody();
            if (!(dynamic ? state.showDynamic : state.showStatic) ||
                body == selected || (links && body->getParent() == selected) ||
                !body->isActiveInHierarchy())
                continue;
            preview.color = dynamic ? IM_COL32(80, 225, 125, 255)
                                    : IM_COL32(255, 100, 170, 255);
            preview.body(*body, viewProjection);
        }
    }
    if (selected && selected->isActiveInHierarchy()) {
        preview.color = IM_COL32(255, 150, 32, 255);
        if (links)
            selected->forEachChild([&](Scene::Prim& child) {
                preview.body(child, viewProjection);
            });
        else
            preview.body(*selected, viewProjection);
    }
    preview.draw->PopClipRect();
}

inline const char* addMenu(bool enabled, bool geometry = false) {
    const char* kind = nullptr;
    if (ImGui::BeginMenu("Add", enabled)) {
        if (geometry) {
            if (ImGui::MenuItem("Group"))
                kind = "Group";
            for (const char* shape : {"Cube", "Sphere", "Cylinder", "Plane"})
                if (ImGui::MenuItem(shape))
                    kind = shape;
            ImGui::Separator();
        }
        if (ImGui::MenuItem("Camera"))
            kind = "Camera";
        if (ImGui::BeginMenu("Light")) {
            for (const char* light :
                 {"Directional", "Point", "Spot", "Rect", "Dome"})
                if (ImGui::MenuItem(light))
                    kind = light;
            ImGui::EndMenu();
        }
        ImGui::EndMenu();
    }
    return kind;
}

inline const char* primTypeLabel(Scene::PrimType type) {
    switch (type) {
    case Scene::PrimType::Root:
        return "Root";
    case Scene::PrimType::Xform:
        return "Xform";
    case Scene::PrimType::Mesh:
        return "Mesh";
    case Scene::PrimType::MeshInstance:
        return "MeshInstance";
    case Scene::PrimType::Camera:
        return "Camera";
    case Scene::PrimType::Light:
        return "Light";
    case Scene::PrimType::Resource:
        return "Resource";
    }
    return "Unknown";
}

// Only inspect a subtree's deletion policy when its menu is open.
// The caller balances TreePop after visiting the children of an open row.
template <typename DeleteReason>
SceneTree::Action drawRow(SceneTree& tree, const SceneTree::Row& item,
                          DeleteReason deleteReason) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::PushID(item.path.c_str());
    const bool resource = SceneTree::isResource(item.path);
    bool visible = item.visible;
    ImGui::BeginDisabled(resource || !item.editable);
    const bool toggle = ImGui::Checkbox("##Visible", &visible);
    ImGui::EndDisabled();
    ImGui::SameLine();

    const bool muted = !item.effective || item.unusedResource ||
                       (resource && std::string_view(item.type) != "Resource");
    if (muted || item.external)
        ImGui::PushStyleColor(
            ImGuiCol_Text, muted
                               ? ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled)
                               : ImVec4(0.48f, 0.72f, 0.94f, 1.0f));

    const bool branch = item.branch && !tree.filtering();
    ImGuiTreeNodeFlags flags =
        ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_OpenOnDoubleClick |
        ImGuiTreeNodeFlags_SpanAvailWidth | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    if (item.selected)
        flags |= ImGuiTreeNodeFlags_Selected;
    if (!branch)
        flags |= ImGuiTreeNodeFlags_Leaf;
    const char* label = item.path.c_str() + (item.path.rfind('/') + 1);
    const bool open = ImGui::TreeNodeEx(
        "##Prim", flags, "%s%s", item.external ? ICON_FA_LOCK "  " : "", label);
    const bool select = ImGui::IsItemClicked(ImGuiMouseButton_Left);
    if (muted || item.external)
        ImGui::PopStyleColor();

    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::BeginTooltip();
        ImGui::TextUnformatted(item.path.c_str());
        if (item.external)
            ImGui::TextUnformatted("External Buffer (read-only transform)");
        if (item.unusedResource)
            ImGui::TextUnformatted("Unused resource");
        ImGui::EndTooltip();
    }
    if (ImGui::BeginPopupContextItem("PrimContextMenu")) {
        const char* reason =
            resource ? "Managed by SceneResourceManager." : deleteReason();
        if (ImGui::MenuItem("Delete...", nullptr, false, !reason))
            tree.requestDelete(item.path);
        if (reason)
            ImGui::TextDisabled("%s", reason);
        ImGui::EndPopup();
    }
    ImGui::TableSetColumnIndex(1);
    ImGui::TextDisabled("%s", item.type);
    ImGui::PopID();
    if (branch && open)
        ImGui::TreePush(item.path.c_str());
    return {toggle, select, branch && open};
}

inline void primSummary(const char* name, const char* path, const char* type,
                        bool external, const char* parent,
                        const char* renderable) {
    ImGui::SeparatorText("Prim");
    if (ImGui::BeginTable("PrimSummary", 2,
                          ImGuiTableFlags_SizingStretchProp)) {
        const auto property = [](const char* label) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextDisabled("%s", label);
            ImGui::TableSetColumnIndex(1);
        };

        property("Name");
        ImGui::TextUnformatted(name);
        property("Path");
        ImGui::TextWrapped("%s", path);
        property("Type");
        ImGui::TextUnformatted(type);
        property("Source");
        if (external) {
            ImGui::TextColored(ImVec4(0.48f, 0.72f, 0.94f, 1.0f),
                               ICON_FA_LOCK "  ExternalBuffer");
        } else {
            ImGui::TextUnformatted("SceneGraph");
        }
        property("Parent");
        ImGui::TextUnformatted(parent);
        property("Renderable");
        ImGui::TextUnformatted(renderable);
        ImGui::EndTable();
    }
}


inline bool decomposeTransform(const glm::mat4& matrix, glm::vec3& translation,
                               glm::vec3& rotationDegrees, glm::vec3& scale) {
    glm::quat rotation;
    glm::vec3 skew;
    glm::vec4 perspective;
    if (!glm::decompose(matrix, scale, rotation, translation, skew,
                        perspective))
        return false;
    rotationDegrees = glm::degrees(glm::eulerAngles(glm::normalize(rotation)));
    return true;
}

inline void transform(glm::vec3& translation, glm::vec3& rotationDegrees,
                      glm::vec3& scale) {
    constexpr float minControlRatio = 0.55f;
    const float available = ImGui::GetContentRegionAvail().x;
    const float labelWidth = ImGui::CalcTextSize("Rotation(deg)").x +
                             ImGui::GetStyle().ItemInnerSpacing.x;
    ImGui::PushItemWidth(
        std::max(available * minControlRatio, available - labelWidth));
    ImGui::DragFloat3("Position", &translation.x, 0.01f);
    ImGui::DragFloat3("Rotation(deg)", &rotationDegrees.x, 0.1f, 0.0f, 0.0f,
                      "%.2f");
    ImGui::DragFloat3("Scale", &scale.x, 0.01f);
    ImGui::PopItemWidth();
}

// Snapshots bake emissive strength into RGB and carry opaque base colors.
inline bool pbr(float* baseColor, float& metallic, float& roughness,
                float* emissive, float* strength = nullptr) {
    bool changed = strength ? ImGui::ColorEdit4("Base Color", baseColor)
                            : ImGui::ColorEdit3("Base Color", baseColor);
    changed |= ImGui::SliderFloat("Metallic", &metallic, 0, 1);
    changed |=
        ImGui::SliderFloat("Roughness", &roughness, strength ? 0.02f : 0.0f, 1);
    changed |= ImGui::ColorEdit3(
        "Emissive Color", emissive,
        strength ? 0 : ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float);
    if (strength)
        changed |=
            ImGui::DragFloat("Emissive Strength", strength, 0.05f, 0, 100);
    return changed;
}

inline bool light(float* color, float& intensity, float speed = 0.05f) {
    bool changed = ImGui::ColorEdit3("Color", color);
    changed |= ImGui::DragFloat("Intensity", &intensity, speed, 0, FLT_MAX);
    return changed;
}

} // namespace KE::SceneWidgets
