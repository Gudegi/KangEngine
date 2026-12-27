#pragma once

#include <imgui.h>
#include <IconsFontAwesome7.h>
#include "engine/scene/native/prim.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/component/articulation_component.hpp"
#include "engine/scene/component/articulation_binding_component.hpp"
#include "scene_tree.hpp"
#include "panel_layout.hpp"
#include "animation/rotation_degrees.hpp"
#include "editor_widgets.hpp"
#include "editor_icons.hpp"
#include "scene_colliders.hpp"
#include "collider_lines.hpp"
#include "engine/graphics/material/colors.hpp"
#ifdef KANGENGINE_USE_PHYSX
#include "physics/physics.hpp"
#include "engine/scene/component/scene_physics_system.hpp"
#endif
#include "engine/core/app/scene_physics_preview.hpp"
#include <string_view>
#include <functional>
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
    if (editorTheme().brand) {
        const float side = ImGui::GetFrameHeight();
        EditorWidgets::sameLineIfFits(side);
        const auto icon = *showColliders ? EditorWidgets::Icon::Eye : EditorWidgets::Icon::Hidden;
        if (EditorWidgets::lineButton("##Colliders", icon, nullptr, {side, side}, *showColliders))
            *showColliders = !*showColliders;
    } else {
        ImGui::SameLine();
        if (ImGui::SmallButton(*showColliders ? ICON_FA_EYE "###Colliders"
                                              : ICON_FA_EYE_SLASH "###Colliders"))
            *showColliders = !*showColliders;
    }
    EditorWidgets::itemTooltip(*showColliders ? "Hide selected colliders" : "Show selected colliders");
}

// App-owned simulations omit Reset and Stop. Previews keep them visible
// but disabled until a simulation session is active.
inline std::optional<Scene::ScenePhysicsPreview::Action>
physicsControls(float right, bool running,
                std::optional<bool> resetEnabled = std::nullopt,
                const char* error = nullptr, ToolbarGaps::Span* gap = nullptr) {
    using Action = Scene::ScenePhysicsPreview::Action;
    std::optional<Action> action;
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const float left = ImGui::GetCursorPosX();
    const int count = resetEnabled.has_value() ? 4 : 2;
    const float width = ImGui::GetFrameHeight() * count + spacing * (count - 1);
    const bool compact = right < left + width;
    const char* toggle = running ? ICON_FA_PAUSE : ICON_FA_PLAY;
    const char* label = running ? "Pause Physics" : "Play Physics";
    const bool failed = error && *error;
    const char* icon = failed ? ICON_FA_TRIANGLE_EXCLAMATION : toggle;
    const char* tip = failed ? error : label;

    ImGui::PushID("ScenePhysics");
    if (compact) {
        const auto menuIcon = std::string(icon) + " " ICON_FA_CARET_DOWN;
        if (PanelLayout::menuBarButton(menuIcon.c_str(), failed ? tip : "Physics controls", running))
            ImGui::OpenPopup("Physics");
        if (ImGui::BeginPopup("Physics")) {
            if (ImGui::MenuItem(label))
                action = Action::Toggle;
            if (ImGui::MenuItem("Step"))
                action = Action::Step;
            if (resetEnabled.has_value()) {
                if (ImGui::MenuItem("Reset", nullptr, false, *resetEnabled))
                    action = Action::Reset;
                if (ImGui::MenuItem("Stop", nullptr, false, *resetEnabled))
                    action = Action::Stop;
            }
            ImGui::EndPopup();
        }
    } else {
        ImGui::SetCursorPosX(std::clamp((ImGui::GetWindowWidth() - width) / 2,
                                        left, right - width));
        if (gap)
            *gap = {left, ImGui::GetCursorPosX()};
        if (PanelLayout::menuBarButton(icon, tip, running))
            action = Action::Toggle;
        ImGui::SameLine(0, spacing);
        if (PanelLayout::menuBarButton(ICON_FA_FORWARD_STEP, "Step Physics"))
            action = Action::Step;
        if (resetEnabled.has_value()) {
            ImGui::BeginDisabled(!*resetEnabled);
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

inline bool isChildLink(const Scene::Prim& prim) {
    auto* parent = prim.getParent();
    const auto tree = parent ? parent->getArticulationComponent() : nullptr;
    return tree && std::any_of(tree->joints().begin(), tree->joints().end(),
                               [&](const auto& edge) {
                                   return edge.child == prim.getName();
                               });
}

inline void shapeDetails(const Scene::InspectedShape& shape, bool picked) {
    ImGui::PushID(shape.idx);
    if (picked)
        ImGui::SetNextItemOpen(true, ImGuiCond_Appearing);
    if (ImGui::TreeNodeEx("Shape",
                          picked ? ImGuiTreeNodeFlags_Selected |
                                       ImGuiTreeNodeFlags_DefaultOpen
                                 : 0,
                          "Shape %d  %s%s", shape.idx, shape.type.c_str(),
                          picked ? " (selected)" : "")) {
        const auto& s = shape.size;
        if (shape.type == "box")
            ImGui::Text("Size: %.4g, %.4g, %.4g", s.x, s.y, s.z);
        if (shape.type == "sphere" || shape.type == "capsule")
            ImGui::Text("Radius: %.4g", s.x);
        if (shape.type == "capsule")
            ImGui::Text("Cylinder length: %.4g (X axis)", s.y);
        if (shape.vertices)
            ImGui::Text("Vertices: %zu, triangles: %zu", shape.vertices,
                        shape.triangles);
        if (shape.type == "triangle_mesh" || shape.type == "convex_mesh") {
            const auto& scale = shape.meshScale;
            ImGui::Text("Scale: %.4g, %.4g, %.4g", scale.x, scale.y, scale.z);
        }
        const auto& p = shape.localPosition;
        const auto& q = shape.localRotation;
        ImGui::TextWrapped("Local position\n%.4g, %.4g, %.4g", p.x, p.y, p.z);
        ImGui::TextWrapped("Local rotation (XYZW)\n%.4g, %.4g, %.4g, %.4g", q.x,
                           q.y, q.z, q.w);
        ImGui::TreePop();
    }
    ImGui::PopID();
}

inline void runtimeDetails(const Scene::Prim& prim) {
    auto component = prim.getPhysicsInspectionComponent();
    if (!component)
        return;
    ImGui::SeparatorText("Physics Inspection");
    if (const auto& body = component->body()) {
        ImGui::Text("Body: %s", body->kind.c_str());
        if (body->envId >= 0)
            ImGui::TextWrapped("Env %d / Object %d / Body %d", body->envId,
                               body->objId, body->bodyId);
        if (body->instanceIdx >= 0)
            ImGui::Text("Instance: %d", body->instanceIdx);
        if (!body->available)
            ImGui::TextDisabled("Collider data unavailable");
        else {
            ImGui::Text("Colliders: %zu", body->shapes.size());
            for (const auto& shape : body->shapes)
                shapeDetails(shape, shape.idx == body->pickedShapeIdx);
        }
    }
    if (const auto& motion = component->motion()) {
        ImGui::Text("Mass: %.4g kg", motion->mass);
        const auto& v = motion->linear;
        const auto& w = motion->angular;
        ImGui::TextWrapped("Linear (m/s)\n%.4g, %.4g, %.4g", v.x, v.y, v.z);
        ImGui::TextWrapped("Angular (rad/s)\n%.4g, %.4g, %.4g", w.x, w.y, w.z);
    }
}

inline void inspectSceneBody(SceneColliders& state, Scene::Prim& prim,
                             PhysicsWorld* world) {
    std::optional<Scene::BodyMotion> motion;
    if (prim.isDynamicRigidBody() && prim.isActiveInHierarchy()) {
#ifdef KANGENGINE_USE_PHYSX
        if (world)
            motion = world->getScenePhysicsSystem().inspectMotion(prim);
#endif
        if (!world && state.readMotion)
            motion = state.readMotion(prim);
    }
    if (motion)
        state.inspect(prim, nullptr, motion);
    else
        state.clearInspection();
}

inline void physicsSummary(const Scene::Prim& prim, bool* showColliders,
                           int pickedShapeIdx, bool readOnly,
                           const std::function<bool()>& beginVelocityEdit = {},
                           const std::function<void()>& drawColliderEditor = {}) {
    if (const auto body = prim.getRigidBodyComponent()) {
        EditorWidgets::section("Rigid body");
        EditorWidgets::propertyRow("Type", body->isDynamic() ? "Dynamic" : "Static");
        ImGui::Text("Colliders: %zu", body->data().collisionGeoms.size());
        colliderToggle(showColliders);
        if (drawColliderEditor) {
            ImGui::BeginDisabled(readOnly || body->isRegistered());
            drawColliderEditor();
            ImGui::EndDisabled();
        }
        // Authored shape data belongs to the body, even before a world exists.
        const auto& shapes = body->data().collisionGeoms;
        for (size_t idx = 0; idx < shapes.size(); ++idx) {
            const auto& shape = shapes[idx];
            Scene::InspectedShape row;
            row.idx = int(idx);
            row.localPosition = {shape.pos.x(), shape.pos.y(), shape.pos.z()};
            row.localRotation = {shape.quat.w(), shape.quat.x(), shape.quat.y(),
                                 shape.quat.z()};
            if (shape.type == Asset::CollisionGeomDesc::Type::Box) {
                row.type = "box";
                row.size = 2.f * glm::vec3(shape.size[0], shape.size[1],
                                           shape.size[2]);
            } else if (shape.type == Asset::CollisionGeomDesc::Type::Capsule) {
                row.type = "capsule";
                row.size.x = shape.size[0];
                row.size.y = 2.f * shape.size[1];
            } else {
                row.type = "sphere";
                row.size.x = shape.size[0];
            }
            shapeDetails(row, row.idx == pickedShapeIdx);
        }
        // Inactive bodies can be unregistered even during a preview.
        ImGui::BeginDisabled(readOnly || body->isRegistered());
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
            bool changed = EditorWidgets::vector3("Initial velocity (m/s)", &linear.x, 0.01f, false);
            changed |= EditorWidgets::vector3("Initial angular velocity (rad/s)", &angular.x, 0.01f, false);
            if (changed && (!beginVelocityEdit || beginVelocityEdit()))
                body->setInitialVelocity(linear, angular);
        }
        ImGui::EndDisabled();
        EditorWidgets::propertyRow("Scene physics", body->isRegistered() ? "Registered" : "Unregistered");
    }
    if (const auto component = prim.getArticulationComponent();
        component && component->hasJointTree()) {
        ImGui::SeparatorText("Articulation");
        ImGui::Text("Links: %d   Joints: %zu", component->bodyCount(),
                    component->joints().size());
        colliderToggle(showColliders);
        ImGui::Text("Scene physics: %s",
                    component->isRegistered() ? "Registered" : "Unregistered");
        ImGui::BeginDisabled(readOnly || component->isRegistered());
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

    void line(glm::vec4 a, glm::vec4 b, float width = 2.f) const {
        // Clip against the near plane before perspective division.
        const float d0 = a.w + a.z, d1 = b.w + b.z;
        if (d0 < 0 && d1 < 0)
            return;
        if (d0 < 0)
            a = glm::mix(a, b, d0 / (d0 - d1));
        else if (d1 < 0)
            b = glm::mix(b, a, d1 / (d1 - d0));
        draw->AddLine(screen(a), screen(b), color, width);
    }

    void primitive(const glm::mat4& clip, ColliderLines::Type type,
                   glm::vec3 dimensions, bool mesh, bool simple) const {
        auto drawLines = [&](bool outline) {
            for (const auto& edge : ColliderLines::unitLines(type, outline)) {
                const auto a = ColliderLines::scale(edge[0], type, dimensions);
                const auto b = ColliderLines::scale(edge[1], type, dimensions);
                line(clip * glm::vec4(a, 1), clip * glm::vec4(b, 1));
            }
        };
        if (mesh)
            drawLines(false);
        // Box outlines are already a subset of their triangle edges.
        if (simple && !(mesh && type == ColliderLines::Type::Box))
            drawLines(true);
    }

    void tint(ColorType type) {
        const auto& c = ColorLibrary::get(type);
        color = ImGui::GetColorU32(ImVec4(c.r, c.g, c.b, 1.f));
    }

    void marker(glm::vec4 p, ColorType type, float radius = 5.f) {
        if (p.w <= 0 || p.z < -p.w || p.z > p.w)
            return;
        tint(type);
        draw->AddCircleFilled(screen(p), radius, color);
    }

    void axes(const glm::mat4& clip) {
        constexpr ColorType colors[] = {ColorType::RED, ColorType::GREEN,
                                        ColorType::BLUE};
        for (int i = 0; i < 3; ++i) {
            tint(colors[i]);
            line(clip[3], clip[3] + clip[i] * .2f);
        }
    }

    void contact(const InspectionContact& c, const PhysicsDisplayOptions& o,
                 const glm::mat4& vp, bool sleeping) {
        const float load = glm::length(c.force);
        if (c.separation > 0 && load < 1e-4f)
            return;
        const auto p = vp * glm::vec4(c.position, 1);
        const float length = .2f * o.scale;
        if (o.normal) {
            tint(sleeping ? ColorType::ROYAL_BLUE : ColorType::PASTEL_YELLOW);
            line(p, p + vp * glm::vec4(c.normal * length, 0), 2 * o.thickness);
        }
        if (o.hasForce && o.force && load > 0) {
            tint(sleeping ? ColorType::ROYAL_BLUE : ColorType::PASTEL_PURPLE);
            line(p,
                 p + vp *
                         glm::vec4(c.force * (.05f * length * o.forceScale), 0),
                 3 * o.thickness);
        }
        if (sleeping && (o.mode || o.normal || o.force)) {
            marker(p, ColorType::ROYAL_BLUE);
        } else if (o.hasForce && o.mode) {
            // Same force and tangential speed thresholds as ContactDisplay.
            const auto tangent =
                c.velocity - glm::dot(c.velocity, c.normal) * c.normal;
            marker(p, load < 1e-4f                    ? ColorType::LIGHT_GRAY
                      : glm::length(tangent) >= 1e-3f ? ColorType::PASTEL_ORANGE
                                                      : ColorType::PASTEL_CYAN);
        } else if (o.normal) {
            marker(p, ColorType::PASTEL_YELLOW, 3.f);
        }
    }

    void body(Scene::Prim& prim, const glm::mat4& viewProjection,
              const SceneColliders& state, int picked = -1) const {
        const auto* rigid = prim.getRigidBody();
        if (!rigid || !prim.isActive())
            return;
        const bool dynamic = prim.isDynamicRigidBody();
        const bool mesh = dynamic ? state.showDynamic : state.showStatic;
        const bool simple = dynamic ? state.simpleDynamic : state.simpleStatic;
        const auto bodyToClip = viewProjection * prim.computeWorldMatrix();
        for (size_t idx = 0; idx < rigid->collisionGeoms.size(); ++idx) {
            if (picked >= 0 && int(idx) != picked)
                continue;
            const auto& shape = rigid->collisionGeoms[idx];
            const auto clip =
                inspectionFrame(bodyToClip, shape.pos, shape.quat);
            // The per-selection eye keeps its outline when both groups are off.
            primitive(clip, shape.type,
                      {shape.size[0], shape.size[1], shape.size[2]}, mesh,
                      simple || !mesh);
        }
    }
};

// Authored primitives without explicit inertia use uniform density.
inline glm::vec3 bodyCenter(const Asset::RigidDesc& body) {
    if (body.inertial) {
        const auto& c = body.inertial->com;
        return {c.x(), c.y(), c.z()};
    }
    glm::vec3 weighted(0);
    float total = 0;
    for (const auto& shape : body.collisionGeoms) {
        const auto& s = shape.size;
        const float volume =
            shape.type == Asset::CollisionGeomDesc::Type::Box
                ? 8 * s[0] * s[1] * s[2]
                : (4.f / 3) * glm::pi<float>() * s[0] * s[0] * s[0];
        weighted +=
            glm::vec3(shape.pos.x(), shape.pos.y(), shape.pos.z()) * volume;
        total += volume;
    }
    return total > 0 ? weighted / total : glm::vec3(0);
}

inline void drawContacts(ColliderPreview& preview, SceneColliders& state,
                         PhysicsWorld* world, const glm::mat4& vp) {
    state.contactCount = state.sleepingCount = 0;
    if (!state.contacts)
        return;
#ifdef KANGENGINE_USE_PHYSX
    if (world) {
        state.contactDisplay = world->inspectContacts();
        const auto& display = *state.contactDisplay;
        state.sleepingCount = display.sleepingCount;
        state.contactCount = display.points.size() - state.sleepingCount;
        for (size_t i = 0; i < display.points.size(); ++i) {
            const auto& c = display.points[i];
            const bool sleeping = i < state.sleepingCount;
            const auto velocity = state.mode && !sleeping
                                      ? c.relativeVelocity()
                                      : glm::vec3(0);
            preview.contact({c.position, c.normal,
                             display.dt > 0 ? c.impulse / display.dt : glm::vec3(0),
                             velocity, c.separation},
                            state, vp, sleeping);
        }
        return;
    }
#endif
    if (state.readContacts) {
        state.readContacts(state, state.mode && state.hasForce);
        state.contactCount = state.points.size() - state.sleepingCount;
        for (size_t i = 0; i < state.points.size(); ++i)
            preview.contact(state.points[i], state, vp, i < state.sleepingCount);
    } else {
        state.contactDisplay.reset();
    }
}

inline void drawColliders(SceneColliders& state, Scene::Prim& root,
                          Scene::Prim* selected,
                          const glm::mat4& viewProjection, ImVec2 origin,
                          ImVec2 size, PhysicsWorld* world = nullptr,
                          ImDrawList* drawList = nullptr) {
#ifdef KANGENGINE_USE_PHYSX
    state.hasContacts = true;
#endif
    if (selected && !state.showSelected &&
        !(state.picking() && selected->hasRigidBodyComponent() &&
          (selected->isDynamicRigidBody() ? state.dynamicVisible()
                                          : state.staticVisible())))
        selected = nullptr;
    if ((!selected && !state.visible()) || size.x <= 0 || size.y <= 0)
        return;

    const auto tree = selected ? selected->getArticulationComponent() : nullptr;
    const bool links = tree && tree->hasJointTree();
    ColliderPreview preview{drawList ? drawList : ImGui::GetWindowDrawList(),
                            origin, size, 0};
    preview.draw->PushClipRect(origin, {origin.x + size.x, origin.y + size.y},
                               true);
    if (state.bodyAxes || state.bodyCOM || state.jointAxes || state.robotCOM) {
        const auto& bodies = state.bodies(root);
        if (state.bodyAxes || state.bodyCOM) {
            for (auto* prim : bodies) {
                if (!prim->isDynamicRigidBody() || !prim->isActiveInHierarchy())
                    continue;
                const auto clip = viewProjection * prim->computeWorldMatrix();
                if (state.bodyAxes)
                    preview.axes(clip);
                if (state.bodyCOM)
                    preview.marker(
                        clip * glm::vec4(bodyCenter(*prim->getRigidBody()), 1),
                        ColorType::PASTEL_YELLOW);
            }
        }
        if (state.jointAxes || state.robotCOM) {
            for (auto* robot : state.robots()) {
                const auto articulation = robot->getArticulationComponent();
                if (!articulation || !articulation->hasJointTree() ||
                    !robot->isActiveInHierarchy())
                    continue;
                if (state.jointAxes) {
                    for (const auto& joint : articulation->joints()) {
                        auto* link = robot->getChild(joint.child);
                        if (link && link->isActive())
                            preview.axes(
                                viewProjection *
                                inspectionFrame(link->computeWorldMatrix(),
                                                joint.pos1, joint.rot1));
                    }
                }
                if (state.robotCOM) {
                    glm::vec4 weighted(0);
                    robot->forEachChild([&](Scene::Prim& link) {
                        auto* body = link.getRigidBody();
                        if (body && body->inertial && link.isActive())
                            weighted += link.computeWorldMatrix() *
                                        glm::vec4(bodyCenter(*body), 1) *
                                        body->inertial->mass;
                    });
                    if (weighted.w > 0)
                        preview.marker(viewProjection * (weighted / weighted.w),
                                       ColorType::PASTEL_PURPLE, 7.f);
                }
            }
        }
    }
    if (state.collidersVisible()) {
        for (auto* body : state.bodies(root)) {
            const bool dynamic = body->isDynamicRigidBody();
            if (!(dynamic ? state.dynamicVisible() : state.staticVisible()) ||
                (body == selected && state.pickedShapeIdx < 0) ||
                (links && body->getParent() == selected) ||
                !body->isActiveInHierarchy())
                continue;
            preview.color = dynamic ? IM_COL32(80, 225, 125, 255)
                                    : IM_COL32(255, 100, 170, 255);
            preview.body(*body, viewProjection, state);
        }
    }
    if (selected && selected->isActiveInHierarchy()) {
        if (state.pickedShapeIdx >= 0)
            preview.tint(ColorType::YELLOW);
        else
            preview.color = IM_COL32(255, 150, 32, 255);
        if (links)
            selected->forEachChild([&](Scene::Prim& child) {
                preview.body(child, viewProjection, state);
            });
        else
            preview.body(*selected, viewProjection, state,
                         state.pickedShapeIdx);
    }
    drawContacts(preview, state, world, viewProjection);
    preview.draw->PopClipRect();
}

inline const char* addMenu(bool enabled, bool geometry = false,
                           const std::function<void()>& drawShapes = {}) {
    const char* kind = nullptr;
    if (ImGui::BeginMenu("Add", enabled)) {
        if (drawShapes)
            drawShapes();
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
                          DeleteReason deleteReason, bool allowDelete = true) {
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
                               : editorTheme().primary);

    const bool branch = item.branch && !tree.filtering();
    ImGuiTreeNodeFlags flags =
        ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_OpenOnDoubleClick |
        ImGuiTreeNodeFlags_SpanAvailWidth | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    if (item.selected)
        flags |= ImGuiTreeNodeFlags_Selected;
    if (!branch)
        flags |= ImGuiTreeNodeFlags_Leaf;
    const char* label = item.path.c_str() + (item.path.rfind('/') + 1);
    const char* prefix = item.external ? ICON_FA_LOCK "  " : "";
    if (branch)
        tree.expandForMove(item.path);
    const bool open =
        item.batchInstanceCount
            ? ImGui::TreeNodeEx("##Prim", flags, "%s%s × %u", prefix, label,
                                item.batchInstanceCount)
            : ImGui::TreeNodeEx("##Prim", flags, "%s%s", prefix, label);
    const bool select = ImGui::IsItemClicked(ImGuiMouseButton_Left);
    if (muted || item.external)
        ImGui::PopStyleColor();
    if (item.movable)
        tree.dragDrop(item.path);

    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::BeginTooltip();
        ImGui::TextUnformatted(item.path.c_str());
        if (item.movable)
            ImGui::TextUnformatted("Drag onto a parent or drop at Root.");
        if (item.external)
            ImGui::TextUnformatted("External Buffer (read-only transform)");
        if (item.unusedResource)
            ImGui::TextUnformatted("Unused resource");
        ImGui::EndTooltip();
    }
    if (allowDelete && ImGui::BeginPopupContextItem("PrimContextMenu")) {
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
            ImGui::TextColored(editorTheme().primary,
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


inline constexpr float positionSpeed = 0.01f;
inline constexpr float rotationSpeed = 0.1f;
inline constexpr float scaleSpeed = 0.01f;

inline bool decomposeTransform(const glm::mat4& matrix, glm::vec3& translation,
                               glm::vec3& rotationDegrees, glm::vec3& scale) {
    glm::quat rotation;
    glm::vec3 skew;
    glm::vec4 perspective;
    if (!glm::decompose(matrix, scale, rotation, translation, skew,
                        perspective))
        return false;
    rotationDegrees = Animation::rotationDegrees(rotation);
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
    ImGui::DragFloat3("Translation", &translation.x, positionSpeed);
    ImGui::DragFloat3("Rotation(deg)", &rotationDegrees.x, rotationSpeed, 0.0f, 0.0f,
                      "%.2f");
    ImGui::DragFloat3("Scale", &scale.x, scaleSpeed);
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
