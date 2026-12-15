#pragma once

#include <imgui.h>
#include <IconsFontAwesome7.h>
#include "engine/scene/native/prim.hpp"
#include "scene_tree.hpp"
#include <string_view>
#ifndef GLM_ENABLE_EXPERIMENTAL
#define GLM_ENABLE_EXPERIMENTAL
#endif
#include <glm/gtx/matrix_decompose.hpp>
#include <glm/gtx/quaternion.hpp>
#include <cfloat>
#include <algorithm>

namespace KE::SceneWidgets {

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
