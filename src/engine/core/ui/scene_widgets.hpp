#pragma once

#include <imgui.h>
#include <IconsFontAwesome7.h>
#ifndef GLM_ENABLE_EXPERIMENTAL
#define GLM_ENABLE_EXPERIMENTAL
#endif
#include <glm/gtx/matrix_decompose.hpp>
#include <glm/gtx/quaternion.hpp>
#include <cfloat>
#include <algorithm>

namespace KE::SceneWidgets {

inline bool beginPrimTable() {
    if (!ImGui::BeginTable("ScenePrimTree", 2,
                           ImGuiTableFlags_Resizable | ImGuiTableFlags_RowBg |
                               ImGuiTableFlags_BordersInnerV))
        return false;
    ImGui::TableSetupColumn("Scene", ImGuiTableColumnFlags_WidthStretch, 0.65f);
    ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthStretch, 0.35f);
    ImGui::TableHeadersRow();
    return true;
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

// Keep scene ownership and mutation outside the widgets. The caller supplies
// a stable ImGui ID and balances TreePop for open branches after their
// children.
inline bool visibility(bool& visible, bool editable) {
    ImGui::BeginDisabled(!editable);
    const bool changed = ImGui::Checkbox("##Visible", &visible);
    ImGui::EndDisabled();
    ImGui::SameLine();
    return changed;
}

inline bool treeItem(const char* label, bool selected, bool branch,
                     bool external, bool expanded = false) {
    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow |
                               ImGuiTreeNodeFlags_OpenOnDoubleClick |
                               ImGuiTreeNodeFlags_SpanAvailWidth;
    if (selected)
        flags |= ImGuiTreeNodeFlags_Selected;
    if (expanded)
        flags |= ImGuiTreeNodeFlags_DefaultOpen;
    if (!branch)
        flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    return ImGui::TreeNodeEx("##Prim", flags, "%s%s",
                             external ? ICON_FA_LOCK "  " : "", label);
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
