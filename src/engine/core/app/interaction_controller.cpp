#include "engine/core/app/interaction_controller.hpp"

#include <imgui.h>
#include <ImGuizmo.h>
#include <glm/gtc/type_ptr.hpp>
#include <limits>

#include "engine/scene/types/camera.hpp"

namespace KE {

bool GizmoController::isUsing() const { return _visible && ImGuizmo::IsUsing(); }
bool GizmoController::isOver() const { return _visible && ImGuizmo::IsOver(); }

bool GizmoController::rotationDrag(RotationDrag& drag) const {
    return ImGuizmo::GetRotationDrag(drag.localAxis, drag.radians, glm::value_ptr(drag.worldAxis));
}

bool GizmoController::hasUsableBasis(const glm::mat4& transform) {
    // Compare relative volume so small, uniformly scaled models remain editable.
    const glm::mat3 axes(transform);
    const float volume = glm::length(axes[0]) * glm::length(axes[1]) * glm::length(axes[2]);
    const float det = glm::determinant(axes);
    return std::isfinite(det) && std::abs(det) > std::numeric_limits<float>::epsilon() * volume;
}

void GizmoController::hide() {
    if (isUsing()) {
        ImGuizmo::Enable(false);
        ImGuizmo::Enable(true);
    }
    _visible = false;
}

bool GizmoController::manipulateTransform(Camera& camera, glm::mat4& transform,
                                          float x, float y, float width,
                                          float height,
                                          ImDrawList* drawList) {
    // ImGuizmo inverts the model on every frame, even before a drag starts.
    if (!hasUsableBasis(transform)) {
        hide();
        return false;
    }
    _visible = true;
    ImGuizmo::SetOrthographic(false);
    ImGuizmo::SetGizmoSizeClipSpace(0.1f * scale);
    if (drawList)
        ImGuizmo::SetDrawlist(drawList);
    ImGuizmo::SetRect(x, y, width, height);

    const glm::mat4 view = camera.getViewMatrix();
    const glm::mat4 proj = camera.getProjMatrix();
    ImGuizmo::OPERATION operation = ImGuizmo::TRANSLATE | ImGuizmo::ROTATE;
    switch (_operation) {
    case GizmoOperation::Translate:
        operation = ImGuizmo::TRANSLATE;
        break;
    case GizmoOperation::Rotate:
        operation = ImGuizmo::ROTATE;
        break;
    case GizmoOperation::Scale:
        operation = ImGuizmo::SCALE;
        break;
    case GizmoOperation::TranslateRotate:
        operation = ImGuizmo::TRANSLATE | ImGuizmo::ROTATE;
        break;
    case GizmoOperation::Universal:
        operation = ImGuizmo::TRANSLATE | ImGuizmo::ROTATE | ImGuizmo::SCALE;
        break;
    }
    const ImGuizmo::MODE mode =
        _space == GizmoSpace::Local ? ImGuizmo::LOCAL : ImGuizmo::WORLD;
    return ImGuizmo::Manipulate(glm::value_ptr(view), glm::value_ptr(proj),
                                operation, mode, glm::value_ptr(transform));
}

} // namespace KE
