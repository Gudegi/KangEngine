#include "renderer_widgets.hpp"
#include "scene_colliders.hpp"
#include "geometry/bounds.hpp"
#include "engine/graphics/material/colors.hpp"
#include "engine/scene/types/camera.hpp"
#include <array>
#define IMVIEWGUIZMO_IMPLEMENTATION
#include "ImViewGuizmo.h"
#include "editor_widgets.hpp"
#include "editor_icons.hpp"
#include <cfloat>
#include "camera_view_controls.hpp"
#include "imgui_rhi_renderer.hpp"
#include "engine/core/app/interaction_controller.hpp"
#include "engine/core/app/input_controller.hpp"
#include <IconsFontAwesome7.h>
#include "engine/graphics/renderer/renderer.hpp"
#include "engine/graphics/renderer/rasterizer.hpp"
#include "engine/graphics/renderer/selection_outline_processor.hpp"
#include <algorithm>
#include <cmath>
#include <imgui_internal.h>
#include <map>

namespace KE {

Scene::Prim* SceneColliders::pickBody(Scene::Prim& root,
                                      const glm::mat4& viewProjection,
                                      glm::vec2 ndc) {
    const InspectionRay worldRay(viewProjection, ndc);
    float closest = worldRay.length;
    Scene::Prim* hit = nullptr;
    pickedShapeIdx = -1;
    for (auto* prim : bodies(root)) {
        if (!(prim->isDynamicRigidBody() ? dynamicVisible()
                                         : staticVisible()) ||
            !prim->isActiveInHierarchy())
            continue;
        const auto world = prim->computeWorldMatrix();
        const auto& shapes = prim->getRigidBody()->collisionGeoms;
        for (size_t idx = 0; idx < shapes.size(); ++idx) {
            const auto& shape = shapes[idx];
            // Intersect in shape space so compound offsets and rotations match
            // the displayed surface, even for links without a visual mesh.
            const auto local =
                glm::inverse(inspectionFrame(world, shape.pos, shape.quat));
            Geometry::Ray ray(
                glm::vec3(local * glm::vec4(worldRay.origin, 1)),
                glm::vec3(local * glm::vec4(worldRay.direction, 0)));
            const glm::vec3 half(shape.size[0], shape.size[1], shape.size[2]);
            float distance = 0;
            const bool found =
                shape.type == Asset::CollisionGeomDesc::Type::Box
                    ? Geometry::intersects(ray, Geometry::AABB{-half, half},
                                           distance)
                    : ray.intersectSphere(glm::vec3(0), half.x, distance);
            if (found && distance >= 0 && distance < closest) {
                closest = distance;
                hit = prim;
                pickedShapeIdx = int(idx);
            }
        }
    }
    return hit;
}

bool CameraViewControls::draw(bool pending) {
    const float scale = panelScale();
    const auto next = [scale](float width) {
        if (ImGui::GetItemRectMax().x + width * scale <
            ImGui::GetWindowPos().x + ImGui::GetWindowWidth())
            ImGui::SameLine();
    };
    next(185);
    ImGui::SetNextItemWidth(120.0f * scale);
    const char* aspects[] = {"Free", "16:9", "4:3", "1:1", "Custom"};
    ImGui::Combo("Aspect", &_aspectPreset, aspects, IM_ARRAYSIZE(aspects));
    if (_aspectPreset == 4) {
        next(160);
        ImGui::SetNextItemWidth(100.0f * scale);
        ImGui::DragFloat("Custom", &_customAspect, 0.01f, 0.01f, 100.0f,
                         "%.2f");
    }

    next(195);
    ImGui::SetNextItemWidth(115.0f * scale);
    const char* captures[] = {"Panel", "FHD", "4K", "Custom"};
    ImGui::Combo("Capture", &_capturePreset, captures, IM_ARRAYSIZE(captures));
    if (_capturePreset == 3) {
        next(160);
        ImGui::SetNextItemWidth(90.0f * scale);
        ImGui::InputInt("W", &_customCaptureWidth, 0, 0);
        next(160);
        ImGui::SetNextItemWidth(90.0f * scale);
        ImGui::InputInt("H", &_customCaptureHeight, 0, 0);
        _customCaptureWidth = std::max(1, _customCaptureWidth);
        _customCaptureHeight = std::max(1, _customCaptureHeight);
    }

    next(48);
    ImGui::BeginDisabled(pending);
    const bool screenshotRequested =
        ImGui::Button(ICON_FA_CAMERA "##CameraViewScreenshot");
    EditorWidgets::itemTooltip(pending ? "Saving screenshot..." : "Save Camera View screenshot");
    ImGui::EndDisabled();
    return screenshotRequested;
}

float CameraViewControls::aspect() const {
    const float ratios[] = {0, 16.f / 9.f, 4.f / 3.f, 1.f,
                            std::max(0.01f, _customAspect)};
    return ratios[_aspectPreset];
}

ImVec2 CameraViewControls::captureSize(ImVec2 panelSize) const {
    const ImVec2 sizes[] = {
        panelSize,
        {1920, 1080},
        {3840, 2160},
        {float(_customCaptureWidth), float(_customCaptureHeight)}};
    return sizes[_capturePreset];
}

void CameraViewControls::fit(ImVec2& imageMin, ImVec2& imageSize,
                             float aspectOverride) const {
    const ImVec2 contentMin = ImGui::GetCursorScreenPos();
    const ImVec2 contentSize = ImGui::GetContentRegionAvail();
    imageMin = contentMin;
    imageSize = contentSize;
    if (aspectOverride <= 0)
        aspectOverride = aspect();
    if (aspectOverride > 0.0f && contentSize.x > 1.0f && contentSize.y > 1.0f) {
        const float availableAspect = contentSize.x / contentSize.y;
        if (availableAspect > aspectOverride) {
            imageSize.y = contentSize.y;
            imageSize.x = contentSize.y * aspectOverride;
            imageMin.x += (contentSize.x - imageSize.x) * 0.5f;
        } else {
            imageSize.x = contentSize.x;
            imageSize.y = contentSize.x / aspectOverride;
            imageMin.y += (contentSize.y - imageSize.y) * 0.5f;
        }
    }
}

} // namespace KE

namespace KE::RendererWidgets {
namespace {

glm::vec3 toViewGuizmoSpace(const glm::vec3& value, UpAxis upAxis) {
    // ImViewGuizmo is right-handed, Y-up and -Z-forward. Keep Y-up scenes as
    // they are. The cyclic permutation for Z-up preserves handedness and maps
    // all three positive scene axes to positive gizmo axes.
    if (upAxis == UpAxis::Z)
        return {value.y, value.z, value.x};
    return value;
}

glm::vec3 fromViewGuizmoSpace(const glm::vec3& value, UpAxis upAxis) {
    if (upAxis == UpAxis::Z)
        return {value.z, value.x, value.y};
    return value;
}

} // namespace

bool viewGizmo(Camera& camera, ImVec2 imageMin, ImVec2 imageSize, float scale) {
    const ImGuiStyle& style = ImGui::GetStyle();
    constexpr float viewGuizmoScale = 0.5f;
    ImViewGuizmo::Style& guizmoStyle = ImViewGuizmo::GetStyle();
    guizmoStyle.scale = viewGuizmoScale * scale;
    // In a narrow split, the top axis handle would share the eye's hit area.
    float toolbar = 0.f;
    if (editorTheme().brand && imageSize.x < 24 * ImGui::GetFontSize()) {
        // A narrow two-rig view needs the upper corner clear of the second subject.
        const float span = 2.f * (128.f + guizmoStyle.circleRadius);
        const float corner = std::min(imageSize.x * .24f, imageSize.y * .32f);
        guizmoStyle.scale = std::clamp(corner / span, guizmoStyle.scale * .4f, guizmoStyle.scale);
        const float buttons = 4 * ImGui::GetFrameHeight() + 6 * style.ItemSpacing.x +
                              4 * style.ItemInnerSpacing.x;
        if (imageSize.x < buttons + span * guizmoStyle.scale)
            toolbar = ImGui::GetFrameHeight() + 2 * style.ItemInnerSpacing.y + style.ItemSpacing.y;
    }

    // Rotate() names this argument `position`, but the implementation uses
    // it as the gizmo center. Include the axis-handle radius in the bounds.
    const float guizmoExtent =
        (128.0f + guizmoStyle.circleRadius) * guizmoStyle.scale;
    const float guizmoMargin = style.ItemSpacing.x;
    if (imageSize.x >= 2.0f * (guizmoExtent + guizmoMargin) &&
        imageSize.y >= toolbar + 2.0f * (guizmoExtent + guizmoMargin)) {
        const ImVec2 imageMax(imageMin.x + imageSize.x,
                              imageMin.y + imageSize.y);
        const ImVec2 guizmoCenter(imageMax.x - guizmoExtent - guizmoMargin,
                                  imageMin.y + toolbar + guizmoExtent + guizmoMargin);

        const UpAxis upAxis = camera.getUpAxis();
        // The conversion to gizmo space maps Z-up scene axes to Y/Z/X.
        const auto& theme = editorTheme();
        for (int i = 0; i < 3; ++i) {
            const int axis = upAxis == UpAxis::Z ? (i + 1) % 3 : i;
            guizmoStyle.axisLabels[2 * i] = EditorTheme::axisLabels[2 * axis];
            guizmoStyle.axisLabels[2 * i + 1] = EditorTheme::axisLabels[2 * axis + 1];
            guizmoStyle.axisColors[i] = ImGui::GetColorU32(theme.axes[axis]);
        }
        guizmoStyle.labelColor = ImGui::GetColorU32(theme.onColor);
        guizmoStyle.highlightColor = ImGui::GetColorU32(theme.warning);
        glm::vec3 cameraPosition =
            toViewGuizmoSpace(camera.getCameraPos(), upAxis);
        const glm::vec3 pivot =
            toViewGuizmoSpace(camera.getTargetPos(), upAxis);
        const glm::vec3 lookDirection = pivot - cameraPosition;

        if (glm::length2(lookDirection) > 1.0e-8f) {
            const glm::vec3 cameraUp =
                toViewGuizmoSpace(camera.getCameraUpDir(), upAxis);
            glm::quat cameraRotation = glm::quatLookAt(
                glm::normalize(lookDirection), glm::normalize(cameraUp));

            ImViewGuizmo::BeginFrame();
            ImGui::GetWindowDrawList()->PushClipRect(imageMin, imageMax, true);
            const bool cameraModified = ImViewGuizmo::Rotate(
                cameraPosition, cameraRotation, pivot, guizmoCenter);
            ImGui::GetWindowDrawList()->PopClipRect();

            if (cameraModified) {
                // This Camera is target-based, so keeping the target fixed
                // and applying the new orbit position is sufficient. Its
                // view matrix, pole and azimuth are refreshed by the
                // setter.
                camera.setCameraPos(
                    fromViewGuizmoSpace(cameraPosition, upAxis));
            }
            return ImViewGuizmo::IsUsing() || ImViewGuizmo::IsOver();
        }
    }
    return false;
}

void physicsInspector(PhysicsDisplayOptions& o) {
    const bool panel = editorTheme().brand && !(ImGui::GetCurrentWindow()->Flags & ImGuiWindowFlags_Popup);
    auto swatch = [panel](ColorType type) {
        const auto& c = ColorLibrary::get(type);
        const auto p = ImGui::GetCursorScreenPos();
        const float width = ImGui::GetFontSize() * .65f;
        const auto tint = ImGui::GetColorU32(ImVec4(c.r, c.g, c.b, 1));
        if (panel) {
            const float baseline = ImGui::GetCurrentWindow()->DC.CurrLineTextBaseOffset;
            ImGui::GetWindowDrawList()->AddCircleFilled(
                {p.x + width * .5f, p.y + baseline + ImGui::GetFontSize() * .5f}, width * .45f, tint);
        } else {
            const float y = p.y + (ImGui::GetFrameHeight() - width) * .5f;
            ImGui::GetWindowDrawList()->AddRectFilled({p.x, y}, {p.x + width, y + width}, tint);
        }
        ImGui::Dummy({width, width});
        ImGui::SameLine();
    };
    const auto option = [&](const char* label, bool* value, std::optional<ColorType> color = {}) {
        if (!panel) {
            if (color)
                swatch(*color);
            ImGui::Checkbox(label, value);
            return;
        }
        if (color) {
            const auto& c = ColorLibrary::get(*color);
            const ImVec4 tint(c.r, c.g, c.b, 1.f);
            EditorWidgets::option(label, value, &tint);
        } else {
            EditorWidgets::option(label, value);
        }
    };
    const auto picking = [&]() {
        if (!o.collidersVisible())
            o.pick = false;
        ImGui::BeginDisabled(!o.collidersVisible());
        option(panel ? "Pick colliders" : "Pick Colliders", &o.pick);
        if (panel && !o.collidersVisible())
            EditorWidgets::itemTooltip("Show a collider first to pick it in Inspect mode.");
        ImGui::EndDisabled();
        if (o.pick)
            ImGui::TextDisabled("Inspect mode: pick collision surfaces.");
    };
    if (panel) {
        EditorWidgets::section("Colliders");
        // Mesh edges and simple outlines can be enabled together.
        const auto& style = ImGui::GetStyle();
        const float gap = style.ItemSpacing.x;
        const float minCell = EditorWidgets::buttonWidth("Simple");
        const auto group = [&](const char* name, ColorType tint, bool& mesh, bool& simple) {
            ImGui::PushID(name);
            const float width = ImGui::GetContentRegionAvail().x;
            const float column = ImMax(width * .36f, ImGui::CalcTextSize("Dynamic").x +
                                       ImGui::GetFontSize() + 2 * gap);
            const bool inlineRow = width >= column + gap + 2 * minCell;
            const float start = ImGui::GetCursorPosX();
            if (inlineRow)
                ImGui::AlignTextToFramePadding();
            swatch(tint);
            ImGui::TextUnformatted(name);
            if (inlineRow)
                ImGui::SameLine(start + column);
            const float space = ImGui::GetContentRegionAvail().x;
            const bool pair = space >= 2 * minCell + gap;
            const float cell = pair ? (space - gap) * .5f : space;
            if (EditorWidgets::button("Mesh", mesh ? "selected" : "neutral", cell,
                                      "Toggle collision mesh edges"))
                mesh = !mesh;
            if (pair)
                ImGui::SameLine();
            if (EditorWidgets::button("Simple", simple ? "selected" : "neutral", cell,
                                      "Toggle simple collision outlines"))
                simple = !simple;
            ImGui::PopID();
        };
        group("Static", ColorType::PINK, o.showStatic, o.simpleStatic);
        ImGui::BeginDisabled(!o.hasDynamic);
        group("Dynamic", ColorType::GREEN, o.showDynamic, o.simpleDynamic);
        ImGui::EndDisabled();
        picking();
        EditorWidgets::section("Contacts");
    } else {
        option("Static Colliders", &o.showStatic, ColorType::PINK);
        ImGui::BeginDisabled(!o.hasDynamic);
        option("Dynamic Colliders", &o.showDynamic, ColorType::GREEN);
        ImGui::EndDisabled();
        option("Simple Static Colliders", &o.simpleStatic, ColorType::PINK);
        ImGui::BeginDisabled(!o.hasDynamic);
        option("Simple Dynamic Colliders", &o.simpleDynamic, ColorType::GREEN);
        ImGui::EndDisabled();
        ImGui::Separator();
    }
    ImGui::BeginDisabled(!o.hasContacts);
    option(panel ? "Contact points" : "Contacts", &o.contacts);
    if (panel && !o.hasContacts)
        EditorWidgets::itemTooltip("The current physics source does not report contact points.");
    ImGui::EndDisabled();
    if (o.contacts && o.hasContacts) {
        option("Normal", &o.normal, ColorType::PASTEL_YELLOW);
        if (!panel)
            ImGui::SameLine();
        ImGui::BeginDisabled(!o.hasForce);
        option("Force", &o.force, ColorType::PASTEL_PURPLE);
        option("Contact Mode (estimated)", &o.mode);
        ImGui::EndDisabled();
        if (!o.hasForce)
            ImGui::TextDisabled("Contact forces unavailable");
        if (o.mode && o.hasForce) {
            swatch(ColorType::LIGHT_GRAY);
            ImGui::TextUnformatted("Unloaded");
            EditorWidgets::sameLineIfFits(ImGui::CalcTextSize("Sticking").x + 2 * ImGui::GetFontSize());
            swatch(ColorType::PASTEL_CYAN);
            ImGui::TextUnformatted("Sticking");
            EditorWidgets::sameLineIfFits(ImGui::CalcTextSize("Sliding").x + 2 * ImGui::GetFontSize());
            swatch(ColorType::PASTEL_ORANGE);
            ImGui::TextUnformatted("Sliding");
        }
        ImGui::SliderFloat(panel ? debugField("##Contact scale") : "Contact scale",
                           &o.scale, .01f, 100.f, "%.2f", ImGuiSliderFlags_Logarithmic);
        if (o.force && o.hasForce)
            ImGui::SliderFloat(panel ? debugField("##Force scale") : "Force scale", &o.forceScale, .01f, 100.f,
                               "%.2f", ImGuiSliderFlags_Logarithmic);
        if (o.normal || (o.force && o.hasForce))
            ImGui::SliderFloat(panel ? debugField("##Arrow thickness") : "Arrow thickness", &o.thickness, .25f, 5.f);
        ImGui::TextDisabled("Reported contact points: %zu", o.contactCount);
        if (o.sleepingCount) {
            swatch(ColorType::ROYAL_BLUE);
            ImGui::Text("Sleeping (last sample): %zu", o.sleepingCount);
        }
    }
    if (panel)
        EditorWidgets::section("Center of mass");
    else
        ImGui::Separator();
    ImGui::BeginDisabled(!o.hasCOM);
    option("Body / link COM", &o.bodyCOM, ColorType::PASTEL_YELLOW);
    option("Whole robot COM", &o.robotCOM, ColorType::PASTEL_PURPLE);
    ImGui::EndDisabled();
    if (panel)
        EditorWidgets::section("Coordinate axes");
    ImGui::BeginDisabled(!o.hasFrames);
    option("Body / link axes", &o.bodyAxes);
    option("Joint axes", &o.jointAxes);
    ImGui::EndDisabled();
    if (o.bodyAxes || o.jointAxes)
        ImGui::TextDisabled("X red / Y green / Z blue");
    ImGui::Separator();
    if (!panel)
        picking();
}

void physicsInspectorContents(SceneColliders* colliders,
                              const std::function<void()>& inspector) {
    if (!colliders && !inspector)
        ImGui::TextDisabled("No physics inspection source connected");
    if (colliders) {
        ImGui::PushID("SceneColliders");
        if (inspector)
            ImGui::SeparatorText("Scene");
        physicsInspector(*colliders);
        if (!colliders->contacts) {
            colliders->contactDisplay.reset();
            colliders->contactCount = colliders->sleepingCount = 0;
        }
        ImGui::PopID();
    }
    if (inspector) {
        if (colliders)
            ImGui::SeparatorText("Runtime");
        inspector();
    }
}

// The View popup lives outside the viewport child. Compute both anchors from
// the same image bounds so resizing and letterboxing keep the buttons together.
struct ViewportToolbar {
    float side, label, eye, axes;
    ImVec2 padding, size, viewOffset;
    bool horizontal;

    explicit ViewportToolbar(ImVec2 bounds) {
        const float width = bounds.x;
        const auto& style = ImGui::GetStyle();
        const float gap = style.ItemSpacing.x;
        const bool brand = editorTheme().brand;
        const float frame = ImGui::GetFrameHeight();
        side = brand ? frame : frame + 2 * style.FramePadding.x;
        padding = brand ? style.ItemInnerSpacing : style.WindowPadding;
        const float inspect = ImGui::CalcTextSize(ICON_FA_ARROW_POINTER "  Inspect").x +
                              2 * style.FramePadding.x;
        const float view = ImGui::CalcTextSize(ICON_FA_EYE "  View").x + 2 * style.FramePadding.x;
        axes = brand ? 12 * ImGui::GetFontSize() : 0;
        const float margins = 5 * gap + 4 * padding.x;
        const bool wide = width >= 38 * ImGui::GetFontSize() && bounds.y >= 7 * side;
        horizontal = brand && !wide && width >= 4 * side + margins;
        if (horizontal) {
            const bool labeled = width >= 3 * inspect + view + margins + axes;
            label = labeled ? inspect : 0;
            eye = labeled ? view : 0;
            size = {3 * std::max(label, side) + 2 * gap + 2 * padding.x, side + 2 * padding.y};
            viewOffset = {size.x + gap, 0};
        } else {
            label = (brand ? wide : width >= 8 * inspect) ? inspect : 0;
            eye = (brand ? wide : width >= 8 * view) ? (brand ? inspect : view) : 0;
            size = {std::max(label, side) + 2 * padding.x,
                    3 * side + 2 * style.ItemSpacing.y + 2 * padding.y};
            viewOffset = {0, size.y + gap};
        }
    }
};

void viewMenu(ImVec2 origin, ImVec2 size, bool editor,
              SceneColliders* colliders, const std::function<void()>& inspector,
              const std::function<void()>& renderOutput,
              const std::function<void()>& viewControls) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float margin = style.ItemSpacing.x;
    if (ImGui::GetTopMostPopupModal())
        return;
    const bool brand = editorTheme().brand;
    const float buttonSize = ImGui::GetFrameHeight();
    ImVec2 padding = style.FramePadding;
    ImVec2 offset{};
    float viewWidth = 0;
    if (editor) {
        const ViewportToolbar tools(size);
        if (brand)
            padding = tools.padding;
        offset = tools.viewOffset;
        viewWidth = tools.eye;
    } else if (brand) {
        // Keep the standalone eye's full click target inside a compact frame.
        const float inset = style.ItemInnerSpacing.x * .5f;
        padding = {inset, inset};
    }
    if (size.x < offset.x + std::max(viewWidth, buttonSize) + 2 * (padding.x + margin) ||
        size.y < offset.y + buttonSize + 2 * (padding.y + margin))
        return;

    ImGui::SetNextWindowPos(
        ImVec2(origin.x + margin + offset.x, origin.y + margin + offset.y));
    constexpr ImGuiWindowFlags flags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoFocusOnAppearing;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, padding);
    if (brand)
        ImGui::PushStyleColor(ImGuiCol_WindowBg, BrandStyle::floating);
    const bool visible = ImGui::Begin("##ViewportViewMenu", nullptr, flags);
    if (brand)
        ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    if (visible) {
        const bool labeled = viewWidth > 0;
        const ImVec2 button{labeled ? viewWidth : buttonSize, buttonSize};
        const bool clicked = brand
            ? EditorWidgets::lineButton("##View", EditorWidgets::Icon::Eye,
                                        labeled ? "View" : nullptr, button, false)
            : ImGui::Button(labeled ? ICON_FA_EYE "  View" : ICON_FA_EYE "##View", button);
        if (clicked)
            ImGui::OpenPopup("ViewOptions");
        EditorWidgets::itemTooltip("View");
        if (ImGui::BeginPopup("ViewOptions")) {
            if (viewControls)
                viewControls();
            if (ImGui::BeginMenu("Physics Inspector", colliders || inspector)) {
                physicsInspectorContents(colliders, inspector);
                ImGui::EndMenu();
            }
            if (!colliders && !inspector &&
                ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("No physics inspection source connected");
            if (renderOutput && ImGui::BeginMenu("Viewport Channels")) {
                renderOutput();
                ImGui::EndMenu();
            }
            ImGui::EndPopup();
        }
    }
    ImGui::End();
}

void shortcutHelp(bool& open, bool keyboard, bool playback, bool simulation,
                  bool force, bool recording, bool editor) {
    if (!open)
        return;

    ImGui::SetNextWindowSizeConstraints(ImVec2(360.0f, 0.0f),
                                        ImVec2(FLT_MAX, FLT_MAX));
    if (!ImGui::Begin("Keyboard & Mouse Help", &open,
                      ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::End();
        return;
    }

    const auto shortcut = [](const char* input, const char* action) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted(input);
        ImGui::TableSetColumnIndex(1);
        ImGui::TextWrapped("%s", action);
    };
    const auto section = [](const char* label) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextDisabled("%s", label);
    };

    if (ImGui::BeginTable("ShortcutHelpTable", 2,
                          ImGuiTableFlags_BordersInnerH |
                              ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Input", ImGuiTableColumnFlags_WidthFixed,
                                140.0f);
        ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableHeadersRow();

        section("Camera");
        shortcut("Left drag", "Orbit Camera");
        shortcut("Right drag", "Look Around");
        if (editor) {
            shortcut("Middle drag", "Pan Camera");
            shortcut("F", "Focus on Selected");
        }
        if (keyboard) {
            shortcut("W / S", "Move Up / Down");
            shortcut("A / D", "Move Left / Right");
        }
        shortcut("Mouse wheel", "Dolly Camera");

        section("Interaction");
        shortcut("Left click", "Select / Clear Selection");
        if (force)
            shortcut("Shift + Left drag", "Apply Force (Force Mode)");
        shortcut("Edit mode gizmo", "Transform Object");
        shortcut("Escape", "Cancel / Close");

        section(playback ? "Playback" : "Simulation");
        if (playback) {
            shortcut("Space", "Play / Pause");
        } else if (simulation) {
            shortcut("Enter", "Play / Pause");
            shortcut("Space", "Pause / Step");
        } else {
            shortcut("Enter / Space", "Disabled");
        }

        section("Interface");
        shortcut("?", "Toggle Help");
        shortcut("H", "Toggle UI");
        shortcut("T", "Screenshot");
        if (recording)
            shortcut("Shift + T", "Record Video");
        ImGui::EndTable();
    }
    ImGui::End();
}

void performance(Renderer& renderer, int& statistic, int& window,
                 const std::function<void()>& timingPlot,
                 const std::function<void()>& resourceUsage) {
    bool enabled = renderer.profilerEnabled();
    if (ImGui::Checkbox("Renderer Profiler", &enabled))
        renderer.setProfilerEnabled(enabled);
    const auto frame = renderer.latestFrameProfile();
    if (frame)
        timingPlot();
    else
        ImGui::TextDisabled(
            "Enable Renderer Profiler to collect frame timings.");
    if (resourceUsage)
        resourceUsage();
    if (frame && ImGui::CollapsingHeader("Profiler details")) {
        ImGui::Text("Capture %llu / frame %llu",
                    (unsigned long long)frame->captureId,
                    (unsigned long long)frame->frameIndex);
        ImGui::TextDisabled("RHI counters exclude ImGui");
        const auto& c = frame->counters;
        ImGui::Text("Draws: %llu  Instances: %llu  Triangles: %llu",
                    (unsigned long long)c.drawCalls,
                    (unsigned long long)c.instances,
                    (unsigned long long)c.triangles);
        ImGui::Text(
            "Upload: %llu bytes  Allocations: %llu",
            (unsigned long long)(c.bufferUploadBytes + c.textureUploadBytes),
            (unsigned long long)c.bufferAllocations);
        if (ImGui::TreeNode("Scope statistics")) {
            ImGui::Combo("Statistic", &statistic, "Mean\0Median\0p95\0Max\0");
            ImGui::SliderInt("Recent frames", &window, 1, 240);
            const auto summary = renderer.profileSummary(window);
            ImGui::Text("Capture %llu: %llu frames",
                        (unsigned long long)summary.captureId,
                        (unsigned long long)summary.frameCount);
            ImGui::TextDisabled("Per-frame inclusive sums; "
                                "absent/incomplete scopes excluded");
            if (ImGui::BeginTable("Scope summary", 5,
                                  ImGuiTableFlags_Borders |
                                      ImGuiTableFlags_RowBg)) {
                ImGui::TableSetupColumn("Scope");
                ImGui::TableSetupColumn("ms");
                ImGui::TableSetupColumn("Ready");
                ImGui::TableSetupColumn("Pending");
                ImGui::TableSetupColumn("Unavailable");
                ImGui::TableHeadersRow();
                for (const auto& scope : summary.scopes) {
                    const auto value = statistic == 1   ? scope.medianMs
                                       : statistic == 2 ? scope.p95Ms
                                       : statistic == 3 ? scope.maxMs
                                                        : scope.meanMs;
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::Text("%s %s",
                                scope.domain ==
                                        Backend::ProfileTimingDomain::Cpu
                                    ? "CPU"
                                    : "GPU",
                                scope.path.c_str());
                    ImGui::TableNextColumn();
                    if (value)
                        ImGui::Text("%.3f", *value);
                    else
                        ImGui::TextUnformatted("--");
                    ImGui::TableNextColumn();
                    ImGui::Text("%llu", (unsigned long long)scope.readyFrames);
                    ImGui::TableNextColumn();
                    ImGui::Text("%llu",
                                (unsigned long long)scope.pendingFrames);
                    ImGui::TableNextColumn();
                    ImGui::Text("%llu",
                                (unsigned long long)scope.unavailableFrames);
                }
                ImGui::EndTable();
            }
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("CPU scopes (inclusive)")) {
            ImGui::TextDisabled("Latest frame: total per name / calls; "
                                "expand for individual calls");
            ImGui::TextDisabled(
                "Inclusive times overlap; do not sum different scopes");
            std::map<std::string, std::vector<const Backend::ProfileSample*>>
                groups;
            for (const auto& sample : frame->samples)
                if (sample.domain == Backend::ProfileTimingDomain::Cpu)
                    groups[sample.path].push_back(&sample);
            for (const auto& [path, samples] : groups) {
                double totalMs = 0;
                bool complete = frame->droppedSamples == 0;
                for (const auto* sample : samples) {
                    if (sample->available() && sample->durationMs)
                        totalMs += *sample->durationMs;
                    else
                        complete = false;
                }
                // The path, rather than changing timings/counts, owns the
                // ImGui ID so expansion survives subsequent frames.
                const bool expanded =
                    complete
                        ? ImGui::TreeNodeEx(
                              path.c_str(), ImGuiTreeNodeFlags_None,
                              "%s: %.3f ms (%zu calls)", path.c_str(), totalMs,
                              samples.size())
                        : ImGui::TreeNodeEx(path.c_str(),
                                            ImGuiTreeNodeFlags_None,
                                            "%s: total unavailable (%zu calls)",
                                            path.c_str(), samples.size());
                if (!expanded)
                    continue;
                if (frame->droppedSamples)
                    ImGui::TextDisabled(
                        "Capture overflow: some calls may be missing");
                for (const auto* sample : samples) {
                    const char* parent = "root";
                    if (sample->parentSampleId &&
                        *sample->parentSampleId < frame->samples.size())
                        parent = frame->samples[*sample->parentSampleId]
                                     .path.c_str();
                    if (sample->available() && sample->durationMs)
                        ImGui::Text("#%llu: %.3f ms (in %s)",
                                    (unsigned long long)sample->sampleId,
                                    *sample->durationMs, parent);
                    else
                        ImGui::TextDisabled(
                            "#%llu: %s (in %s)",
                            (unsigned long long)sample->sampleId,
                            sample->status ==
                                    Backend::ProfileSampleStatus::Pending
                                ? "pending"
                                : "unavailable",
                            parent);
                }
                ImGui::TreePop();
            }
            ImGui::TreePop();
        }
        const auto capabilities = renderer.profilerCapabilities();
        if (!capabilities.passTimestamps) {
            ImGui::TextDisabled("GPU pass timing unavailable");
        } else if (ImGui::TreeNode("GPU timings (inclusive)")) {
            const auto history = renderer.frameProfileHistory();
            auto found = std::find_if(
                history.rbegin(), history.rend(), [&](const auto& f) {
                    return f->captureId == frame->captureId && f->finalized &&
                           std::any_of(
                               f->samples.begin(), f->samples.end(),
                               [](const auto& sample) {
                                   return sample.domain ==
                                              Backend::ProfileTimingDomain::
                                                  Gpu &&
                                          sample.available();
                               });
                });
            if (found == history.rend())
                ImGui::TextUnformatted("Waiting for GPU results");
            else {
                ImGui::Text("Measured frame %llu",
                            (unsigned long long)(*found)->frameIndex);
                if ((*found)->gpuLatencyFrames)
                    ImGui::Text("Result delay: %u frames",
                                *(*found)->gpuLatencyFrames);
                else
                    ImGui::TextDisabled("Some GPU scopes unavailable");
                for (const auto& sample : (*found)->samples)
                    if (sample.domain == Backend::ProfileTimingDomain::Gpu &&
                        sample.available())
                        ImGui::Text("%s: %.3f ms", sample.path.c_str(),
                                    *sample.durationMs);
            }
            if (capabilities.externalTimestamps)
                ImGui::TextDisabled(
                    "Frame: GL interval before swap, includes idle gaps");
            else
                ImGui::TextDisabled("Whole-frame/UI/native timing unavailable");
            ImGui::TextDisabled(
                "Excludes present/CUDA timing; do not sum scopes");
            ImGui::TreePop();
        }
    }
}

const char* debugField(const char* id, float minWidthEm) {
    return EditorWidgets::fieldId(id, minWidthEm, 10.f * ImGui::GetFontSize());
}

bool cameraMoveSpeed(float& speed, const char* label, bool relative) {
    const char* id = label ? label : debugField("##Camera Move Speed");
    if (relative) {
        // Keep the stored setting compatible with fixed-speed application cameras.
        float factor = speed / InputController::defaultMoveSpeed;
        if (!ImGui::DragFloat(id, &factor, .01f,
                              0.f, maxMoveSpeed / InputController::defaultMoveSpeed,
                              "%.2fx", ImGuiSliderFlags_AlwaysClamp))
            return false;
        speed = factor * InputController::defaultMoveSpeed;
        return true;
    }
    return ImGui::DragFloat(id, &speed, .2f,
                            0.f, maxMoveSpeed, label ? "%.2f units/s" : "%.2f",
                            label ? ImGuiSliderFlags_AlwaysClamp : 0);
}

void selectionOutline(SelectionOutlineConfig& config,
                      const char* (*label)(const char*)) {
    if (label)
        ImGui::Checkbox(label("##Enabled"), &config.enabled);
    else
        EditorWidgets::checkbox("Selection Outline", &config.enabled);
    ImGui::ColorEdit4(label ? label("##Color") : debugField("##Selection Outline Color", 12.5f),
                      &config.color.x);
    ImGui::SliderFloat(label ? label("##Radius") : debugField("##Selection Outline Radius"),
                       &config.radius, minOutlineRadius, maxOutlineRadius, "%.1f px",
                       ImGuiSliderFlags_AlwaysClamp);
}

namespace {
void pushRenderWidth() {
    constexpr float minControlRatio = 0.48f;
    constexpr float labelWidthEm = 10.5f;
    const float available = ImGui::GetContentRegionAvail().x;
    ImGui::PushItemWidth(
        std::max(available * minControlRatio,
                 available - ImGui::GetFontSize() * labelWidthEm));
}

void backgroundControls(Renderer& renderer) {
    auto* rasterizer = renderer.rasterizer();
    auto background = renderer.settings().background;
    const ImGuiColorEditFlags colorFlags =
        rasterizer ? ImGuiColorEditFlags_None : ImGuiColorEditFlags_NoAlpha;
    bool groundChanged = EditorWidgets::option("Show Grid", &background.showGrid);
    const float colorWidth = rasterizer ? 12.5f : 10.f;
    groundChanged |= ImGui::ColorEdit4(debugField("##Grid Color", colorWidth),
                                       &background.gridColor.x, colorFlags);
    if (ImGui::ColorEdit4(debugField("##Background Color", colorWidth), &background.backgroundColor.x,
                          colorFlags))
        renderer.setBackgroundColor(background.backgroundColor);
    groundChanged |= ImGui::ColorEdit4(
        debugField("##Checker A", colorWidth), &background.checkerColor1.x, colorFlags);
    groundChanged |= ImGui::ColorEdit4(
        debugField("##Checker B", colorWidth), &background.checkerColor2.x, colorFlags);
    if (rasterizer) {
        const char* groundShadingLabels[] = {"Phong", "PBR"};
        int groundShading = static_cast<int>(background.groundShadingModel);
        if (ImGui::Combo(debugField("##Ground Shading"), &groundShading,
                         groundShadingLabels, 2)) {
            background.groundShadingModel =
                static_cast<GroundShadingModel>(groundShading);
            groundChanged = true;
        }
    }
    groundChanged |= ImGui::SliderFloat(
        debugField("##Ground Metallic"), &background.groundMetallic, 0.0f, 1.0f);
    groundChanged |= ImGui::SliderFloat(
        debugField("##Ground Roughness"), &background.groundRoughness, 0.04f, 1.0f);
    groundChanged |= ImGui::DragFloat(debugField("##Grid Scale"), &background.gridScale,
                                      0.05f, 0.05f, 20.0f);
    groundChanged |=
        ImGui::DragFloat(debugField("##Grid Line Width"), &background.gridLineWidth,
                         0.001f, 0.001f, 0.49f);
    if (rasterizer)
        groundChanged |= ImGui::SliderFloat(
            debugField("##Grid Emission"), &background.gridEmission, 0.0f, 2.0f);
    if (groundChanged)
        renderer.setGroundStyle(background);
}

void exposureControls(Renderer& renderer) {
    auto& rendererSettings = renderer.settings();
    if (EditorWidgets::disclosure("Exposure", "", true)) {
        float exposure = rendererSettings.exposure;
        if (ImGui::SliderFloat(debugField("##Linear Exposure"), &exposure, 0.0f, 5.0f))
            renderer.setExposure(exposure);
    }

    if (renderer.rasterizer() && EditorWidgets::disclosure("Post Processing", "", true)) {
        ImGui::SliderFloat(debugField("##Gamma Correction"), &rendererSettings.gamma, 0.f,
                           5.f);
        const char* toneMapLabels[] = {"None", "Reinhard Simple", "Exponential",
                                       "ACES Narkowicz", "ACES Hill"};
        int toneMapMode = static_cast<int>(rendererSettings.toneMapMode);
        if (ImGui::Combo(debugField("##Tone Mapping"), &toneMapMode, toneMapLabels, 5)) {
            rendererSettings.toneMapMode =
                static_cast<ToneMapMode>(toneMapMode);
        }
        if (rendererSettings.toneMapMode != ToneMapMode::None) {
            ImGui::SliderFloat(debugField("##Tone Map Exposure"),
                               &rendererSettings.toneMapExposure, 0.f, 5.f);
        }
        EditorWidgets::option("Bloom", &rendererSettings.bloom.enabled);
        if (rendererSettings.bloom.enabled) {
            ImGui::SliderFloat(debugField("##Bloom Threshold"),
                               &rendererSettings.bloom.threshold, 0.0f, 10.0f);
            ImGui::SliderFloat(debugField("##Bloom Intensity"),
                               &rendererSettings.bloom.intensity, 0.0f, 2.0f);
            ImGui::SliderInt(debugField("##Bloom Iterations"),
                             &rendererSettings.bloom.iterations, 0, 16);
            ImGui::SliderInt(debugField("##Bloom Downsample"),
                             &rendererSettings.bloom.downsample, 1, 8);
        }
    }
}

void cascadeTint(Rasterizer& rasterizer) {
    bool tint = rasterizer.getDebugCsmCascadeTint();
    if (EditorWidgets::checkbox("Debug CSM Cascade Tint", &tint))
        rasterizer.setDebugCsmCascadeTint(tint);
}

void shadowControls(Rasterizer* rasterizer, bool diagnostics) {
    if (rasterizer && EditorWidgets::disclosure("Shadows")) {
        float distance = rasterizer->getShadowDistance();
        if (ImGui::SliderFloat(debugField("##Shadow Distance"), &distance, 0.0f, 300.0f)) {
            rasterizer->setShadowDistance(distance);
        }
        ImGui::SetItemTooltip("Set to zero to disable shadows.");
        int pcfSamples = rasterizer->getShadowPcfSamples();
        if (ImGui::SliderInt(debugField("##Shadow PCF Samples"), &pcfSamples, 1, 16)) {
            rasterizer->setShadowPcfSamples(pcfSamples);
        }

        bool useCsm = rasterizer->getUseCsm();
        if (EditorWidgets::option("Use CSM", &useCsm)) {
            rasterizer->setUseCsm(useCsm);
        }
        if (useCsm) {
            int cascadeCount = rasterizer->getCascadeCount();
            if (ImGui::SliderInt(debugField("##CSM Cascade Count"), &cascadeCount, 1,
                                 Rasterizer::MaxShadowCascades)) {
                rasterizer->setCascadeCount(cascadeCount);
            }
            float cascadeLambda = rasterizer->getCascadeLambda();
            if (ImGui::SliderFloat(debugField("##CSM Cascade Lambda"), &cascadeLambda, 0.0f,
                                   1.0f)) {
                rasterizer->setCascadeLambda(cascadeLambda);
            }
            bool useTightShadowFit = rasterizer->getUseTightShadowFit();
            if (EditorWidgets::option("Tight Shadow Fit", &useTightShadowFit)) {
                rasterizer->setUseTightShadowFit(useTightShadowFit);
            }
            if (diagnostics)
                cascadeTint(*rasterizer);
        }
    }
}

void qualityPreset(Rasterizer& rasterizer, BloomConfig& bloom) {
    struct Preset {
        const char* name;
        int samples, iterations, downsample;
    };
    constexpr Preset presets[] = {
        {"Preview", 2, 2, 4}, {"Balanced", 8, 4, 2}, {"High", 16, 6, 1}};
    const auto matches = [&](const Preset& preset) {
        return rasterizer.getShadowPcfSamples() == preset.samples &&
               bloom.iterations == preset.iterations &&
               bloom.downsample == preset.downsample;
    };
    const char* current = "Custom";
    for (const auto& preset : presets)
        if (matches(preset))
            current = preset.name;
    if (ImGui::BeginCombo(debugField("##Quality"), current)) {
        for (const auto& preset : presets) {
            if (ImGui::Selectable(preset.name, matches(preset))) {
                rasterizer.setShadowPcfSamples(preset.samples);
                bloom.iterations = preset.iterations;
                bloom.downsample = preset.downsample;
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("Adjust shadow filtering and bloom sampling.");
}
} // namespace

void renderSettings(Renderer& renderer) {
    pushRenderWidth();
    auto* rasterizer = renderer.rasterizer();
    if (rasterizer)
        qualityPreset(*rasterizer, renderer.settings().bloom);
    else {
        ImGui::BeginDisabled();
        ImGui::TextWrapped("Quality, post processing and shadows require the native renderer.");
        ImGui::EndDisabled();
    }
    exposureControls(renderer);
    shadowControls(rasterizer, false);
    if (EditorWidgets::disclosure("Background and grid"))
        backgroundControls(renderer);
    ImGui::PopItemWidth();
}

void debug(Renderer& renderer, bool topDown, bool* wireframe,
           const std::function<void()>& interaction,
           const std::function<void()>& lighting, bool separateSettings) {
    pushRenderWidth();
    Rasterizer* rasterizer = renderer.rasterizer();
    if (EditorWidgets::disclosure("Controls", "", true)) {
        if (wireframe && renderer.capabilities().wireframe)
            EditorWidgets::checkbox("Wireframe", wireframe);
        if (!separateSettings) {
            ImGui::SeparatorText("Background");
            backgroundControls(renderer);
        }
        interaction();
    }
    if (!separateSettings)
        exposureControls(renderer);
    if (renderer.capabilities().selectionOutline &&
        EditorWidgets::disclosure("Selection")) {
        if (auto* outline = renderer.selectionOutline())
            selectionOutline(outline->config());
    }

    lighting();

    if (!separateSettings)
        shadowControls(rasterizer, true);
    ImGui::PopItemWidth();
    if (!rasterizer)
        return;

    if (EditorWidgets::disclosure("Diagnostics")) {
        if (separateSettings && rasterizer->getUseCsm())
            cascadeTint(*rasterizer);
        bool frustumCulling = rasterizer->isFrustumCullingEnabled();
        if (EditorWidgets::checkbox("Frustum Culling", &frustumCulling)) {
            rasterizer->setFrustumCullingEnabled(frustumCulling);
        }
        bool debugRenderAABB = rasterizer->getDebugRenderAABB();
        if (EditorWidgets::checkbox("Show Render AABB", &debugRenderAABB)) {
            rasterizer->setDebugRenderAABB(debugRenderAABB);
        }
        if (frustumCulling) {
            // Batch = one instancer/draw group. Instance = one transform inside
            // that batch, culled by its world AABB.
            const auto count = [](const char* label, int culled, int total) {
                if (editorTheme().brand) {
                    const float em = ImGui::GetFontSize();
                    EditorWidgets::fieldLabel(label, 5.f * em, false, 10.f * em);
                    ImGui::TextWrapped("%d / %d", culled, total);
                } else {
                    ImGui::Text("%s %d / %d", label, culled, total);
                }
            };
            count("Culled Batches", rasterizer->getCullingCulledBatches(),
                  rasterizer->getCullingTotalBatches());
            count("Culled Instances", rasterizer->getCullingCulledInstances(),
                  rasterizer->getCullingTotalInstances());
        }
    }

    if (EditorWidgets::disclosure("Shadow Map Preview")) {
        if (rasterizer->getUseCsm()) {
            const int cascadeCount = rasterizer->getCascadeCount();
            ImGui::Text("CSM Shadow Maps");
            const float cell = ImGui::CalcTextSize("Cascade 0 4096x4096").x + 2 * ImGui::GetStyle().CellPadding.x;
            const int columns = ImGui::GetContentRegionAvail().x < 2 * cell ? 1 : 2;
            if (ImGui::BeginTable("CSMShadowMapPreview", columns)) {
                for (int i = 0; i < cascadeCount; ++i) {
                    auto* cascadeFbo = rasterizer->getCascadeShadowFbo(i);
                    if (!cascadeFbo)
                        continue;
                    auto* depthTex = cascadeFbo->getDepthTexture();
                    if (!depthTex)
                        continue;
                    ImGui::TableNextColumn();
                    ImGui::TextWrapped("Cascade %d %dx%d", i, depthTex->getWidth(),
                                       depthTex->getHeight());
                    const float side = ImGui::GetContentRegionAvail().x;
                    ImGui::Image(
                        ImGuiRhiRenderer::current().textureId(depthTex),
                        ImVec2(side, side), ImVec2(0, topDown ? 0 : 1),
                        ImVec2(1, topDown ? 1 : 0));
                }
                ImGui::EndTable();
            }
        } else {
            auto* shadowFbo = rasterizer->getShadowFbo();
            if (shadowFbo) {
                auto* depthTex = shadowFbo->getDepthTexture();
                if (depthTex) {
                    ImGui::Text("Shadow Map %dx%d", depthTex->getWidth(),
                                depthTex->getHeight());
                    ImGui::Image(
                        ImGuiRhiRenderer::current().textureId(depthTex),
                        ImVec2(128, 128), ImVec2(0, topDown ? 0 : 1),
                        ImVec2(1, topDown ? 1 : 0));
                }
            }
        }
    }
}

bool openFolder(const char* folderUri) {
    auto open = ImGui::GetPlatformIO().Platform_OpenInShellFn;
    return open && open(GImGui, folderUri);
}

bool RenderResultView::select(bool hasPrevious) {
    if (!GImGui || !GImGui->WithinFrameScope)
        return false;
    const bool before = _previous;
    if (editorTheme().brand) {
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float width = ImMax(1.f, (ImGui::GetContentRegionAvail().x - gap) * .5f);
        const bool narrow = width < EditorWidgets::buttonWidth("B  Previous");
        if (EditorWidgets::button(narrow ? "A" : "A  Latest", _previous ? "quiet" : "selected",
                                  width, "Latest render"))
            _previous = false;
        ImGui::SameLine();
        ImGui::BeginDisabled(!hasPrevious);
        if (EditorWidgets::button(narrow ? "B" : "B  Previous", _previous ? "selected" : "quiet",
                                  width, hasPrevious ? "Previous render" : nullptr))
            _previous = true;
        ImGui::EndDisabled();
    } else {
        if (ImGui::RadioButton("A Latest", !_previous))
            _previous = false;
        ImGui::SameLine();
        ImGui::BeginDisabled(!hasPrevious);
        if (ImGui::RadioButton("B Previous", _previous))
            _previous = true;
        ImGui::EndDisabled();
    }
    if (!hasPrevious)
        EditorWidgets::itemTooltip("Render the same frame again to compare.");
    if (before != _previous)
        _status = nullptr;
    return _previous;
}

void RenderResultView::draw(Backend::Texture* texture, std::string path,
                            const char* folderUri, int frame, bool hasAlpha) {
    if (!GImGui || !GImGui->WithinFrameScope)
        return;
    const bool compact = editorTheme().brand && texture &&
        ImGui::GetContentRegionAvail().y < 8 * ImGui::GetFrameHeightWithSpacing();
    if (compact) {
        if (EditorWidgets::button("File and zoom...", "neutral", -1.f))
            ImGui::OpenPopup("##ResultTools");
        ImGui::SetNextWindowSizeConstraints({18 * ImGui::GetFontSize(), 0}, {FLT_MAX, FLT_MAX});
    }
    float steps = 0.f;
    if (!compact || ImGui::BeginPopup("##ResultTools")) {
        if (texture) {
            const int width = texture->getWidth(), height = texture->getHeight();
            if (frame >= 0)
                ImGui::TextDisabled("%d x %d    Frame %d", width, height, frame);
            else
                ImGui::TextDisabled("%d x %d    Still", width, height);
        }
        ImGui::SetNextItemWidth(-1.f);
        ImGui::InputText("##ResultPath", path.data(), path.size() + 1,
                         ImGuiInputTextFlags_ReadOnly | ImGuiInputTextFlags_AutoSelectAll);
        ImGui::SetItemTooltip("%s", path.c_str());
        if (ImGui::Button("Copy Path")) {
            ImGui::SetClipboardText(path.c_str());
            _status = "Copied";
        }
        EditorWidgets::sameLineIfFits(EditorWidgets::buttonWidth("Open Folder"));
        if (ImGui::Button("Open Folder")) {
            _status = openFolder(folderUri) ? nullptr : "Cannot open folder";
        }
        if (_status) {
            EditorWidgets::sameLineIfFits(ImGui::CalcTextSize(_status).x);
            ImGui::TextDisabled("%s", _status);
        }
        if (texture) {
            ImGui::Separator();
            if (ImGui::Button("Fit")) {
                _zoom = 1.f;
                _pan = {};
            }
            ImGui::SameLine();
            if (ImGui::Button(" - "))
                steps = -1.f;
            ImGui::SameLine();
            if (ImGui::Button(" + "))
                steps = 1.f;
            EditorWidgets::sameLineIfFits(ImGui::CalcTextSize("1000% of fit").x);
            ImGui::TextDisabled("%.0f%% of fit", _zoom * 100.f);
        }
        if (compact)
            ImGui::EndPopup();
    }
    if (!texture)
        return;

    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 area = ImGui::GetContentRegionAvail();
    if (area.x <= 1.f || area.y <= 1.f)
        return;
    ImVec2 start, size;
    CameraViewControls{}.fit(start, size, float(texture->getWidth()) / texture->getHeight());
    ImGui::InvisibleButton("##ResultImage", area);
    ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
    const auto& io = ImGui::GetIO();
    const ImVec2 center(start.x + size.x / 2, start.y + size.y / 2);
    ImVec2 anchor, drag;
    if (ImGui::IsItemHovered() && io.MouseWheel != 0.f) {
        steps = io.MouseWheel;
        anchor = {io.MousePos.x - center.x, io.MousePos.y - center.y};
    }
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left))
        drag = io.MouseDelta;

    const float before = _zoom;
    if (steps != 0.f)
        _zoom = std::clamp(_zoom * std::pow(1.25f, steps), 0.25f, 32.f);
    // Clamp only the visible offset when the other image has less room to pan.
    auto offset = [&](float& pan, float fit, float extent, float pivot, float delta) {
        auto limit = [&](float value, float zoom) {
            const float bound = std::max(0.f, 0.5f * (1.f - extent / (fit * zoom)));
            return std::clamp(value, -bound, bound);
        };
        float visible = limit(pan, before);
        if (before != _zoom || delta != 0.f) {
            // Hold the pixel under the pointer fixed while zooming.
            const float shift = pivot * (1.f / _zoom - 1.f / before) + delta / _zoom;
            visible = limit(visible + shift / fit, _zoom);
            pan = visible;
        }
        return visible * fit * _zoom;
    };
    const float x = center.x + offset(_pan.x, size.x, area.x, anchor.x, drag.x);
    const float y = center.y + offset(_pan.y, size.y, area.y, anchor.y, drag.y);
    const ImVec2 half(size.x * _zoom / 2, size.y * _zoom / 2);
    const ImVec2 min(x - half.x, y - half.y);
    const ImVec2 max(x + half.x, y + half.y);
    const ImVec2 end(origin.x + area.x, origin.y + area.y);
    auto* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(origin, end, true);
    if (hasAlpha)
        ImGui::RenderColorRectWithAlphaCheckerboard(
            draw, ImMax(min, origin), ImMin(max, end), 0, ImGui::GetFontSize() * 0.65f, {});
    draw->AddImage(ImGuiRhiRenderer::current().textureId(texture), min, max);
    draw->PopClipRect();
}

void viewport(Backend::Texture* texture, bool topDown, ImVec2& contentMin,
              ImVec2& contentSize, ImVec2& imageMin, ImVec2& imageSize) {
    contentMin = ImGui::GetCursorScreenPos();
    contentSize = ImGui::GetContentRegionAvail();

    const ImVec2 max(contentMin.x + contentSize.x,
                     contentMin.y + contentSize.y);
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(contentMin, max,
                            ImGui::GetColorU32(ImGuiCol_WindowBg));
    drawList->AddRect(contentMin, max, ImGui::GetColorU32(ImGuiCol_Border));

    imageMin = contentMin;
    imageSize = contentSize;
    if (texture && texture->getWidth() > 0 && texture->getHeight() > 0 &&
        contentSize.x > 1.0f && contentSize.y > 1.0f) {
        const float textureAspect = static_cast<float>(texture->getWidth()) /
                                    static_cast<float>(texture->getHeight());
        CameraViewControls{}.fit(imageMin, imageSize, textureAspect);
        ImGui::SetCursorScreenPos(imageMin);
        ImGui::Image(ImGuiRhiRenderer::current().textureId(texture), imageSize,
                     topDown ? ImVec2(0, 0) : ImVec2(0, 1),
                     topDown ? ImVec2(1, 1) : ImVec2(1, 0));
    }

    ImGui::SetCursorScreenPos(contentMin);
    const ImVec2 buttonSize(std::max(contentSize.x, 1.0f),
                            std::max(contentSize.y, 1.0f));
    ImGui::Dummy(buttonSize);
}

namespace {

bool toolButton(const char* label, const char* tooltip, float side, bool active,
                bool enabled = true, float width = 0) {
    ImGui::BeginDisabled(!enabled);
    ImGui::PushStyleColor(ImGuiCol_Button, active ? EditorWidgets::selectionFill()
                                                 : ImGui::GetStyleColorVec4(ImGuiCol_ChildBg));
    const bool clicked = ImGui::Button(label, ImVec2(std::max(width, side), side));
    ImGui::PopStyleColor();
    if (active && !editorTheme().brand)
        EditorWidgets::markSelected();
    EditorWidgets::itemTooltip(tooltip);
    ImGui::EndDisabled();
    return clicked;
}

void interactionButtons(InteractionMode& mode, GizmoController& gizmo,
                        float side, bool inspect, bool edit, float width = 0) {
    if (toolButton(width ? ICON_FA_ARROW_POINTER "  Inspect" : ICON_FA_ARROW_POINTER "##InspectMode",
                   "Inspect", side,
                   mode == InteractionMode::Inspect, inspect, width))
        mode = InteractionMode::Inspect;
    if (toolButton(width ? ICON_FA_UP_DOWN_LEFT_RIGHT "  Edit" : ICON_FA_UP_DOWN_LEFT_RIGHT "##EditMode",
                   "Edit Transform (Move and Rotate)", side,
                   mode == InteractionMode::Edit &&
                       gizmo.operation() != GizmoOperation::Scale,
                   edit, width)) {
        mode = InteractionMode::Edit;
        gizmo.setOperation(GizmoOperation::TranslateRotate);
    }
}

void transformOptions(GizmoController& gizmo, float side, bool allowScale) {
    const bool scale = gizmo.operation() == GizmoOperation::Scale;
    const char* scaleTip = allowScale ? "Scale"
        : "Rigid bodies require unit scale. Scale a visual child instead.";
    if (toolButton(ICON_FA_MAXIMIZE "##Scale", scaleTip, side, scale, allowScale))
        gizmo.setOperation(scale ? GizmoOperation::TranslateRotate
                                 : GizmoOperation::Scale);

    // ImGuizmo always scales along local axes. Keep the move/rotate space
    // intact.
    ImGui::SameLine();
    const bool local = scale || gizmo.space() == GizmoSpace::Local;
    if (toolButton(local ? ICON_FA_CUBE "###Space" : ICON_FA_GLOBE "###Space",
                   scale ? "Scale uses local axes"
                   : local ? "Local axes (switch to World)"
                         : "World axes (switch to Local)",
                   side, local, !scale))
        gizmo.setSpace(local ? GizmoSpace::World : GizmoSpace::Local);
}

} // namespace

InteractionMode transformMenuBar(InteractionMode mode, GizmoController& gizmo,
                                 bool allowScale) {
    const float side = ImGui::GetFrameHeight();
    interactionButtons(mode, gizmo, side, true, true);
    if (mode == InteractionMode::Edit)
        transformOptions(gizmo, side, allowScale);
    return mode;
}

InteractionMode viewportToolbox(ImVec2 origin, ImVec2 size,
                                InteractionMode mode, GizmoController& gizmo,
                                ViewportTools enabled,
                                const char* cameraLabel, ImVec2* bottomToolSize) {
    if (bottomToolSize)
        *bottomToolSize = {};
    const ImGuiStyle& style = ImGui::GetStyle();
    const float margin = style.ItemSpacing.x;
    const ViewportToolbar tools(size);
    const float side = tools.side, width = tools.label;
    const ImVec2 toolboxSize = tools.size;
    if (toolboxSize.x + margin * 2 > size.x ||
        toolboxSize.y + margin * 2 > size.y)
        return mode;

    const ImVec2 pos(origin.x + margin, origin.y + margin);
    ImGui::SetCursorScreenPos(pos);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, tools.padding);
    const bool brand = editorTheme().brand;
    ImGui::PushStyleColor(ImGuiCol_ChildBg, brand ? BrandStyle::floating
                                                  : ImGui::GetStyleColorVec4(ImGuiCol_WindowBg));
    constexpr auto flags =
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    if (ImGui::BeginChild("ViewportToolbox", toolboxSize,
                          ImGuiChildFlags_Borders, flags)) {
        if (brand) {
            using EditorWidgets::Icon;
            const auto choose = [&](Icon icon, const char* label, InteractionMode target,
                                    bool allowed, const char* hint) {
                ImGui::PushID(label);
                ImGui::BeginDisabled(!allowed);
                if (EditorWidgets::lineButton("##mode", icon, width ? label : nullptr,
                                              {std::max(width, side), side}, mode == target)) {
                    mode = target;
                    if (mode == InteractionMode::Edit)
                        gizmo.setOperation(GizmoOperation::TranslateRotate);
                }
                EditorWidgets::itemTooltip(!enabled.inspect ? "Picking unavailable on this backend"
                    : allowed ? hint
                    : target == InteractionMode::Edit ? enabled.editRestriction
                    : "Force requires an active physics simulation");
                ImGui::EndDisabled();
                ImGui::PopID();
            };
            choose(Icon::Inspect, "Inspect", InteractionMode::Inspect, enabled.inspect, "Inspect selection");
            if (tools.horizontal) ImGui::SameLine();
            choose(Icon::Axes, "Edit", InteractionMode::Edit, enabled.edit, "Edit transform");
            if (tools.horizontal) ImGui::SameLine();
            choose(Icon::Bolt, "Force", InteractionMode::Force, enabled.force, "Apply force by dragging");
        } else {
            interactionButtons(mode, gizmo, side, enabled.inspect, enabled.edit, width);
            if (toolButton(width ? ICON_FA_HAND_FIST "  Force" : ICON_FA_HAND_FIST "##ForceMode",
                           "Apply Force", side, mode == InteractionMode::Force, enabled.force, width))
                mode = InteractionMode::Force;
        }
    }
    ImGui::EndChild();

    const float nextX = pos.x + toolboxSize.x + style.ItemSpacing.x;
    const float labelX = tools.horizontal
        ? nextX + std::max(side, tools.eye) + 2 * tools.padding.x + margin : nextX;
    const ImVec2 optionsSize(2 * side + style.ItemSpacing.x +
                                 2 * style.WindowPadding.x,
                             side + 2 * style.WindowPadding.y);
    const bool bottom = brand && size.y > 4 * optionsSize.y;
    const auto options = bottom
        ? ImVec2(origin.x + (size.x - optionsSize.x) * .5f,
                 origin.y + size.y - optionsSize.y - margin)
        : tools.horizontal
        ? ImVec2(pos.x, pos.y + toolboxSize.y + style.ItemSpacing.y)
        : ImVec2(nextX, pos.y + side + style.ItemSpacing.y);
    if (enabled.edit && mode == InteractionMode::Edit &&
        options.x + optionsSize.x + margin <= origin.x + size.x &&
        options.y + optionsSize.y <= origin.y + size.y) {
        if (bottom && bottomToolSize)
            *bottomToolSize = optionsSize;
        ImGui::SetCursorScreenPos(options);
        if (ImGui::BeginChild("TransformOptions", optionsSize,
                              ImGuiChildFlags_Borders, flags))
            transformOptions(gizmo, side, enabled.scale);
        ImGui::EndChild();
    }
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    if (cameraLabel && *cameraLabel) {
        const ImVec2 text = ImGui::CalcTextSize(cameraLabel);
        const ImVec2 pad = style.FramePadding;
        const float x = brand ? origin.x + size.x - tools.axes - text.x - 2 * pad.x - margin : labelX;
        const float right = x + text.x + 2 * pad.x;
        if (x >= labelX && right + margin <= origin.x + size.x) {
            auto* draw = ImGui::GetWindowDrawList();
            const ImVec2 end(right, pos.y + ImGui::GetFrameHeight());
            if (brand)
                EditorWidgets::floatingPanel(draw, {x, pos.y}, end);
            else
                draw->AddRectFilled({x, pos.y}, end, ImGui::GetColorU32(ImGuiCol_WindowBg), style.FrameRounding);
            draw->AddText({x + pad.x, pos.y + pad.y},
                          ImGui::GetColorU32(ImGuiCol_Text), cameraLabel);
        }
    }
    return mode;
}

} // namespace KE::RendererWidgets
