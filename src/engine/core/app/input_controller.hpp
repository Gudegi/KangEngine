#pragma once

#include "engine/scene/types/camera.hpp"
#include <algorithm>
#include <cmath>
#include <functional>

namespace KE {

// Platform adapters supply logical pixels, normalized wheel steps and key
// states. Override only the actions that differ for a particular app.
class InputController {
  public:
    enum class Action { None, Select, Orbit, Look, Pan, Gizmo, Force, Panel };
    enum class Shortcut {
        None,
        Cancel,
        ToggleUI,
        Help,
        Screenshot,
        Record,
        Play,
        Pause,
        Step,
        ResetPreview
    };

    // Degrees per logical pixel and distance multiplier per wheel step.
    float orbitSensitivity = glm::degrees(0.008f);
    float lookSensitivity = orbitSensitivity;
    float zoomFactor = 0.9f;
    bool invertY = false;
    bool invertScroll = false;
    bool selectionEnabled = true;
    bool keyboardEnabled = true;
    static constexpr float defaultMoveSpeed = 15.f;
    float moveSpeed = defaultMoveSpeed;
    // Script hooks return true to consume a single action.
    std::function<bool(const char*, float, float)> cameraInput;

    virtual ~InputController() = default;

    template <class KeyDown> glm::vec2 movement(KeyDown down) const {
        if (!keyboardEnabled)
            return {};
        return {down('D') - down('A'), down('W') - down('S')};
    }

    virtual Action press(bool right, bool shift, bool modified,
                         bool forceMode) const {
        if (right)
            return Action::Look;
        if (shift && forceMode)
            return Action::Force;
        if (shift || modified)
            return Action::None;
        return selectionEnabled ? Action::Select : Action::Orbit;
    }

    // Keep the full displacement until the pointer clears the click tolerance.
    struct Pointer {
        Action action = Action::None;
        glm::dvec2 position{}, delta{};
        bool rightButton = false;
        // Height of the viewport image in logical pixels at the start of a pan.
        float panHeight = 0.f;

        void begin(Action next, bool right = false) {
            action = next;
            rightButton = right;
            delta = {};
        }

        void move(glm::dvec2 next) {
            if (action == Action::Select || action == Action::Orbit ||
                action == Action::Look || action == Action::Pan) {
                delta += next - position;
                if (action == Action::Select && glm::dot(delta, delta) > 16.0)
                    action = Action::Orbit;
            }
            position = next;
        }

        glm::vec2 takeDrag() {
            if (action != Action::Orbit && action != Action::Look &&
                action != Action::Pan)
                return {};
            const glm::vec2 drag(delta);
            delta = {};
            return drag;
        }
    };

    void navigate(Camera& camera, Pointer& pointer, glm::vec2 axes,
                  float seconds, bool shift, bool blocked, bool relative = false) {
        const auto drag = pointer.takeDrag();
        if (blocked || pointer.action == Action::Gizmo ||
            pointer.action == Action::Panel)
            return;
        glm::vec2 step(0.f);
        if (axes != glm::vec2(0)) {
            // In the editor, 1x traverses half the viewport height per second.
            float speed = moveSpeed;
            if (relative)
                speed *= viewHeight(camera) * 0.5f / defaultMoveSpeed;
            step = axes * (speed * seconds);
        }
        if (pointer.action == Action::Pan && pointer.panHeight > 0.f &&
            drag != glm::vec2(0)) {
            // Keep the point on the target plane under the mouse.
            step += glm::vec2(-drag.x, drag.y) *
                    (viewHeight(camera) / pointer.panHeight);
        }
        if (step != glm::vec2(0)) {
            const bool fixed = pointer.action == Action::Orbit ||
                               pointer.action == Action::Select;
            if (!consumed("move", step.x, step.y))
                move(camera, step.x, step.y, fixed);
        }
        if (pointer.action == Action::Orbit && !shift && drag != glm::vec2(0)) {
            if (!consumed("orbit", drag.x, drag.y))
                orbit(camera, drag.x, drag.y);
        } else if (pointer.action == Action::Look &&
                   glm::dot(drag, drag) >= 1.f) {
            if (!consumed("look", drag.x, drag.y))
                lookAround(camera, drag.x, drag.y);
        }
    }

    // A complete drag may arrive between two frames. Its owner is the
    // physical button, even when press() remaps the default action.
    bool release(Camera& camera, Pointer& pointer, bool right, bool shift,
                 bool blocked) {
        if (right != pointer.rightButton)
            return false;
        const bool pick = pointer.action == Action::Select && !blocked;
        navigate(camera, pointer, {}, 0.f, shift, blocked);
        pointer.begin(Action::None);
        return pick;
    }

    void scroll(Camera& camera, float steps) {
        if (steps == 0.f)
            return;
        if (!consumed("zoom", 0.f, steps))
            zoom(camera, steps);
    }

    virtual void orbit(Camera& camera, float dx, float dy) {
        camera.setCameraPos(camera.getTargetPos() +
                            offset(camera, dx, dy, orbitSensitivity));
    }

    virtual void lookAround(Camera& camera, float dx, float dy) {
        camera.setTargetPos(camera.getCameraPos() -
                            offset(camera, dx, dy, lookSensitivity));
    }

    // Displacements are in world units along the current camera axes.
    virtual void move(Camera& camera, float right, float up, bool keepTarget) {
        const auto shift =
            camera.getCameraRightDir() * right + camera.getCameraUpDir() * up;
        const auto position = camera.getCameraPos() + shift;
        if (keepTarget) {
            // Never cross the pole while moving around a fixed target.
            const auto axis = camera.getUpVector();
            const auto front = camera.getCameraLookDir();
            const auto horizontal = front - glm::dot(front, axis) * axis;
            if (glm::dot(camera.getTargetPos() - position, horizontal) < 0.f)
                return;
        } else {
            camera.setTargetPos(camera.getTargetPos() + shift);
        }
        camera.setCameraPos(position);
    }

    virtual void zoom(Camera& camera, float steps) {
        const float minimum = std::max(camera.getNearPlane() * 2.f, 0.01f);
        const float maximum =
            std::max(camera.getFarPlane() * 0.95f, minimum + 0.01f);
        const float distance =
            camera.getCamToLookDistance() * std::pow(zoomFactor, invertScroll ? -steps : steps);
        camera.setCameraPos(camera.getTargetPos() -
                            camera.getCameraLookDir() *
                                std::clamp(distance, minimum, maximum));
    }

    // ASCII control codes keep this mapping independent of GLFW and the DOM.
    virtual Shortcut shortcut(char key, bool shift, bool playback,
                              bool paused) const {
        switch (key) {
        case 27:
            return Shortcut::Cancel;
        case 'H':
            return Shortcut::ToggleUI;
        case '/':
            return shift ? Shortcut::Help : Shortcut::None;
        case 'T':
            return shift ? Shortcut::Record : Shortcut::Screenshot;
        case '\r':
            return playback ? Shortcut::None : Shortcut::Pause;
        case 'R':
            return playback ? Shortcut::None : Shortcut::ResetPreview;
        case ' ':
            return playback ? Shortcut::Play
                   : paused ? Shortcut::Step
                            : Shortcut::Pause;
        default:
            return Shortcut::None;
        }
    }

  private:
    static float viewHeight(Camera& camera) {
        // Clip w at the target is distance in perspective and one in orthographic.
        const auto projection = camera.getProjMatrix();
        const float w = projection[3][3] - projection[2][3] * camera.getCamToLookDistance();
        return 2.f * w / projection[1][1];
    }

    bool consumed(const char* action, float x, float y) const {
        if (!cameraInput)
            return false;
        // The callback can unregister itself during dispatch.
        const auto callback = cameraInput;
        return callback(action, x, y);
    }

    glm::vec3 offset(Camera& camera, float dx, float dy,
                     float sensitivity) const {
        if (invertY)
            dy = -dy;
        const bool zUp = camera.getUpAxis() == UpAxis::Z;
        const float phi =
            glm::radians(camera.azimuth + (zUp ? -dx : dx) * sensitivity);
        const float theta = glm::radians(
            std::clamp(camera.pole - dy * sensitivity, 0.01f, 179.99f));
        const float radius = camera.getCamToLookDistance();
        const float planar = radius * std::sin(theta);
        const float x = planar * std::cos(phi);
        const float side = planar * std::sin(phi);
        const float height = radius * std::cos(theta);
        return zUp ? glm::vec3(x, side, height) : glm::vec3(x, height, side);
    }
};

} // namespace KE
