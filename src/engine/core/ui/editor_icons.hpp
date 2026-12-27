#pragma once

#include <imgui.h>
#include <initializer_list>

namespace KE::EditorWidgets {

// Line icons share a 20-unit drawing grid. The caller owns the hit target,
// accessible label and tooltip, including when the icon is rendered alone.
enum class Icon {
    Cube,
    Person,
    Link,
    Layers,
    Camera,
    Light,
    Axes,
    Eye,
    Hidden,
    Layout,
    Motion,
    Retarget,
    Bolt,
    Inspect,
    Lock,
    Frame,
    Folder,
    Edit,
    Chevron,
    Plus,
    Target,
    Rotate,
    Key,
    Channels,
    Curve,
    Pin,
    KeyAdd,
    Sphere,
    Floor,
    Stairs
};

inline void drawIcon(Icon icon, ImVec2 pos, float size, ImU32 color) {
    auto* draw = ImGui::GetWindowDrawList();
    const float u = size / 20.f;
    const float stroke = 1.6f * u;
    const auto p = [&](float x, float y) {
        return ImVec2(pos.x + x * u, pos.y + y * u);
    };
    const auto line = [&](float x, float y, float x2, float y2) {
        draw->AddLine(p(x, y), p(x2, y2), color, stroke);
    };
    const auto ring = [&](float x, float y, float r) {
        draw->AddCircle(p(x, y), r * u, color, 16, stroke);
    };
    const auto box = [&](float x, float y, float x2, float y2) {
        draw->AddRect(p(x, y), p(x2, y2), color, 2 * u, 0, stroke);
    };
    switch (icon) {
    case Icon::Target:
        ring(10, 10, 6);
        ring(10, 10, 1.5f);
        line(1, 10, 5, 10);
        line(15, 10, 19, 10);
        line(10, 1, 10, 5);
        line(10, 15, 10, 19);
        break;
    case Icon::Rotate:
        draw->PathArcTo(p(10, 10), 7 * u, -2.4f, 2.65f, 24);
        draw->PathStroke(color, 0, stroke);
        line(2, 12, 4, 17);
        line(4, 17, 9, 15);
        break;
    case Icon::Key:
    case Icon::KeyAdd:
        draw->AddQuad(p(10, 1.5f), p(18.5f, 10), p(10, 18.5f), p(1.5f, 10),
                      color, stroke);
        if (icon == Icon::KeyAdd) {
            line(7, 10, 13, 10);
            line(10, 7, 10, 13);
        }
        break;
    case Icon::Channels:
        for (int i : {0, 1, 2}) {
            const int x = i == 1 ? 13 : 7, y = 4 + 6 * i;
            line(2, y, x - 2, y);
            line(x + 2, y, 18, y);
            ring(x, y, 2);
        }
        break;
    case Icon::Curve:
        draw->AddBezierCubic(p(4, 15), p(12, 15), p(8, 5), p(16, 5), color,
                             stroke);
        ring(3, 15, 2);
        ring(17, 5, 2);
        break;
    case Icon::Pin:
        line(9, 2, 18, 11);
        line(11, 4, 6, 8);
        line(16, 9, 12, 14);
        line(6, 8, 3, 8);
        line(3, 8, 12, 17);
        line(12, 17, 12, 14);
        line(2, 18, 7.5f, 12.5f);
        break;
    case Icon::Plus:
        line(3, 10, 17, 10);
        line(10, 3, 10, 17);
        break;
    case Icon::Eye:
    case Icon::Hidden:
        draw->AddBezierCubic(p(1, 10), p(5, 1), p(15, 1), p(19, 10), color,
                             stroke);
        draw->AddBezierCubic(p(1, 10), p(5, 19), p(15, 19), p(19, 10), color,
                             stroke);
        ring(10, 10, 3);
        if (icon == Icon::Hidden)
            line(2, 2, 18, 18);
        break;
    case Icon::Person:
        ring(10, 3.5f, 2);
        line(2, 7, 10, 8);
        line(10, 8, 18, 7);
        line(10, 8, 10, 12);
        line(10, 12, 5, 19);
        line(10, 12, 15, 19);
        break;
    case Icon::Link:
        ring(5, 15, 3.5f);
        ring(15, 5, 3.5f);
        line(6, 14, 14, 6);
        break;
    case Icon::Sphere:
        ring(10, 10, 8);
        draw->AddBezierCubic(p(10, 2), p(4, 3), p(4, 17), p(10, 18), color,
                             stroke);
        draw->AddBezierCubic(p(2, 10), p(3, 14), p(17, 14), p(18, 10), color,
                             stroke);
        break;
    case Icon::Floor:
        line(1, 10, 10, 5);
        line(10, 5, 19, 10);
        line(1, 10, 10, 15);
        line(10, 15, 19, 10);
        line(5.5f, 7.5f, 14.5f, 12.5f);
        line(14.5f, 7.5f, 5.5f, 12.5f);
        break;
    case Icon::Stairs:
        for (int i : {0, 1, 2}) {
            const int x = 2 + i * 5, y = 17 - i * 5;
            line(x, y, x, y - 5);
            line(x, y - 5, x + 5, y - 5);
        }
        line(2, 17, 17, 17);
        line(17, 17, 17, 2);
        break;
    case Icon::Cube:
        line(2, 5.5f, 10, 1.5f);
        line(10, 1.5f, 18, 5.5f);
        line(2, 5.5f, 10, 10);
        line(10, 10, 18, 5.5f);
        line(2, 5.5f, 2, 14);
        line(18, 5.5f, 18, 14);
        line(10, 10, 10, 18.5f);
        line(2, 14, 10, 18.5f);
        line(10, 18.5f, 18, 14);
        break;
    case Icon::Layers:
        line(1, 6, 10, 1.5f);
        line(10, 1.5f, 19, 6);
        for (int y : {6, 10, 14}) {
            line(1, y, 10, y + 4.5f);
            line(10, y + 4.5f, 19, y);
        }
        break;
    case Icon::Layout:
        box(2, 2, 18, 18);
        line(8, 2, 8, 18);
        line(8, 10, 18, 10);
        break;
    case Icon::Camera:
        box(1, 5, 13, 16);
        line(13, 9, 19, 6);
        line(19, 6, 19, 15);
        line(19, 15, 13, 12);
        break;
    case Icon::Light:
        ring(10, 10, 4);
        for (int i : {0, 20}) {
            line(10, i, 10, i ? 17 : 3);
            line(i, 10, i ? 17 : 3, 10);
            line(i ? 17 : 3, 3, i ? 15 : 5, 5);
            line(i ? 17 : 3, 17, i ? 15 : 5, 15);
        }
        break;
    case Icon::Axes:
        line(10, 2, 10, 18);
        line(2, 10, 18, 10);
        for (int i : {2, 18}) {
            const int j = i == 2 ? 5 : 15;
            line(i, 10, j, 7);
            line(i, 10, j, 13);
            line(10, i, 7, j);
            line(10, i, 13, j);
        }
        break;
    case Icon::Motion:
        draw->AddTriangle(p(3, 3), p(14, 10), p(3, 17), color, stroke);
        line(17, 3, 17, 17);
        break;
    case Icon::Retarget:
        line(2, 6, 17, 6);
        line(13, 2, 17, 6);
        line(13, 10, 17, 6);
        line(3, 14, 18, 14);
        line(3, 14, 7, 10);
        line(3, 14, 7, 18);
        break;
    case Icon::Bolt:
        line(12, 1, 3, 12);
        line(3, 12, 9, 12);
        line(9, 12, 8, 19);
        line(8, 19, 17, 8);
        line(17, 8, 11, 8);
        line(11, 8, 12, 1);
        break;
    case Icon::Inspect:
        line(3, 2, 17, 9);
        line(17, 9, 10, 10);
        line(10, 10, 6, 17);
        line(6, 17, 3, 2);
        line(10, 10, 17, 18);
        break;
    case Icon::Lock:
        box(4, 8, 16, 18);
        draw->PathArcTo(p(10, 8), 4 * u, 3.14159f, 6.28318f, 10);
        draw->PathStroke(color, 0, stroke);
        break;
    case Icon::Frame:
        for (int x : {2, 18})
            for (int y : {2, 18}) {
                line(x, y, x == 2 ? 7 : 13, y);
                line(x, y, x, y == 2 ? 7 : 13);
            }
        ring(10, 10, 3);
        break;
    case Icon::Folder:
        line(2, 5, 2, 16);
        line(2, 16, 18, 16);
        line(18, 16, 18, 6);
        line(18, 6, 10, 6);
        line(10, 6, 8, 4);
        line(8, 4, 2, 4);
        line(2, 4, 2, 5);
        line(2, 9, 18, 9);
        break;
    case Icon::Edit:
        line(3, 13, 14, 2);
        line(14, 2, 18, 6);
        line(18, 6, 7, 17);
        line(7, 17, 2, 18);
        line(2, 18, 3, 13);
        line(11, 5, 15, 9);
        break;
    case Icon::Chevron:
        line(7, 5, 12, 10);
        line(12, 10, 7, 15);
        break;
    }
}

} // namespace KE::EditorWidgets
