#pragma once

#include "editor_widgets.hpp"
#include <IconsFontAwesome7.h>
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace KE::EditorWidgets {

inline void checkMark(ImDrawList* draw, ImVec2 center, float em, ImU32 color) {
    const ImVec2 bend(center.x - 0.1f * em, center.y + 0.24f * em);
    draw->AddLine({center.x - 0.36f * em, center.y}, bend, color, 0.13f * em);
    draw->AddLine(bend, {center.x + 0.36f * em, center.y - 0.26f * em}, color, 0.13f * em);
}

// A zero-based current step, or labels.size() once all steps are complete.
inline void steps(const std::vector<std::string>& labels, size_t current) {
    if (labels.empty() || current > labels.size())
        throw std::invalid_argument("Expected steps and a valid current step");
    const auto& theme = editorTheme();
    const float em = ImGui::GetFontSize();
    const float width = ImGui::GetContentRegionAvail().x;
    const float cell = width / labels.size();
    const auto pos = ImGui::GetCursorScreenPos();
    auto* draw = ImGui::GetWindowDrawList();
    const auto muted = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    const auto line = ImGui::GetColorU32(ImGuiCol_Separator);
    const float y = pos.y + em * 1.18f;
    ImGui::Dummy({width, em * 2.36f});
    for (size_t i = 0; i < labels.size(); ++i) {
        const auto* label = labels[i].c_str();
        const float textWidth = ImGui::CalcTextSize(label).x;
        const bool complete = i < current;
        const bool active = i == current;
        const auto accent = ImGui::GetColorU32(complete ? theme.success : theme.primary);
        const bool showLabel = textWidth + 3 * em < cell;
        const float x = pos.x + cell * (i + 0.5f) - (showLabel ? (textWidth + em) * 0.5f : 0);
        if (i)
            draw->AddLine({pos.x + i * cell - em * 0.5f, y},
                          {pos.x + i * cell + em * 0.5f, y}, complete || active ? accent : line);
        if (active || complete)
            draw->AddCircleFilled({x, y}, em * 0.74f, accent);
        else
            draw->AddCircle({x, y}, em * 0.71f, muted);
        if (complete) {
            checkMark(draw, {x, y}, em, ImGui::GetColorU32(theme.onColor));
        } else {
            const auto number = std::to_string(i + 1);
            draw->AddText({x - ImGui::CalcTextSize(number.c_str()).x / 2, y - em / 2},
                          active ? ImGui::GetColorU32(theme.onColor) : muted, number.c_str());
        }
        if (showLabel)
            draw->AddText({x + 1.15f * em, y - em / 2},
                          active ? ImGui::GetColorU32(ImGuiCol_Text) : muted, label);
    }
}

inline void status(const char* message, std::string_view tone, bool singleLine = false) {
    const auto& color = editorTheme().action(tone);
    const float em = ImGui::GetFontSize();
    const auto pos = ImGui::GetCursorScreenPos();
    const ImVec2 center(pos.x + em / 2, pos.y + em / 2);
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddCircleFilled(center, em / 2, ImGui::GetColorU32(color));
    if (tone == "success")
        checkMark(draw, center, em, ImGui::GetColorU32(editorTheme().onColor));
    else {
        const char* icon = tone == "warning" || tone == "danger" ? "!" : "i";
        draw->AddText({center.x - ImGui::CalcTextSize(icon).x / 2, pos.y},
                      ImGui::GetColorU32(editorTheme().onColor), icon);
    }
    ImGui::Dummy({em, em});
    ImGui::SameLine();
    if (!singleLine) {
        ImGui::TextWrapped("%s", message);
        return;
    }
    const auto start = ImGui::GetCursorScreenPos();
    const float width = ImMax(1.f, ImGui::GetContentRegionAvail().x);
    const float right = start.x + width;
    ImGui::Dummy({width, em});
    ImGui::RenderTextEllipsis(draw, start, {right, start.y + em}, right, right,
                              message, message + std::strcspn(message, "\r\n"), nullptr);
    if (ImGui::IsItemHovered())
        ImGui::SetItemTooltip("%s", message);
}

inline void progress(float fraction) {
    ScopedColors colors;
    colors.push(ImGuiCol_PlotHistogram, editorTheme().primary);
    ImGui::ProgressBar(fraction < 0 ? -float(ImGui::GetTime()) : ImSaturate(fraction),
                       {-1, ImGui::GetFontSize() * 0.42f}, "");
}

// Keep the viewport interactive while a file is being prepared.
inline bool loadingStatus(const char* label, const char* stage, float fraction, const char* error) {
    const auto* viewport = ImGui::GetMainViewport();
    const float em = ImGui::GetFontSize();
    const float bottom = viewport->WorkPos.y + viewport->WorkSize.y;
    ImGui::SetNextWindowPos({viewport->GetWorkCenter().x, bottom - em},
                            ImGuiCond_Always, {0.5f, 1.f});
    ImGui::SetNextWindowSize({32.f * em, 0});
    bool dismiss = false;
    if (ImGui::Begin("##EditorLoading", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoDocking |
                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                     ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoNav)) {
        const bool failed = *error != '\0';
        const char* action = failed ? "Dismiss" : "Cancel";
        ImGui::AlignTextToFramePadding();
        if (failed)
            ImGui::TextUnformatted("Load failed");
        else if (fraction >= 0)
            ImGui::Text("%s   %.0f%%", stage, fraction * 100.f);
        else
            ImGui::Text("%s...", stage);
        ImGui::SameLine();
        alignEnd(buttonWidth(action));
        dismiss = button(action);
        if (failed)
            status(error, "danger");
        else {
            status(label, "selected", true);
            progress(fraction);
        }
    }
    ImGui::End();
    return dismiss;
}

// Keep the full item list on the widget. A closed picker only reads the selection.
class SearchPicker {
public:
    explicit SearchPicker(std::vector<std::string> items) : _items(std::move(items)) {}

    int draw(const char* label, int selected) {
        const auto& current = _items.at(selected);
        ImGui::PushID(label);
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##items", current.c_str(), ImGuiComboFlags_HeightLarge)) {
            if (ImGui::IsWindowAppearing()) {
                _filter[0] = 0;
                ImGui::SetKeyboardFocusHere();
            }
            ImGui::SetNextItemWidth(-1);
            const bool enter = ImGui::InputTextWithHint(
                "##filter", label, _filter, sizeof(_filter), ImGuiInputTextFlags_EnterReturnsTrue);
            // Scrolling long rigs must leave the filter accessible.
            constexpr int visibleRows = 8;
            const int count = static_cast<int>(_items.size());
            const float height = ImMin(count, visibleRows) * ImGui::GetTextLineHeightWithSpacing();
            ImGui::BeginChild("##results", {0, height});
            bool found = false;
            for (int i = 0; i < count; ++i) {
                const auto* name = _items[i].c_str();
                if (*_filter && !ImStristr(name, nullptr, _filter, nullptr))
                    continue;
                ImGui::PushID(i);
                const bool clicked = ImGui::Selectable(name, i == selected);
                if (clicked || (enter && *_filter && !found)) {
                    selected = i;
                    ImGui::CloseCurrentPopup();
                }
                ImGui::PopID();
                found = true;
            }
            if (!found)
                hint("No matches");
            ImGui::EndChild();
            ImGui::EndCombo();
        }
        ImGui::PopID();
        return selected;
    }

private:
    std::vector<std::string> _items;
    char _filter[128] = {};
};

// Reserve space for state even when a filename spans the entire panel.
inline void summary(const char* title, const char* detail, const char* badge, std::string_view tone) {
    const auto& style = ImGui::GetStyle();
    const auto& theme = editorTheme();
    const auto accent = ImGui::GetColorU32(theme.action(tone));
    const float em = ImGui::GetFontSize();
    const float pad = style.WindowPadding.x;
    const float width = ImMax(1.f, ImGui::GetContentRegionAvail().x);
    const float height = 2 * (pad + em) + style.ItemSpacing.y;
    const auto pos = ImGui::GetCursorScreenPos();
    const ImVec2 end(pos.x + width, pos.y + height);
    ImGui::Dummy({width, height});
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(pos, end, ImGui::GetColorU32(ImGuiCol_FrameBg), style.FrameRounding);
    draw->AddRectFilled(pos, {pos.x + 0.2f * em, end.y}, accent, style.FrameRounding);
    const float badgeWidth = ImGui::CalcTextSize(badge).x + 2 * style.FramePadding.x;
    float right = end.x - pad;
    const float top = pos.y + pad;
    const bool showBadge = *badge && width > badgeWidth + 3 * pad + 4 * em;
    if (showBadge) {
        draw->AddRectFilled({right - badgeWidth, pos.y + pad * 0.5f},
                            {right, top + em + pad * 0.5f}, accent, style.FrameRounding);
        draw->AddText({right - badgeWidth + style.FramePadding.x, top},
                      ImGui::GetColorU32(theme.onColor), badge);
        right -= badgeWidth + pad;
    }
    const auto line = [&](const char* text, float y, float limit) {
        ImGui::RenderTextEllipsis(draw, {pos.x + pad, y}, {limit, y + em}, limit, limit,
                                  text, nullptr, nullptr);
    };
    line(title, top, right);
    {
        ScopedColors colors;
        colors.push(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
        line(detail, top + em + style.ItemSpacing.y, end.x - pad);
    }
    if (ImGui::IsItemHovered() && ((!showBadge && *badge) ||
        ImGui::CalcTextSize(title).x > right - pos.x - pad ||
        ImGui::CalcTextSize(detail).x > width - 2 * pad))
        ImGui::SetItemTooltip("%s  %s\n%s", title, badge, detail);
}

// Group rows expand in place. Only leaves have editable channel state.
inline const char* channelRow(int index, const char* label, int depth, int count,
                              bool group, bool open, bool selected, bool pinned, bool locked) {
    const float em = ImGui::GetFontSize();
    const float height = ImGui::GetFrameHeight();
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const auto pos = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    const float actions = group ? 0 : (height + spacing) * 2;
    const float rowWidth = ImMax(em, width - actions);
    ImGui::PushID(index);
    const char* action = "";
    if (ImGui::Selectable("##channel", selected, 0, {rowWidth, height}))
        action = group ? "toggle" : "select";
    // The selectable already reserved the entire row height for scrolling.
    if (!ImGui::IsItemVisible()) {
        ImGui::PopID();
        return action;
    }
    const float indent = ImMin(depth * em * 0.7f, rowWidth * 0.32f);
    const float x = pos.x + indent + em * 0.25f;
    const float y = pos.y + (height - em) * 0.5f;
    const float right = pos.x + rowWidth - spacing;
    auto* draw = ImGui::GetWindowDrawList();
    const auto text = ImGui::GetColorU32(ImGuiCol_Text);
    if (group)
        ImGui::RenderArrow(draw, {x, y}, text, open ? ImGuiDir_Down : ImGuiDir_Right, 0.85f);
    else
        draw->AddCircleFilled({x + em * 0.4f, y + em / 2}, em * 0.2f,
                              count ? ImGui::GetColorU32(editorTheme().selected)
                                    : ImGui::GetColorU32(ImGuiCol_TextDisabled));
    char total[24] = {};
    if (count)
        ImFormatString(total, IM_ARRAYSIZE(total), "%d", count);
    const float end = right - ImGui::CalcTextSize(total).x;
    draw->AddText({end, y}, ImGui::GetColorU32(ImGuiCol_TextDisabled), total);
    ImGui::RenderTextEllipsis(draw, {x + em, y}, {end - spacing, y + em},
                              end - spacing, end - spacing, label, nullptr, nullptr);
    if (ImGui::IsItemHovered())
        ImGui::SetItemTooltip("%s", label);
    if (!group) {
        ImGui::SameLine();
        if (button(ICON_FA_THUMBTACK, pinned ? "selected" : "quiet", height,
                   pinned ? "Unpin channel" : "Pin channel to keep it visible"))
            action = "pin";
        ImGui::SameLine();
        if (button(locked ? ICON_FA_LOCK : ICON_FA_LOCK_OPEN, locked ? "warning" : "quiet", height,
                   locked ? "Unlock channel" : "Lock channel to protect its keys"))
            action = "lock";
    }
    ImGui::PopID();
    return action;
}

inline bool mappingRow(const char* id, const char* source, const char* target,
                       bool selected, bool conflict) {
    const auto& theme = editorTheme();
    const float em = ImGui::GetFontSize();
    const auto pos = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    const float height = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.y;
    ImGui::PushID(id);
    const bool clicked = ImGui::InvisibleButton("##row", {ImMax(1.f, width), height});
    ImGui::PopID();
    const bool hovered = ImGui::IsItemHovered();
    auto* draw = ImGui::GetWindowDrawList();
    const ImVec2 end(pos.x + width, pos.y + height);
    if (selected || hovered)
        draw->AddRectFilled(pos, end, ImGui::GetColorU32(selected ? ImGuiCol_HeaderActive :
                                                       ImGuiCol_HeaderHovered), ImGui::GetStyle().FrameRounding);
    if (selected)
        draw->AddRectFilled(pos, {pos.x + em * 0.19f, end.y}, ImGui::GetColorU32(theme.primary));

    const float mid = pos.x + width * 0.5f;
    const float y = pos.y + (height - em) / 2;
    const bool mapped = *target != 0;
    const auto muted = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    const auto text = ImGui::GetColorU32(ImGuiCol_Text);
    const auto accent = conflict ? ImGui::GetColorU32(theme.warning) :
        mapped ? ImGui::GetColorU32(theme.success) : muted;
    const float center = y + em / 2;
    if (conflict) {
        draw->AddCircleFilled({mid, center}, em * 0.48f, accent);
        draw->AddText({mid - ImGui::CalcTextSize("!").x / 2, y}, ImGui::GetColorU32(theme.onColor), "!");
    } else if (mapped) {
        draw->AddLine({mid - em * 0.52f, center}, {mid + em * 0.36f, center}, accent, em * 0.1f);
        draw->AddTriangleFilled({mid + em * 0.52f, center}, {mid + em * 0.12f, center - em * 0.3f},
                                {mid + em * 0.12f, center + em * 0.3f}, accent);
    } else {
        draw->AddCircle({mid, center}, em * 0.25f, muted);
    }
    const auto cell = [&](float left, float right, const char* value, ImU32 color) {
        const ImVec4 clip(left, pos.y, right, end.y);
        draw->AddText(nullptr, 0, {left, y}, color, value, nullptr, 0, &clip);
    };
    cell(pos.x + em * 0.55f, mid - em, source, text);
    cell(mid + em, end.x, mapped ? target : "Unmapped", mapped ? text : muted);
    if (hovered)
        ImGui::SetItemTooltip("%s  ->  %s", source, mapped ? target : "Unmapped");
    return clicked;
}

inline std::optional<ImVec2> viewportPoint(ImVec2 origin, ImVec2 size,
                                          const glm::mat4& viewProjection, const glm::vec3& point) {
    const auto p = viewProjection * glm::vec4(point, 1.f);
    if (p.w <= 0 || glm::abs(p.x) > p.w || glm::abs(p.y) > p.w)
        return {};
    return ImVec2(origin.x + (1.f + p.x / p.w) * size.x / 2,
                  origin.y + (1.f - p.y / p.w) * size.y / 2);
}

// Draw in the viewport layer so review marks never enter picks or rendered frames.
inline void contactPoints(ImVec2 origin, ImVec2 size, const glm::mat4& viewProjection,
                          const float* points, const bool* planted,
                          const std::vector<std::string>& labels) {
    const auto& theme = editorTheme();
    const float em = ImGui::GetFontSize();
    auto* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(origin, {origin.x + size.x, origin.y + size.y}, true);
    const auto mouse = ImGui::GetMousePos();
    float nearest = em * 0.7f;
    for (size_t i = 0; i < labels.size(); ++i) {
        auto p = viewportPoint(origin, size, viewProjection, glm::make_vec3(points + 3 * i));
        if (!p)
            continue;
        const auto color = ImGui::GetColorU32(planted[i] ? theme.success : theme.warning);
        const float radius = em * (planted[i] ? 0.46f : 0.32f);
        draw->AddCircleFilled(*p, radius + em * 0.12f, ImGui::GetColorU32(ImGuiCol_WindowBg));
        if (planted[i])
            draw->AddCircleFilled(*p, radius, color);
        else
            draw->AddCircle(*p, radius, color, 0, em * 0.12f);
        const float distance = std::hypot(mouse.x - p->x, mouse.y - p->y);
        if (distance < nearest && ImGui::IsWindowHovered() && !ImGui::IsAnyMouseDown()) {
            nearest = distance;
            ImGui::SetTooltip("%s    /    %s", labels[i].c_str(), planted[i] ? "Contact" : "Free");
        }
    }
    draw->PopClipRect();
}

inline void motionTrace(ImVec2 origin, ImVec2 size, const glm::mat4& viewProjection,
                        const float* points, size_t count, const int* parents,
                        int focus, std::string_view tone, int firstFrame) {
    const auto& theme = editorTheme();
    const auto& tint = theme.action(tone);
    const float em = ImGui::GetFontSize();
    auto* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(origin, {origin.x + size.x, origin.y + size.y}, true);
    const auto project = [&](int idx) {
        return viewportPoint(origin, size, viewProjection, glm::make_vec3(points + 3 * idx));
    };
    const auto mouse = ImGui::GetMousePos();
    float nearest = em * 0.5f;
    int hovered = -1;
    for (int i = 0; i < int(count); ++i) {
        const auto p = project(i);
        if (!p)
            continue;
        auto color = parents ? tint : (i <= focus ? theme.selected : theme.warning);
        const int parent = parents ? parents[i] : i - 1;
        if (parent >= 0) {
            if (auto q = project(parent)) {
                const float length = std::hypot(p->x - q->x, p->y - q->y);
                // Keep small bones legible without filling in a whole hand.
                const float width = parents ? ImClamp(length * 0.09f, em * 0.09f, em * 0.37f) : em * 0.14f;
                color.w = parents ? 0.58f : 0.9f;
                draw->AddLine(*q, *p, ImGui::GetColorU32(color), width);
                if (parents && length < em * 0.7f)
                    continue;
            }
        }
        const float radius = em * (parents ? 0.23f : 0.15f);
        color.w = parents ? 0.72f : 1.f;
        draw->AddCircleFilled(*p, radius, ImGui::GetColorU32(color));
        if (!parents) {
            const float distance = std::hypot(mouse.x - p->x, mouse.y - p->y);
            if (distance < nearest) {
                nearest = distance;
                hovered = i;
            }
        }
    }
    if (auto p = project(focus))
        draw->AddCircle(*p, em * 0.43f, parents ? ImGui::GetColorU32(tint) : ImGui::GetColorU32(ImGuiCol_Text),
                        0, em * 0.13f);
    if (hovered >= 0 && ImGui::IsWindowHovered() && !ImGui::IsAnyMouseDown()) {
        draw->AddCircle(*project(hovered), em * 0.35f, ImGui::GetColorU32(ImGuiCol_Text));
        ImGui::SetTooltip("Frame %d", firstFrame + hovered);
    }
    draw->PopClipRect();
}

inline void viewportPair(ImVec2 origin, ImVec2 size, const glm::mat4& viewProjection,
                         const char* source, const char* target,
                         const std::optional<glm::vec3>& a, const std::optional<glm::vec3>& b) {
    const auto& theme = editorTheme();
    const float em = ImGui::GetFontSize();
    auto* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(origin, {origin.x + size.x, origin.y + size.y}, true);
    const auto tag = [&](const char* label, float center, const ImVec4& tint) {
        if (!*label)
            return;
        const auto width = ImGui::CalcTextSize(label).x + 2 * em;
        const auto x = origin.x + size.x * center - width * 0.5f;
        const auto y = origin.y + size.y - 2.9f * em;
        draw->AddRectFilled({x, y}, {x + width, y + 1.9f * em}, ImGui::GetColorU32(tint), em);
        draw->AddText({x + em, y + em * 0.45f}, ImGui::GetColorU32(theme.onColor), label);
    };
    tag(source, *target ? 0.28f : 0.5f, theme.selected);
    tag(target, *source ? 0.72f : 0.5f, theme.warning);

    const auto left = a ? viewportPoint(origin, size, viewProjection, *a) : std::nullopt;
    const auto right = b ? viewportPoint(origin, size, viewProjection, *b) : std::nullopt;
    if (left && right) {
        draw->AddLine(*left, *right, IM_COL32(0, 0, 0, 125), em * 0.27f);
        draw->AddLine(*left, *right, ImGui::GetColorU32(theme.primary), em * 0.13f);
    }
    const auto marker = [&](ImVec2 p, const ImVec4& tint) {
        draw->AddCircleFilled(p, em * 0.78f, IM_COL32(0, 0, 0, 150));
        draw->AddCircle(p, em * 0.69f, ImGui::GetColorU32(tint), 0, em * 0.16f);
        draw->AddCircleFilled(p, em * 0.26f, ImGui::GetColorU32(tint));
    };
    if (left)
        marker(*left, theme.selected);
    if (right)
        marker(*right, theme.warning);
    draw->PopClipRect();
}

} // namespace KE::EditorWidgets
