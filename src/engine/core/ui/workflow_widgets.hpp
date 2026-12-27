#pragma once

#include "editor_widgets.hpp"
#include "editor_icons.hpp"
#include <IconsFontAwesome7.h>
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace KE::EditorWidgets {

// The column widths stay fixed as the pose changes. Fall back to labeled
// vectors when three signed angles would no longer fit across the dock.
inline void poseRow(const char* label, const char* caption, float* values = nullptr) {
    const auto& style = ImGui::GetStyle();
    const float em = ImGui::GetFontSize(), gap = style.ItemInnerSpacing.x;
    const float width = ImGui::GetContentRegionAvail().x;
    const float left = 6.5f * em;
    const float cell = (width - left - 2 * gap) / 3;
    if (!editorTheme().brand || cell < ImGui::CalcTextSize("-180.000").x + gap) {
        if (values)
            vector3(label, values, 0, true);
        return;
    }
    const auto start = ImGui::GetCursorScreenPos();
    const float height = values ? ImGui::GetFrameHeight() : em;
    ImGui::Dummy({width, height});
    const float y = start.y + (height - em) * .5f;
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddText({start.x, y}, ImGui::GetColorU32(ImGuiCol_TextDisabled), caption);
    for (int i = 0; i < 3; ++i) {
        const float x = start.x + left + i * (cell + gap);
        const char* axis = EditorTheme::axisLabels[i * 2];
        const auto tint = ImGui::GetColorU32(editorTheme().axes[i]);
        if (!values) {
            draw->AddText({x + (cell - ImGui::CalcTextSize(axis).x) * .5f, y}, tint, axis);
            continue;
        }
        const ImVec2 a{x, start.y}, b{x + cell, start.y + height};
        draw->AddRectFilled(a, b, ImGui::GetColorU32(ImGuiCol_FrameBg), style.FrameRounding);
        char number[48];
        ImFormatString(number, sizeof(number), "%.3f", ImAbs(values[i]) < .0005f ? 0.f : values[i]);
        ImGui::RenderTextClipped(a, b, number, nullptr, nullptr, {.5f, .5f});
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip) && ImGui::IsMouseHoveringRect(a, b))
            ImGui::SetTooltip("%s %s   %.6g   (read-only)", label, axis, values[i]);
    }
}

inline void keySummary(bool pose, std::string_view axes) {
    const auto& style = ImGui::GetStyle();
    const auto& theme = editorTheme();
    const float width = ImGui::GetContentRegionAvail().x;
    const float height = ImGui::GetFrameHeight(), gap = style.ItemSpacing.x;
    const float em = ImGui::GetFontSize();
    if (width < 17.f * em) {
        propertyRow("Pose key", pose ? "Keyed" : "None");
        propertyRow("Axis keys", axes.empty() ? "None" : axes.data());
        return;
    }
    const auto pos = ImGui::GetCursorScreenPos();
    ImGui::Dummy({width, height});
    const float mid = pos.y + height * .5f, y = mid - em * .5f;
    const auto text = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddText({pos.x, y}, text, "Pose key");
    const float x = pos.x + ImGui::CalcTextSize("Pose key").x + gap;
    const auto tint = pose ? ImGui::GetColorU32(theme.primary) : text;
    drawIcon(Icon::Key, {x, y}, em, tint);
    draw->AddText({x + em + gap * .5f, y}, tint, pose ? "Keyed" : "None");
    const float start = pos.x + width - 4.5f * em;
    draw->AddText({start - gap - ImGui::CalcTextSize("Axis keys").x, y}, text, "Axis keys");
    for (int i = 0; i < 3; ++i) {
        const char* axis = EditorTheme::axisLabels[i * 2];
        const bool keyed = axes.find(*axis) != std::string_view::npos;
        const float cx = start + (i + .5f) * 1.5f * em;
        const float radius = .67f * em;
        draw->AddRectFilled({cx - radius, mid - radius}, {cx + radius, mid + radius},
            keyed ? ImGui::GetColorU32(theme.axes[i]) : ImGui::GetColorU32(ImGuiCol_FrameBg), style.FrameRounding);
        draw->AddText({cx - ImGui::CalcTextSize(axis).x * .5f, y},
                      keyed ? ImGui::GetColorU32(theme.onColor) : text, axis);
    }
    itemTooltip("Pose key covers the whole channel. Highlighted axes have individual keys at this frame.");
}

inline bool actionRow(const char* label, Icon icon, const char* tooltip) {
    const auto& style = ImGui::GetStyle();
    const auto pos = ImGui::GetCursorScreenPos();
    const float side = BrandStyle::icon * panelScale();
    const float gap = style.ItemSpacing.x;
    ImGui::PushID(label);
    const bool pressed = button("##action", "quiet", -1, tooltip);
    ImGui::PopID();
    const auto end = ImGui::GetItemRectMax();
    const float mid = (pos.y + end.y) * .5f;
    const auto muted = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    drawIcon(icon, {pos.x + gap, mid - side * .5f}, side, muted);
    const float right = end.x - gap;
    ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(),
        {pos.x + 2 * gap + side, mid - ImGui::GetFontSize() * .5f}, {right, end.y}, right, right,
        label, ImGui::FindRenderedTextEnd(label), nullptr);
    return pressed;
}

// Clip and joint headers share the same two-line grid as the scene inspector.
inline void motionHeader(const char* title, const char* detail, const char* badge, Icon icon, bool dirty) {
    const auto& style = ImGui::GetStyle();
    const auto& theme = editorTheme();
    const auto start = ImGui::GetCursorScreenPos();
    const float width = ImMax(1.f, ImGui::GetContentRegionAvail().x);
    const float em = ImGui::GetFontSize(), gap = style.ItemSpacing.x;
    const float height = ImMax(BrandStyle::detailRowHeight * panelScale(), 2 * em + style.ItemInnerSpacing.y);
    ImGui::Dummy({width, height});
    auto* draw = ImGui::GetWindowDrawList();
    float left = start.x;
    if (width >= 12 * em) {
        draw->AddRectFilled(start, {left + height, start.y + height},
                            ImGui::GetColorU32(BrandStyle::selected), style.FrameRounding);
        const float inset = height * .21f;
        drawIcon(icon, {left + inset, start.y + inset},
                 height - 2 * inset, ImGui::GetColorU32(theme.primary));
        left += height + gap;
    }
    const float end = start.x + width;
    const float top = start.y + (height - 2 * em - style.ItemInnerSpacing.y) * .5f;
    const float badgeWidth = ImGui::CalcTextSize(badge).x;
    const float titleWidth = ImGui::CalcTextSize(title).x;
    // Prefer a complete caption over a badge when only the caption would fit.
    const bool showBadge = badgeWidth > 0 && end - left > 4 * em + badgeWidth + 2 * gap &&
        (titleWidth > end - left || titleWidth + badgeWidth + 2 * gap <= end - left);
    const auto accent = ImGui::GetColorU32(dirty ? theme.warning : theme.primary);
    float right = end;
    if (showBadge) {
        right -= badgeWidth;
        draw->AddText({right, top}, accent, badge);
        right -= gap;
    }
    if (dirty) {
        right -= .55f * em;
        draw->AddCircleFilled({right + em * .25f, top + em * .5f}, em * .21f, accent);
        right -= gap * .5f;
    }
    ScopedColors colors;
    colors.push(ImGuiCol_Text, BrandStyle::strong);
    auto* face = headingFont(title, EditorTheme::sectionScale);
    if (face)
        ImGui::PushFont(face);
    ImGui::RenderTextEllipsis(draw, {left, top}, {right, top + em}, right, right, title, nullptr, nullptr);
    if (face)
        ImGui::PopFont();
    colors.push(ImGuiCol_Text, style.Colors[ImGuiCol_TextDisabled]);
    ImGui::RenderTextEllipsis(draw, {left, top + em + style.ItemInnerSpacing.y},
                              {end, start.y + height}, end, end, detail, nullptr, nullptr);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
        ImGui::SetTooltip("%s   %s\n%s", title, badge, detail);
}

inline bool motionListHeader() {
    ImGui::AlignTextToFramePadding();
    heading("Motions", BrandStyle::labelScale);
    const float side = BrandStyle::icon * panelScale();
    const float width = side + 2 * ImGui::GetStyle().WindowPadding.x;
    alignEnd(width);
    const bool add = button("##add_motion", "quiet", width, "Add motion");
    const auto min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
    drawIcon(Icon::Plus, {(min.x + max.x - side) * .5f, (min.y + max.y - side) * .5f}, side,
             ImGui::GetColorU32(ImGuiCol_Text));
    return add;
}

inline bool motionAsset(const char* id, const char* name, const char* detail,
                        Icon subject, Icon action, const ImVec4& color, const char* tooltip,
                        bool selected = false, bool* toggleVisibility = nullptr) {
    const auto& style = ImGui::GetStyle();
    const float em = ImGui::GetFontSize();
    const bool open = !toggleVisibility;
    const float pad = open && ImGui::GetContentRegionAvail().x < 12 * em
        ? style.ItemSpacing.x : style.WindowPadding.x;
    const float gap = style.ItemInnerSpacing.y;
    const float padY = style.ItemSpacing.y;
    const float h = 2 * (em + padY) + gap;
    const auto pos = ImGui::GetCursorScreenPos();
    auto* draw = ImGui::GetWindowDrawList();
    const float side = BrandStyle::icon * panelScale();
    ImGui::PushID(id);
    bool pressed;
    if (open) {
        ImGui::PushStyleColor(ImGuiCol_Button, style.Colors[ImGuiCol_FrameBg]);
        pressed = ImGui::Button("##asset", {-1, h});
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
            ImGui::SetTooltip("%s\n%s\n%s", tooltip, name, detail);
    } else {
        // Selecting a clip for inspection must not change playback or visibility.
        const float eye = side + 2 * pad;
        const float width = ImMax(eye + 1.f, ImGui::GetContentRegionAvail().x);
        const ImVec2 end(pos.x + width, pos.y + h);
        const auto fill = selected ? selectionFill() : style.Colors[ImGuiCol_FrameBg];
        draw->AddRectFilled(pos, end, ImGui::GetColorU32(fill), style.FrameRounding);
        if (selected && editorTheme().brand) {
            const float stroke = 2 * panelScale();
            draw->AddRectFilled({pos.x, pos.y + padY}, {pos.x + stroke, end.y - padY},
                                ImGui::GetColorU32(color), stroke);
        }
        ImGui::BeginGroup();
        pressed = ImGui::InvisibleButton("##asset", {width - eye, h}, ImGuiButtonFlags_EnableNav);
        if (ImGui::IsItemHovered())
            draw->AddRectFilled(pos, end, ImGui::GetColorU32(ImGuiCol_Text, .06f), style.FrameRounding);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
            ImGui::SetTooltip("%s\n%s\n%s", subject == Icon::Link ? "Motion with model" : "Skeletal motion",
                              tooltip, detail);
        ImGui::SameLine(0, 0);
        *toggleVisibility = ImGui::InvisibleButton("##visibility", {eye, h}, ImGuiButtonFlags_EnableNav);
        if (ImGui::IsItemHovered())
            draw->AddRectFilled(ImGui::GetItemRectMin(), end, ImGui::GetColorU32(ImGuiCol_Text, .1f),
                                style.FrameRounding);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
            ImGui::SetTooltip("%s %s", action == Icon::Eye ? "Hide" : "Show", name);
        ImGui::EndGroup();
    }
    ImGui::PopID();
    if (ImGui::IsItemHovered())
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    const auto end = ImGui::GetItemRectMax();
    const auto tint = ImGui::GetColorU32(color);
    const float center = pos.y + h * .5f;
    float x = pos.x + pad;
    if (end.x - pos.x > em * 12) {
        drawIcon(subject, {x, center - side * .65f}, side * 1.3f, tint);
        x += side * 1.3f + pad;
    }
    drawIcon(action, {end.x - pad - side, center - side * .5f}, side,
             open || action == Icon::Hidden ? ImGui::GetColorU32(ImGuiCol_TextDisabled)
                                            : ImGui::GetColorU32(ImGuiCol_Text));
    const float right = end.x - side - 2 * pad;
    if (right > x) {
        ScopedColors colors;
        const auto text = editorTheme().brand ? BrandStyle::strong : style.Colors[ImGuiCol_Text];
        colors.push(ImGuiCol_Text, action == Icon::Hidden ? style.Colors[ImGuiCol_TextDisabled] : text);
        auto* face = headingFont(name, BrandStyle::labelScale);
        if (face)
            ImGui::PushFont(face);
        ImGui::RenderTextEllipsis(draw, {x, pos.y + padY}, {right, center}, right, right, name, nullptr, nullptr);
        if (face)
            ImGui::PopFont();
        colors.push(ImGuiCol_Text, style.Colors[ImGuiCol_TextDisabled]);
        ImGui::RenderTextEllipsis(draw, {x, center + gap * .5f}, {right, end.y}, right, right, detail, nullptr, nullptr);
    }
    return pressed;
}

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
    if (theme.brand) {
        const auto& style = ImGui::GetStyle();
        const float gap = style.ItemSpacing.x;
        const float height = em + style.ItemSpacing.y;
        const float mid = pos.y + height * .5f;
        const auto tint = ImGui::GetColorU32(theme.primary);
        ImGui::Dummy({width, height});
        if (cell < 6 * em) {
            const size_t index = ImMin(current, labels.size() - 1);
            const auto* text = labels[index].c_str();
            draw->AddText({pos.x, mid - em * .5f}, tint, text);
            const float start = pos.x + ImGui::CalcTextSize(text).x + gap;
            const float segment = (pos.x + width - start) / labels.size();
            if (segment > gap)
                for (size_t i = 0; i < labels.size(); ++i)
                    draw->AddLine({start + segment * i, mid}, {start + segment * (i + 1) - gap * .5f, mid},
                                  i <= current ? tint : line, 2 * panelScale());
        } else {
            float previous = pos.x;
            for (size_t i = 0; i < labels.size(); ++i) {
                const char* text = labels[i].c_str();
                const float length = ImGui::CalcTextSize(text).x;
                const float left = pos.x + cell * i + (cell - length - em - gap) * .5f;
                if (i && left > previous + 2 * gap)
                    draw->AddLine({previous + gap, mid}, {left - gap, mid}, line);
                const ImVec2 center(left + em * .5f, mid);
                if (i < current)
                    checkMark(draw, center, em, tint);
                else if (i == current)
                    draw->AddCircleFilled(center, em * .28f, tint);
                else
                    draw->AddCircle(center, em * .25f, muted);
                draw->AddText({left + em + gap, mid - em * .5f}, i == current ? tint : muted, text);
                previous = left + em + gap + length;
            }
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
            ImGui::SetTooltip("%s", current == labels.size() ? "Complete" : labels[current].c_str());
        return;
    }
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

inline void statusDot(ImDrawList* draw, ImVec2 center, const ImVec4& color) {
    draw->AddCircleFilled(center, ImGui::GetFontSize() * .21f, ImGui::GetColorU32(color));
}

inline void status(const char* message, std::string_view tone, bool singleLine = false) {
    const auto& theme = editorTheme();
    const bool preview = tone == "preview";
    const float em = ImGui::GetFontSize();
    const auto pos = ImGui::GetCursorScreenPos();
    const ImVec2 center(pos.x + em / 2, pos.y + em / 2);
    auto* draw = ImGui::GetWindowDrawList();
    if (preview && theme.brand) {
        statusDot(draw, center, theme.warning);
    } else {
        if (preview)
            tone = "warning";
        draw->AddCircleFilled(center, em / 2, ImGui::GetColorU32(theme.action(tone)));
        if (tone == "success")
            checkMark(draw, center, em, ImGui::GetColorU32(theme.onColor));
        else {
            const char* icon = tone == "warning" || tone == "danger" ? "!" : "i";
            draw->AddText({center.x - ImGui::CalcTextSize(icon).x / 2, pos.y},
                          ImGui::GetColorU32(theme.onColor), icon);
        }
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
    const bool preview = theme.brand && tone == "preview";
    const auto& color = tone == "preview" ? theme.warning : theme.action(tone);
    const auto accent = ImGui::GetColorU32(color);
    const float em = ImGui::GetFontSize();
    const float pad = style.WindowPadding.x;
    const float width = ImMax(1.f, ImGui::GetContentRegionAvail().x);
    const float height = 2 * (pad + em) + style.ItemSpacing.y;
    const auto pos = ImGui::GetCursorScreenPos();
    const ImVec2 end(pos.x + width, pos.y + height);
    ImGui::Dummy({width, height});
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(pos, end, ImGui::GetColorU32(ImGuiCol_FrameBg), style.FrameRounding);
    if (!theme.brand)
        draw->AddRectFilled(pos, {pos.x + 0.2f * em, end.y}, accent, style.FrameRounding);
    const float badgeWidth = ImGui::CalcTextSize(badge).x + (preview ? em : 2 * style.FramePadding.x);
    float right = end.x - pad;
    const float top = pos.y + pad;
    const bool showBadge = *badge && width > badgeWidth + 3 * pad + 4 * em;
    if (showBadge && preview) {
        statusDot(draw, {right - badgeWidth + em * .25f, top + em * .5f}, color);
        draw->AddText({right - badgeWidth + em, top}, ImGui::GetColorU32(ImGuiCol_Text), badge);
        right -= badgeWidth + pad;
    } else if (showBadge) {
        const auto fill = theme.brand ? ImGui::GetColorU32(
            ImLerp(style.Colors[ImGuiCol_FrameBg], color, .12f)) : accent;
        draw->AddRectFilled({right - badgeWidth, pos.y + pad * 0.5f},
                            {right, top + em + pad * 0.5f}, fill, style.FrameRounding);
        draw->AddText({right - badgeWidth + style.FramePadding.x, top},
                      theme.brand ? accent : ImGui::GetColorU32(theme.onColor), badge);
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

inline bool targetRow(const char* name, const char* owner, bool selected) {
    const auto& style = ImGui::GetStyle();
    const float em = ImGui::GetFontSize(), gap = style.ItemSpacing.x;
    const auto pos = ImGui::GetCursorScreenPos();
    ImGui::PushID(name);
    ScopedColors colors;
    colors.push(ImGuiCol_Header, BrandStyle::selected);
    const bool clicked = ImGui::Selectable("##target", selected, 0, {0, em + style.ItemInnerSpacing.y});
    ImGui::PopID();
    if (!ImGui::IsItemVisible())
        return clicked;
    auto* draw = ImGui::GetWindowDrawList();
    const auto end = ImGui::GetItemRectMax();
    const float y = pos.y + style.ItemInnerSpacing.y * .5f;
    const auto accent = ImGui::GetColorU32(editorTheme().primary);
    float right = end.x - gap;
    if (owner || selected) {
        right -= em;
        if (selected)
            checkMark(draw, {right + em * .5f, y + em * .5f}, em, accent);
        else
            drawIcon(Icon::Link, {right, y}, em, ImGui::GetColorU32(ImGuiCol_TextDisabled));
        right -= gap;
    }
    if (selected)
        colors.push(ImGuiCol_Text, editorTheme().primary);
    ImGui::RenderTextEllipsis(draw, {pos.x + gap, y}, {right, end.y}, right, right, name, nullptr, nullptr);
    if (ImGui::IsItemHovered())
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
        ImGui::SetTooltip("%s%s%s", name, owner ? "\nMapped to " : "", owner ? owner : "");
    return clicked;
}

inline bool mappingRow(const char* id, const char* source, const char* target,
                       bool selected, bool conflict) {
    const auto& theme = editorTheme();
    const float em = ImGui::GetFontSize();
    const auto pos = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    const float padding = ImGui::GetStyle().ItemInnerSpacing.y;
    const float height = ImGui::GetFrameHeight() + (theme.brand ? -padding : padding);
    ImGui::PushID(id);
    const bool clicked = ImGui::InvisibleButton("##row", {ImMax(1.f, width), height});
    ImGui::PopID();
    if (!ImGui::IsItemVisible())
        return clicked;
    const bool hovered = ImGui::IsItemHovered();
    auto* draw = ImGui::GetWindowDrawList();
    const ImVec2 end(pos.x + width, pos.y + height);
    if (selected || hovered) {
        const auto fill = selected && theme.brand ? ImGui::GetColorU32(BrandStyle::selected) :
            ImGui::GetColorU32(selected ? ImGuiCol_HeaderActive : ImGuiCol_HeaderHovered);
        draw->AddRectFilled(pos, end, fill, ImGui::GetStyle().FrameRounding);
    }
    if (selected && !theme.brand)
        draw->AddRectFilled(pos, {pos.x + em * 0.19f, end.y}, ImGui::GetColorU32(theme.primary));

    const float mid = pos.x + width * 0.5f;
    const float y = pos.y + (height - em) / 2;
    const bool mapped = *target != 0;
    const auto muted = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    const auto& text = selected && theme.brand ? theme.primary : ImGui::GetStyleColorVec4(ImGuiCol_Text);
    const auto accent = conflict ? ImGui::GetColorU32(theme.warning) :
        mapped ? ImGui::GetColorU32(theme.brand ? theme.primary : theme.success) : muted;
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
    const auto cell = [&](float left, float right, const char* value, const ImVec4& color) {
        if (theme.brand) {
            ImGui::PushStyleColor(ImGuiCol_Text, color);
            ImGui::RenderTextEllipsis(draw, {left, y}, {right, end.y}, right, right, value, nullptr, nullptr);
            ImGui::PopStyleColor();
            return;
        }
        const ImVec4 clip(left, pos.y, right, end.y);
        draw->AddText(nullptr, 0, {left, y}, ImGui::GetColorU32(color), value, nullptr, 0, &clip);
    };
    cell(pos.x + em * 0.55f, mid - em, source, text);
    cell(mid + em, end.x, mapped ? target : "Unmapped",
         mapped ? text : ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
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

inline float viewportLabelBottom(ImVec2 origin, ImVec2 size, float toolHeight) {
    const float gap = toolHeight > 0 ? 2 * ImGui::GetStyle().ItemSpacing.x : ImGui::GetFontSize();
    return origin.y + size.y - toolHeight - gap;
}

// A child window keeps clicks on the preview actions out of scene picking.
inline bool beginMotionPreviewActions(ImVec2 origin, ImVec2 size, float toolHeight, bool header) {
    const auto& style = ImGui::GetStyle();
    const float line = ImGui::GetFrameHeight();
    if (header) {
        // Keep Compare visible unless the buttons would obscure the pose.
        if (size.x >= 20 * line && size.y >= 16 * line)
            return false;
        size.x -= style.WindowPadding.x;
    }

    const ImVec2 pad = header ? ImVec2{} : style.ItemInnerSpacing;
    const float gap = style.ItemSpacing.x;
    const float width = ImMin(size.x, 5 * line + gap + 2 * pad.x);
    const float minimum = buttonWidth("Apply") + gap + buttonWidth("Cancel") + 2 * pad.x;
    const float height = line + 2 * pad.y + (width < minimum ? line + style.ItemSpacing.y : 0);
    const float y = header ? origin.y : viewportLabelBottom(origin, size, toolHeight) - height;
    if (width <= 0 || y < origin.y)
        return false;

    ImGui::SetCursorScreenPos({origin.x + (size.x - width) * .5f, y});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, pad);
    if (!header)
        ImGui::PushStyleColor(ImGuiCol_ChildBg, BrandStyle::floating);
    const bool visible = ImGui::BeginChild("MotionPreviewActions", {width, height},
        header ? ImGuiChildFlags_None : ImGuiChildFlags_Borders,
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    if (!header)
        ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    if (!visible)
        ImGui::EndChild();
    return visible;
}

inline void viewportPair(ImVec2 origin, ImVec2 size, ImVec2 bottomTools, const glm::mat4& viewProjection,
                         const char* source, const char* target,
                         const std::optional<glm::vec3>& a, const std::optional<glm::vec3>& b) {
    const auto& theme = editorTheme();
    const float em = ImGui::GetFontSize();
    auto* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(origin, {origin.x + size.x, origin.y + size.y}, true);
    // Only the labels share the bottom edge with the transform controls.
    // Projected markers must keep the original image coordinates.
    const auto& style = ImGui::GetStyle();
    const float margin = style.ItemSpacing.x;
    // On small images leave the pose visible between the labels.
    const float inset = style.ItemInnerSpacing.x;
    const float side = (size.x - bottomTools.x) * .5f - 2 * inset;
    const bool corners = theme.brand && size.x < 38 * em && side >= 4 * em;
    const float bottom = corners ? origin.y + size.y - margin :
                                   viewportLabelBottom(origin, size, bottomTools.y);
    const bool paired = *source && *target;
    const float span = corners ? side : (paired ? .44f * size.x : size.x) - 2 * margin;
    const float padX = corners ? inset : em;
    const float padY = !theme.brand ? em * .45f : corners ? style.ItemInnerSpacing.y : style.FramePadding.y;
    const float indicator = theme.brand ? (corners ? em * .8f : em) : 0;
    const float wrap = span - 2 * padX - indicator;
    const auto tag = [&](const char* label, bool left, const ImVec4& tint) {
        if (!*label || wrap < em)
            return;
        const auto text = ImGui::CalcTextSize(label, nullptr, false, wrap);
        const float width = text.x + 2 * padX + indicator;
        const float height = text.y + 2 * padY;
        const float center = paired ? (left ? .28f : .72f) : .5f;
        const float x = origin.x + (corners ? (left ? inset : size.x - inset - width)
                                             : size.x * center - width * .5f);
        const float y = bottom - height;
        if (y < origin.y + margin)
            return;
        if (theme.brand) {
            floatingPanel(draw, {x, y}, {x + width, bottom});
            statusDot(draw, {x + padX + em * .25f, y + padY + em * .5f}, tint);
        } else {
            draw->AddRectFilled({x, y}, {x + width, bottom}, ImGui::GetColorU32(tint),
                                text.y > em ? ImGui::GetStyle().FrameRounding : em);
        }
        const auto color = theme.brand ? ImGui::GetColorU32(ImGuiCol_Text) : ImGui::GetColorU32(theme.onColor);
        draw->AddText(nullptr, em, {x + padX + indicator, y + padY}, color, label, nullptr, wrap);
    };
    tag(source, true, theme.selected);
    tag(target, false, theme.warning);

    const auto left = a ? viewportPoint(origin, size, viewProjection, *a) : std::nullopt;
    const auto right = b ? viewportPoint(origin, size, viewProjection, *b) : std::nullopt;
    if (left && right) {
        draw->AddLine(*left, *right, EditorTheme::linkShadow, em * 0.27f);
        draw->AddLine(*left, *right, ImGui::GetColorU32(theme.primary), em * 0.13f);
    }
    const auto marker = [&](ImVec2 p, const ImVec4& tint) {
        draw->AddCircleFilled(p, em * 0.78f, EditorTheme::markerShadow);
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
