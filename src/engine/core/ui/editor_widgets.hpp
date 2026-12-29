#pragma once

#include "editor_theme.hpp"
#include "editor_icons.hpp"
#include <imgui_internal.h>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace KE::EditorWidgets {

inline void floatingPanel(ImDrawList* draw, ImVec2 start, ImVec2 end) {
    const auto& style = ImGui::GetStyle();
    draw->AddRectFilled(start, end, ImGui::GetColorU32(BrandStyle::floating), style.ChildRounding);
    draw->AddRect(start, end, ImGui::GetColorU32(ImGuiCol_Border), style.ChildRounding,
                  ImDrawFlags_None, style.ChildBorderSize);
}

inline ImVec2 dockPadding() {
    const bool compact = ImGui::GetMainViewport()->Size.x < 76 * ImGui::GetFontSize();
    return {(compact ? BrandStyle::small : BrandStyle::padding) * panelScale(),
            (BrandStyle::tabHeight - panelFontSize) * .5f * panelScale()};
}

// DockSpace and Begin must reserve the same title height. Restore the regular
// frame padding before drawing the contents, including for floating panels.
inline bool beginPanel(const char* name, bool* open, ImGuiWindowFlags flags = 0) {
    if (!editorTheme().brand)
        return ImGui::Begin(name, open, flags);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, dockPadding());
    const bool visible = ImGui::Begin(name, open, flags);
    ImGui::PopStyleVar();
    return visible;
}

struct ScopedColors {
    int count = 0;
    void push(ImGuiCol role, const ImVec4& color) {
        ImGui::PushStyleColor(role, color);
        ++count;
    }
    ~ScopedColors() { ImGui::PopStyleColor(count); }
};

inline void scaledText(const char* label, float scale) {
    const float previous = ImGui::GetCurrentWindow()->FontWindowScale;
    ImGui::SetWindowFontScale(previous * scale);
    ImGui::TextWrapped("%s", label);
    ImGui::SetWindowFontScale(previous);
}

inline bool needsMergedFont(const char* label) {
    for (const char* p = label; *p; ++p)
        if (static_cast<unsigned char>(*p) >= 128)
            return true;
    return false;
}

inline ImFont* headingFont(const char* label, float scale) {
    // Use the merged face for localized and icon-prefixed labels.
    if (needsMergedFont(label))
        return nullptr;
    const auto& theme = editorTheme();
    return scale > 1.f ? theme.bold : theme.medium;
}

inline void heading(const char* label, float scale = EditorTheme::headingScale) {
    ScopedColors colors;
    if (editorTheme().brand)
        colors.push(ImGuiCol_Text, BrandStyle::strong);
    auto* face = headingFont(label, scale);
    if (face)
        ImGui::PushFont(face);
    scaledText(label, scale);
    if (face)
        ImGui::PopFont();
}

inline void hint(const char* label) {
    ScopedColors colors;
    colors.push(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    if (editorTheme().brand)
        scaledText(label, BrandStyle::hintScale);
    else
        ImGui::TextWrapped("%s", label);
}

inline void itemTooltip(const char* description) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("%s", description);
}

// Flat disclosure rows use the same storage and ID scope as other ImGui
// controls. Keep the trailing chevron aligned across all inspector groups.
inline bool disclosure(const char* label, const char* detail = "", bool initiallyOpen = false,
                       bool secondary = false) {
    if (!editorTheme().brand)
        return ImGui::CollapsingHeader(label, initiallyOpen ? ImGuiTreeNodeFlags_DefaultOpen : 0);
    ImGui::PushID(label);
    const ImGuiID id = ImGui::GetID("##expanded");
    auto* storage = ImGui::GetStateStorage();
    bool open = storage->GetBool(id, initiallyOpen);
    const auto& style = ImGui::GetStyle();
    const float gap = style.ItemSpacing.x;
    const float em = ImGui::GetFontSize();
    const float height = secondary ? ImGui::GetFrameHeight() : BrandStyle::disclosureHeight * panelScale();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
    if (ImGui::Button("##toggle", {-1, height})) {
        open = !open;
        storage->SetBool(id, open);
    }
    ImGui::PopStyleColor();
    const bool hovered = ImGui::IsItemHovered();
    if (hovered)
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    const auto pos = ImGui::GetItemRectMin();
    const auto end = ImGui::GetItemRectMax();
    const float y = pos.y + (height - em) * .5f;
    auto* draw = ImGui::GetWindowDrawList();
    auto* face = secondary ? nullptr : headingFont(label, BrandStyle::labelScale);
    const float fontSize = secondary ? em : em * BrandStyle::labelScale;
    const float labelX = pos.x + (secondary ? gap : 0.f);
    const auto muted = ImGui::GetColorU32(hovered ? ImGuiCol_Text : ImGuiCol_TextDisabled);
    const float right = end.x - em - gap;
    const auto* stop = ImGui::FindRenderedTextEnd(label);
    if (!secondary && pos.y > ImGui::GetCurrentWindow()->DC.CursorStartPos.y + gap)
        draw->AddLine(pos, {end.x, pos.y}, ImGui::GetColorU32(ImGuiCol_Separator, .75f));
    draw->PushClipRect(pos, {right, end.y}, true);
    draw->AddText(face, fontSize, {labelX, pos.y + (height - fontSize) * .5f},
                  secondary ? ImGui::GetColorU32(ImGuiCol_Text) : ImGui::GetColorU32(BrandStyle::strong),
                  label, stop);
    if (*detail) {
        const float x = right - ImGui::CalcTextSize(detail).x;
        const auto width = (face ? face : ImGui::GetFont())->CalcTextSizeA(fontSize, FLT_MAX, 0.f, label, stop).x;
        if (x > labelX + width + gap)
            draw->AddText({x, y}, muted, detail);
    }
    draw->PopClipRect();
    const float cx = end.x - .6f * em, cy = pos.y + .5f * height, r = em * .28f;
    const float sign = open ? -1.f : 1.f;
    const auto arrow = hovered ? ImGui::GetColorU32(editorTheme().primary) : muted;
    draw->AddLine({cx - r, cy - sign * r * .5f}, {cx, cy + sign * r * .5f}, arrow, panelScale() * 1.4f);
    draw->AddLine({cx, cy + sign * r * .5f}, {cx + r, cy - sign * r * .5f}, arrow, panelScale() * 1.4f);
    ImGui::PopID();
    return open;
}

inline bool checkbox(const char* label, bool* value) {
    if (!editorTheme().brand)
        return ImGui::Checkbox(label, value);
    // Keep the check mark close to the text height in dense toolbar rows.
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImGui::GetStyle().ItemInnerSpacing);
    const bool changed = ImGui::Checkbox(label, value);
    ImGui::PopStyleVar();
    if (ImGui::IsItemHovered())
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return changed;
}

inline float buttonWidth(const char* label) {
    return ImGui::CalcTextSize(label, nullptr, true).x + 2 * ImGui::GetStyle().FramePadding.x;
}

inline float checkboxWidth(const char* label) {
    const auto gap = ImGui::GetStyle().ItemInnerSpacing;
    const float side = editorTheme().brand ? ImGui::GetFontSize() + 2 * gap.y : ImGui::GetFrameHeight();
    return side + gap.x + ImGui::CalcTextSize(label, nullptr, true).x;
}

inline void sameLineIfFits(float width) {
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + width <= right)
        ImGui::SameLine();
}

// Keep labels on one grid. Long captions move above the controls as a unit.
inline void fieldLabel(const char* label, float minWidth, bool framed = true, float column = 0.f) {
    const float available = ImGui::GetContentRegionAvail().x;
    if (column <= 0.f)
        column = ImMin(available * 0.36f, ImGui::GetFontSize() * 9.f);
    const float x = ImGui::GetCursorPosX();
    const bool inlineLabel = column + minWidth <= available &&
        ImGui::CalcTextSize(label).x + ImGui::GetStyle().ItemSpacing.x <= column;
    if (framed && inlineLabel)
        ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    ImGui::TextWrapped("%s", label);
    ImGui::PopStyleColor();
    if (inlineLabel)
        ImGui::SameLine(x + column);
}

// KE places the label before the control. Other themes keep ImGui's trailing label.
inline const char* fieldId(const char* id, float minWidthEm = 6.f, float column = 0.f) {
    if (!editorTheme().brand)
        return id + 2;
    fieldLabel(id + 2, minWidthEm * ImGui::GetFontSize(), true, column);
    ImGui::SetNextItemWidth(-FLT_MIN);
    return id;
}

// Use the visible label for sizing, ignoring ImGui's hidden ID suffix.
inline std::pair<float, int> buttonRow(const std::vector<std::string>& labels,
                                       const char* caption, bool stretch, bool segmented,
                                       bool symbols = false) {
    const int count = int(labels.size());
    if (!count)
        return {0, 1};
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    float cell = ImGui::GetFrameHeight();
    float natural = 0;
    for (const auto& label : labels) {
        const float width = buttonWidth(label.c_str());
        natural += width + gap;
        cell = ImMax(cell, width);
    }
    if (caption) {
        // Move the caption above a segmented choice before giving up equal cells.
        const float group = editorTheme().brand && stretch ? count * (cell + gap) : natural;
        fieldLabel(caption, group - gap);
    }
    const float space = ImGui::GetContentRegionAvail().x + gap;
    if (symbols && editorTheme().brand) {
        const float marked = cell + BrandStyle::icon * panelScale() + ImGui::GetStyle().ItemInnerSpacing.x;
        if (count * (marked + gap) <= space)
            cell = marked;
    }
    const int capacity = ImClamp(int(space / (cell + gap)), 1, count);
    // Prefer natural widths to orphaning a short option on a second line.
    if (capacity < count && natural <= space)
        return {0, count};
    const int rows = (count + capacity - 1) / capacity;
    const int columns = (count + rows - 1) / rows;
    const float width = stretch ? ImMax(1.f, IM_TRUNC(space / columns - gap)) : cell;
    if (segmented && columns == count) {
        const auto start = ImGui::GetCursorScreenPos();
        const float right = start.x + count * (width + gap) - gap;
        ImGui::GetWindowDrawList()->AddRectFilled(start, {right, start.y + ImGui::GetFrameHeight()},
            ImGui::GetColorU32(ImGuiCol_FrameBg), ImGui::GetStyle().FrameRounding);
    }
    return {width, columns};
}

inline void alignEnd(float width) {
    const float x = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - width;
    if (ImGui::GetWindowPos().x + x >= ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x)
        ImGui::SameLine(x);
}

inline void toolbarDivider() {
    const auto& style = ImGui::GetStyle();
    const float gap = style.ItemSpacing.x;
    if (ImGui::GetItemRectMax().x + 3 * gap >
        ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x)
        return;
    ImGui::SameLine();
    const auto pos = ImGui::GetCursorScreenPos();
    const float x = pos.x + gap * 0.5f;
    const float height = ImGui::GetFrameHeight();
    ImGui::Dummy({gap, height});
    ImGui::GetWindowDrawList()->AddLine({x, pos.y + style.FramePadding.y},
        {x, pos.y + height - style.FramePadding.y}, ImGui::GetColorU32(ImGuiCol_Separator));
}

inline ImVec4 selectionFill() {
    if (editorTheme().brand)
        return BrandStyle::selected;
    return ImLerp(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg), editorTheme().selected, 0.25f);
}

inline void markSelected() {
    const auto min = ImGui::GetItemRectMin();
    const auto max = ImGui::GetItemRectMax();
    const float inset = ImGui::GetStyle().FrameRounding;
    const float stroke = ImMax(1.f, 0.13f * ImGui::GetFontSize());
    const float bottom = max.y - 1.f;
    ImGui::GetWindowDrawList()->AddRectFilled(
        {min.x + inset, bottom - stroke}, {max.x - inset, bottom},
        ImGui::GetColorU32(editorTheme().selected));
}

inline bool lineButton(const char* id, Icon icon, const char* title, ImVec2 size,
                       bool active, bool workspace = false) {
    const auto fill = active
        ? (workspace ? BrandStyle::activeTab : BrandStyle::selected)
        : ImVec4(0, 0, 0, 0);
    ImGui::PushStyleColor(ImGuiCol_Button, fill);
    const bool pressed = ImGui::Button(id, size);
    ImGui::PopStyleColor();
    const auto start = ImGui::GetItemRectMin();
    const float side = BrandStyle::icon * panelScale();
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float titleWidth = title ? ImGui::CalcTextSize(title).x : 0;
    const float x = start.x + (title && !workspace ? gap :
        (size.x - side - (title ? titleWidth + gap : 0)) * .5f);
    const float mid = start.y + size.y * .5f;
    const auto color = ImGui::GetColorU32(active ? ImGuiCol_CheckMark :
                                         workspace ? ImGuiCol_TextDisabled : ImGuiCol_Text);
    drawIcon(icon, {x, mid - side * .5f}, side, color);
    if (title)
        ImGui::GetWindowDrawList()->AddText(active ? headingFont(title, 1.f) : nullptr, ImGui::GetFontSize(),
            {x + side + gap, mid - ImGui::GetFontSize() * .5f},
            active && workspace ? ImGui::GetColorU32(BrandStyle::strong) : color, title);
    if (ImGui::IsItemHovered())
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return pressed;
}

inline bool button(const char* label, std::string_view tone = "neutral", float width = 0,
                   const char* tooltip = nullptr, std::optional<Icon> symbol = {}) {
    const auto& theme = editorTheme();
    const auto& style = ImGui::GetStyle();
    const bool emphasize = theme.brand && tone == "primary" && theme.medium && !needsMergedFont(label);
    if (emphasize)
        ImGui::PushFont(theme.medium);

    // Narrow docks drop the icon before truncating the caption.
    const float gap = style.ItemInnerSpacing.x;
    const float side = symbol && theme.brand ? BrandStyle::icon * panelScale() : 0.f;
    const float available = ImMax(1.f, ImGui::GetContentRegionAvail().x);
    const float text = ImGui::CalcTextSize(label, nullptr, true).x;
    const float needed = text + 2 * style.FramePadding.x;
    const float natural = needed + (side > 0 ? side + gap : 0.f);
    const float size = width < 0 ? available : ImMin(width > 0 ? width : natural, available);
    const bool marked = side > 0 && size >= text + side + 3 * gap;

    bool clicked;
    {
        ScopedColors colors;
        const bool selected = tone == "selected";
        const bool disabled = ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled;
        if (tone == "quiet") {
            colors.push(ImGuiCol_Button, theme.action(tone));
        } else if (tone != "neutral" && !(tone == "primary" && disabled)) {
            const auto fill = selected ? selectionFill() : theme.action(tone);
            const auto& highlight = selected ? theme.selected : theme.onColor;
            if (!selected || theme.brand)
                colors.push(ImGuiCol_Text, highlight);
            colors.push(ImGuiCol_Button, fill);
            colors.push(ImGuiCol_ButtonHovered, ImLerp(fill, highlight, EditorTheme::buttonHoverMix));
            colors.push(ImGuiCol_ButtonActive, ImLerp(fill, highlight, EditorTheme::buttonActiveMix));
        }

        if (marked)
            ImGui::PushID(label);
        clicked = ImGui::Button(marked ? "##motion_action" : label, {size, 0});
        if (marked)
            ImGui::PopID();
        if (marked && ImGui::IsItemVisible()) {
            const auto pos = ImGui::GetItemRectMin();
            const float x = pos.x + (size - text - side - gap) * .5f;
            const float y = pos.y + ImGui::GetItemRectSize().y * .5f;
            const auto color = ImGui::GetColorU32(ImGuiCol_Text);
            drawIcon(*symbol, {x, y - side * .5f}, side, color);
            ImGui::GetWindowDrawList()->AddText({x + side + gap, y - ImGui::GetFontSize() * .5f},
                                                color, label, ImGui::FindRenderedTextEnd(label));
        }
        if (selected && !theme.brand)
            markSelected();
    }
    if (emphasize)
        ImGui::PopFont();
    if (ImGui::IsItemHovered() || ImGui::IsItemActive())
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    if (tooltip)
        itemTooltip(tooltip);
    else if (size < needed &&
             ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("%.*s", int(ImGui::FindRenderedTextEnd(label) - label), label);
    return clicked;
}

inline float toolbarInset() {
    return (BrandStyle::toolbarHeight * panelScale() - ImGui::GetFrameHeight()) * .5f;
}

inline bool beginToolbar(bool brand) {
    if (!brand)
        return ImGui::BeginMainMenuBar();
    const auto padding = ImGui::GetStyle().FramePadding;
    const float inset = toolbarInset();
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {padding.x, padding.y + inset});
    const bool bar = ImGui::BeginMainMenuBar();
    ImGui::PopStyleVar();
    if (bar) {
        ImGui::SetCursorPos({ImGui::GetStyle().WindowPadding.x, inset});
        ImGui::GetCurrentWindow()->DC.CurrLineTextBaseOffset = padding.y;
    }
    return bar;
}

inline bool beginApplicationMenu(ImTextureID logo) {
    const auto side = ImGui::GetFrameHeight();
    const auto start = ImGui::GetCursorScreenPos();
    if (button(logo ? "##KE" : "KE", "quiet", side * 1.6f,
               "Application menu"))
        ImGui::OpenPopup("##Application");
    const auto end = ImGui::GetItemRectMax();
    if (logo) {
        auto* draw = ImGui::GetWindowDrawList();
        draw->AddImage(logo, start, {start.x + side, end.y});
        ImGui::RenderArrow(draw, {end.x - side * .45f, start.y + side * .35f},
                           ImGui::GetColorU32(ImGuiCol_TextDisabled), ImGuiDir_Down, .65f);
    }
    ImGui::SetNextWindowPos({start.x, end.y + ImGui::GetStyle().ItemSpacing.y});
    ImGui::SetNextWindowSizeConstraints({side * 6, 0}, {FLT_MAX, FLT_MAX});
    return ImGui::BeginPopup("##Application");
}

// A whole row is clickable, including the label and optional color legend.
inline bool option(const char* label, bool* value, const ImVec4* swatch = nullptr) {
    if (!editorTheme().brand)
        return ImGui::Checkbox(label, value);
    const auto& style = ImGui::GetStyle();
    const float em = ImGui::GetFontSize();
    const float width = ImGui::GetContentRegionAvail().x;
    const float gap = width < 12 * em ? style.ItemInnerSpacing.x : style.ItemSpacing.x;
    const float caption = width - 2 * em - 3 * gap - (swatch ? .6f * em + gap : 0.f);
    const float labelWidth = ImGui::CalcTextSize(label).x;
    const bool wrap = caption >= 4 * em && labelWidth > caption;
    const float height = wrap ? ImGui::CalcTextSize(label, nullptr, false, caption).y : em;
    ImGui::PushID(label);
    ImGui::PushStyleColor(ImGuiCol_Button, editorTheme().action("quiet"));
    const bool changed = ImGui::Button("##option", {-1, height + 2 * style.FramePadding.y});
    ImGui::PopStyleColor();
    ImGui::PopID();
    if (ImGui::IsItemHovered() || ImGui::IsItemActive())
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    if (changed)
        *value = !*value;
    const auto start = ImGui::GetItemRectMin(), end = ImGui::GetItemRectMax();
    const float y = (start.y + end.y) * .5f;
    auto* draw = ImGui::GetWindowDrawList();
    float x = start.x + gap;
    if (swatch) {
        draw->AddCircleFilled({x + .3f * em, y}, .3f * em, ImGui::GetColorU32(*swatch));
        x += .6f * em + gap;
    }
    const float right = end.x - gap, left = right - 2.f * em;
    const float radius = .55f * em;
    const auto track = *value ? editorTheme().primary : style.Colors[ImGuiCol_Separator];
    const auto thumb = *value ? editorTheme().onColor : style.Colors[ImGuiCol_TextDisabled];
    draw->AddRectFilled({left, y - radius}, {right, y + radius}, ImGui::GetColorU32(track), radius);
    draw->AddCircleFilled({*value ? right - radius : left + radius, y}, radius * .68f,
                          ImGui::GetColorU32(thumb));
    if (wrap) {
        draw->AddText(nullptr, em, {x, start.y + style.FramePadding.y},
                      ImGui::GetColorU32(ImGuiCol_Text), label, nullptr, caption);
    } else if (left - gap > x)
        ImGui::RenderTextEllipsis(draw, {x, y - em * .5f}, {left - gap, end.y},
                                  left - gap, left - gap, label, nullptr, nullptr);
    if (!wrap && labelWidth > caption)
        itemTooltip(label);
    return changed;
}

inline bool iconButton(const char* label, const char* tooltip, float side) {
    ScopedColors colors;
    colors.push(ImGuiCol_Button, editorTheme().action("quiet"));
    const float padding = ImMax(0.f, (side - ImGui::GetFontSize()) * .5f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(0, padding));
    const bool clicked = ImGui::Button(label, {side, side});
    ImGui::PopStyleVar();
    if (ImGui::IsItemHovered() || ImGui::IsItemActive())
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    itemTooltip(tooltip);
    return clicked;
}

inline void section(const char* label, bool align = false) {
    const float em = ImGui::GetFontSize();
    if (editorTheme().brand) {
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
        if (align)
            ImGui::AlignTextToFramePadding();
        heading(label, BrandStyle::labelScale);
        return;
    }
    ImGui::Dummy({0, em * 0.3f});
    if (align) {
        ImGui::AlignTextToFramePadding();
        heading(label, EditorTheme::sectionScale);
        return;
    }
    const auto pos = ImGui::GetCursorScreenPos();
    const float right = pos.x + ImGui::GetContentRegionAvail().x;
    auto* draw = ImGui::GetWindowDrawList();
    heading(label, EditorTheme::sectionScale);
    const float start = ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x;
    if (start < right) {
        const float y = pos.y + ImGui::GetItemRectSize().y * 0.5f;
        draw->AddLine({start, y}, {right, y}, ImGui::GetColorU32(ImGuiCol_Separator));
    }
}

inline void propertyRow(const char* label, const char* value) {
    fieldLabel(label, 5 * ImGui::GetFontSize(), false);
    ImGui::TextWrapped("%s", value);
}

inline bool vector3(const char* label, float* values, float speed, bool readOnly,
                    float limit = 0.f) {
    const auto drag = [&](float* value) {
        return ImGui::DragFloat("##value", value, speed, -limit, limit, "%.3f",
                                limit > 0 ? ImGuiSliderFlags_AlwaysClamp : ImGuiSliderFlags_None);
    };
    const auto& theme = editorTheme();
    const float available = ImGui::GetContentRegionAvail().x;
    const auto& style = ImGui::GetStyle();
    if (theme.brand && available >= 15 * ImGui::GetFontSize()) {
        const float em = ImGui::GetFontSize();
        const float gap = style.ItemInnerSpacing.x;
        const bool degrees = std::string_view(label) == "Rotation (degrees)";
        const float labelWidth = std::max(5.f * em, ImGui::CalcTextSize(degrees ? "Rotation °" : label).x);
        const bool inlineLabel = available - labelWidth - gap >= 15 * em;
        const float width = (available - (inlineLabel ? labelWidth + gap : 0) - 2 * gap) / 3;
        const float start = ImGui::GetCursorPosX();
        bool changed = false;
        ImGui::PushID(label);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {gap, style.FramePadding.y});
        if (inlineLabel)
            ImGui::AlignTextToFramePadding();
        hint(inlineLabel && degrees ? "Rotation °" : label);
        if (degrees)
            itemTooltip("Rotation in degrees");
        if (inlineLabel)
            ImGui::SameLine(start + labelWidth + gap);
        for (int i = 0; i < 3; ++i) {
            if (i)
                ImGui::SameLine(0, gap);
            ImGui::PushID(i);
            const auto pos = ImGui::GetCursorScreenPos();
            auto* draw = ImGui::GetWindowDrawList();
            const auto fill = ImGui::GetColorU32(ImGuiCol_FrameBg, readOnly ? .55f : 1.f);
            draw->AddRectFilled(pos, {pos.x + width, pos.y + ImGui::GetFrameHeight()},
                                fill, style.FrameRounding);
            ImGui::AlignTextToFramePadding();
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + gap);
            ImGui::TextColored(theme.axes[i], "%s", EditorTheme::axisLabels[2 * i]);
            ImGui::SameLine(0, 0);
            const float inputWidth = pos.x + width - ImGui::GetCursorScreenPos().x;
            ImGui::SetNextItemWidth(inputWidth);
            ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0,0,0,0));
            if (readOnly) {
                const float number = ImAbs(values[i]) < .0005f ? 0.f : values[i];
                ImGui::Dummy({inputWidth, ImGui::GetFrameHeight()});
                char text[48];
                ImFormatString(text, sizeof(text), "%.3f", number);
                ImGui::RenderTextClipped(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
                                         text, nullptr, nullptr, {.5f, .5f});
            } else {
                changed |= drag(values + i);
            }
            if (!readOnly && ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
                ImGui::SetTooltip("%s %s   %.6g%s", label, EditorTheme::axisLabels[2 * i],
                                  values[i], readOnly ? "   (read-only)" : "");
            ImGui::PopStyleColor();
            ImGui::PopID();
        }
        ImGui::PopStyleVar();
        ImGui::PopID();
        return changed;
    }
    const float cell = ImGui::CalcTextSize("X-000.000").x + style.ItemInnerSpacing.x +
                       2 * style.CellPadding.x + (readOnly ? 0 : 2 * style.FramePadding.x);
    const bool stacked = available < 3 * cell;
    hint(label);
    bool changed = false;
    if (ImGui::BeginTable(label, stacked ? 1 : 3, ImGuiTableFlags_SizingStretchSame)) {
        for (int i = 0; i < 3; ++i) {
            ImGui::TableNextColumn();
            if (!readOnly)
                ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme.axes[i], "%s", EditorTheme::axisLabels[2 * i]);
            const float axisGap = ImGui::GetFontSize() - ImGui::GetItemRectSize().x;
            ImGui::SameLine(0, ImMax(0.f, axisGap) + style.ItemInnerSpacing.x);
            if (readOnly) {
                // Suppress negative zero at the displayed precision.
                ImGui::Text("%.3f", ImAbs(values[i]) < 0.0005f ? 0.f : values[i]);
            } else {
                ImGui::PushID(i);
                ImGui::SetNextItemWidth(-1);
                changed |= drag(values + i);
                ImGui::PopID();
            }
        }
        ImGui::EndTable();
    }
    return changed;
}

} // namespace KE::EditorWidgets
