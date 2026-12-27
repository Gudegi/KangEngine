"""Shared panel widgets for built-in tools and local editor add-ons."""

from collections.abc import Iterable
import sys

from kangengine import imgui
from kangengine.animation._editing.curves import (
    CubicCurve as CubicCurve,
    CurveKey as CurveKey,
    KeyTransform as KeyTransform,
    ScalarCurve as ScalarCurve,
)

from .channel_tree import ChannelTree as ChannelTree
from .key_tools import KeyTools as KeyTools
from .motion_contacts import MotionContacts as MotionContacts
from .motion_mirror import MotionMirror as MotionMirror
from .motion_review import MotionReview as MotionReview
from .timeline import CurveOverlay as CurveOverlay, TimelineTracks as TimelineTracks

_MODIFIER = "Cmd" if sys.platform == "darwin" else "Ctrl"
SAVE_SHORTCUT = f"{_MODIFIER}+S"
SAVE_AS_SHORTCUT = f"{_MODIFIER}+Shift+S"

heading = imgui.text_heading
hint = imgui._editor_hint
color = imgui._editor_color
property_row = imgui._property_row
section = imgui._section
field_label = imgui._field_label
toolbar_divider = imgui._toolbar_divider
row_height = imgui._editor_row_height
icons = imgui._editor_icons
MotionIcon = imgui._MotionIcon
align_end = imgui._align_end
same_line_if_fits = imgui._same_line_if_fits
vector3 = imgui._editor_vector3
rotation = imgui._editor_rotation
curve_value = imgui._curve_value
steps = imgui._editor_steps
status = imgui._editor_status
progress = imgui._editor_progress
summary = imgui._editor_summary
header = imgui._editor_header
option = imgui._editor_option
SearchPicker = imgui._SearchPicker
mapping_row = imgui._editor_mapping_row
viewport_pair = imgui._editor_viewport_pair


def input_label(label: str) -> str:
    """Draw a separate grid label and use a hidden label for the scalar control."""
    if not imgui._editor_brand():
        return label
    field_label(label, 8)
    imgui.set_next_item_width(-1)
    return f"##{label}"


def menu_item(label: str, enabled: bool = True) -> bool:
    return imgui._menu_item(label, enabled)


def button(
    label: str, tone: str = "neutral", *, wide: bool = False, width: float = 0,
    tooltip: str | None = None, symbol: MotionIcon | None = None,
) -> bool:
    """Draw an editor action, optionally filling the remaining row width."""
    return imgui._editor_button(label, tone, wide=wide, width=width, tooltip=tooltip, symbol=symbol)


def icon_button(label: str, icon: str, *, tooltip: str | None = None) -> bool:
    """Draw a toolbar icon with a stable action ID and a text description."""
    return imgui._editor_button(label, "quiet", icon=icons[icon], tooltip=tooltip)


class ButtonRow:
    """Size a row for the current panel, keeping equal widths where possible."""

    __slots__ = ("width", "columns", "index")

    def __init__(self, labels, *, caption=None, stretch=True, segmented=False, symbols=False):
        self.width, self.columns = imgui._editor_row(labels, caption, stretch, segmented, symbols)
        self.index = 0

    def button(self, label, tone="neutral", *, tooltip=None, symbol=None):
        if self.index % self.columns:
            imgui.same_line()
        self.index += 1
        # Ragged rows reserve only each caption's natural width.
        return button(label, tone, width=self.width, tooltip=tooltip, symbol=symbol if self.width else None)

    def toggle(self, label, enabled):
        """Return the new state of an independent option in the row."""
        if self.button(label, "selected" if enabled else "neutral"):
            return not enabled
        return enabled


def actions(*labels: str, primary: str | None = None) -> str | None:
    """Return the clicked label from an evenly spaced row of actions."""
    row = ButtonRow(labels)
    clicked = None
    for label in labels:
        if row.button(label, "primary" if label == primary else "neutral"):
            clicked = label
    return clicked


def toggle(label: str, enabled: bool, *, action: str | None = None) -> tuple[bool, bool]:
    """Return the new toggle state and whether its adjacent action was requested."""
    _, enabled = imgui.checkbox(label, enabled)
    if not action or not enabled:
        return enabled, False
    align_end((action,))
    return enabled, button(action)


def text_input(label: str, value: str) -> str:
    """Place a full-width text field below its label."""
    hint(label)
    imgui.set_next_item_width(-1)
    return imgui.input_text(f"##{label}", value)[1]


def choice(label: str, options: Iterable[str], selected: str, *,
           caption: str | None = None, stretch: bool = False, tools=None) -> str:
    """Draw a segmented choice in a toolbar or a labeled panel row."""
    options = tuple(options)
    grouped = imgui._editor_brand()
    row = ButtonRow(options, caption=caption, stretch=stretch or caption is not None,
                    segmented=grouped, symbols=bool(tools))
    idle = "quiet" if grouped and row.width and row.columns == len(options) else "neutral"
    for option in options:
        symbol, tip = tools[option] if tools else (None, None)
        if row.button(f"{option}##{label}", "selected" if option == selected else idle, symbol=symbol, tooltip=tip):
            selected = option
    return selected


class TangentControls:
    """Edit one component. A side is 0 for incoming, 1 for outgoing, or None for both."""

    def __init__(self):
        self.linked = True

    def draw(self, slopes, unit, apply):
        hint(f"Tangents ({unit}/frame)")
        same_line_if_fits("Linked", checkbox=True)
        _, self.linked = imgui.checkbox("Linked", self.linked)
        width = imgui.calc_text_size("-000.0000")[0] * 1.25
        for side, (name, slope) in enumerate(zip(("In", "Out"), slopes)):
            if side:
                same_line_if_fits(name, width)
            imgui.set_next_item_width(width)
            imgui.begin_disabled(slope is None)
            changed, value = curve_value(name, slope or 0.0)
            imgui.end_disabled()
            if changed:
                apply(side, value)
                return
        row = ButtonRow(("Auto", "Flat"))
        if row.button("Auto", tooltip="Recompute both slopes from neighboring keys"):
            apply(None, None)
        if row.button("Flat", tooltip="Set both slopes to zero"):
            apply(None, 0.0)


class KeyTransformEditor:
    """Stage precise offsets and scale factors until Apply or a one-frame nudge."""

    def __init__(self):
        self.pivot = "First"
        self._unit = None
        self._reset()

    def _reset(self):
        self.frame_offset = 0
        self.value_offset = 0.0
        self.time_scale = self.value_scale = 1.0

    def draw(self, selection, apply, *, unit=None, retime=True):
        """Call apply(transform, pivot) once. Omit unit for timing-only tracks."""
        if not selection:
            return
        # Never carry an uncommitted angular offset into a position curve.
        if self._unit != unit:
            self._unit = unit
            self._reset()
        section(f"Transform   /   {len(selection)} selected")
        if retime:
            self.pivot = choice("pivot", ("First", "Center", "Playhead"), self.pivot, caption="Pivot")
        field_label("Frame offset")
        imgui.set_next_item_width(-1)
        self.frame_offset = imgui._input_int("##frames", self.frame_offset)
        if retime:
            field_label("Time scale")
            imgui.set_next_item_width(-1)
            _, self.time_scale = curve_value("##time_scale", self.time_scale, enter=False)
        if unit is not None:
            field_label(f"Offset ({unit})")
            imgui.set_next_item_width(-1)
            _, self.value_offset = curve_value("##value_offset", self.value_offset, enter=False)
            field_label("Value scale")
            imgui.set_next_item_width(-1)
            _, self.value_scale = curve_value("##value_scale", self.value_scale, enter=False)
        row = ButtonRow(("-1f", "+1f", "Apply", "Reset"))
        if row.button("-1f", tooltip="Move selection one frame earlier"):
            apply(KeyTransform(frame_offset=-1), self.pivot)
        if row.button("+1f", tooltip="Move selection one frame later"):
            apply(KeyTransform(frame_offset=1), self.pivot)
        if row.button("Apply##transform", "primary", tooltip="Scale around the pivot, then apply offsets"):
            transform = KeyTransform(
                self.frame_offset, self.time_scale if retime else 1.0,
                self.value_offset if unit is not None else 0.0,
                self.value_scale if unit is not None else 1.0,
            )
            apply(transform, self.pivot)
            self._reset()
        if row.button("Reset##transform", "quiet"):
            self._reset()


def clipped_rows(items, reveal, draw):
    """Draw visible rows and include a newly selected item for scroll-to-selection."""
    clicked = None
    focus = items.index(reveal) if reveal is not None and reveal in items else -1

    def draw_range(first, end):
        nonlocal clicked
        for idx in range(first, end):
            item = items[idx]
            if draw(item):
                clicked = item
            if idx == focus:
                imgui._reveal_item()

    imgui._clip_rows(len(items), focus, draw_range)
    return clicked


class MappingList:
    """Search source/target pairs without changing their original row indices."""

    def __init__(self):
        self.query = ""
        self.filter = "All"
        self._last_selection = None
        self._rows = None

    def _matching_ids(self, rows):
        query = self.query.strip().casefold()
        if not query and self.filter == "All":
            return range(len(rows))

        # Built-in rows are immutable. Add-ons can edit their lists in place.
        if rows is self._rows and self._query == query and self._filter == self.filter:
            return self._filtered
        self._rows = rows if isinstance(rows, tuple) else None
        self._query, self._filter = query, self.filter
        self._filtered = []
        for idx, (source, target, issue) in enumerate(rows):
            if self.filter == "Mapped" and not target:
                continue
            if self.filter == "Unmapped" and target:
                continue
            if self.filter == "Issues" and not issue:
                continue
            if query and query not in source.casefold() and query not in target.casefold():
                continue
            self._filtered.append(idx)
        return self._filtered

    def draw(self, key, rows, selected, *, height=0.0):
        """Return the clicked row index, or None. Rows are (source, target, conflict)."""
        brand = imgui._editor_brand()
        search = imgui._editor_search if brand else text_input
        self.query = search(f"Search {key}", self.query)
        self.filter = choice(key, ("All", "Mapped", "Unmapped", "Issues"), self.filter, stretch=True)
        clicked = None
        if brand and not height:
            # A short dock can scroll the parent to reach at least three rows.
            height = max(3 * row_height(), imgui.content_region_avail()[1])
        if imgui.begin_child(key, height=height, border=not brand):
            def draw_row(idx):
                source, target, conflict = rows[idx]
                return mapping_row(str(idx), source, target, selected=idx == selected, conflict=conflict)

            matches = self._matching_ids(rows)
            reveal = selected if brand and selected != self._last_selection else None
            clicked = clipped_rows(matches, reveal, draw_row)
            self._last_selection = selected
            if not matches:
                hint("No matching rows. Try another filter or search.")
        imgui.end_child()
        return clicked
