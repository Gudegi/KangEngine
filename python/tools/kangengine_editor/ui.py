"""Shared panel widgets for built-in tools and local editor add-ons."""

from collections.abc import Iterable

from kangengine import imgui

heading = imgui.text_heading
hint = imgui._editor_hint
color = imgui._editor_color
property_row = imgui._property_row
section = imgui._section
same_line_if_fits = imgui._same_line_if_fits
vector3 = imgui._editor_vector3
rotation = imgui._editor_rotation
steps = imgui._editor_steps
status = imgui._editor_status
progress = imgui._editor_progress
mapping_row = imgui._editor_mapping_row
viewport_pair = imgui._editor_viewport_pair


def button(
    label: str, tone: str = "neutral", *, wide: bool = False, tooltip: str | None = None
) -> bool:
    """Draw an editor action, optionally filling the remaining row width."""
    return imgui._editor_button(label, tone, wide=wide, tooltip=tooltip)


def text_input(label: str, value: str) -> str:
    """Place a full-width text field below its label."""
    hint(label)
    imgui.set_next_item_width(-1)
    return imgui.input_text(f"##{label}", value)[1]


def choice(label: str, options: Iterable[str], selected: str) -> str:
    """Draw a single-selection button group and return the active option."""
    for idx, option in enumerate(options):
        if idx:
            same_line_if_fits(option)
        if button(
            f"{option}##{label}", "selected" if option == selected else "neutral"
        ):
            selected = option
    return selected


class MappingList:
    """Search source/target pairs without changing their original row indices."""

    def __init__(self):
        self.query = ""
        self.filter = "All"

    def draw(self, key, rows, selected, *, height=0.0):
        """Return the clicked row index, or None. Rows are (source, target, conflict)."""
        self.query = text_input(f"Search {key}", self.query)
        self.filter = choice(key, ("All", "Mapped", "Unmapped", "Issues"), self.filter)
        query = self.query.strip().casefold()
        clicked = None
        visible = imgui.begin_child(key, height=height, border=True)
        if visible:
            found = False
            for idx, (source, target, conflict) in enumerate(rows):
                if self.filter == "Mapped" and not target:
                    continue
                if self.filter == "Unmapped" and target:
                    continue
                if self.filter == "Issues" and not conflict:
                    continue
                if (
                    query
                    and query not in source.casefold()
                    and query not in target.casefold()
                ):
                    continue
                found = True
                if mapping_row(
                    str(idx),
                    source,
                    target,
                    selected=idx == selected,
                    conflict=conflict,
                ):
                    clicked = idx
            if not found:
                hint("No matching rows. Try another filter or search.")
        imgui.end_child()
        return clicked
