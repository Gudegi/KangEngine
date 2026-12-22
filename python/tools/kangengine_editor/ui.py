"""Shared panel widgets for built-in tools and local editor add-ons."""

from collections.abc import Iterable

from kangengine import imgui

heading = imgui.text_heading
hint = imgui.text_disabled
property_row = imgui._property_row
section = imgui._section
same_line_if_fits = imgui._same_line_if_fits
vector3 = imgui._editor_vector3


def button(label: str, tone: str = "neutral", *, wide: bool = False) -> bool:
    """Draw an editor action, optionally filling the remaining row width."""
    return imgui._editor_button(label, tone, wide=wide)


def choice(label: str, options: Iterable[str], selected: str) -> str:
    """Draw a single-selection button group and return the active option."""
    for idx, option in enumerate(options):
        if idx:
            same_line_if_fits(option)
        if button(f"{option}##{label}", "selected" if option == selected else "neutral"):
            selected = option
    return selected
