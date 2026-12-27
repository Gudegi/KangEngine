"""Use the source joint span to suggest file unit conversions."""

import numpy as np

import kangengine as ke
from kangengine import imgui

from .. import ui


_SOURCE_UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def source_unit(scale):
    return next((name for name, value in _SOURCE_UNITS.items() if value == scale), "")


def joint_height(state, up_axis):
    """Measure the vertical span of joint centers in one pose, excluding the mesh."""
    up = 2 if up_axis == ke.UpAxis.Z else 1
    return float(np.ptp(state.compute_global_matrices()[:, up, 3]))


def bind_height(tree, up_axis, rotations=None):
    # Measure once at import so crouches and jumps never change the unit suggestion.
    if rotations is None:
        rotations = []
        for idx in range(tree.num_joints()):
            q = tree.local_rotation(idx)
            rotations.append((q.w, q.x, q.y, q.z))
    bind = ke.animation.SkeletonState.from_rotation_and_root_translation(tree, rotations, (0, 0, 0))
    return joint_height(bind, up_axis)


def _suggested_unit(height, scale):
    # Only offer a conversion when it would yield a plausible human-sized rig.
    for unit, factor in _SOURCE_UNITS.items():
        if 0.5 <= height * factor / scale <= 3.0:
            return unit
    return None


class MotionUnits:
    def __init__(self, height):
        self.height = height
        self.scale_error = ""

    def draw(self, scale, *, compact=False):
        """Return a requested scale. Keep the displayed value until the new rig is ready."""
        height = self.height
        current = source_unit(scale)
        caption = None if compact else "Source unit"
        selected = ui.choice("import_unit", _SOURCE_UNITS, current, caption=caption)
        if compact:
            width = imgui.calc_text_size("100.0000")[0] * (1.1 if imgui._editor_brand() else 1.3)
            ui.same_line_if_fits("Scale", width)
            if imgui._editor_brand():
                ui.hint("Scale", align=True)
                imgui.same_line()
                imgui.set_next_item_width(-1)
                commit, value = ui.curve_value("##import_scale", scale)
            else:
                imgui.set_next_item_width(width)
                commit, value = ui.curve_value("Scale##import_scale", scale)
        else:
            ui.field_label("Import scale")
            imgui.set_next_item_width(-1)
            commit, value = ui.curve_value("##import_scale", scale)
        if selected != current:
            self.scale_error = ""
            return _SOURCE_UNITS[selected]
        if commit:
            self.scale_error = ""
            # Match the four decimals displayed by the numeric input.
            value = round(value, 4)
            if not 0.0001 <= value <= 100:
                self.scale_error = "Enter a scale from 0.0001 to 100."
            elif value != round(scale, 4):
                return value
        if self.scale_error:
            ui.status(self.scale_error, "danger")

        if height > 0 and not 0.25 <= height <= 5.0:
            ui.status("Unusual skeleton scale. Check the source unit.", "warning")
            unit = _suggested_unit(height, scale)
            if unit and ui.button(f"Use {unit}##fix_unit", "primary"):
                self.scale_error = ""
                return _SOURCE_UNITS[unit]
        return None
