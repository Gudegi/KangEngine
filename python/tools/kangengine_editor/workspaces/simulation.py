"""Expose the existing scene physics inspector."""

import kangengine as ke
from kangengine import imgui

from .. import ui


def register(editor):
    editor.register_panel("Physics Inspector", draw_physics, menu_order=3)
    editor.register_workspace("Simulation", left=("Physics Inspector",))


def start_sample(app):
    from ..scene.ball_drop import create_ball_drop

    app.activate("Scene")
    app._panel_layout.select_workspace("Simulation")
    app.clear_debug_lines(app.GRID_PATH)
    create_ball_drop(app)


def draw_physics(app):
    ui.section("Viewport shortcuts")
    if app.playback_controller.has_targets:
        if imgui.button("Switch to scene physics"):
            app.activate("Scene")
    else:
        imgui.text_disabled("Click the viewport to use shortcuts.")
        ui.property_row("Enter", "Play or pause")
        ui.property_row("Space", "Step one frame")
        ui.property_row("R", "Reset")

    ui.section("Scene physics")
    if app._draw_physics_inspector():
        return
    imgui.text_wrapped("Open a scene with rigid bodies using File > Open Scene.")
    if app.up_axis == ke.UpAxis.Z and not app._physics_preview_active and not app._has_linked_stage:
        if ui.button("Try Ball Drop", "primary", wide=True):
            if any(
                p.get_path() not in ("/.Resources", "/lights")
                for p in app.scene.get_root_prim().get_children()
            ):
                app.registry.panel_errors["Physics Inspector"] = "Start the sample in an empty scene."
            else:
                start_sample(app)
        app._show_panel_error("Physics Inspector")
