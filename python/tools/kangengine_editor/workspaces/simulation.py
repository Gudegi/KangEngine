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


def _shortcuts():
    ui.hint("Click the viewport to use shortcuts.")
    ui.property_row("Enter", "Play or pause")
    ui.property_row("Space", "Pause or step once")
    ui.property_row("R", "Reset")


def draw_physics(app):
    brand = imgui._editor_brand()
    motion = app.playback_controller.has_targets
    if brand:
        backend = "PhysX" if app.backend == "physx" else "Newton"
        state = "Motion playback" if motion else "Preview active" if app._physics_preview_active else "Scene preview"
        ui.header("Rigid bodies", state, backend, ui.MotionIcon.bolt)
    else:
        ui.section("Viewport shortcuts")
    if motion:
        if ui.button("Switch to scene physics", wide=brand):
            app.activate("Scene")
    elif not brand:
        _shortcuts()

    if not brand:
        ui.section("Scene physics")
    if not app._draw_physics_inspector():
        _empty_physics(app, brand)
    if brand and not motion and imgui._editor_disclosure("Viewport shortcuts", secondary=True):
        _shortcuts()


def _empty_physics(app, brand):
    busy = bool(app._document_busy() or app.files.job or app.loading.job)
    if brand:
        ui.section("No rigid bodies")
        ui.hint("Open a physics scene or add a shape with a static or dynamic body.")
        imgui.begin_disabled(busy)
        if ui.button("Open Scene...", wide=True):
            app.files.request("scene")
        imgui.end_disabled()
    else:
        imgui.text_wrapped("Open a scene with rigid bodies using File > Open Scene.")
    if app.up_axis == ke.UpAxis.Z and not app._physics_preview_active and not app._has_linked_stage:
        imgui.begin_disabled(busy)
        sample = ui.button("Try Ball Drop", "primary", wide=True)
        imgui.end_disabled()
        if sample:
            if any(
                p.get_path() not in ("/.Resources", "/lights")
                for p in app.scene.get_root_prim().get_children()
            ):
                app.registry.panel_errors["Physics Inspector"] = "Start the sample in an empty scene."
            else:
                start_sample(app)
        app._show_panel_error("Physics Inspector")
