"""Choose a retarget tool without replacing the scene."""

from kangengine import imgui

from .. import ui

_METHODS = {"Angle": "Angle", "Robot IK": "IK"}


def register(editor):
    editor.register_panel("Retarget", draw_retarget, menu_order=5)
    editor.register_workspace("Retarget", left=("Retarget",), bottom="Timeline")


def draw_retarget(app):
    ui.section("Retarget method")
    current = "Robot IK" if app.active == "IK" else app.active
    selected = ui.choice("method", _METHODS, current)
    if selected != current:
        options = {}
        if app.sequencer is not None and "skeletal" in app.clips:
            options["source_path"] = app.clips["skeletal"].source
        app.open_retarget(_METHODS[selected], **options)
    imgui.separator()
    if app.active in ("Angle", "IK"):
        app.tools[app.active].draw()
    else:
        ui.property_row("Angle", "Map joints between two skeletons.")
        ui.property_row("Robot IK", "Fit motion to a robot with a pair config.")
        if app.sequencer is not None and "skeletal" in app.clips:
            ui.section("Source motion")
            imgui.text_wrapped(str(app.clips["skeletal"].source))
