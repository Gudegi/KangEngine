"""Choose a retarget tool without replacing the scene."""

from kangengine import imgui

from .. import ui

_METHODS = {"Angle": "Angle", "Robot IK": "IK"}


def register(editor):
    editor.register_panel("Retarget", draw_retarget, menu_order=5)
    editor.register_panel("Pair Inspector", draw_pair, menu_order=5)
    editor.register_panel("Motion Output", draw_output, menu_order=5)
    editor.register_workspace(
        "Retarget",
        left=("Retarget",),
        right=("Pair Inspector",),
        inspector=("Motion Output",),
        bottom="Timeline",
    )


def draw_pair(app):
    if app.active in ("Angle", "IK"):
        app.tools[app.active].draw_pair()
    else:
        ui.section("Joint selection")
        ui.hint("Choose a method to inspect source joints and their targets.")


def draw_output(app):
    if app.active in ("Angle", "IK"):
        app.tools[app.active].draw_output()
    else:
        ui.section("Motion formats")
        ui.property_row("Angle", "BVH skeleton motion")
        ui.property_row("Robot IK", "NPZ robot motion")
        ui.hint("Save a separate JSON config to reuse the mapping on another clip.")


def draw_retarget(app):
    if app.active in ("Angle", "IK"):
        ui.heading("Retarget")
        current = "Robot IK" if app.active == "IK" else "Angle"
        selected = ui.choice("method", _METHODS, current, caption="Method")
        if selected != current:
            app.open_retarget(_METHODS[selected])
        app.tools[app.active].draw()
        return

    source = None
    if app.sequencer is not None and "skeletal" in app.clips:
        source = app.clips["skeletal"].source
        ui.section("Source from Motion Viewer")
        imgui.text_wrapped(str(source))
    ui.section("Transfer to a character")
    ui.hint("Map joints to another skeleton and save a BVH.")
    if ui.button("Angle##method", wide=True):
        app.open_retarget("Angle", source_path=source, background=True)
    ui.section("Fit to a robot")
    ui.hint("Load a robot and link mappings from a pair JSON. Save the motion as NPZ.")
    if ui.button("Robot IK##method", wide=True):
        app.open_retarget("IK", source_path=source, background=True)
