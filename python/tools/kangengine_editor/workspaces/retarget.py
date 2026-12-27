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


def draw_timeline(app):
    if app.active == "Angle":
        angle = app.tools["Angle"]
        if angle.source_motion is not None:
            source = angle.source_motion
            info = f"{source.num_frames()} frames   ·   {source.fps():g} fps"
            ui.header(angle.source_edit.asset_path.name, info, "", ui.MotionIcon.motion)
            if ui.button("Preview source", symbol=ui.MotionIcon.motion,
                         tooltip="Switch from mapping to source playback"):
                angle._preview_source()
            return
    ui.header("Motion preview", "Open a source clip to enable playback.", "", ui.MotionIcon.motion)


def draw_pair(app):
    if app.active in ("Angle", "IK"):
        tool = app.tools[app.active]
        if not tool.review:
            tool.draw_pair()
    elif imgui._editor_brand():
        ui.header("Joint pairs", "Choose Angle or Robot IK to start.", "", ui.MotionIcon.retarget)
    else:
        ui.section("Joint selection")
        ui.hint("Choose a method to inspect source joints and their targets.")


def draw_output(app):
    if app.active in ("Angle", "IK"):
        tool = app.tools[app.active]
        if not tool.review:
            tool.draw_output()
    elif imgui._editor_brand():
        ui.header("Motion export", "Preview the mapped clip before saving.", "", ui.MotionIcon.motion)
        ui.section("Reusable mapping")
        ui.hint("Save the config as JSON to reuse the same joint pairs on another clip.")
    else:
        ui.section("Motion formats")
        ui.property_row("Angle", "BVH skeleton motion")
        ui.property_row("Robot IK", "NPZ robot motion")
        ui.hint("Save a separate JSON config to reuse the mapping on another clip.")


def draw_retarget(app):
    brand = imgui._editor_brand()
    if app.active in ("Angle", "IK"):
        current = "Robot IK" if app.active == "IK" else "Angle"
        if brand:
            selected = ui.choice("method", _METHODS, current, stretch=True)
        else:
            ui.heading("Retarget")
            selected = ui.choice("method", _METHODS, current, caption="Method")
        if selected != current:
            app.open_retarget(_METHODS[selected])
        app.tools[app.active].draw()
        return

    source = None
    if app.skeletal_clip is not None:
        source = app.skeletal_clip.source
        if brand:
            ui.header(source.name, "From Motion Viewer", "", ui.MotionIcon.motion)
        else:
            ui.section("Source from Motion Viewer")
            imgui.text_wrapped(str(source))
    if brand:
        ui.section("Transfer motion")
        imgui._motion_header("Character", "Map joints between skeletons", "BVH", joint=True)
    else:
        ui.section("Transfer to a character")
        ui.hint("Map joints to another skeleton and save a BVH.")
    if ui.button("Angle##method", wide=True, symbol=ui.MotionIcon.retarget if brand else None):
        app.open_retarget("Angle", source_path=source, background=True)
    if brand:
        ui.section("Solve motion")
        imgui._motion_header("Robot", "Fit links with a pair JSON", "NPZ", model=True)
    else:
        ui.section("Fit to a robot")
        ui.hint("Load a robot and link mappings from a pair JSON. Save the motion as NPZ.")
    if ui.button("Robot IK##method", wide=True, symbol=ui.MotionIcon.retarget if brand else None):
        app.open_retarget("IK", source_path=source, background=True)
