"""Motion viewer and editing controls for the shared editor."""

from kangengine import imgui

from .. import ui


def register(editor):
    editor.register_panel("Motion Tools", draw_tools, menu_order=1)
    editor.register_panel("Solver", draw_solver, menu_order=4)
    editor.register_workspace("Animation", left=("Motion Tools",), bottom="Timeline")


def draw_solver(app):
    if app.active == "Edit":
        app.tools["Edit"].draw("Solver")
    else:
        imgui.text_wrapped("Open a motion in Motion Tools to edit solver settings.")


def choose_motion(app):
    from ..animation.retarget_editor_common import RetargetFileDialogs

    RetargetFileDialogs.open_file(
        "edit", "Open motion or project", "Motion{.npz,.bvh,.fbx}"
    )
    app._opening_motion = True


def process_open_dialog(app):
    finished, path = imgui.display_file_dialog("edit")
    if not finished:
        return
    app._opening_motion = False
    if path:
        open_file(app, path)


def open_file(app, path):
    app._panel_layout.select_workspace("Animation")
    try:
        app.open_motion(path)
    except (OSError, ValueError, RuntimeError) as error:
        app.registry.panel_errors["Motion Tools"] = str(error)


def draw_file_menu(app):
    project = app.tools.get("Edit")
    available = not app._physics_preview_active and not app.output.animation
    if imgui._menu_item("Open Motion or Project...", available and project is None):
        choose_motion(app)
    if project is None:
        return
    if app.active != "Edit":
        if imgui._menu_item("Resume Motion Editing", available):
            app._panel_layout.select_workspace("Animation")
            app.activate("Edit")
    else:
        project.draw_save_actions(menu=True, enabled=available and project.pending is None)


def draw_inspector(app, prim):
    if app.active != "Edit":
        return False
    editor = app.tools["Edit"]
    if prim != editor.handle.prim:
        return False
    editor.draw_inspector()
    return True


def draw_tools(app):
    project = app.tools.get("Edit")
    if app.active == "Edit":
        ui.heading("Motion Editor")
        ui.same_line_if_fits("Back to Viewer")
        if ui.button("Back to Viewer"):
            app.activate("Viewer")
            return
    else:
        if app.active == "Viewer":
            ui.heading("Motion Viewer")
        elif ui.button("Motion Viewer", "primary"):
            app.activate("Viewer")
        if project:
            ui.same_line_if_fits("Resume Editing")
            if ui.button("Resume Editing", "primary"):
                app.activate("Edit")
                return
        else:
            loaded = app.sequencer is not None and "skeletal" in app.clips
            if loaded:
                ui.same_line_if_fits("Edit Motion")
                if ui.button("Edit Motion", "primary"):
                    app.edit_loaded_motion()
                    return
            if ui.button(
                "Open for Editing...", "neutral" if loaded else "primary"
            ):
                choose_motion(app)
            if not loaded:
                ui.same_line_if_fits("Edit a Walk")
                if imgui.button("Edit a Walk"):
                    app.open_motion()
                    return

    if project and app.active != "Edit":
        ui.property_row("Paused", project.timeline.motion_name)
    if app.active not in ("Viewer", "Edit"):
        return

    # Keep mode switching visible while the controls below it scroll.
    visible = imgui.begin_child(
        app.active, flags=imgui.WindowFlags_HorizontalScrollbar
    )
    try:
        if not visible:
            return
        if app.active == "Edit":
            _draw_edit_controls(app)
        else:
            app._ensure_motion_tools()
            app._draw_motion_tools()
    finally:
        imgui.end_child()


def _draw_edit_controls(app):
    editor = app.tools["Edit"]
    editor.draw("Motion Tools")
    if editor.pending is not None:
        return
    if not app._panel_layout.is_panel_open("Solver") and imgui.collapsing_header(
        "Solver"
    ):
        editor.draw("Solver")

    ui.section("Project")
    ui.property_row("Clip", editor.timeline.motion_name)
    timeline_open = app._panel_layout.is_panel_open("Timeline")
    if not timeline_open and imgui.button("Show Timeline"):
        app._panel_layout.set_panel_open("Timeline", True)
    if editor.status:
        imgui.text_wrapped(editor.status)
    else:
        ui.hint("Save or export from File or Timeline.")
    if imgui.button("Close Project..."):
        if not editor.has_unsaved_edits():
            app.close_motion()
            return
        app._confirm_close = True
    if app._confirm_close:
        imgui.text_wrapped("Discard unsaved motion edits?")
        if ui.button("Discard", "danger"):
            app.close_motion()
            return
        ui.same_line_if_fits("Cancel")
        if imgui.button("Cancel"):
            app._confirm_close = False
