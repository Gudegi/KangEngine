"""Motion viewer and editing controls for the shared editor."""

from pathlib import Path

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
        ui.hint("Choose Edit Motion or Resume Editing in Motion Tools to adjust IK.")


def choose_motion(app, *, edit=False):
    from ..animation.retarget_editor_common import RetargetFileDialogs

    title = "Open for editing" if edit else "Preview motion or open project"
    RetargetFileDialogs.open_file("motion", title, "Motion{.npz,.bvh,.fbx}")
    app._opening_motion = "Edit" if edit else "Viewer"


def process_open_dialog(app):
    finished, path = imgui.display_file_dialog("motion")
    if not finished:
        return
    mode, app._opening_motion = app._opening_motion, None
    if not path:
        return
    if mode == "Edit" or Path(path).suffix.lower() == ".npz":
        open_file(app, path)
    else:
        app._panel_layout.select_workspace("Animation")
        app.activate("Viewer")
        app._ensure_motion_tools()
        app.skeletal_path = path
        app._try_load("skeletal")


def open_file(app, path):
    app._panel_layout.select_workspace("Animation")
    try:
        if Path(path).suffix.lower() == ".npz":
            app.open_motion(path)
        else:
            app.open_motion_async(path)
    except (OSError, ValueError, RuntimeError) as error:
        app.registry.panel_errors["Motion Tools"] = str(error)


def draw_file_menu(app):
    project = app.tools.get("Edit")
    available = not app._physics_preview_active and not app.output.animation
    if imgui._menu_item("Preview Motion or Open Project...", available and project is None):
        choose_motion(app)
    if project is None:
        return
    if app.active != "Edit":
        if imgui._menu_item("Resume Motion Editing", available):
            app._panel_layout.select_workspace("Animation")
            app.activate("Edit")
    else:
        project.draw_save_actions(menu=True, enabled=available and not project.command_doc.preview)


def draw_playback(app):
    ui.heading("Playback")
    if app.sequencer is None or not app.clips:
        ui.hint("Open a character motion or load a robot in Motion Tools.")
        ui.section("Controls")
        ui.property_row("Play / pause", "Space in viewport")
        ui.property_row("Scrub", "Drag the timeline ruler")
        ui.property_row("Loop", "Timeline > Range")
        return
    if not app.playback_controller.has_targets:
        ui.status("Enable Show on a clip to resume playback.", "warning")
        return
    panel = app.sequencer
    ui.property_row("State", "Playing" if panel.is_playing() else "Paused")
    ui.property_row("Time", f"{panel.current_time():.3f} s")
    for slot, label in (("skeletal", "Character"), ("articulation", "Robot")):
        clip = app.clips.get(slot)
        if clip is None or not clip.visible:
            continue
        frame = app.preview_frame(clip.visual)
        last = clip.motion.num_frames() - 1
        ui.section(label)
        if slot == "skeletal" and app.mirror.enabled:
            ui.property_row("Preview", "Mirrored")
        ui.property_row("Source frame", f"{frame} / {last}")
        ui.progress(frame / last if last else 1.0)
        ui.property_row("Joints", str(clip.motion.num_joints()))
        ui.property_row("Source", str(clip.source))
    ui.hint("Space to play or pause with the viewport focused.")


def draw_inspector(app, prim):
    if app.active != "Edit":
        return False
    editor = app.tools["Edit"]
    if prim != editor.handle.prim:
        return False
    editor.draw_inspector()
    return True


def draw_overlay(app):
    if app.active == "Edit":
        editor = app.tools["Edit"]
        if editor.pending is not None:
            ui.viewport_pair(app, "", "Preview    /    Enter to apply    /    Backspace to cancel")
        else:
            editor.review.draw_overlay(
                app, editor.frame, editor.source_matrices[:, :, :3, 3],
                editor.display_result.matrices[:, :, :3, 3], editor.joint_idx,
                playing=editor.timeline.player.playing, to_world=editor.stage.points,
            )
            if not editor.review.original and editor.key_preview is None:
                editor.contacts.draw_overlay(app, editor.stage.points)
    else:
        app._draw_motion_overlay()


def _project_actions(app, project):
    if project:
        project.draw_summary(paused=True)
        if ui.button("Resume Editing", "primary", wide=True):
            app.activate("Edit")
        return
    clip = app.clips.get("skeletal") if app.sequencer is not None else None
    open_label = "Open for Editing..."
    if clip and clip.visible:
        edit_label = "Edit Original" if app.mirror.enabled else "Edit Motion"
        actions = ui.ButtonRow((edit_label, open_label))
        if actions.button(edit_label, "primary", tooltip="Start editing the source clip at the current frame"):
            app.edit_loaded_motion()
            return
    else:
        actions = ui.ButtonRow((open_label, "Edit a Walk") if not clip else (open_label,))
    if actions.button(open_label, tooltip="Open a BVH, FBX or saved NPZ project"):
        choose_motion(app, edit=True)
    if not clip and actions.button("Edit a Walk"):
        app.open_motion()


def draw_tools(app):
    project = app.tools.get("Edit")
    if app.active == "Edit":
        ui.heading("Motion Editor")
        if project.pending is not None:
            project.draw("Motion Tools")
            return
        ui.align_end(("Back to Viewer",))
        if ui.button("Back to Viewer", "quiet", tooltip="Pause this project and return to the viewer"):
            app.activate("Viewer")
            return
        project.draw_summary()
        if app._confirm_close:
            ui.status("Discard unsaved motion edits?", "warning")
            if ui.button("Discard", "danger"):
                app.close_motion()
                return
            ui.same_line_if_fits("Cancel")
            if imgui.button("Cancel"):
                app._confirm_close = False
            return
    elif app.active == "Viewer":
        app._ensure_motion_tools()
        ui.heading("Motion Viewer")
        if project or "skeletal" in app.clips:
            _project_actions(app, project)
            if app.active != "Viewer":
                return
        elif not app.clips:
            ui.hint("Preview a character, a robot or both together.")
    else:
        if ui.button("Motion Viewer", "primary"):
            app.activate("Viewer")
            return
        _project_actions(app, project)
        return

    # Reserve a project header, two action rows and export feedback below the scroll area.
    editing = app.active == "Edit"
    visible = imgui.begin_child(app.active, height=-4 * ui.row_height() if editing else 0,
                                flags=imgui.WindowFlags_AlwaysVerticalScrollbar)
    try:
        if not visible:
            return
        if editing:
            project.draw("Motion Tools")
            if not app._panel_layout.is_panel_open("Solver") and imgui.collapsing_header("Solver"):
                project.draw("Solver")
            project.mirror.draw_pairs()
        else:
            app._draw_motion_tools()
            if app.clips and not app._panel_layout.is_panel_open("Timeline"):
                if ui.button("Show Timeline"):
                    app._panel_layout.set_panel_open("Timeline", True)
            if not project and "skeletal" not in app.clips:
                ui.section("Editing")
                _project_actions(app, project)
    finally:
        imgui.end_child()
    if editing:
        _draw_project(app, project)


def _draw_project(app, editor):
    imgui.separator()
    ui.heading("Project")
    hidden = not app._panel_layout.is_panel_open("Timeline")
    close = "Close Project..."
    ui.align_end(("Show Timeline", close) if hidden else (close,))
    if hidden:
        if imgui.button("Show Timeline"):
            app._panel_layout.set_panel_open("Timeline", True)
        imgui.same_line()
    if imgui.button(close):
        if not editor.has_unsaved_edits():
            app.close_motion()
            return
        app._confirm_close = True
    editor.draw_save_actions(enabled=not editor.command_doc.preview)
