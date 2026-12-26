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

    title = "Import motion for editing" if edit else "Preview motion or import NPZ"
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
        app.files.request("import", path)
    else:
        app._panel_layout.select_workspace("Animation")
        app.activate("Viewer")
        app._ensure_motion_tools()
        app.skeletal_path = path
        app._try_load("skeletal")


def draw_file_menu(app):
    project = app.tools.get("Edit")
    available = not app._document_busy() and not app.files.job and not app.loading.job
    for action, title, shortcut in (
        ("new", "New Project", None),
        ("project", "Open Project...", None),
        ("scene", "Open Scene...", None),
        ("save", "Save Project", ui.SAVE_SHORTCUT),
        ("save_as", "Save Project As...", ui.SAVE_AS_SHORTCUT),
        ("export", "Export Scene...", None),
    ):
        if imgui._menu_item(title, available, shortcut):
            app.files.request(action)
    if app.project.source and imgui._menu_item("Export USD Layer...", available):
        app.files.request("layer")
    remote = app.files.remote
    if remote.enabled:
        if imgui._menu_item("Revoke MCP Project Save", True):
            remote.set_enabled(False)
    elif app.project.path and imgui._menu_item("Allow MCP Project Save", available and remote.has_destination):
        remote.set_enabled(True)
    imgui.text_wrapped(f"Project: {app.project.path or 'Untitled'}")
    if app.project.source:
        imgui.text_wrapped(f"USD source: {app.project.source}")
    imgui.separator()
    if imgui._menu_item("Preview Motion...", available):
        choose_motion(app)
    if imgui._menu_item("Import Motion for Editing...", available):
        choose_motion(app, edit=True)
    if project is None:
        return
    if app.active != "Edit":
        if imgui._menu_item("Resume Motion Editing", available):
            app._panel_layout.select_workspace("Animation")
            app.activate("Edit")
    else:
        project.draw_save_actions(menu=True, enabled=available and not project.command_doc.preview)
    if imgui._menu_item("Remove Motion from Project", available):
        app.files.request("remove")


def draw_playback(app):
    ui.heading("Playback")
    scene = app.scene_edits.timeline
    if scene.active:
        ui.property_row("Source", "Scene")
        ui.property_row("State", "Playing" if scene.panel.is_playing() else "Paused")
        ui.property_row("Frame", f"{app.scene_frame} / {app.scene_end_frame}")
        ui.hint("Select a track or scene object. Use Space to play or pause.")
        return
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
            if (app.clips or app.scene_edits.timeline.active) and not app._panel_layout.is_panel_open("Timeline"):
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
    close = "Close Editing"
    ui.align_end(("Show Timeline", close) if hidden else (close,))
    if hidden:
        if imgui.button("Show Timeline"):
            app._panel_layout.set_panel_open("Timeline", True)
        imgui.same_line()
    if imgui.button(close):
        app.close_motion()
        return
    editor.draw_save_actions(enabled=not editor.command_doc.preview and not app.files.job)
