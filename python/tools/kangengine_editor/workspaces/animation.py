"""Motion viewer and editing controls for the shared editor."""

from pathlib import Path

from kangengine import imgui

from .. import ui

_FILE_SHORTCUTS = {"save": ui.SAVE_SHORTCUT, "save_as": ui.SAVE_AS_SHORTCUT}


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
        app._skeletal_inputs()
        app.skeletal_path = path
        app._try_load("skeletal")


def draw_file_menu(app):
    project = app.tools.get("Edit")
    available = not app._document_busy() and not app.files.job and not app.loading.job
    for action, title in imgui._project_file_items.items():
        if imgui._menu_item(title, available, _FILE_SHORTCUTS.get(action)):
            app._editor_action(action, "")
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


def draw_motion_inspector(app):
    if app.scene_edits.timeline.active:
        ui.heading("Scene")
        ui.hint("Select an object in Scene Graph to inspect its properties.")
        return
    clip = app.selected_clip
    if clip is None:
        ui.heading("Motion")
        ui.hint("Open a motion in Motion Tools.")
        return

    from ..animation.motion_units import source_unit
    from ..animation.retarget_editor_common import coordinate_label

    # The timeline ruler can have a different frame rate from the selected clip.
    motion = clip.motion
    brand = imgui._editor_brand()
    single = brand and len(app.clips) == 1
    if not clip.shown:
        detail = "Hidden"
    elif single:
        detail = "Articulation motion" if clip.model else "Skeleton motion"
    else:
        frame = app.sequencer._source_frame(motion.num_frames(), motion.fps())
        detail = f"Source frame  {frame} / {motion.num_frames() - 1}"
    badge = clip.source.suffix[1:].upper()
    if brand:
        imgui._motion_header(clip.label, detail, badge, joint=clip.mirror is not None, model=clip.model is not None)
    else:
        ui.summary(clip.label, detail, badge=badge, tone="selected")

    ui.section("Source")
    if clip.mirror and clip.mirror.enabled:
        ui.property_row("Preview", "Mirrored")
    ui.property_row("Axes", coordinate_label(clip.coordinates))
    ui.property_row("Unit", source_unit(clip.source_scale) or f"{clip.source_scale:g} m / unit")
    if clip.import_note:
        ui.status(clip.import_note, "selected")
    if not brand or imgui._editor_disclosure("Clip details", secondary=True, open=not single):
        if not brand:
            ui.section("Clip details")
        if clip.model:
            ui.property_row("Model", clip.model.name)
        ui.property_row("Duration", f"{motion.duration():.2f} s")
        ui.property_row("Frame rate", f"{motion.fps():g} fps")
        ui.property_row("Joints", str(motion.num_joints()))
    if (clip.imported or clip.model) and imgui._editor_disclosure("File paths", secondary=True):
        ui.property_row("Motion", str(clip.source))
        if clip.model:
            ui.property_row("Model", str(clip.model))
            if clip.model_import.angle_config_path and clip.source.suffix.lower() != ".npz":
                ui.property_row("Config", clip.model_import.angle_config_path)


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
            if not editor.preview_in_header:
                if imgui._editor_brand():
                    editor.draw_viewport_actions(header=False)
                else:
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
    clip = app.skeletal_clip
    open_label = "Open for Editing..."
    if not clip and imgui._editor_brand():
        if imgui._action_row(open_label, "folder", "Open a BVH, FBX or saved NPZ project"):
            choose_motion(app, edit=True)
        if imgui._action_row("Edit a Walk", "edit", "Start with the sample walk"):
            app.open_motion()
        return
    if app.active != "Viewer" and clip and clip.visible:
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
    brand = imgui._editor_brand()
    if app.active == "Edit":
        if not brand:
            ui.heading("Motion Editor")
        if project.pending is not None:
            if brand:
                project.draw_summary()
            project.draw("Motion Tools")
            return
        if not brand:
            ui.align_end(("Back to Viewer",))
            if ui.button("Back to Viewer", "quiet", tooltip="Pause this project and return to the viewer"):
                app.activate("Viewer")
                return
        project.draw_summary()
    elif app.active == "Viewer":
        app._ensure_motion_tools()
        if project:
            _project_actions(app, project)
            if app.active != "Viewer":
                return
    else:
        if ui.button("Motion Viewer", "primary"):
            app.activate("Viewer")
            return
        _project_actions(app, project)
        return

    # Short docks scroll as one surface so the footer cannot cover the joint picker.
    editing = app.active == "Edit"
    footer = 0
    if editing:
        width, height = imgui.content_region_avail()
        rows = 4
        if brand:
            rows = 2 + (not app._panel_layout.is_panel_open("Timeline"))
            rows += bool(project.mirror.error or project.mirror.status)
        if not brand or (height >= (rows + 4) * ui.row_height() and width >= 7 * ui.row_height()):
            footer = (rows + .5 if brand else rows) * ui.row_height()
    # Toggling contacts grows the scroll area. Keep the display buttons stationary.
    reserve_scroll = editing or app.skeletal_clip is not None or not brand
    flags = imgui.WindowFlags_AlwaysVerticalScrollbar if reserve_scroll else 0
    visible = imgui.begin_child(app.active, height=-footer, flags=flags)
    try:
        if not visible:
            return
        if editing:
            project.draw("Motion Tools")
            solver = "Root locked" if project.edits.lock_root else "Root free"
            if not app._panel_layout.is_panel_open("Solver") and imgui._editor_disclosure("Solver", solver):
                project.draw("Solver")
            project.mirror.draw_pairs()
            if not footer:
                _draw_project(app, project)
        else:
            app._draw_motion_tools(edit_motion=None if project else app.edit_loaded_motion)
            if app.active != "Viewer":
                return
            if (app.clips or app.scene_edits.timeline.active) and not app._panel_layout.is_panel_open("Timeline"):
                if ui.button("Show Timeline"):
                    app._panel_layout.set_panel_open("Timeline", True)
            if not project and imgui._editor_disclosure("Editing", "", not app.clips):
                _project_actions(app, project)
    finally:
        imgui.end_child()
    if footer:
        _draw_project(app, project)


def _draw_project(app, editor):
    imgui.separator()
    hidden = not app._panel_layout.is_panel_open("Timeline")
    close = "Close Editing"
    if imgui._editor_brand():
        if hidden and ui.button("Show Timeline", "quiet", wide=True):
            app._panel_layout.set_panel_open("Timeline", True)
        if ui.button("Back to Viewer", "quiet", tooltip="Pause this project and return to the viewer"):
            app.activate("Viewer")
            return
        ui.align_end((close,))
    else:
        ui.heading("Project")
        ui.align_end(("Show Timeline", close) if hidden else (close,))
        if hidden:
            if imgui.button("Show Timeline"):
                app._panel_layout.set_panel_open("Timeline", True)
            imgui.same_line()
    if imgui.button(close):
        app.close_motion()
        return
    editor.draw_save_actions(enabled=not editor.command_doc.preview and not app.files.job)
