"""Exercise workspace layouts and motion tools with windowless ImGui input."""

from concurrent.futures import Future
from dataclasses import replace
import filecmp
from pathlib import Path
import sys
import time
from unittest.mock import Mock, patch

import kangengine as ke
from kangengine.animation._editing.motion_document import MotionDocument
from kangengine.animation._editing.motion_evaluator import evaluate
from kangengine.animation._editing.sample_motion import walking_clip
from kangengine.app.mcp.control import camera_get
from kangengine.exports import save_motion_bvh
import numpy as np
from preferences_smoke import preferences, session
from remote_ui_smoke import (
    capture, click, click_button, isolated_preferences, pointer, preferences_path, press, widget_position,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from kangengine_editor import ui
from kangengine_editor.animation.clip_loading import ClipImport, LoadedClip
from kangengine_editor.editor import Editor, parse_args
from kangengine_editor.project_io import ProjectSnapshot, publish_project, read_project
from kangengine_editor.workspaces import registry
from simulation.scene_editor_ball_drop import BallDrop
from view_fbx_character import default_fbx_file


def draw_frames(app, count):
    for _ in range(count):
        app.update_and_draw()


def open_editor_menu(app, name):
    # The 14 px KE toolbar opens a single column of application menus.
    click(app, 30, 30)
    row = ("File", "Edit", "Add", "Settings", "View", "Help").index(name)
    click(app, 45, 64 + 20 * row)


def switch(app, name):
    click(app, 40 if name == "Layout" else 120, 32)
    draw_frames(app, 3)
    assert app._panel_layout.workspace == name


def tool_row(app, name):
    # At the 14 px smoke preset the View menu uses 18 px rows after the built-ins.
    panels = [panel for panel in app.registry.panels if panel != "Add-ons"]
    row = len(panels) if name == "Reset Dock Layout" else panels.index(name)
    return 169 + row * 18


def open_from_view(app, name, menu_y):
    click(app, 205, 10)
    click(app, 235, menu_y)
    assert app._panel_layout.is_panel_open(name)


def select_gizmo(app, prim, operation=ke.GizmoOperation.TRANSLATE_ROTATE):
    app.select_prim(prim)
    app.set_interaction_mode(ke.InteractionMode.EDIT)
    app.set_gizmo_operation(operation)


def drag(app, x, y, dx, dy):
    pointer(app, x, y, 0)
    pointer(app, x, y, 1)
    pointer(app, x + dx // 2, y + dy // 2, 1)
    pointer(app, x + dx, y + dy, 1)
    pointer(app, x + dx, y + dy, 0)


def drag_inspector_scale(app, axis, dx):
    # The native Inspector uses three equal-width fields in the FHD Layout workspace.
    drag(app, (1716, 1792, 1868)[axis], 680, dx, 0)


def check_gizmo_drag(app, prim, x, y, dx, dy):
    """Verify one reversible edit without camera motion and return the dragged pose."""
    doc = app.scene_edits.doc
    count = len(doc.history.past)
    dirty = app.project.dirty
    camera = camera_get(app)
    local = np.asarray(prim.compute_local_matrix()).copy()
    world = np.asarray(prim.compute_world_matrix()).copy()

    drag(app, x, y, dx, dy)
    assert camera_get(app) == camera and len(doc.history.past) == count + 1, (x, y)
    assert app.project.dirty
    moved_local = np.asarray(prim.compute_local_matrix()).copy()
    moved_world = np.asarray(prim.compute_world_matrix()).copy()

    doc.ui("history.undo")
    assert app.project.dirty == dirty
    np.testing.assert_array_equal(prim.compute_local_matrix(), local)
    np.testing.assert_allclose(prim.compute_world_matrix(), world, atol=1e-6)
    doc.ui("history.redo")
    np.testing.assert_allclose(prim.compute_world_matrix(), moved_world, atol=1e-6)
    doc.ui("history.undo")
    return moved_local, moved_world


def check_rotation_delta(before, after, axis, *, atol=1e-6):
    delta = after[:3, :3] @ np.linalg.inv(before[:3, :3])
    np.testing.assert_allclose(delta @ axis, axis, atol=atol)
    np.testing.assert_allclose(delta.T @ delta, np.eye(3), atol=atol)
    np.testing.assert_allclose(after[:, 3], before[:, 3], atol=1e-6)
    assert np.linalg.det(delta) > 0 and np.linalg.norm(delta - np.eye(3)) > 0.01
    return delta


def open_and_move(app, name, menu_y):
    open_from_view(app, name, menu_y)
    # Move the floating panel by its title bar. Its close button moves with it.
    drag(app, 170, 70, 100, 80)


def check_motion_tools(app, motion):
    controller = app.playback_controller
    viewer = app.sequencer
    viewer.set_playing(False)
    viewer.set_current_time(35.75 / viewer._frame_spec()[1])
    assert viewer.current_frame() == 35
    app._panel_layout.set_panel_open("Timeline", False)
    viewer_camera = camera_get(app)
    click_button(app, "Edit Motion", colored=True)
    edit = app.tools["Edit"]
    assert app.active == "Edit" and edit.frame == 35
    assert app._scene_open_warning() and not edit.has_unsaved_edits()
    edit.command_doc.ui("motion.set_solver", lock_root=False)
    assert app._scene_open_warning()
    assert app._panel_layout.is_panel_open("Timeline")
    assert edit.source.num_frames() == 90
    np.testing.assert_allclose(
        edit.source.global_positions()[0, 1], [0, 1, 0], atol=1e-6
    )
    edit._seek(20)
    edit_camera = camera_get(app)
    click_button(app, "Back to Viewer", colored=True)
    assert app.active == "Viewer" and viewer.current_frame() == 35
    assert camera_get(app) == viewer_camera
    assert app._scene_open_warning()
    assert controller.get_targets() == [viewer]
    app._panel_layout.set_panel_open("Timeline", False)
    click_button(app, "Resume Editing", colored=True)
    assert app._panel_layout.is_panel_open("Timeline")
    assert app.active == "Edit" and app.tools["Edit"] is edit and edit.frame == 20
    assert camera_get(app) == edit_camera
    click_button(app, "Close Editing")
    assert app.active == "Viewer" and edit.stage is None
    assert app.project.motion is edit.document and "Edit" not in app.commands.documents
    assert app._scene_open_warning()
    click_button(app, "Resume Editing", colored=True)
    assert edit.command_doc.session is app.commands and edit.frame == 20
    app.remove_motion()
    assert app.active == "Viewer" and "Edit" not in app.tools
    assert not app.project.motion_dirty and app.unsaved_documents() == ["Scene"]
    # The last sample belongs to the clip until the entire interval has elapsed.
    viewer.set_current_time(89.75 / viewer._frame_spec()[1])
    click_button(app, "Edit Motion", colored=True)
    edit = app.tools["Edit"]
    assert edit.frame == 89 and edit.range_start <= 89 <= edit.range_end
    click_button(app, "Add target", colored=True)
    assert edit.edits.target(89, edit.joint_idx) is not None, edit.status
    app.close_motion()
    edit = app.open_motion()
    draw_frames(app, 3)
    app._panel_layout.set_panel_open("Timeline", False)
    click(app, 350, 550)  # Focus the viewport below the interaction tools.
    local = np.asarray(edit.handle.get_local_translation())
    edit.handle.set_local_translation(ke.Vec3(*(local + [0.02, 0, 0])))
    app.update_and_draw()
    assert edit.pending is not None
    with patch.object(Editor, "keyboard_input_captured", True):
        press(app, ke.keys.ENTER)
        press(app, ke.keys.BACKSPACE)
        assert edit.pending is not None and not edit.edits.targets
    press(app, ke.keys.BACKSPACE)
    assert edit.pending is None and not edit.edits.targets
    edit.handle.set_local_translation(ke.Vec3(*(local + [0.02, 0, 0])))
    app.update_and_draw()
    assert edit.pending is not None
    press(app, ke.keys.ENTER)
    assert edit.pending is None and edit.edits.targets
    saved = edit.edits

    app._panel_layout.select_workspace("Retarget")
    app.update_and_draw()
    assert controller.get_targets() == [edit.timeline]
    angle = app.open_retarget("Angle", source_path=motion, target_path=motion)
    angle._auto_map_joints()
    angle._compute_retarget(5)
    assert angle.showing_result, angle.status
    source = angle.retarget_source_motion
    expected = ke.animation.AngleRetargeter(
        source.skeleton_tree, angle.target_edit.tree, angle.config
    ).retarget_motion(source)
    np.testing.assert_allclose(
        angle.result_motion.global_matrices(), expected.global_matrices()
    )
    ik = app.open_retarget("IK", source_path=motion)
    app.update_and_draw()
    assert controller.get_targets() == [ik.sequencer], ik.status
    app.activate("Angle")
    assert controller.get_targets() == [angle.sequencer] and angle.showing_result
    app.activate("Edit")
    assert controller.get_targets() == [edit.timeline] and edit.edits == saved
    app.activate("Viewer")
    assert controller.get_targets() == [viewer] and not viewer.is_playing()
    app._panel_layout.select_workspace("Animation")


def finish_project(app):
    deadline = time.monotonic() + 10
    while app.files.job:
        assert time.monotonic() < deadline, app.files.job
        app.update_and_draw()
    assert not app.files.error, app.files.error


def save_and_reopen(app, project):
    app.save_project(project)
    finish_project(app)
    app.open_project(project)
    finish_project(app)


def finish_load(app):
    deadline = time.monotonic() + 10
    while app.loading.job:
        assert time.monotonic() < deadline, app.loading.job
        app.update_and_draw()


def set_unit(app, button):
    draw_frames(app, 3)
    click_button(app, button, colored=True)
    app.update_and_draw()
    finish_load(app)
    assert not app.loading.error and not app.registry.panel_errors, app.loading.error


def check_loading(app, directory):
    app.save_scene(directory / "empty.kscene")
    # Keep a request pending for deterministic input and automation checks.
    task = Mock()
    task.progress.return_value = ("reading", 1, 4)
    task.done.return_value = False

    def addon(pending):
        yield pending
        raise AssertionError("Cancelled add-on request was published")

    def remote(command, **args):
        reply = app.automation.submit(command, **args)
        app.update_and_draw()
        return reply.result(timeout=1)

    draw_frames(app, 3)
    job_id = app.loading.start("Add-on preview", addon(task))
    info = remote("editor_documents")["loading"]
    assert info["job_id"] == job_id and info["stage"] == "reading"
    assert info["completed"] == 1 and info["total"] == 4
    scene = app.scene_edits.doc
    request = dict(
        app_session_id=app.automation.app_session_id, document_id=scene.id,
        request_id="cancel-load", expected_revision=scene.history.revision,
        command="loading.cancel", args={"job_id": job_id},
    )
    receipt = remote("editor_execute", request=request)
    assert receipt["status"] == "cancelled" and receipt["revision"] == request["expected_revision"]
    assert remote("editor_job", job_id=job_id)["status"] == "cancelled"
    task.cancel.assert_called_once()
    batch = Mock(spec=ke.tasks.TextureBatch)
    batch.progress.return_value = ("uploading", 1, 2)
    batch.advance.return_value = False
    next_id = app.loading.start("Next preview", addon(batch))
    remote("editor_execute", request=request)
    stale = remote("editor_execute", request=dict(request, request_id="stale-cancel"))
    assert stale["code"] == "NOT_FOUND" and app.loading.job["job_id"] == next_id
    press(app, ke.keys.ESCAPE)
    batch.cancel.assert_called_once()
    assert not app.loading.job and app.commands.jobs[next_id]["status"] == "cancelled"

    clip = walking_clip()
    path = save_motion_bvh(directory / "walk.bvh", clip)
    installed = []

    def load_preview():
        motion = yield ke.asset.BVHLoader.load_motion_async(
            tasks=app.loading.tasks, bvh_path=str(path)
        )
        installed.append(motion)

    job_id = app.loading.start(path.name, load_preview())
    finish_load(app)
    assert remote("editor_job", job_id=job_id)["status"] == "completed"
    assert len(installed) == 1 and installed[0].num_frames() == clip.num_frames()

    # Superseding a completed but unconsumed task must not replace the new project.
    old = app.open_motion_async(path)
    current = app.open_motion_async(path, still_frames=12)
    finish_load(app)
    assert app.commands.jobs[old]["status"] == "cancelled"
    assert app.commands.jobs[current]["status"] == "completed", app.loading.error
    edit = app.tools["Edit"]
    assert edit.source.num_frames() == 12
    edit._seek(5)
    set_unit(app, "cm##import_unit")
    edit = app.tools["Edit"]
    assert edit.frame == 5 and edit.source.num_frames() == 12
    assert edit.imported.scale == 0.01
    np.testing.assert_allclose(edit.source.root_translations()[0], clip.root_translations()[0] * 0.01)
    pending = app.open_motion_async(path)
    edit.command_doc.ui("motion.set_solver", lock_root=False)
    app.update_and_draw()
    assert app.commands.jobs[pending]["status"] == "cancelled"
    assert app.tools["Edit"] is edit and edit.has_unsaved_edits()
    with patch.object(ke.imgui, "_project_prompt", return_value="Cancel") as prompt:
        set_unit(app, "m##import_unit")
        assert prompt.called
    assert app.tools["Edit"] is edit and not edit.edits.lock_root

    failed = app.open_motion_async(directory / "missing.bvh")
    finish_load(app)
    assert app.commands.jobs[failed]["status"] == "failed" and app.loading.error
    assert app.tools["Edit"] is edit
    pending = app.open_motion_async(path)
    app.load_scene(directory / "empty.kscene")
    assert app.commands.jobs[pending]["status"] == "cancelled"
    assert not app.loading.job and not app.tools


def select_retarget_file(app, key, path):
    def selection(dialog):
        return dialog == key, str(path) if dialog == key else ""

    with patch.object(ke.imgui, "display_file_dialog", selection):
        app.update_and_draw()
    # Confirm the draft and resolve the pending open on separate frames.
    for _ in range(2):
        if not app.files.intent:
            break
        app.update_and_draw()
    assert not app.files.intent and not app.files.error, app.files.error


def choose_retarget_file(app, key, path):
    select_retarget_file(app, key, path)
    finish_load(app)
    assert not app.registry.panel_errors


def check_retarget(app, directory):
    motion = save_motion_bvh(directory / "Walk.bvh", walking_clip())
    pair = directory / "walk_angle_retarget.json"
    draw_frames(app, 3)
    # Two playback tracks should leave most of the FHD workspace for mapping.
    assert timeline_rect(app)[3] <= app.get_height() / 4
    click_button(app, "Angle##method", colored=True)
    angle = app.tools["Angle"]
    for key in ("angle_source_motion", "target_skeleton"):
        x, y = widget_position(app, key, "_retarget_input")
        with patch.object(angle.dialogs, "open_file") as dialog:
            click(app, x + 12, y + 12)
        assert dialog.call_count == 1 and dialog.call_args.args[0] == key
    choose_retarget_file(app, "angle_source_motion", motion)
    choose_retarget_file(app, "target_skeleton", motion)
    assert angle.config is not None, angle.status
    check_angle_mapping(app, angle, pair)
    check_angle_preview(app, angle, directory)
    check_angle_replacement(app, angle, pair)
    height = check_angle_units(app, angle, pair)
    check_ik_units(app, motion, height)
    assert angle.config.joint_map and not app.registry.panel_errors


def check_angle_mapping(app, angle, pair):
    click_button(app, "Auto-map joints", colored=True)
    assert len(angle.config.joint_map) == angle.source_edit.tree.num_joints()
    doc = angle.editing.doc
    assert doc.history.dirty
    with patch.object(angle.source_edit, "set_local_rotations") as update:
        doc.ui("history.undo")
        update.assert_not_called()
    assert not angle.config.joint_map and not doc.history.dirty
    doc.ui("history.redo")
    assert len(angle.config.joint_map) == angle.source_edit.tree.num_joints()

    # Equal rigs should line up in both depth and height, regardless of bind origin.
    def positions(rig):
        return np.asarray([np.asarray(j.get_world_translation()) for j in rig.joint_prims])

    left, right = positions(angle.source_edit), positions(angle.target_edit)
    np.testing.assert_allclose(left[:, 1:], right[:, 1:], atol=1e-5)
    assert left[:, 2].min() > 0
    angle.browser.table.query = "leftshoulder"
    rows = {}
    draw_row = ui.mapping_row

    def record(row, *args, **kwargs):
        rows[row] = ke.imgui.cursor_screen_pos()
        return draw_row(row, *args, **kwargs)

    with patch.object(ui, "mapping_row", record):
        app.update_and_draw()
    assert list(rows) == ["3"], rows
    x, y = rows["3"]
    click(app, x + 12, y + 8)
    assert angle.selected_source_joint == angle.selected_target_joint == 3
    press(app, ke.keys.F)
    np.testing.assert_allclose(camera_get(app)["target"], left[3], atol=1e-5)
    angle.browser.table.query = ""

    # Choosing a target only stages the replacement, including when it already has an owner.
    original = dict(angle.config.joint_map)
    source, target = angle.source_edit.names[3], angle.target_edit.names[4]
    angle.browser.search = target
    x, y = widget_position(app, target, "_retarget_target")
    click(app, x + 12, y + 8)
    assert angle.selected_target_joint == 4 and angle.config.joint_map == original
    click_button(app, "Replace pair", colored=True)
    assert angle.config.joint_map[source] == target and len(angle.config.joint_map) == len(original) - 1
    doc.ui("history.undo")
    assert angle.config.joint_map == original
    angle.browser.search = ""

    with patch.object(angle, "_calibration", wraps=angle._calibration) as snapshot:
        click_button(app, "Overlay##compare", colored=True)
        snapshot.assert_not_called()
    np.testing.assert_allclose(positions(angle.source_edit), positions(angle.target_edit), atol=1e-5)
    click_button(app, "Side by side##compare", colored=True)
    np.testing.assert_allclose(positions(angle.target_edit), right, atol=1e-5)
    choose_retarget_file(app, "save_retarget_config", pair)
    assert pair.is_file(), angle.status
    assert not doc.history.dirty
    angle._rotate_target_facing_y(90)
    angle.editing.sync()
    facing = angle._working_config()
    rotation = doc.history.state.facing
    doc.ui("retarget.angle.set_scale", side="target", scale=1.5)
    doc.ui("history.undo")
    assert angle._working_config() == facing
    doc.ui("history.undo")
    assert not doc.history.dirty and not angle.has_unsaved_edits()
    receipt = app.execute(doc.id, "retarget.angle.set_calibration", {"facing": rotation})
    assert receipt["status"] == "applied" and angle._working_config() == facing
    angle.editing.sync()
    doc.ui("history.undo")
    assert not doc.history.dirty and not angle.has_unsaved_edits()


def check_angle_preview(app, angle, directory):
    result = directory / "result.bvh"
    click_button(app, "Preview full motion", colored=True)
    click_button(app, "Overlay##compare", colored=True)
    np.testing.assert_allclose(angle.source_preview.points(), angle.target_preview.points(), atol=1e-5)
    click_button(app, "Side by side##compare", colored=True)
    choose_retarget_file(app, "save_retarget_motion", result)
    saved = ke.asset.BVHLoader.load_motion(bvh_path=str(result), scale=1.0)
    assert saved.num_frames() == angle.source_motion.num_frames()

    # Failed replacements leave the previous preview usable.
    preview = angle.result_motion
    choose_retarget_file(app, "angle_source_motion", directory / "missing.bvh")
    assert angle.result_motion is preview and angle.showing_result
    choose_retarget_file(app, "retarget_config", directory / "missing_angle_retarget.json")
    assert angle.result_motion is preview and angle.showing_result

    # A new clip retains the mapping, but requires a fresh result.
    replacement = save_motion_bvh(directory / "Other.bvh", walking_clip())
    choose_retarget_file(app, "angle_source_motion", replacement)
    assert angle.source_edit.asset_path == replacement, angle.status
    assert angle.config.joint_map and angle.result_motion is None
    click_button(app, "Preview full motion", colored=True)
    click_button(app, "Mapping", colored=True)
    angle._select_source(0)
    click_button(app, "Unmap", colored=True)
    assert angle.result_motion is None and not app.playback_controller.has_targets
    stale = directory / "stale.bvh"
    angle.motion_path_text = str(stale)
    angle._save_motion()
    assert not stale.exists()


def check_angle_replacement(app, angle, pair):
    # Keep the old document live until the requested pair is ready to install.
    directory = pair.parent
    doc = angle.editing.doc
    current_path = angle.config_path_text
    draft = angle._working_config()
    with patch.object(ke.imgui, "_project_prompt", return_value="Cancel") as prompt:
        choose_retarget_file(app, "retarget_config", pair)
        prompt.assert_called_once_with("Save unsaved Angle changes?", ["Save", "Discard"])
    assert angle.editing.doc is doc and doc.history.dirty
    assert angle._working_config() == draft
    with patch.object(ke.imgui, "_project_prompt", return_value="Discard"):
        choose_retarget_file(app, "retarget_config", directory / "missing_angle_retarget.json")
        assert angle.config_path_text == current_path and "failed" in angle.status, angle.status
        assert angle.editing.doc is doc and angle._working_config() == draft
        select_retarget_file(app, "retarget_config", pair)
    job = app.loading.job["job_id"]
    doc.ui("retarget.angle.set_scale", side="target", scale=1.5)
    finish_load(app)
    assert app.commands.jobs[job]["status"] == "cancelled"
    assert angle.editing.doc is doc and doc.history.dirty
    doc.ui("history.undo")
    assert angle._working_config() == draft

    with patch.object(ke.imgui, "_project_prompt", return_value="Discard"):
        choose_retarget_file(app, "retarget_config", pair)
    assert angle.editing.doc is not doc and not angle.has_unsaved_edits()
    assert len(angle.config.joint_map) == len(draft.joint_map) + 1

    angle._clear_all()
    choose_retarget_file(app, "retarget_config", pair)
    assert angle.config.joint_map and not angle.has_unsaved_edits(), angle.status
    angle._compute_retarget(5)
    assert angle.result_motion.num_frames() == 5
    with patch.object(ke.animation, "AngleRetargeter", side_effect=ValueError("bad pose")):
        angle._compute_retarget(None)
    assert angle.result_motion is None and "bad pose" in angle.status
    assert angle.config.joint_map and not app.playback_controller.has_targets
    angle._compute_retarget(5)
    assert angle.result_motion is not None
    angle.target_edit.multiply_root_scale(2)
    stale = directory / "stale.bvh"
    angle.motion_path_text = str(stale)
    angle._save_motion()
    assert not stale.exists() and angle.result_motion is None


def check_angle_units(app, angle, pair):
    # Unit changes reimport the open file without baking in the retarget calibration.
    original = ke.animation.AngleRetargetConfig.load(pair)
    height = angle.source_edit.units.height
    before = angle._working_config()
    target = angle.target_edit
    set_unit(app, "cm##import_unit")
    scaled = angle._working_config()
    assert scaled.source_profile.translation_unit_scale == 0.01
    assert scaled.joint_map == before.joint_map and scaled.translation_scale == before.translation_scale
    assert scaled.source_bind_local_wxyz == before.source_bind_local_wxyz
    assert angle.target_edit is target and angle.has_unsaved_edits()
    np.testing.assert_allclose(scaled.source_bind_root, np.asarray(before.source_bind_root) * 0.01)
    np.testing.assert_allclose(angle.source_edit.units.height, height * 0.01, rtol=1e-5)
    converted = pair.with_name("centimeters_angle_retarget.json")
    angle.save_config(converted)
    assert ke.animation.AngleRetargetConfig.load(pair) == original
    assert ke.animation.AngleRetargetConfig.load(converted).source_profile.translation_unit_scale == 0.01
    set_unit(app, "Use m##fix_unit")
    np.testing.assert_allclose(angle.source_edit.units.height, height)
    return height


def check_ik_units(app, motion, height):
    directory = motion.parent
    click_button(app, "Robot IK##method", colored=True)
    choose_retarget_file(app, "ik_source_motion", motion)
    ik = app.tools["IK"]
    assert ik.source_path == motion
    centimeters = save_motion_bvh(
        directory / "Centimeters.bvh", ke.animation.scale_skeleton_motion(walking_clip(), 100)
    )
    choose_retarget_file(app, "ik_source_motion", centimeters)
    np.testing.assert_allclose(ik.units.height, height * 100, rtol=1e-5)
    ik._multiply_source_scale(1.5)
    set_unit(app, "Use cm##fix_unit")
    assert ik.source_settings.translation_unit_scale == 0.01 and ik.source_scale == 1.5
    np.testing.assert_allclose(ik.units.height, height, rtol=1e-5)
    ik._select_pair(ik.source_motion.node_names()[4])
    press(app, ke.keys.F)
    np.testing.assert_allclose(camera_get(app)["target"], ik.source_visual.points()[4], atol=1e-5)
    click_button(app, "Fit to View", colored=True)
    draw_frames(app, 2)
    assert not np.allclose(camera_get(app)["target"], ik.source_visual.points()[4])
    np.testing.assert_allclose(ik.source_motion.root_translations()[:, 2],
                               walking_clip().root_translations()[:, 1], atol=1e-5)
    displayed = ik.source_visual
    choose_retarget_file(app, "ik_source_motion", directory / "missing.bvh")
    assert ik.source_visual is displayed and ik.source_path == centimeters
    assert ik.source_settings.translation_unit_scale == 0.01
    click_button(app, "Angle##method", colored=True)


def check_angle_auto_map(app, pair):
    finish_load(app)
    draw_frames(app, 3)
    angle = app.tools["Angle"]
    doc = angle.editing.doc
    initial = angle._working_config()
    assert not initial.joint_map
    expected = ke.animation.AngleRetargetConfig._load_for_clip(pair, default_fbx_file()).joint_map
    arm = "mixamorig:LeftArm"
    angle._select_source(angle.source_edit.names.index(arm))
    click_button(app, "Auto-map joints", colored=True)
    mapped = angle._working_config()
    assert mapped.joint_map == expected
    mapped.joint_map = {}
    assert mapped == initial
    assert angle._selection() == (arm, "LeftShoulder")
    receipt = app.commands.execute(doc.id, "retarget.angle.auto_map", {}, origin="mcp")
    assert receipt["status"] == "unchanged", receipt
    doc.ui("history.undo")
    assert angle._working_config() == initial and angle._selection() == (arm, None)
    doc.ui("history.redo")
    assert angle._selection() == (arm, "LeftShoulder")
    click_button(app, "Preview full motion", colored=True)
    result = angle.result_motion
    assert result is not None, angle.status
    knee = result.node_names().index("LeftKnee")
    assert np.ptp(result.local_rotations_wxyz()[:, knee, 0]) > 0.05
    assert not app.registry.panel_errors


def check_angle_arm_alignment(app, angle):
    doc = angle.editing.doc
    before = angle._working_config()
    click_button(app, "A-Pose (30°)", colored=True)
    aligned = angle._working_config()
    assert aligned.source_bind_local_wxyz == before.source_bind_local_wxyz
    assert aligned.target_bind_local_wxyz == before.target_bind_local_wxyz
    assert aligned.joint_map == before.joint_map
    assert aligned.source_retarget_local_wxyz["mixamorig:LeftShoulder"] == (
        before.source_retarget_local_wxyz["mixamorig:LeftShoulder"]
    )
    for rig, parts in ((angle.source_edit, ("Arm", "ForeArm", "Hand")),
                       (angle.target_edit, ("Shoulder", "Elbow", "Wrist"))):
        points = rig.world_points()
        for side, sign in (("Left", 1), ("Right", -1)):
            prefix = "mixamorig:" if rig is angle.source_edit else ""
            ids = [rig.names.index(prefix + side + part) for part in parts]
            offsets = np.diff(points[ids], axis=0)
            directions = offsets / np.linalg.norm(offsets, axis=1, keepdims=True)
            expected = [sign * np.sqrt(0.75), -0.5, 0]
            np.testing.assert_allclose(directions, [expected, expected], atol=1e-5)

    # A repeat is a no-op and one Undo restores both rigs, including manual edits.
    receipt = app.commands.execute(doc.id, "retarget.angle.align_pose", {"pose": "A"}, origin="mcp")
    assert receipt["status"] == "unchanged", receipt
    doc.ui("history.undo")
    assert angle._working_config() == before
    doc.ui("history.redo")
    assert angle._working_config() == aligned
    click_button(app, "Target B##pose_rig", colored=True)
    click_button(app, "T-Pose", colored=True)
    target_only = angle._working_config()
    assert target_only.source_retarget_local_wxyz == aligned.source_retarget_local_wxyz
    assert target_only.target_retarget_local_wxyz == before.target_bind_local_wxyz


def check_angle_bind_pose(app, directory):
    angle = app.tools["Angle"]
    finish_load(app)
    draw_frames(app, 3)
    assert angle.config is not None, angle.status
    pair = Path(angle.config_path_text)
    doc = angle.editing.doc
    source = angle.source_motion
    samples = source.local_rotations_wxyz().copy()
    name = "mixamorig:LeftUpLeg"
    joint = source.node_names().index(name)
    initial = angle._working_config()
    bind = initial.source_bind_local_wxyz[name]
    assert bind == initial.source_retarget_local_wxyz[name]
    assert abs(np.dot(bind, samples[0, joint])) < 0.999
    assert initial.source_profile.reference_skeleton == default_fbx_file().resolve()

    # The BVH-based Mixamo pair used to put the left knee above the hip.
    angle._select_source(joint)
    click_button(app, "Pose##calibration", colored=True)
    click_button(app, "Preview full motion", colored=True)
    assert app.get_selection().prim is None
    assert app.get_interaction_mode() == ke.InteractionMode.INSPECT
    result = angle.result_motion
    hip, knee = (result.node_names().index(n) for n in ("LeftHip", "LeftKnee"))
    points = result.global_positions()[0]
    assert points[knee, 1] - points[hip, 1] < -0.44
    click_button(app, "Mapping", colored=True)
    click_button(app, "Pose##calibration", colored=True)

    doc.ui("retarget.angle.set_retarget_pose", side="source", joint=name, rotation_wxyz=[1, 0, 0, 0])
    assert angle._working_config().source_bind_local_wxyz[name] == bind
    click_button(app, "Reset joint to bind", colored=True)
    assert not doc.history.dirty and not angle.has_unsaved_edits()
    doc.ui("history.undo")
    assert angle._working_config().source_retarget_local_wxyz[name] == (1, 0, 0, 0)
    doc.ui("history.redo")
    assert angle._working_config() == initial

    doc.ui("retarget.angle.set_retarget_pose", side="target", joint="LeftShoulder",
           rotation_wxyz=[0.965925826, 0, 0, 0.258819045])
    edited = angle._working_config()
    assert edited.target_bind_local_wxyz == initial.target_bind_local_wxyz
    assert edited.target_retarget_local_wxyz != initial.target_retarget_local_wxyz
    click_button(app, "Reset B to bind", colored=True)
    assert angle._working_config() == initial
    doc.ui("history.undo")
    check_angle_arm_alignment(app, angle)
    np.testing.assert_array_equal(source.local_rotations_wxyz(), samples)

    path = directory / "mixamo_angle_retarget.json"
    angle.save_config(path)
    angle._compute_retarget(None)
    expected = angle.result_motion.global_positions()
    processor = ke.animation.AngleRetargetProcessor(path)
    np.testing.assert_allclose(processor.process_motion(source).global_positions(), expected, atol=1e-6)
    angle._clear_all()
    angle.open_config(path, background=True)
    finish_load(app)
    assert not angle.has_unsaved_edits(), angle.status
    angle._compute_retarget(None)
    np.testing.assert_allclose(angle.result_motion.global_positions(), expected, atol=1e-6)
    assert not app.registry.panel_errors

    check_angle_config_first(app, angle, pair, initial, result, directory)
    height = angle.source_edit.units.height
    click_button(app, "Robot IK##method", colored=True)
    choose_retarget_file(app, "ik_source_motion", default_fbx_file())
    ik = app.tools["IK"]
    assert ik.source_path == default_fbx_file().resolve(), ik.status
    np.testing.assert_allclose(ik.units.height, height, atol=1e-6)

    # A path entered after Clear should use the same units as the file picker.
    ik._clear_all()
    ik.source_path_text = str(default_fbx_file())
    ik._request_source()
    finish_load(app)
    assert ik.source_settings.translation_unit_scale == 0.01
    np.testing.assert_allclose(ik.units.height, height, atol=1e-6)
    click_button(app, "Angle##method", colored=True)
    angle._clear_all()
    angle.source_path_text = str(default_fbx_file())
    angle._load_source()
    assert angle.source_translation_unit_scale == 0.01
    np.testing.assert_allclose(angle.source_edit.units.height, height, atol=1e-6)


def check_angle_config_first(app, angle, pair, initial, result, directory):
    # Config first must give the same calibration and full preview without
    # installing the external BVH dataset, even after an incompatible clip.
    angle._clear_all()
    with patch.dict("os.environ", {"KE_MOTION_DATASETS_DIR": str(directory / "missing")}):
        choose_retarget_file(app, "retarget_config", pair)
        assert angle.config is None and angle.editing.doc is None and not app.loading.error
        click_button(app, "Cancel config", colored=True)
        assert not angle.config_path_text
        choose_retarget_file(app, "retarget_config", pair)
        wrong = save_motion_bvh(directory / "other.bvh", walking_clip())
        choose_retarget_file(app, "angle_source_motion", wrong)
        assert "Missing source joints" in app.loading.error
        assert angle.source_edit is None and angle.target_edit is None
        choose_retarget_file(app, "angle_source_motion", default_fbx_file())
        assert not app.loading.error and not angle.editing.doc.history.dirty
        assert angle._working_config() == initial
        click_button(app, "Preview full motion", colored=True)
        np.testing.assert_array_equal(angle.result_motion.global_positions(), result.global_positions())


def check_retarget_y_up(app):
    angle = app.tools["Angle"]
    draw_frames(app, 3)
    assert app.up_axis == ke.UpAxis.Y
    for rig in (angle.source_edit, angle.target_edit):
        points = [joint.get_world_translation() for joint in rig.joint_prims]
        assert abs(points[0].z) < 1e-5
        assert 0 < min(p.y for p in points) < 0.03
    assert not angle.has_unsaved_edits()
    app.select_prim(angle.target_edit.handles[4].prim)
    press(app, ke.keys.F)
    np.testing.assert_allclose(camera_get(app)["target"], angle.target_edit.world_points()[4], atol=1e-5)


def check_result_review(app):
    angle = app.tools["Angle"]
    finish_load(app)
    draw_frames(app, 4)

    # An offscreen joint must scroll into view without submitting the entire map.
    pairs = angle.browser.pairs
    last = str(len(pairs) - 1)
    with patch.object(ui, "mapping_row", wraps=ui.mapping_row) as row:
        app.update_and_draw()
        assert 0 < row.call_count < len(pairs)
        assert last not in {call.args[0] for call in row.call_args_list}
        angle._select_source(angle.source_edit.names.index(pairs[-1][0]))
        draw_frames(app, 2)
        row.reset_mock()
        app.update_and_draw()
        assert last in {call.args[0] for call in row.call_args_list}

    click_button(app, "Preview full motion", colored=True)
    draw_frames(app, 5)
    layout = app._panel_layout
    review = angle.review
    assert review and layout.is_panel_open("Scene") and layout.is_panel_open("Inspector")
    assert not layout.is_panel_open("Pair Inspector") and not layout.is_panel_open("Motion Output")
    result = angle.result_motion
    original = result.root_translations().copy()

    # The viewport has no window padding. Match the header's left inset in the KE layout.
    margins = []
    button = ke.imgui._editor_button

    def measure(label, *args, **kwargs):
        if label == "Fit to View":
            width = ui.ButtonRow((label,), stretch=False).width
            margins.append(ke.imgui.content_region_avail()[0] - width)
        return button(label, *args, **kwargs)

    with patch.object(ke.imgui, "_editor_button", measure):
        app.update_and_draw()
    np.testing.assert_allclose(margins, [12], atol=1)
    with patch.object(review, "frame_visible", wraps=review.frame_visible) as fit:
        click_button(app, "Fit to View", colored=True)
        draw_frames(app, 2)
        fit.assert_called_once()
    assert angle.result_motion is result

    # The timeline legend must use the same source and target colors as Motion review.
    colors = {}
    draw = app._draw_timeline

    def draw_comparison():
        for tone in ("primary", "warning"):
            colors[tone] = np.rint(np.asarray(ui.color(tone))[:3] * 255)
        draw()

    with patch.object(app, "_draw_timeline", draw_comparison):
        app.update_and_draw()
    pixels = capture(app)
    np.testing.assert_allclose(pixels[840, 27, :3], colors["primary"], atol=1)
    np.testing.assert_allclose(pixels[862, 27, :3], colors["warning"], atol=1)

    # Check both opacity sliders and the independent eye on the 14 px KE layout.
    click(app, 165, 212)
    click(app, 147, 296)
    assert 0.2 < review.source.opacity < 0.5
    assert 0.1 < review.target.opacity < 0.4
    with patch.object(app, "log_debug_lines", wraps=app.log_debug_lines) as lines:
        click(app, 131, 330)
        draw_frames(app, 3)
        assert review.show_paths and lines.call_count == 2
        angle.sequencer.set_current_frame(8)
        draw_frames(app, 5)
        assert lines.call_count == 2
        click_button(app, "Overlay##compare", colored=True)
        draw_frames(app, 2)
        assert lines.call_count == 4
    click(app, 255, 170)
    assert not review.source.root.is_visible() and review.target.root.is_visible()
    # The hidden source skips sampling, then catches up at the current time.
    with patch.object(angle.source_preview, "apply_time", wraps=angle.source_preview.apply_time) as sample:
        angle.sequencer.set_current_frame(15)
        draw_frames(app, 3)
        sample.assert_not_called()
    root = review.target.root.get_parent()
    root.set_visible(False)
    with patch.object(ui, "viewport_pair", wraps=ui.viewport_pair) as labels:
        draw_frames(app, 3)
        labels.assert_not_called()
    root.set_visible(True)
    click(app, 255, 170)
    draw_frames(app, 2)
    assert angle.source_preview._displayed_state[0] == 15
    app.select_prim(review.target.root)
    assert app._selection_bounds() is not None
    click_button(app, "Mapping", colored=True)
    draw_frames(app, 4)
    assert angle.review is None and review.source.root.is_visible()
    assert layout.is_panel_open("Pair Inspector") and layout.is_panel_open("Motion Output")
    widget_position(app, "Pose##calibration", "_editor_button")
    np.testing.assert_array_equal(result.root_translations(), original)
    assert not app.registry.panel_errors


def check_compact_retarget(app):
    angle = app.tools["Angle"]
    draw_frames(app, 4)
    assert not angle.overlapped
    click_button(app, "Retarget view...###retarget_view", colored=True)
    draw_frames(app, 2)
    click_button(app, "Overlay##compare", colored=True)
    assert angle.overlapped and not app.registry.panel_errors
    click_button(app, "Fit to View", colored=True)
    press(app, ke.keys.ESCAPE)
    draw_frames(app, 2)
    click_button(app, "Preview source", colored=True)
    draw_frames(app, 3)
    assert angle.showing_result and app.playback_controller.get_targets() == [angle.sequencer]


def check_compact_rendering(app, directory):
    draw_frames(app, 5)
    # Framing
    click(app, 80, 363)
    draw_frames(app, 3)
    # New from View
    click(app, 180, 389)
    draw_frames(app, 3)
    assert app.active_scene_camera_path()
    press(app, ke.keys.ESCAPE)
    draw_frames(app, 3)

    app.set_video_recording_dir(directory)
    app.set_video_recording_resolution(640, 360)
    results = app.output.results
    for color in ([0.3, 0.5, 0.8, 1], [0.8, 0.5, 0.3, 1]):
        app.set_background_color(color)
        click_button(app, "Save PNG", colored=True)
        draw_frames(app, 4)
    assert results.previous.texture is results.latest.texture is None

    # Changing A/B should swap the exported pixels without changing the viewport.
    def preview():
        draw_frames(app, 4)
        return capture(app)[390:460, 20:150, :3]

    # Result
    click(app, 110, 293)
    latest = preview()
    assert results.latest.texture is not None and results.previous.texture is None
    # B
    click(app, 122, 330)
    previous = preview()
    assert results.previous.texture is not None
    assert np.mean(latest != previous) > 0.5
    # A
    click(app, 46, 330)
    np.testing.assert_array_equal(preview(), latest)
    assert not app.registry.panel_errors


def check_retarget_mjcf(app, directory):
    angle = app.tools["Angle"]

    def check_floor():
        # Rendering applies the bind pose to the mesh on the first frame.
        app.update_and_draw()
        root = app.scene.native.get_prim_at_path(f"{angle.target_edit.root_path}/surface")
        assert abs(ke.imgui._editor_mesh_floor(root, app.up_axis)) < 1e-5

    bind_root = (0.0, 1.0, 0.0)
    doc = angle.editing.doc
    doc.ui("retarget.angle.set_calibration", target_bind_root=bind_root)
    check_floor()
    doc.ui("history.undo")
    check_floor()
    doc.ui("history.redo")
    check_floor()

    pair = directory / "robot_angle_retarget.json"
    angle.save_config(pair)
    angle.open_config(pair)
    assert angle.editing.doc is not doc, angle.status
    check_floor()
    assert angle.target_edit.bind_root == bind_root and not angle.has_unsaved_edits()


def check_welcome(app):
    app._welcome = app.args.welcome
    draw_frames(app, 4)
    press(app, ke.keys.ESCAPE)
    assert not app._welcome
    # The menu owns its dismissal key. A click in the viewport must regain focus.
    click(app, 18, 10)
    press(app, ke.keys.ESCAPE)
    # In the empty editor Escape still opens the exit prompt and cancels it.
    click(app, 400, 400)
    assert not app.keyboard_input_captured
    press(app, ke.keys.ESCAPE)
    assert app.keyboard_input_captured
    press(app, ke.keys.ESCAPE)
    click(app, 400, 400)
    assert not app.keyboard_input_captured
    app._welcome = True
    draw_frames(app, 4)
    click(app, 580, 380)  # Edit a Walk at 1000 x 850
    draw_frames(app, 4)
    assert not app._welcome and app.active == "Edit"
    assert app.tools["Edit"].source.motion_name() == "KW Walking"
    assert app.tools["Edit"].display == "Mesh"
    assert app.get_selection().prim == app.tools["Edit"].handle.prim
    assert app._panel_layout.workspace == "Animation"
    for name in ("Scene", "Performance", "Inspector", "Renderer Debug"):
        assert app._panel_layout.is_panel_open(name)
    switch(app, "Layout")
    assert not app._panel_layout.is_panel_open("Timeline")


def check_studio(app):
    draw_frames(app, 3)
    assert app.up_axis == ke.UpAxis.Y and app._panel_layout.workspace == "Animation"
    stage = f"{app._motion_preview_root()}/Studio"
    assert app.scene.get_prim_at_path(f"{stage}/Floor") is not None
    assert app.viewport_stage.mode == "Studio"
    assert len(app.get_renderer().point_lights()) == 2
    assert app.scene.get_prim_at_path("/lights/default_directional") is None
    for name in ("Fill", "Rim"):
        assert app.scene.get_prim_at_path(f"{stage}/{name}") is None
    assert app.sequencer is not None


def check_scene_gestures(app, directory):
    group = app.scene.define_prim("/Group", ke.scene.PrimType.XFORM)
    group.set_local_translation(ke.Vec3(1, 0, 0))
    path = "/Group/Ball"
    mesh = app.scene.add_mesh(
        path, ke.geometry.create_sphere_data(0.2, 12, 8), app.create_standard_materials().common
    )
    mesh.prim.set_local_translation(ke.Vec3(-1, 0, 1))
    app.set_camera_view(position=[0, -4, 1.8], target=[0, 0, 1])
    select_gizmo(app, mesh.prim, ke.GizmoOperation.TRANSLATE)
    draw_frames(app, 8)

    doc = app.scene_edits.doc
    assert doc.history.dirty
    app.save_project(directory / "gesture.kproj")
    finish_project(app)
    original = app._editor_prim(path)
    # Native controls in the fixed FHD Layout preset, in screen pixels.
    gizmo_x = (842, 558)
    inspector_position_x = (1700, 617)
    drag_pixels = 32
    for x, y in (gizmo_x, inspector_position_x):
        drag(app, x, y, drag_pixels, 0)
        assert len(doc.history.past) == 1
        assert mesh.prim.get_local_translation().x < 0 < mesh.prim.get_world_translation().x
        doc.ui("history.undo")
        assert app._editor_prim(path) == original and not doc.history.dirty
        app.update_and_draw()

    arrow_x, arrow_y = gizmo_x
    pointer(app, arrow_x, arrow_y, 0)
    pointer(app, arrow_x, arrow_y, 1)
    pointer(app, arrow_x + drag_pixels, arrow_y, 1)
    assert doc.preview
    press(app, ke.keys.ESCAPE)
    pointer(app, arrow_x + drag_pixels, arrow_y, 0)
    assert not doc.preview and app._editor_prim(path) == original and doc.history.future

    # Adding a prim clears Redo. Rejecting its transform must leave history untouched.
    external = app.scene.define_prim("/External", ke.scene.PrimType.XFORM)
    external.add_render_component().transform_source = ke.render.TransformSource.EXTERNAL_BUFFER
    app.scene_edits.collect()
    assert not doc.history.future
    revision = doc.history.revision
    assert not app._editor_action("transform", "/External")
    moved = app.execute(doc.id, "scene.set_local_transform", {
        "path": "/External", "translation": [1, 2, 3],
    })
    assert moved["code"] == "UNSUPPORTED" and not doc.preview
    assert doc.history.revision == revision


def check_scene_commands(app, directory):
    parent = app.scene.define_prim("/Group", ke.scene.PrimType.XFORM)
    path = "/Group/Object"
    child = app.scene.define_prim(path, ke.scene.PrimType.XFORM)
    parent.set_local_translation(ke.Vec3(5, 0, 2))
    child.set_local_translation(ke.Vec3(1, 0, 0))
    child.set_local_scale(ke.Vec3(2, 1, 1))
    doc = app.scene_edits.doc
    app.save_project(directory / "before.kproj")
    finish_project(app)
    initial = doc.history.revision
    original = app._editor_prim(path)
    for x in (7, 8, 9):
        assert app._editor_action("transform", path)
        matrix = np.asarray(child.compute_world_matrix()).copy()
        matrix[0, 3] = x
        child.set_world_matrix(matrix.T.copy())
    assert app.execute(doc.id, "history.undo")["code"] == "BUSY"
    with np.testing.assert_raises_regex(RuntimeError, "Finish the current scene edit"):
        app._capture_scene(str(directory))
    app.scene_edits.finish()
    assert doc.history.revision == initial + 1 and child.get_local_translation().x == 4
    doc.ui("history.undo")
    assert app._editor_prim(path) == original and not doc.history.dirty
    assert app._editor_action("transform", path)
    child.set_local_translation(ke.Vec3(12, 1, 3))
    assert app._editor_action("cancel", "")
    app.scene_edits.finish()
    assert app._editor_prim(path) == original and doc.history.future
    doc.ui("history.redo")
    doc.ui("scene.set_local_transform", path=path, translation=[2, 0, 0])
    assert child.get_world_translation().x == 7
    doc.ui("scene.set_state", path=path, active=False)
    assert child.is_visible() and not child.is_active()
    doc.ui("history.undo")
    assert child.is_active() and child.is_visible()
    saved = directory / "local.kscene"
    # A project writer can prepare the scene and still abandon the entire save.
    before = app.commands.changes()["latest"]
    revision = doc.history.revision
    text = app._capture_scene(str(directory))
    assert not app._scene_path and not saved.exists()
    assert doc.history.dirty and doc.history.revision == revision
    assert app.commands.changes()["latest"] == before
    app.save_scene(saved)
    assert doc.history.dirty and saved.read_text() == text
    app.save_project(directory / "local.kproj")
    finish_project(app)
    assert not doc.history.dirty
    doc.ui("history.undo")
    assert doc.history.dirty
    candidate = directory / "other"
    assert app._capture_scene(str(candidate)) != text
    with np.testing.assert_raises_regex(RuntimeError, "Cannot create"):
        app.save_scene(candidate / "failed.kscene")
    assert not candidate.exists() and Path(app._scene_path) == saved
    assert saved.read_text() == text and doc.history.dirty and doc.history.future
    app.load_scene(saved)
    assert app.execute(doc.id, "history.undo")["code"] == "STALE_DOCUMENT"
    assert not app.scene_edits.doc.history.past

    # The legacy automation API cannot bypass the editor's revision contract.
    denied = app.automation.submit("scene_set_visibility", path=path, visible=False)
    app.update_and_draw()
    assert denied.exception(timeout=1).code == "UNSUPPORTED"

    # A deleted subtree cannot block Undo or redirect it to a replacement at the same path.
    doc = app.scene_edits.doc
    other = app.scene.define_prim("/Other", ke.scene.PrimType.XFORM)
    doc.ui("history.batch", commands=[
        dict(command="scene.set_state", args=dict(path=p, visible=False)) for p in (path, "/Other")
    ])
    doc.ui("scene.set_state", path=path, active=False)
    app.remove_prim("/Group")
    replacement = app.scene.define_prim(path, ke.scene.PrimType.XFORM)
    replacement.set_visible(False)
    assert len(doc.history.past) == 1
    doc.ui("history.undo")
    assert other.is_visible() and not replacement.is_visible() and doc.history.dirty
    doc.ui("history.redo")
    assert not other.is_visible()
    doc.ui("scene.set_state", path=path, visible=True)
    doc.ui("history.undo")
    assert not replacement.is_visible()


def check_project_archive(app, directory):
    """Capture scene and motion edits together from the Layout workspace."""
    edit = app.tools["Edit"]
    edit.command_doc.ui(
        "motion.put_keys",
        keys=[dict(frame=3, channel=-1, value=[0.25, 1.0, 0.0])],
    )

    app._panel_layout.select_workspace("Layout")
    app.update_and_draw()
    app.scene.add_mesh(
        "/Box", ke.geometry.create_cube_data(1), app.create_pbr_material()
    )
    scene = app.scene_edits.doc
    scene.ui("scene.set_local_transform", path="/Box", translation=[3, 1, 0])
    assert scene.history.dirty
    assert edit.has_unsaved_edits()

    # Publishing bytes alone must not advance either document's save marker.
    path = directory / "walk.kproj"
    text = app._capture_scene(str(directory))
    publish_project(path, ProjectSnapshot(text, edit.document.capture(directory)))
    assert not app._scene_path
    assert scene.history.dirty
    assert edit.has_unsaved_edits()

    # Only authored scene content belongs in the archive.
    with path.open("rb") as stream:
        data = read_project(stream)
    assert data.scene == text
    assert "Box" in data.scene
    assert "MotionPreview" not in data.scene

    restored = MotionDocument.from_snapshot(
        data.motion_metadata, data.arrays, directory
    )
    assert restored.edits == edit.edits
    result = evaluate(restored.source, restored.edits)
    np.testing.assert_allclose(result.matrices, edit.result.matrices)


def check_workspaces(app, directory):
    layout = app._panel_layout
    BallDrop.create_scene(app)
    ball = app.scene.get_prim_at_path("/Ball")
    ball.set_local_translation(ke.Vec3(0.4, 0, 3))
    camera = camera_get(app)
    draw_frames(app, 5)
    assert layout.workspace == "Layout" and app.sequencer is None
    open_and_move(app, "Timeline", 187)
    switch(app, "Animation")
    assert layout.is_panel_open("Timeline") and layout.is_panel_open("Motion Tools")
    assert camera_get(app) == camera and app.get_selection().prim == ball
    assert ball.get_world_translation().z == 3
    open_and_move(app, "Physics Inspector", 205)
    switch(app, "Layout")
    assert not layout.is_panel_open("Physics Inspector")
    click(app, 628, 150)
    assert not layout.is_panel_open("Timeline")
    switch(app, "Animation")
    assert layout.is_panel_open("Timeline")
    click(app, 628, 150)
    assert not layout.is_panel_open("Physics Inspector")

    # Claim the preferred preview name before loading the first clip.
    app.scene.define_prim("/MotionPreview", ke.scene.PrimType.XFORM)
    app.scene.define_prim("/MotionPreview_1", ke.scene.PrimType.XFORM)
    motion = directory / "test.bvh"
    motion.write_text(
        "HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n"
        " CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
        " JOINT Chest\n {\n  OFFSET 0 1 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n"
        "  End Site\n  {\n   OFFSET 0 1 0\n  }\n }\n}\n"
        "MOTION\nFrames: 90\nFrame Time: 0.0333333333\n" + "0 0 0 0 0 0 0 0 0\n" * 90
    )
    def choose(key):
        return (True, str(motion)) if key == "view_motion" else (False, None)

    with patch.object(ke.imgui, "display_file_dialog", side_effect=choose):
        app.update_and_draw()
    finish_load(app)
    assert app.active == "Viewer" and "Edit" not in app.commands.documents
    assert app.playback_controller.has_targets, app.status
    panel = app.sequencer
    panel.set_loop_range(10, 70)
    panel.set_current_frame(35)
    camera = camera_get(app)
    switch(app, "Layout")
    assert camera_get(app) == camera and app.get_selection().prim == ball
    assert app.timeline_frame() == panel.current_frame() == 35 and not panel.is_playing()
    click(app, 350, 550)  # Give the viewport keyboard focus.
    press(app, ke.keys.SPACE)
    assert panel.is_playing()
    switch(app, "Animation")
    assert panel.is_playing() and tuple(panel.loop_range()) == (10, 70)
    assert app.playback_controller.get_targets() == [panel]
    assert not app._physics_preview_active

    # The skeletal visual already removes its own subtree.
    preview = app._motion_preview_root()
    assert preview == "/MotionPreview_2"
    subjects = app.scene.get_prim_at_path(f"{preview}/Subjects")
    with patch.object(app.scene, "remove_prim", wraps=app.scene.remove_prim) as remove:
        app._remove(app._selected_motion)
        remove.assert_not_called()
    assert not subjects.get_children()

    # Also cover a real skinned surface when the external sample is installed.
    if default_fbx_file().is_file():
        app.skeletal_path = str(default_fbx_file())
        app._open_skeletal(background=False)
        clip = app.skeletal_clip
        pos = clip.parent.get_world_translation()
        np.testing.assert_allclose([pos.x, pos.y, pos.z], clip.translation)
        app._remove(app._selected_motion)
        assert not subjects.get_children()
    app.skeletal_path = str(motion)
    app._open_skeletal(background=False)
    check_motion_tools(app, motion)
    with patch.object(app, "_draw_motion_tools", side_effect=ValueError("Clip error")):
        app.update_and_draw()
    with patch.object(ke.imgui, "text_wrapped", wraps=ke.imgui.text_wrapped) as message:
        app.update_and_draw()
        message.assert_any_call("Clip error")
        layout.select_workspace("Retarget")
        message.reset_mock()
        app.update_and_draw()
        assert all(call.args != ("Clip error",) for call in message.call_args_list)
    layout.select_workspace("Animation")
    app.update_and_draw()
    path = directory / "edited.kscene"
    app.save_scene(path)
    app.load_scene(path)
    assert app.scene.get_prim_at_path("/MotionPreview") is not None
    assert app.scene.get_prim_at_path("/MotionPreview_1") is not None
    assert app.scene.get_prim_at_path(preview) is None
    assert not app.playback_controller.has_targets
    assert app.sequencer is None and not app.clips and not app.tools
    ball = app.scene.get_prim_at_path("/Ball")
    assert ball.get_world_translation().z == 3
    cursor = app.commands.changes()["latest"]
    click(app, 485, 10)  # Step, then cross workspaces before Stop.
    switch(app, "Layout")
    assert app.timeline_frame() is None
    assert app._physics_preview_active and ball.get_world_translation().z < 3
    with np.testing.assert_raises_regex(RuntimeError, "Stop scene physics"):
        app._capture_scene(str(directory))
    click(app, 541, 10)
    assert not app._physics_preview_active and ball.get_world_translation().z == 3
    assert not app.project.dirty, app.commands.changes(after=cursor)

    # Replacing a source must leave exactly one live preview and timeline.
    layout.select_workspace("Retarget")
    ik = app.open_retarget("IK", source_path=motion)
    first = ik.source_visual.path
    ik._multiply_source_scale(2)
    ik._load_source_motion(motion)
    app.update_and_draw()
    assert app.scene.get_prim_at_path(first) is None
    assert app.scene.get_prim_at_path(ik.source_visual.path) is not None
    assert app.playback_controller.get_targets() == [ik.sequencer]
    ik._clear_all()
    assert not app.playback_controller.has_targets

    angle = app.open_retarget("Angle", source_path=motion, target_path=motion)
    assert angle.config is not None, angle.status
    angle.source_translation_unit_scale = 0.01
    angle.save_config(directory / "test_angle_retarget.json")
    app.update_and_draw()
    assert not app._scene_open_warning(), angle.status
    angle.target_edit.multiply_root_scale(2)
    app.activate("Viewer")
    assert "Angle" in app._scene_open_warning()
    app.save_project(directory / "retarget.kproj")
    finish_project(app)
    assert not app.project.dirty and angle.has_unsaved_edits()
    app.scene.define_prim("/Extra", ke.scene.PrimType.XFORM)
    app.update_and_draw()
    angle.save_config(angle.config_path_text)
    assert not angle.has_unsaved_edits() and app.project.dirty


def toggle_addon(app, name):
    x, y = widget_position(app, f"Enable on next start##{name}", "checkbox")
    click(app, x + 8, y + 7)


def open_addons(app, *, brand=False):
    draw_frames(app, 3)
    if brand:
        open_editor_menu(app, "Settings")
        click(app, 219, 144)
    else:
        # Settings
        click(app, 147, 10)
        # Add-ons
        click(app, 172, 58)
    assert app._panel_layout.is_panel_open("Add-ons")


def check_enable(app, directory):
    # Layout kept this panel open when we registered the folder, even though
    # the intervening session used only the new add-on's workspace.
    draw_frames(app, 3)
    assert app._panel_layout.is_panel_open("Add-ons")
    assert not app._editor_addons

    # Block the temporary file, then retry without restarting.
    blocker = preferences_path(directory).with_suffix(".yaml.tmp")
    blocker.mkdir(parents=True)
    toggle_addon(app, "training")
    assert app.registry.save_error and not app._editor_addons
    blocker.rmdir()
    toggle_addon(app, "training")
    assert not app.registry.save_error and app._editor_addons == ["training"]
    assert not app._panel_layout.has_panel("Training Monitor")


def check_folder(app, root):
    open_addons(app)
    with patch.object(Path, "home", return_value=root):
        click_button(app, "Add Folder", colored=True)
    assert app.registry.picking_folder
    click(app, 226, 602)  # Confirm the current folder in the directory dialog.
    assert app._editor_addon_folders == [str(root)] and not app._editor_addons
    toggle_addon(app, root.name)
    assert app._editor_addons and "Local" not in app.registry.workspaces


def check_unregister(app, root):
    open_addons(app)
    assert app._panel_layout.workspace == "Local"
    click_button(app, f"Remove##{root}")
    assert not app._editor_addon_folders and not app._editor_addons
    assert app._panel_layout.workspace == "Local" and (root / "addon.py").is_file()


def check_tool_failures(app):
    background = app.open_tool("Background")
    foreground = app.open_tool("Foreground")
    displayed = []
    doc = foreground.bind_commands(0, install=displayed.append)
    assert app._focused_document() is doc
    request = dict(
        app_session_id=app.automation.app_session_id, document_id=doc.id, request_id="score",
        expected_revision=0, command="training.set_score", args={"value": 5},
    )
    pending = app.automation.submit("editor_execute", request=request)
    app.update_and_draw()
    assert pending.result(timeout=1)["status"] == "applied"
    assert doc.history.dirty and doc.history.past[-1].origin == "mcp"
    app._editor_action("undo", "")
    assert displayed == [5, 0] and not foreground.has_unsaved_edits()
    foreground.sequencer.set_motion("Preview", 10, 30)
    with (
        patch.object(foreground, "draw_viewport_header", side_effect=lambda: ui.steps(("Open", "Save"), 1)) as header,
        patch.object(foreground, "draw_viewport_overlay", side_effect=lambda: ui.viewport_pair(app, "A", "B")) as overlay,
        patch.object(background, "draw_viewport_header") as hidden,
    ):
        app.update_and_draw()
        header.assert_called_once()
        overlay.assert_called_once()
        hidden.assert_not_called()
        assert not foreground._callback_error
    with patch.object(foreground, "owns_input", return_value=True):
        press(app, ke.keys.SPACE)
        assert not app.playback_controller.playing
    with patch.object(background, "poll", side_effect=ValueError("job failed")) as poll:
        with patch.object(foreground, "pre_render") as render:
            app.update_and_draw()
            app.update_and_draw()
            poll.assert_called_once()
            assert render.call_count == 2 and app.active == "Foreground"
            assert "Background" not in app._scene_open_warning()

    click_button(app, "Retry Background")
    with patch.object(background, "poll") as poll:
        app.update_and_draw()
        poll.assert_called_once()
    assert app.tools["Background"] is background

    app.playback_controller.set_playing(True)
    with patch.object(foreground, "pre_render", side_effect=SystemExit("render failed")):
        app.update_and_draw()
        assert not app.playback_controller.playing
    with patch.object(foreground, "has_unsaved_edits", side_effect=RuntimeError("dirty check failed")):
        assert "Foreground" in app._scene_open_warning()
    assert app.open_tool("Background") is background
    assert app.playback_controller.get_targets() == [background.sequencer]


def check_addon(app, directory, events):
    app.events = events
    layout = app._panel_layout
    edit = app.tools["Edit"]
    edit._seek(17)
    edit.timeline.panel.set_loop_range(10, 70)
    draw_frames(app, 3)
    assert layout.workspace == "Training" and app.monitor_frame == 17
    assert layout.has_panel("Camera View") and not layout.is_panel_open("Camera View")
    assert not layout.has_panel("Partial")
    assert "zbad" in app.registry.errors
    calls = app.monitor_calls
    for name in ("Layout", "Animation", "Retarget", "Simulation", "Rendering", "Training"):
        layout.select_workspace(name)
        app.update_and_draw()
        assert layout.workspace == name
        assert layout.is_panel_open("Training Monitor") == (name == "Training")
        if name != "Training":
            assert app.monitor_calls == calls
        assert app.playback_controller.get_targets() == [edit.timeline]
        assert app.timeline_frame() == 17 and tuple(edit.timeline.panel.loop_range()) == (10, 70)
    assert app.active == "Edit" and app.tools["Edit"] is edit
    assert app.monitor_calls == calls + 1

    # Cross the inclusive loop boundary with exactly one playback tick per draw.
    panel = edit.timeline.panel
    panel.set_loop(True)
    edit._seek(69)
    app.playback_controller.set_playing(True)
    with patch.object(app, "get_delta_time", return_value=1 / edit.source.fps()):
        for name, frame in (("Animation", 70), ("Training", 10), ("Layout", 11)):
            layout.select_workspace(name)
            app.update_and_draw()
            assert layout.workspace == name and app.playback_controller.playing
            assert app.timeline_frame() == edit.frame == frame
            assert tuple(panel.loop_range()) == (10, 70)
            if name == "Training":
                assert app.monitor_frame == frame

    edit._seek(17)
    open_from_view(app, "Training Monitor", tool_row(app, "Training Monitor"))
    assert layout.workspace == "Layout" and not app.playback_controller.playing
    assert app.monitor_frame == app.timeline_frame() == 17
    assert app.playback_controller.get_targets() == [edit.timeline]
    layout.set_panel_open("Training Monitor", False)
    layout.select_workspace("Training")
    app.update_and_draw()

    calls = app.monitor_calls
    layout.set_panel_open("Failure", True)
    draw_frames(app, 3)
    assert app.fail_calls == 1 and app.registry.panel_errors == {"Failure": "draw failed"}
    assert app.monitor_calls > calls
    click_button(app, "Retry")
    assert app.fail_calls == 2
    layout.set_panel_open("Failure", False)
    layout.set_panel_open("Add-ons", True)
    app.update_and_draw()
    app.start_video_recording(directory / "toggle.mp4")
    toggle_addon(app, "training")
    assert app.is_video_recording()
    app.stop_video_recording()
    assert not app._editor_addons and layout.workspace == "Training"
    assert app.tools["Edit"] is edit and app.monitor_frame == 17
    assert app.playback_controller.get_targets() == [edit.timeline] and not events

    check_tool_failures(app)
    with patch.object(app.tools["Background"], "close", side_effect=RuntimeError("close failed")):
        with patch.object(app.tools["Foreground"], "close") as close:
            app.load_scene(directory / "edited.kscene")
            close.assert_called_once()
    assert events == ["scene"] and not app.registry.panel_errors
    assert app.scene.get_prim_at_path("/MotionPreview") is not None
    assert app.get_selection().prim is None and not app.tools
    assert not app.playback_controller.has_targets
    layout.set_panel_open("Timeline", False)
    layout.select_workspace("Layout")
    layout.set_panel_open("Training Monitor", True)
    app.update_and_draw()


def check_reenabled(app):
    app.events = []
    layout = app._panel_layout
    app.update_and_draw()
    assert layout.workspace == "Training" and not layout.is_panel_open("Timeline")
    switch(app, "Layout")
    assert layout.is_panel_open("Training Monitor")


def check_theme(app, directory):
    # Render the same controls through the built-in and external panel paths.
    bounds = {}
    colors = {}
    tones = ("neutral", "primary", "selected", "success", "warning", "danger")
    joints = ui.SearchPicker(["Pelvis", "RightHand"])

    def draw(name):
        x, y = ke.imgui.cursor_screen_pos()
        width, _ = ke.imgui.content_region_avail()
        ui.heading("Tools")
        ui.section("Actions")
        for index, tone in enumerate(tones):
            if index:
                ui.same_line_if_fits(tone)
            ui.button(tone, tone)
        ui.choice("mode", ("Local", "World"), "Local", caption="Mode")
        ui.actions("Reset", "Apply", primary="Apply")
        row = ui.ButtonRow(("Path", "Motion"))
        row.toggle("Path", True)
        row.toggle("Motion", False)
        ui.vector3("Translation", [0, 1, 2])
        ui.rotation("Local rotation (degrees)", ke.Quat(1, 0, 0, 0))
        ui.property_row("Frame", "24")
        ui.hint("Preview")
        ui.toggle("Enabled", True, action="Options")
        bounds[name] = (int(x), int(y), int(width), int(ke.imgui.cursor_screen_pos()[1]))
        colors[name] = tuple(float(v) for v in np.asarray(ui.color("primary")))

    app.draw_example = draw
    panels = app.registry.panels
    panels["Motion Tools"] = replace(panels["Motion Tools"], draw=lambda app: draw("builtin"))

    def draw_side(name):
        ui.summary("Walk", "Frame 24", badge="Preview", tone="warning")
        joints.draw("Search joints", 1)
        ui.status("Mapped", "success")
        ui.progress(0.75)
        ui.mapping_row("link", "A", "B", selected=True)
        colors[name] = tuple(float(v) for v in np.asarray(ui.color("primary")))

    app.draw_side = draw_side

    def compare():
        pixels = capture(app)

        def region(name):
            x, y, width, end = bounds[name]
            return pixels[y:end, x:x + width]

        assert colors["builtin"] == colors["addon"] == colors["top"] == colors["bottom"]
        np.testing.assert_allclose(region("builtin"), region("addon"), atol=1)
        return region("addon")

    draw_frames(app, 4)
    original = compare()
    np.testing.assert_allclose(colors["addon"], np.array([155, 198, 180, 255]) / 255)
    presets = {colors["addon"]}
    active = 3
    center_y = app.get_height() // 2
    for index in (0, 1, 2, 3):
        preferences(app)
        # KE uses taller controls. All four presets keep the same explicit text size.
        brand = active == 3
        click(app, 694, center_y - (74 if brand else 94))
        click(app, 610, center_y - (42 if brand else 67) + 23 * index)
        assert f"theme: {index}" in preferences_path(directory).read_text()
        active = index
        assert colors["builtin"] == colors["addon"]
        presets.add(colors["addon"])
        # Close
        click(app, 766, center_y + 195)
        current = compare()
        assert np.array_equal(current, original) == (index == 3)
    assert len(presets) == 4


def check_scaled_tools(app, text_height):
    """Exercise the compact toolbar with saved scaling and a narrow dock."""
    clicks = []
    metrics = {}

    def draw(_app):
        metrics["text"] = ke.imgui.calc_text_size("한글")
        metrics["missing"] = ke.imgui.calc_text_size("??")
        metrics["accent"] = ui.color("primary")
        ui.heading("모션 도구")
        if ui.icon_button("Duplicate", "duplicate"):
            clicks.append("Duplicate")
        ke.imgui.begin_disabled(True)
        if ui.icon_button("Copy", "copy", tooltip="Select a joint to copy"):
            clicks.append("Copy")
        ke.imgui.end_disabled()
        ui.vector3("Translation", [0, 1, 2])

    panels = app.registry.panels
    panels["Motion Tools"] = replace(panels["Motion Tools"], draw=draw)
    draw_frames(app, 4)
    width, height = metrics["text"]
    assert height == text_height and width > metrics["missing"][0]
    np.testing.assert_allclose(np.asarray(metrics["accent"]), np.array([155, 198, 180, 255]) / 255)
    click_button(app, "Copy", colored=True)
    click_button(app, "Duplicate", colored=True)
    assert clicks == ["Duplicate"]


def check_overflow(app):
    layout = app._panel_layout
    assert not layout.has_panel("Training Monitor") and not app._editor_addons
    draw_frames(app, 3)
    click(app, 615, 32)  # More
    click(app, 510, 141)
    assert layout.workspace == "Experiment workspace 5"
    switch(app, "Layout")


def click_motion_action(app, method, key=None):
    """Use the right edge of the current dock, including its scrollbar and UI scale."""
    draw = getattr(ke.imgui, method)
    positions = []

    def locate(*args):
        if key is None or args[0] == key:
            x, y = ke.imgui.cursor_screen_pos()
            width, _ = ke.imgui.content_region_avail()
            inset = ui.row_height() / 2
            positions.append((x + width - inset, y + inset))
        return draw(*args)

    with patch.object(ke.imgui, method, locate):
        app.update_and_draw()
    assert len(positions) == 1, positions
    click(app, *positions[0])


def choose_preview(app, label):
    click_motion_action(app, "_motion_list_header")
    x, y = widget_position(app, label, "_menu_item")
    click(app, x + 15, y + 6)


def select_preview(app, clip_id):
    x, y = widget_position(app, clip_id, "_motion_asset")
    click(app, x + 12, y + 12)
    assert app._selected_motion == clip_id


def check_model_instances(app, path):
    first_id, first = app._selected_motion, app.selected_clip
    choose_preview(app, "Add with this model...")
    assert Path(app._model_input.model_path) == first.model and not app._model_input.motion_path
    app._model_input.motion_path = str(path)
    click_button(app, "Load motion", colored=True)
    second_id, second = app._selected_motion, app.selected_clip
    assert first_id != second_id and second.visual.asset is first.visual.asset
    assert second.visual is not first.visual and second.source == path
    assert second.model_import is not first.model_import

    panel = app.sequencer
    panel.set_current_time(.5)
    with patch.object(ui, "viewport_pair", wraps=ui.viewport_pair) as labels:
        draw_frames(app, 3)
    labels.assert_not_called()
    assert app.preview_frame(first.visual) == 10 and app.preview_frame(second.visual) == 15
    assert first.translation[1] < second.translation[1]
    # Rotations must differ even after excluding the automatic placement offsets.
    rotations = [np.asarray(c.visual.prims[0].compute_world_matrix())[:3, :3] for c in (first, second)]
    assert not np.allclose(*rotations)

    # Only a track label selects a clip. The track body remains a scrub surface.
    camera = camera_get(app)
    left, top, width, _ = timeline_rect(app)
    for expanded in (False, True):
        click(app, left + 12, top + 47)
        assert panel._view()[1] == expanded and panel.current_time() == .5
    # Inspector follows one selection and reports its own source frame rate.
    for clip, frame in ((first, 10), (second, 15)):
        if clip is first:
            click(app, left + 42, top + 104)
        else:
            select_preview(app, second_id)
        assert app.selected_clip is clip and panel.current_time() == .5
        with patch.object(ke.imgui, "_motion_header", wraps=ke.imgui._motion_header) as header:
            app.update_and_draw()
        header.assert_called_once_with(clip.label, f"Source frame  {frame} / 40", "NPZ", joint=False, model=True)
    assert camera_get(app) == camera
    legend = panel.legend_width()
    click(app, left + legend + (width - legend) * .5, top + 104)
    assert app.selected_clip is second and abs(panel.current_time() - 1) < .1
    panel.set_current_time(.5)
    first_color, second_color = first.color_idx, second.color_idx
    assert first_color != second_color
    # A comparison eye owns only its group. Preserve local eyes, loop and camera.
    mesh = first.visual.prims[0]
    mesh.set_visible(False)
    panel.set_loop_range(10, 29)
    camera = camera_get(app)
    for visible in (False, True):
        click_motion_action(app, "_motion_asset", first_id)
        assert first.visible == visible and second.track_idx == int(visible)
        assert second.color_idx == second_color and app.selected_clip is second
        assert first.root.is_visible() == visible and not mesh.is_visible()
        assert panel.loop_range() == (10, 29) and panel.current_time() == .5
        assert camera_get(app) == camera

    # The Scene Graph and Inspector toggle the prim directly, even while paused.
    first.root.set_visible(False)
    with patch.object(first, "apply", wraps=first.apply) as apply:
        app.update_and_draw()
        assert first.track_idx == -1 and second.track_idx == 0 and not first.visible
        panel.set_current_time(.6)
        app.update_and_draw()
        assert app.preview_frame(first.visual) is None and app.preview_frame(second.visual) == 18
        apply.assert_not_called()
        first.root.set_visible(True)
        app.update_and_draw()
        apply.assert_called_once()
    assert app.preview_frame(first.visual) == 12 and second.track_idx == 1
    assert not mesh.is_visible() and camera_get(app) == camera
    assert panel.loop_range() == (10, 29)
    panel.set_current_time(.5)
    panel.clear_loop_range()
    mesh.set_visible(True)

    # Placement opens by default for a comparison and can still fold away.
    x, y = widget_position(app, "Placement", "_editor_disclosure")
    for expanded in (False, True):
        click(app, x + 10, y + 10)
        with patch.object(ui, "vector3", wraps=ui.vector3) as offset:
            app.update_and_draw()
        assert offset.called == expanded
    before = first.translation.copy()
    old = second.translation.copy()
    with patch.object(ui, "vector3", return_value=(True, [0, .3, 0])):
        app.update_and_draw()
    np.testing.assert_allclose(first.translation, before)
    np.testing.assert_allclose(second.translation, old + [0, .3, 0], atol=1e-6)
    assert panel.current_time() == .5

    # A failed import must leave both IDs and visuals usable. A successful
    # replacement changes only the visual belonging to the targeted row.
    app._model_input.motion_path = "missing.npz"
    app._try_load("articulation", replace_id=second_id)
    assert app.status_tone == "danger" and app.selected_clip is second
    app._model_input.motion_path = str(first.source)
    app._try_load("articulation", replace_id=second_id)
    new = app.selected_clip
    assert app._selected_motion == second_id and new.label != first.label and new.color_idx == second_color
    assert not app.has_preview(second.visual) and app.has_preview(first.visual)
    np.testing.assert_allclose(new.offset, [0, .3, 0])
    app.release_preview(second.visual)
    assert app.selected_clip is new

    # Add-ons can attach several visual-only clips of the same kind.
    name = "Étude · 歩行 · " * 24 + "Copy.npz"
    extra = app.preview_motion(name, first.motion, first.visual.create_instance)
    assert len(app.clips) == 3 and app.preview_frame(extra) == 10
    extra_id = app._selected_motion
    select_preview(app, first_id)
    select_preview(app, extra_id)
    assert app.selected_clip.label == name and app.selected_clip.visual is extra
    app.release_preview(extra)
    app.release_preview(new.visual)
    assert app.selected_clip is first and app.preview_frame(first.visual) == 10
    check_model_reload(app, first, path)
    panel.set_current_time(0)


def check_model_reload(app, first, path):
    # Keep another instance alive while replacing a model in place.
    model = path.parent / "robot.xml"
    meshes = first.model.parent / "meshes"
    original = first.model.read_text().replace('meshdir="meshes"', f'meshdir="{meshes}"')
    model.write_text(original)
    settings = replace(first.model_import, model_path=str(model), motion_path=str(path))
    app._install_clip("articulation", app._load_articulation, settings)
    old = app.selected_clip
    count = len(old.visual.prims)
    model.write_text("\n".join(line for line in original.splitlines() if 'mesh="pelvis"' not in line))
    app._begin_model_import(replace_id=app._selected_motion)
    app._try_load("articulation", replace_id=app._import_target)
    new = app.selected_clip
    assert new.visual.asset is not old.visual.asset and len(new.visual.prims) == count - 1
    assert app.has_preview(first.visual) and len(first.visual.prims) == count

    # Adding with the same model must also notice edits to the source file.
    model.write_text(original)
    app._begin_model_import(reuse=True)
    app._model_input.motion_path = str(path)
    app._try_load("articulation")
    restored = app.selected_clip
    assert len(restored.visual.prims) == count and restored.visual.asset is not new.visual.asset
    app.release_preview(restored.visual)
    app.release_preview(new.visual)
    assert app.selected_clip is first


def check_hidden_parent(app, clip):
    subjects = app.scene.get_prim_at_path(f"{app._motion_preview_root()}/Subjects")
    panel = app.sequencer
    original_time = panel.current_time()
    track = clip.track_idx
    for toggle in (subjects.set_visible, subjects.set_active):
        toggle(False)
        with patch.object(clip, "apply", wraps=clip.apply) as pose, \
                patch.object(ke.imgui, "_contact_points", wraps=ke.imgui._contact_points) as points:
            panel.set_current_frame(12)
            panel.set_playing(True)
            panel._advance(.1)
            panel.set_playing(False)
            draw_frames(app, 2)
            assert clip.visible and clip.track_idx == track and app.preview_frame(clip.visual) is None
            pose.assert_not_called()
            points.assert_not_called()
            toggle(True)
            draw_frames(app, 2)
            pose.assert_called_once()
            assert points.called and app.preview_frame(clip.visual) == 15
    panel.set_current_time(original_time)


def check_skeletal_instances(app):
    first_id, first = app._selected_motion, app.selected_clip
    first.document.ui("motion.set_contacts", enabled=True)
    first.document.ui("motion.preview_mirror", enabled=True)
    choose_preview(app, "Preview walk")
    second_id, second = app._selected_motion, app.selected_clip
    assert first.label != second.label and len(app.clips) == 3
    assert first.mirror.enabled and first.contacts.enabled
    assert not second.mirror.enabled and not second.contacts.enabled
    assert app.commands.documents["Viewer"] is second.document
    check_hidden_parent(app, first)
    select_preview(app, first_id)
    assert app.mirror is first.mirror and app.contacts is first.contacts
    assert app.commands.documents["Viewer"] is first.document
    first.document.ui("motion.preview_mirror", enabled=False)
    first.document.ui("motion.set_contacts", enabled=False)
    select_preview(app, second_id)
    click_button(app, f"Unload##{second_id}", colored=True)
    assert app.skeletal_clip is first and first.document.session is app.commands
    assert second.document.session is None and app.selected_clip is first


def check_motion_pair(app, directory):
    model = Path(ke.__file__).resolve().parent / "assets/characters/g1/g1_29dof.xml"
    data = ke.asset.MJCFLoader.load(mjcf_path=str(model), order="DFS")
    layout = ke.animation.ArticulationCoordinateLayout.from_data(data=data, free_root=True)
    q = np.zeros((41, layout.nq), dtype=np.float32)
    q[:, 2] = np.linspace(.8, .9, len(q))
    q[:, 3] = 1
    qd = np.zeros((len(q), layout.nv), dtype=np.float32)
    qd[:, 2] = .05
    motion = ke.animation.ArticulationMotion.from_arrays(layout, q, qd, 20, "Lift")
    path = ke.animation.save_articulation_motion_npz(motion, directory / "Lift.npz")

    draw_frames(app, 4)
    x, y = widget_position(app, "Motion with model...", "_action_row")
    click(app, x + 12, y + 10)
    app._model_input.model_path, app._model_input.motion_path = str(model), str(path)
    with patch.object(ke.asset.MJCFLoader, "load", wraps=ke.asset.MJCFLoader.load) as load:
        click_button(app, "Load motion", colored=True)
        load.assert_called_once()
    robot_id, robot = app._selected_motion, app.selected_clip
    q[:, 2] = .8
    q[:, 4] = np.sin(np.linspace(0, .1, len(q)))
    q[:, 3] = np.cos(np.linspace(0, .1, len(q)))
    qd.fill(0)
    motion = ke.animation.ArticulationMotion.from_arrays(layout, q, qd, 30, "Tilt")
    check_model_instances(app, ke.animation.save_articulation_motion_npz(motion, directory / "Tilt.npz"))

    choose_preview(app, "Preview walk")
    walk_id, walk = app._selected_motion, app.selected_clip
    assert walk_id != robot_id and robot.visible and walk.visible
    check_skeletal_instances(app)

    # Both visuals sample the same clock, even with different source frame rates.
    panel = app.sequencer
    panel.set_playing(True)
    panel._advance(.5)
    app._apply_pose()
    panel.set_playing(False)
    assert app.preview_frame(walk.visual) == 15 and app.preview_frame(robot.visual) == 10
    camera = camera_get(app)
    select_preview(app, robot_id)
    assert app._selected_motion == robot_id and robot.visible and walk.visible
    assert panel.current_time() == .5 and camera_get(app) == camera
    panel.set_playing(True)
    for clip_id in (walk_id, robot_id):
        select_preview(app, clip_id)
        assert panel.is_playing() and robot.visible and walk.visible
    panel.set_playing(False)
    panel.set_current_time(.5)
    for visible in (False, True):
        click_motion_action(app, "_motion_asset", walk_id)
        assert walk.visible == visible and robot.visible and app._selected_motion == robot_id
        assert app.preview_frame(robot.visual) == 10
    click_button(app, f"Unload##{robot_id}", colored=True)
    assert app._selected_motion == walk_id and app.preview_frame(walk.visual) == 15
    click_button(app, "Edit Motion", colored=True)
    assert app.active == "Edit" and app.tools["Edit"].frame == 15


def check_hidden_timeline(app, clip):
    source = clip.motion
    motion = ke.animation.SkeletonMotion.from_arrays(
        source.skeleton_tree, np.tile(source.root_translations(), (4, 1)),
        np.tile(source.local_rotations_wxyz(), (4, 1, 1)), source.fps(),
    )
    app._install_clip("skeletal", app._skeleton_clip, Path("Long"), motion, clip.coordinates)
    long_clip = app.selected_clip
    panel = app.sequencer
    panel.set_current_frame(330)
    panel.set_loop_range(300, 350)
    left, top, width, _ = timeline_rect(app)
    draw_frames(app, 3)

    # Zoom away from the playhead. Replacing tracks must not trigger cursor follow.
    x, y = left + width * .62, top + 104
    pointer(app, x, y, 0)
    app.send_pointer_event(x=x, y=y, buttons=0, wheel_y=6)
    draw_frames(app, 3)
    first = panel._view()[0]
    assert first > source.num_frames() and not panel._view()[3]
    long_clip.root.set_visible(False)
    draw_frames(app, 3)
    assert panel._view()[0] == 0 and panel.loop_range() is None
    long_clip.root.set_visible(True)
    draw_frames(app, 3)
    assert panel._view()[0] == first and panel.loop_range() == (300, 350)
    assert panel.current_frame() == 330
    panel.set_current_frame(0)
    draw_frames(app, 3)
    assert panel._view()[0] == 0
    for visible in (False, True):
        long_clip.root.set_visible(visible)
        draw_frames(app, 3)
        assert panel._view()[0] == 0
    panel._set_view(0, True, -1, True)
    panel.set_current_frame(330)
    app.release_preview(long_clip.visual)
    wrapped = 330 % source.num_frames()
    assert panel.current_frame() == wrapped and panel.loop_range() is None
    app._install_clip("skeletal", app._skeleton_clip, Path("Other"), motion, clip.coordinates)
    assert panel.current_frame() == wrapped and panel.loop_range() is None
    app.release_preview(app.selected_clip.visual)


def check_background_replacement(app, directory):
    first_id, first = app._selected_motion, app.selected_clip
    app._install_clip("skeletal", app._walk)
    second_id = app._selected_motion
    imported = ClipImport(directory / "Replacement.bvh", 1.0)

    # Keep the read pending until the user has selected another row.
    def load(*_):
        return (yield task)

    with patch.object(ClipImport, "load", load):
        task = Future()
        job = app._open_skeletal(background=True, imported=imported, replace_id=second_id)
        select_preview(app, first_id)
        assert app.loading.job and not task.cancelled()
        task.set_result(LoadedClip(walking_clip()))
        with patch.object(app, "frame_subjects") as fit:
            finish_load(app)
            fit.assert_not_called()
        assert app.commands.jobs[job]["status"] == "completed", app.loading.error
        assert app.clips[second_id].source == imported.path
        assert app.selected_clip is first and app.commands.documents["Viewer"] is first.document

        select_preview(app, second_id)
        task = Future()
        job = app._open_skeletal(background=True, imported=imported, replace_id=second_id)
        app.release_preview(app.selected_clip.visual)
        finish_load(app)
        assert app.commands.jobs[job]["status"] == "cancelled"
        assert task.cancelled() and second_id not in app.clips


def check_motion_viewer(app, directory):
    draw_frames(app, 4)
    click_button(app, "Preview walk", colored=True)
    assert app.active == "Viewer" and "Edit" not in app.tools
    clip = app.skeletal_clip
    assert clip.motion.motion_name() == "KW Walking"
    assert clip.motion.num_frames() == 211 and clip.motion.fps() == 30
    assert isinstance(clip.visual, ke.visual.ArticulatedSurface)
    for mode in ("Both", "Skeleton", "Mesh"):
        click_button(app, f"{mode}##display", colored=True)
        assert clip.display == mode
        assert all(view.component.visible == (mode != "Skeleton") for view in clip.visual.views)
    # Drag inside the track body. The child must not consume the divider gesture.
    draw_frames(app, 3)
    width = app.sequencer.legend_width()
    frame = app.sequencer.current_frame()
    drag(app, 12 + width, 1004, -46, 0)
    draw_frames(app, 3)
    assert app.sequencer.legend_width() == width - 46
    assert app.sequencer.current_frame() == frame

    for visible in (False, True):
        click_motion_action(app, "_motion_asset", app._selected_motion)
        assert clip.visible == visible
        assert app.playback_controller.has_targets == visible
        if not visible:
            with patch.object(ke.imgui, "_motion_header", wraps=ke.imgui._motion_header) as header:
                app.update_and_draw()
            assert header.call_args.args[:2] == (clip.label, "Hidden")
    click_motion_action(app, "_motion_asset", app._selected_motion)
    assert not app.playback_controller.has_targets
    clip.root.set_visible(True)
    app.update_and_draw()
    assert app.playback_controller.has_targets and clip.track_idx == 0
    check_hidden_timeline(app, clip)
    check_background_replacement(app, directory)
    app.sequencer.set_current_frame(20)
    app.update_and_draw()
    assert app.preview_frame(clip.visual) == 20
    np.testing.assert_allclose(
        [np.asarray(prim.get_world_translation()) for prim in clip.visual.prims],
        app._clip_world_points(clip), atol=1e-5,
    )

    def missing_motion(key):
        return "missing.bvh" if key == "view_motion" else None

    with patch.object(app.dialogs, "selected", side_effect=missing_motion):
        app.update_and_draw()
    assert app.skeletal_clip is clip and app.status_tone == "danger"
    click_button(app, "Edit Motion", colored=True)
    edit = app.tools["Edit"]
    assert edit.frame == 20

    # The picker owns Enter while filtering, without starting playback or editing.
    draw = ui.SearchPicker.draw
    positions = []

    def locate(picker, label, selected):
        positions.append(ke.imgui.cursor_screen_pos())
        return draw(picker, label, selected)

    with patch.object(ui.SearchPicker, "draw", locate):
        app.update_and_draw()
    x, y = positions[0]
    click(app, x + 10, y + 8)
    app.update_and_draw()
    before = camera_get(app)
    press(app, ke.keys.F)
    assert camera_get(app) == before
    app.send_text_input(text="lEfTeLbOw")
    app.update_and_draw()
    press(app, ke.keys.ENTER)
    assert edit.names[edit.joint_idx] == "LeftElbow"
    assert not edit.has_unsaved_edits() and not app.playback_controller.playing
    press(app, ke.keys.F)
    point = edit.stage.points(edit.result.matrices[20, edit.joint_idx, :3, 3])
    np.testing.assert_allclose(camera_get(app)["target"], point, atol=1e-5)
    assert not edit.has_unsaved_edits() and edit.frame == 20
    click_button(app, "Root##mode", colored=True)
    assert edit.joint_idx == 0
    click_button(app, "IK##mode", colored=True)
    assert edit.names[edit.joint_idx] == "LeftElbow"
    edit._seek(edit.last_frame)
    app.update_and_draw()
    click_button(app, "Include frame", colored=True)
    assert edit.range_end == edit.last_frame and not edit.has_unsaved_edits()

    # Apply one pose, move its key and undo just the move before reopening.
    edit._seek(20)
    app.update_and_draw()
    local = np.asarray(edit.handle.get_local_translation())
    edit.handle.set_local_translation(ke.Vec3(*(local + [0.03, 0, 0])))
    app.update_and_draw()
    assert edit.pending is not None
    click_button(app, "Apply", colored=True)
    pose = edit.result.matrices[20].copy()
    assert edit.has_unsaved_edits() and edit.edits.target(20, edit.joint_idx)
    np.testing.assert_allclose(
        [np.asarray(prim.get_world_translation()) for prim in edit.surface.prims],
        edit.stage.points(pose[:, :3, 3]), atol=1e-5,
    )
    edit.command_doc.ui(
        "motion.move_keys", keys=[dict(kind="target", frame=20, joint=edit.joint_idx)], delta_frames=2
    )
    assert edit.edits.target(22, edit.joint_idx)
    click_button(app, "Undo", colored=True)
    project = directory / "walk.kproj"
    with patch.object(ke.imgui, "open_save_dialog"), patch.object(
        ke.imgui, "display_file_dialog",
        side_effect=lambda key: (True, str(project)) if key == "project_save" else (False, None),
    ):
        click_button(app, "Save project", colored=True)
        app.update_and_draw()
    finish_project(app)
    assert project.is_file() and not edit.has_unsaved_edits()
    click_button(app, "Close Editing")
    assert app.active == "Viewer"

    path = save_motion_bvh(directory / "walk.bvh", ke.animation.scale_skeleton_motion(walking_clip(), 100))
    app._opening_motion = "Viewer"
    with patch.object(ke.imgui, "display_file_dialog",
                      side_effect=lambda key: (True, str(path)) if key == "motion" else (False, None)):
        app.update_and_draw()
    finish_load(app)
    assert app.active == "Viewer" and app.skeletal_clip.source == path
    height = app.skeletal_clip.units.height
    assert height > 100 and app.get_camera().get_far_plane() > height
    set_unit(app, "Use cm##fix_unit")
    np.testing.assert_allclose(app.skeletal_clip.units.height, height * 0.01, rtol=1e-5)
    assert app.project.motion is edit.document
    app.open_project(project)
    finish_project(app)
    app.activate("Edit")
    reopened = app.tools["Edit"]
    assert reopened.imported is None
    assert app.project.path == project and reopened.edits == edit.edits
    np.testing.assert_allclose(reopened.result.matrices[20], pose, atol=1e-5)
    assert isinstance(reopened.surface, ke.visual.ArticulatedSurface)


def check_skinned_motion(app, directory):
    from kangengine_editor.animation.motion_units import bind_height

    clip = app.skeletal_clip
    bind = ke.asset.FBXLoader.load_skeleton(str(clip.source), scale=clip.imported.scale, bind_pose=True)
    height = bind_height(bind, ke.UpAxis.Y)
    np.testing.assert_allclose(clip.units.height, height, atol=1e-6)
    set_unit(app, "mm##import_unit")
    np.testing.assert_allclose(app.skeletal_clip.units.height, height * 0.1, rtol=1e-5)
    with patch.object(ui, "property_row", wraps=ui.property_row) as rows:
        app.update_and_draw()
    rows.assert_any_call("Unit", "mm")
    rows.assert_any_call("Axes", "Y up / +Z forward")
    set_unit(app, "cm##import_unit")
    clip = app.skeletal_clip
    np.testing.assert_allclose(clip.units.height, height, rtol=1e-5)
    for name in ("Fill", "Rim"):
        assert app.scene.get_prim_at_path(f"{clip.parent.get_path()}/{name}") is None
    app.sequencer.set_current_frame(24)
    draw_frames(app, 4)
    assert clip.display == "Mesh" and clip.overlay is None

    # Toggle the preview root in the default FHD Scene panel without authoring a scene edit.
    root = app.scene.get_prim_at_path(app._motion_preview_root())
    history = app.scene_edits.doc.history
    revision = history.revision
    for visible in (False, True):
        click(app, 1890, 156)
        assert root.is_visible() == visible and root.is_active()
        assert history.revision == revision and not history.dirty

    # A mode switch must not shift neighboring segments or hide the contacts toggle.
    def display_row():
        return np.array([widget_position(app, f"{label}##display", "_editor_button")
                         for label in ("Mesh", "Skeleton", "Both")])

    segments = display_row()
    np.testing.assert_array_equal(segments[:, 1], segments[0, 1])
    steps = np.diff(segments[:, 0])
    assert steps[0] > 0 and abs(steps[0] - steps[1]) <= 1
    x, y = widget_position(app, "Foot contacts", "checkbox")
    assert y > segments[0, 1]
    click(app, x + 7, y + 7)
    assert app.contacts.enabled
    np.testing.assert_array_equal(display_row(), segments)
    contacts = app.contacts.mask.copy()
    click_button(app, "Mirrored##mirror", colored=True)
    np.testing.assert_array_equal(app.contacts.mask, contacts[:, [1, 0, 3, 2]])
    with patch.object(ke.imgui, "_contact_points", wraps=ke.imgui._contact_points) as overlay:
        app.update_and_draw()
        probes = app.contacts.data.foot_indices
        points = clip.points(clip.displayed.frame(24))[probes] + clip.translation
        np.testing.assert_allclose(overlay.call_args.args[1], points, atol=1e-5)
    assert app.sequencer.current_frame() == 24 and clip.displayed is not clip.motion
    assert app.active == "Viewer" and not app._scene_open_warning()
    click_button(app, "Both##display", colored=True)
    assert clip.overlay is not None and clip.display == "Both"
    click_button(app, "Original##mirror", colored=True)
    assert clip.displayed is clip.motion and app.sequencer.current_frame() == 24
    doc = app.commands.documents["Viewer"]
    path = directory / "capoeira_mirrored.bvh"
    doc.ui("motion.export_mirrored", filename=str(path))
    mirrored = ke.asset.BVHLoader.load_motion(bvh_path=str(path), scale=1, has_armature_joint=False)
    original = clip.motion.global_positions()
    names = clip.motion.node_names()
    order = [names.index(name.replace("Left", "@").replace("Right", "Left").replace("@", "Right"))
             for name in names]
    exported = mirrored.node_names()
    ids = [exported.index(name.replace(":", "_")) for name in names]
    np.testing.assert_allclose(
        mirrored.global_positions()[:, ids], original[:, order] * (-1, 1, 1), atol=5e-5
    )
    click_button(app, "Edit Motion", colored=True)
    edit = app.tools["Edit"]
    assert edit.frame == 24 and edit.display == "Both"
    assert edit.imported == clip.imported and edit.document.skin.scale == 0.01
    np.testing.assert_allclose(edit.units.height, height, atol=1e-6)
    assert edit.contacts.enabled
    foot = edit.names.index("mixamorig:RightFoot")
    edit.select_contact(foot)
    app.update_and_draw()
    toggle = widget_position(app, "Pin contact", "_editor_button")
    save = widget_position(app, "Save project", "_editor_button")
    # At FHD the default timeline gets a third of the screen, with IK actions above the footer.
    assert 140 <= timeline_rect(app)[3] <= 1080 / 4
    _, target_y = widget_position(app, "Add target", "_editor_button")
    _, footer_y = widget_position(app, "Close Editing")
    assert target_y + (save[1] - footer_y) <= footer_y
    click_button(app, "Pin contact", colored=True)
    pin, = edit.edits.targets
    assert pin.pinned and pin.joint == foot and pin.start <= edit.frame < pin.end
    assert widget_position(app, "Unpin contact", "_editor_button") == toggle
    assert widget_position(app, "Save project", "_editor_button") == save
    click_button(app, "Frame contact", colored=True)
    assert not edit.timeline.panel._view()[3] and edit.frame == 24
    assert not edit.timeline.panel.is_playing()
    edit.result.check_export()
    click_button(app, "Unpin contact", colored=True)
    assert not edit.edits.targets
    click_button(app, "Undo", colored=True)
    assert edit.edits.targets == (pin,)
    click_button(app, "Undo", colored=True)
    assert not edit.edits.targets and not edit.has_unsaved_edits()
    edit.command_doc.ui("motion.set_contacts", enabled=False)
    assert edit.surface.assets[0] is clip.visual.assets[0]
    joints = app.scene.get_prim_at_path(f"{edit.stage.path}/Actor/joints")
    click_button(app, "Skeleton##display", colored=True)
    assert joints.is_visible() and not any(v.component.visible for v in edit.surface.views)
    click_button(app, "Mesh##display", colored=True)
    assert not joints.is_visible() and all(v.component.visible for v in edit.surface.views)
    assert not edit.has_unsaved_edits()

    # Verify that the drag deforms the mesh before committing the key.
    frame, hand = edit.frame, edit.names.index("mixamorig:RightHand")
    edit._select_joint(hand, "IK")
    app.update_and_draw()
    before = edit.result.matrices[frame].copy()
    goal = before[hand, :3, 3] * 0.95 + before[0, :3, 3] * 0.05
    with patch.object(edit.surface, "apply_global_matrices",
                      wraps=edit.surface.apply_global_matrices) as apply:
        edit.handle.set_local_translation(ke.Vec3(*goal))
        app.update_and_draw()
        assert edit.pending is not None
        np.testing.assert_allclose(apply.call_args.args[0][hand, :3, 3], goal, atol=1e-3)
        click_button(app, "Both##display", colored=True)
        assert edit.pending is not None and joints.is_visible()
        click_button(app, "Apply", colored=True)
        app.update_and_draw()
        pose = edit.result.matrices[frame].copy()
        np.testing.assert_allclose(apply.call_args.args[0], pose, atol=1e-5)
        click_button(app, "Undo", colored=True)
        app.update_and_draw()
        np.testing.assert_allclose(apply.call_args.args[0], before, atol=1e-5)
        click_button(app, "Redo", colored=True)
        app.update_and_draw()
        np.testing.assert_allclose(apply.call_args.args[0], pose, atol=1e-5)

        # The comparison must swap the skinned pose at the same time without editing.
        revision = edit.document.history.revision
        click_button(app, "A Original##review", colored=True)
        app.update_and_draw()
        assert edit.frame == frame and not edit.handle.component.visible
        np.testing.assert_allclose(apply.call_args.args[0], before, atol=1e-5)
        click_button(app, "Overlay##review", colored=True)
        app.update_and_draw()
        np.testing.assert_allclose(apply.call_args.args[0], pose, atol=1e-5)
        for option in ("Ghosts", "Trajectory"):
            x, y = widget_position(app, option, "checkbox")
            click(app, x + 5, y + 5)
        with patch.object(ke.imgui, "_motion_trace", wraps=ke.imgui._motion_trace) as draw:
            app.update_and_draw()
            original, past, future, path = draw.call_args_list
            np.testing.assert_allclose(original.args[1], edit.stage.points(before[:, :3, 3]))
            for trace, offset in ((past, -edit.review.spacing), (future, edit.review.spacing)):
                expected = edit.result.matrices[frame + offset, :, :3, 3]
                np.testing.assert_allclose(trace.args[1], edit.stage.points(expected))
            np.testing.assert_allclose(path.args[1][path.args[2]], edit.stage.points(goal), atol=1e-3)

        press(app, ke.keys.SPACE)
        assert app.playback_controller.playing and not edit.handle.component.visible
        with patch.object(ke.imgui, "_motion_trace", wraps=ke.imgui._motion_trace) as draw:
            app.update_and_draw()
            draw.assert_not_called()
            x, y = widget_position(app, "Clean playback", "checkbox")
            click(app, x + 5, y + 5)
            app.update_and_draw()
            assert draw.called and app.playback_controller.playing
        click_button(app, "B Edited##review", colored=True)
        press(app, ke.keys.SPACE)
        assert not app.playback_controller.playing and edit.handle.component.visible
        assert edit.document.history.revision == revision and edit.pending is None

    project = directory / "character.npz"
    edit.document.save(project)
    app.close_motion()
    assert app.sequencer.current_frame() == frame and clip.display == "Both"
    app._remove(app._selected_motion)
    reopened = app.open_motion(project)
    assert reopened.surface is not None and reopened.edits == edit.edits
    np.testing.assert_allclose(reopened.result.matrices[frame], pose, atol=1e-5)
    app.close_motion()
    app.open_motion_async(project)
    finish_load(app)
    assert app.tools["Edit"].surface is not None, app.loading.error
    app.close_motion()
    app.open_motion_async(clip.source, still_frames=32)
    finish_load(app)
    direct = app.tools["Edit"]
    assert direct.surface is not None and direct.last_frame == 31
    np.testing.assert_allclose(direct.units.height, height, atol=1e-6)

    # Returning to a suspended skeleton must resume its cancelled skin load.
    app.close_motion()
    app._interactive_start = True
    app.activate("Edit")
    assert app.loading.job and direct.surface is None
    app.activate("Viewer")
    assert not app.loading.job
    app.activate("Edit")
    finish_load(app)
    assert direct.surface is not None, app.loading.error


def check_joint_rotation(app):
    edit = app.tools["Edit"]
    edit._seek(20)
    draw_frames(app, 4)
    # Hover the head while the right hand owns the Inspector and gizmo.
    with patch.object(edit, "hover_label", wraps=edit.hover_label) as describe:
        pointer(app, 1010, 254, 0)
        deadline = time.monotonic() + 2
        while not describe.called and time.monotonic() < deadline:
            app.update_and_draw()
        assert describe.called
        assert edit.names[describe.call_args.args[0].instance_index] == "Head"
        assert edit.names[edit.joint_idx] == "RightHand"
        assert app.get_selection().prim == edit.handle.prim

    press(app, ke.keys.ESCAPE)
    assert app.keyboard_input_captured and app.get_selection().prim == edit.handle.prim
    press(app, ke.keys.ESCAPE)
    click_button(app, "FK##mode", colored=True)
    joint = edit.joint_idx
    parent = edit.parents[joint]
    assert edit.mode == "FK" and parent >= 0

    def inspector_rotation():
        with patch.object(ui, "rotation", wraps=ui.rotation) as draw:
            app.update_and_draw()
        values = {call.args[0]: call.args[1] for call in draw.call_args_list}
        return np.asarray(values["Local rotation (degrees)"])

    # Rotate 90 degrees around parent-local Z using a world-aligned handle.
    original = inspector_rotation()
    matrix = edit.result.matrices[edit.frame, joint].copy()
    matrix[:3, :3] = edit.result.matrices[edit.frame, parent, :3, :3] @ [
        [0, -1, 0], [1, 0, 0], [0, 0, 1]
    ]
    expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
    for action in ("Cancel", "Apply"):
        edit.handle.set_local_matrix(matrix.T.copy())
        app.update_and_draw()
        assert edit.pending is not None
        np.testing.assert_allclose(abs(inspector_rotation() @ expected), 1, atol=1e-6)
        if action == "Cancel":
            before = edit.edits
            press(app, ke.keys.SPACE)
            assert not app.playback_controller.playing
            # Scene path filter at FHD
            click(app, 1630, 88)
            app.send_text_input(text="abc")
            app.update_and_draw()
            assert app.keyboard_input_captured
            for key in (ke.keys.SPACE, ke.keys.BACKSPACE, ke.keys.ENTER):
                press(app, key)
                assert edit.pending is not None and edit.edits is before
        else:
            with patch.object(edit, "_commit", side_effect=ValueError("invalid pose")):
                click_button(app, action, colored=True)
            assert edit.pending is not None and "Apply failed" in edit.status
        click_button(app, action, colored=True)
        assert edit.pending is None
        if action == "Cancel":
            assert edit.edits is before and "canceled" in edit.status
        saved = original if action == "Cancel" else expected
        np.testing.assert_allclose(abs(inspector_rotation() @ saved), 1, atol=1e-6)


def run_session(args, check, *params, width=1000, height=850):
    app = Editor(parse_args(args))
    try:
        app.initialize(
            width=width,
            height=height,
            up_axis=ke.UpAxis.Y if app.args.y_up else ke.UpAxis.Z,
            headless=True,
            graphics_backend_type=ke.render.BackendType.WEBGPU,
        )
        app.setup()
        check(app, *params)
    finally:
        app.close()


def timeline_rect(app):
    rects = []

    def measure():
        rects.append((*ke.imgui.cursor_screen_pos(), *ke.imgui.content_region_avail()))

    with patch.object(app, "_draw_timeline", measure):
        draw_frames(app, 3)
    return rects[-1]


def customize_layout(app, rects):
    draw_frames(app, 3)
    open_and_move(app, "Timeline", 187)
    before = timeline_rect(app)
    drag(app, 638, 439, 62, 51)
    app._panel_layout.set_panel_open("Inspector", False)
    rects["Layout"] = timeline_rect(app)
    assert rects["Layout"][2] > before[2]
    switch(app, "Animation")
    before = timeline_rect(app)
    # Resize both splits, including a sidebar narrower than the default minimum.
    drag(app, 460, 569, 0, -50)
    drag(app, 719, 200, 60, 0)
    rects["Animation"] = timeline_rect(app)
    assert rects["Animation"][2] > before[2]
    assert rects["Animation"][3] > before[3]
    layout = app._panel_layout
    layout.set_panel_open("Camera View", True)
    draw_frames(app, 3)
    assert layout.is_panel_open("Camera View")
    layout.set_panel_open("Camera View", False)
    assert timeline_rect(app) == rects["Animation"]
    for mode in (ke.UILayoutMode.VIEWER, ke.UILayoutMode.OVERLAY, ke.UILayoutMode.EDITOR):
        app.set_ui_layout_mode(mode)
        draw_frames(app, 3)
        assert app.get_ui_layout_mode() == mode
    assert timeline_rect(app) == rects["Animation"]


def check_layout_restore(app, rects, reset):
    layout = app._panel_layout
    if reset:
        assert timeline_rect(app) == rects["Layout"]
        assert not layout.is_panel_open("Inspector")
        click(app, 205, 10)
        click(app, 240, tool_row(app, "Reset Dock Layout"))
    draw_frames(app, 3)
    assert not layout.is_panel_open("Timeline") and layout.is_panel_open("Inspector")
    switch(app, "Animation")
    assert timeline_rect(app) == rects["Animation"]


def animation_tab_placement(layout, name):
    # The shorter KE title bar changes panel height, but not the saved width or tab order.
    section = layout.split(f"[Window][{name}##Animation]\n", 1)[1].split("\n\n", 1)[0]
    fields = dict(line.split("=", 1) for line in section.splitlines())
    return fields["Size"].split(",", 1)[0], fields["DockId"]


def check_ke_dock_restore(app, reset):
    draw_frames(app, 5)
    if reset:
        # Switching themes keeps the taller saved timeline until an explicit reset.
        assert timeline_rect(app)[3] > app.get_height() / 4
        open_editor_menu(app, "View")
        # Reset Dock Layout, with built-in tools only.
        click(app, 237, 522)
        draw_frames(app, 5)
    assert 140 <= timeline_rect(app)[3] <= app.get_height() / 4
    # Closing View and reopening the editor must both leave Scene Graph in front.
    click(app, 1630, 88)
    app.send_text_input(text="Resources")
    app.update_and_draw()
    assert app.keyboard_input_captured


def check_renderer_debug(app):
    # In the 1000 x 850 layout, direction and color inputs wrap above the intensity slider.
    draw_frames(app, 5)
    click(app, 871, 392)
    draw_frames(app, 3)
    speed = app.get_camera_move_speed()
    drag(app, 904, 549, 35, 0)
    assert app.get_camera_move_speed() > speed
    click(app, 954, 763)
    sun = app.scene.get_prim_at_path("/lights/default_directional")
    assert sun.get_directional_light().intensity > 6


def check_app_panels():
    # Compare the same selection at 14 px in both standalone modes and the Layout workspace.
    def sidebar(app):
        return capture(app)[:, -328:]

    def select_ball(app):
        ball = app.scene.add_mesh(
            "/Ball", ke.geometry.create_sphere_data(0.2, 12, 8), app.create_standard_materials().common
        ).prim
        ball.set_local_translation([0, 0, 1])
        app.select_prim(ball)
        draw_frames(app, 6)
        return ball

    def compare(app, reference):
        select_ball(app)
        panels = sidebar(app)
        # Scene Graph / Profiler, then Inspector / Renderer Debug and the object header.
        np.testing.assert_array_equal(panels[34:106], reference[34:106])
        np.testing.assert_array_equal(panels[474:502], reference[474:502])
        np.testing.assert_array_equal(panels[505:561, :180], reference[505:561, :180])

    with isolated_preferences(), session(width=1920, height=1080) as app:
        ball = select_ball(app)
        reference = sidebar(app).copy()
        app.set_ui_layout_mode(ke.UILayoutMode.VIEWER)
        draw_frames(app, 5)
        np.testing.assert_array_equal(sidebar(app)[34:], reference[34:])

        # World coordinates are read-only. Visibility is still independently editable.
        drag(app, 1716, 612, 40, 0)
        np.testing.assert_array_equal(ball.get_local_translation(), [0, 0, 1])
        for visible in (False, True):
            click(app, 1884, 784)
            assert ball.is_visible() == visible and ball.is_active()

        # Each disclosure must reveal its own content, then restore the original row spacing.
        for row, label in enumerate(("Appearance", "Mesh", "Material", "Object", "Selection", "Attributes")):
            y = 854 + row * 36
            click(app, 1620, y)
            pointer(app, 640, 360, 0)
            draw_frames(app, 3)
            assert np.any(sidebar(app)[y + 18:] != reference[y + 18:]), label
            click(app, 1620, y)
            pointer(app, 640, 360, 0)
            draw_frames(app, 3)
            np.testing.assert_array_equal(sidebar(app)[838:], reference[838:], err_msg=label)

    with isolated_preferences():
        run_session(["--workspace", "Layout"], compare, reference, width=1920, height=1080)


def check_dock_buttons(app):
    draw_frames(app, 5)
    layout = app._panel_layout
    layout.set_panel_open("Renderer Debug", False)
    panels = ((1821, "Motion Tools"), (1857, "Timeline"), (1893, "Scene"))
    for x, name in panels:
        assert layout.is_panel_open(name)
        click(app, x, 18)
        assert not layout.is_panel_open(name)
    assert layout.is_panel_open("Viewport")
    assert not layout.is_panel_open("Inspector")
    assert not layout.is_panel_open("Performance")
    for x, name in reversed(panels):
        click(app, x, 18)
        assert layout.is_panel_open(name)
    assert layout.is_panel_open("Inspector")
    assert layout.is_panel_open("Performance")
    assert not layout.is_panel_open("Renderer Debug")


def check_ui_assets():
    # An incremental Python build must pick up UI changes even without a module relink.
    source = Path(__file__).resolve().parents[5] / "assets"
    bundled = Path(ke.__file__).resolve().parent / "assets"

    def files(root):
        return {path.relative_to(root) for path in root.rglob("*") if path.is_file() and not path.name.startswith(".")}

    for folder in ("shaders", "fonts", "branding"):
        expected = files(source / folder)
        actual = files(bundled / folder)
        assert actual == expected, (folder, actual ^ expected)
        for path in expected:
            relative = Path(folder) / path
            assert filecmp.cmp(source / relative, bundled / relative, shallow=False), relative


def main():
    check_ui_assets()
    check_app_panels()
    with isolated_preferences():
        run_session(["--workspace", "Animation"], check_dock_buttons, width=1920, height=1080)
    with isolated_preferences():
        run_session(["--workspace", "Animation"], check_renderer_debug)
    with isolated_preferences() as directory:
        start = ["--workspace", "Animation"]
        run_session(start, check_scaled_tools, 14, width=640, height=480)
        path = preferences_path(directory)
        path.write_text("theme: 3\nfont_size: 18\nui_scale: 125\n")
        run_session(start, check_scaled_tools, 22.5)

    with isolated_preferences() as directory:
        run_session(["--workspace", "Animation"], check_loading, directory, width=1920, height=1080)

    if default_fbx_file().is_file():
        with isolated_preferences() as directory:
            run_session(["--motion", str(default_fbx_file())], check_skinned_motion,
                        directory, width=1920, height=1080)
        with isolated_preferences() as directory:
            pair = Path(ke.__file__).resolve().parent / "assets/retarget/angle/pairs/mixamo_to_kw5_angle_retarget.json"
            run_session(["--retarget", "angle", "--motion", str(default_fbx_file()), "--config", str(pair)],
                        check_angle_bind_pose, directory, width=1920, height=1080)
        with isolated_preferences(theme=3, font_size=14):
            run_session(["--retarget", "angle", "--motion", str(default_fbx_file()), "--config", str(pair)],
                        check_result_review, width=1440, height=900)
        with isolated_preferences():
            kw5 = Path(ke.__file__).resolve().parent / "assets/characters/kw/kw5.xml"
            run_session(["--retarget", "angle", "--motion", str(default_fbx_file()), "--model", str(kw5)],
                        check_angle_auto_map, pair, width=1920, height=1080)

    with isolated_preferences() as directory:
        run_session(["--workspace", "Animation"], check_motion_viewer, directory, width=1920, height=1080)

    with isolated_preferences() as directory:
        run_session(["--workspace", "Animation"], check_motion_pair, directory)

    with isolated_preferences() as directory:
        run_session(["--workspace", "Layout"], check_scene_gestures, directory, width=1920, height=1080)

    with isolated_preferences() as directory:
        run_session(["--workspace", "Layout"], check_scene_commands, directory, width=1920, height=1080)

    with isolated_preferences() as directory:
        run_session(["--edit"], check_project_archive, directory)

    with isolated_preferences() as directory:
        # The hover test targets the original sample's head at a fixed pixel.
        path = directory / "legacy.npz"
        MotionDocument(walking_clip()).save(path)
        run_session(["--edit", str(path)], check_joint_rotation, width=1920, height=1080)

    with isolated_preferences(font_size=14) as directory, patch.object(registry, "ADDON_DIR", directory):
        (directory / "example.py").write_text(
            'def register(editor):\n'
            '    editor.register_panel("Example", lambda app: app.draw_example("addon"))\n'
            '    editor.register_panel("Top", lambda app: app.draw_side("top"))\n'
            '    editor.register_panel("Bottom", lambda app: app.draw_side("bottom"))\n'
            '    editor.register_workspace("Pair", left=("Motion Tools",), preview=("Example",),\n'
            '                              right=("Top",), inspector=("Bottom",))\n'
        )
        # Keep both comparison panels tall enough to avoid a scrollbar changing one field grid.
        run_session(["--workspace", "Pair", "--enable-addon", "example"], check_theme, directory, height=1080)

    with isolated_preferences() as directory, patch.object(registry, "entry_points", return_value=[]):
        run_session(["--workspace", "Retarget"], check_retarget, directory, width=1920, height=1080)
        clip = str(directory / "Walk.bvh")
        run_session(["--retarget", "angle", "--motion", clip, "--model", clip],
                    check_retarget_y_up, width=1920, height=1080)
        robot = Path(ke.__file__).resolve().parent / "assets/characters/kw/kw5.xml"
        run_session(["--retarget", "angle", "--motion", clip, "--model", str(robot)],
                    check_retarget_mjcf, directory, width=1920, height=1080)

    with isolated_preferences(theme=3, font_size=14) as directory:
        clip = str(save_motion_bvh(directory / "Walk.bvh", walking_clip()))
        run_session(["--retarget", "angle", "--motion", clip, "--model", clip],
                    check_compact_retarget, width=640, height=480)
        run_session(["--workspace", "Rendering"], check_compact_rendering, directory, width=640, height=480)

    with isolated_preferences(font_size=14, theme=0) as directory, patch.object(registry, "entry_points", return_value=[]):
        rects = {}
        start = ["--workspace", "Layout"]
        run_session(start, customize_layout, rects)
        assert preferences_path(directory).with_name("layout.ini").is_file()
        run_session(start, check_layout_restore, rects, True)
        run_session(start, check_layout_restore, rects, False)

    with isolated_preferences(font_size=14, theme=0) as directory, patch.object(registry, "entry_points", return_value=[]):
        start = ["--workspace", "Animation"]
        run_session(start, draw_frames, 5, width=1920, height=1080)
        layout_path = preferences_path(directory).with_name("layout.ini")
        # Recreate the original window captions while keeping the generated dock tree.
        captions = (("Scene", "Scene Graph"), ("Performance", "Profiler"))
        original = layout_path.read_text()
        for old, new in captions:
            original = original.replace(f"[Window][{new}##Animation]", f"[Window][{old}##Animation]")
        layout_path.write_text(original)
        preferences_path(directory).write_text("theme: 3\nfont_size: 14\n")
        run_session(start, draw_frames, 5, width=1920, height=1080)
        restored = layout_path.read_text()
        for old, new in captions:
            assert animation_tab_placement(restored, new) == animation_tab_placement(original, old)

        for reset in (True, False):
            run_session(start, check_ke_dock_restore, reset, width=1920, height=1080)

    with isolated_preferences(font_size=14, theme=0) as directory, patch.object(registry, "ADDON_DIR", directory):
        run_session([], check_welcome)
        run_session(["--studio"], check_studio)
        run_session([], check_workspaces, directory)
        root = directory / "local_demo"
        root.mkdir()
        (root / "addon.py").write_text('def register(editor): editor.register_workspace("Local")\n')
        run_session(["--workspace", "Layout"], check_folder, root)
        run_session(["--workspace", "Local"], check_unregister, root)
        imported = directory / "training.loaded"
        (directory / "training.py").write_text(
            'from pathlib import Path\n'
            'from kangengine_editor import EditorTool\n'
            'Path(__file__).with_suffix(".loaded").touch()\n'
            'def draw(app):\n'
            '    app.monitor_frame = app.timeline_frame()\n'
            '    app.monitor_calls = getattr(app, "monitor_calls", 0) + 1\n'
            'def fail(app):\n'
            '    from kangengine_editor import ui\n'
            '    ui.heading("Failure")\n'
            '    ui.button("Stop", "danger")\n'
            '    app.fail_calls = getattr(app, "fail_calls", 0) + 1\n'
            '    raise ValueError("draw failed")\n'
            'def on_scene_replaced(app):\n'
            '    app.events.append("scene")\n'
            'def on_close(app):\n'
            '    app.events.append("close")\n'
            'def register(editor):\n'
            '    editor.register_tool("Background", EditorTool)\n'
            '    editor.register_tool("Foreground", EditorTool)\n'
            '    editor.register_command("Foreground", "training.set_score", lambda state, value: value,\n'
            '                            label="Set score", schema={"value": "int"}, remote=True)\n'
            '    editor.register_panel("Training Monitor", draw)\n'
            '    editor.register_panel("Failure", fail)\n'
            '    editor.register_workspace("Training", left=("Training Monitor",), bottom="Timeline")\n'
        )
        run_session([], check_enable, directory)
        assert not imported.exists()
        (directory / "zbad.py").write_text(
            'def register(editor):\n'
            '    editor.register_panel("Partial", print)\n'
            '    editor.register_panel("Camera View", print)\n'
        )
        events = []
        run_session(
            ["--edit", str(directory / "test.bvh"), "--workspace", "Training",
             "--enable-addon", "zbad"],
            check_addon, directory, events,
        )
        assert events == ["scene", "close"]
        assert imported.exists()
        imported.unlink()
        (directory / "tabs.py").write_text(
            'def register(editor):\n'
            '    for i in range(6):\n'
            '        editor.register_workspace(f"Experiment workspace {i}")\n'
        )
        run_session(["--enable-addon", "tabs"], check_overflow, width=640)
        assert not imported.exists()
        run_session(["--enable-addon", "training", "--workspace", "Training"], check_reenabled)
    print("PASS: shared editor workspaces, add-ons, motion playback and physics restore")


if __name__ == "__main__":
    main()
