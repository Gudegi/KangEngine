"""Exercise the integrated File menu, save boundaries and project transitions."""

from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import kangengine as ke
from editor_workspace_smoke import drag, finish_project, open_editor_menu, run_session
from remote_ui_smoke import click, isolated_preferences, press, widget_position
from kangengine_editor.project_io import read_project
from kangengine_editor.workspaces.simulation import start_sample


def menu(app, item):
    open_editor_menu(app, "File")
    x, y = widget_position(app, item, "_menu_item")
    click(app, x + 16, y + 7)


def shortcut(app, modifier, *, shift=False):
    app.send_key_event(key=modifier, down=True)
    if shift:
        app.send_key_event(key=ke.keys.LEFT_SHIFT, down=True)
    app.update_and_draw()
    press(app, ord("S"))
    if shift:
        app.send_key_event(key=ke.keys.LEFT_SHIFT, down=False)
    app.send_key_event(key=modifier, down=False)
    app.update_and_draw()


def check_files(app, directory):
    project = directory / "layout.kproj"
    for _ in range(4):
        app.update_and_draw()
    with np.testing.assert_raises_regex(ValueError, "kproj"):
        app.save_project()
    with np.testing.assert_raises_regex(ValueError, "kproj"):
        app.save_project(directory / "bad.npz")

    with (
        patch.object(ke.imgui, "open_save_dialog") as picker,
        patch.object(ke.imgui, "display_file_dialog", return_value=(True, "")),
    ):
        menu(app, "Save Project")
        picker.assert_called_once()
        assert not app.files.dialog and app.project.path is None
        modifiers = [ke.keys.LEFT_CONTROL]
        if sys.platform == "darwin":
            modifiers.append(ke.keys.LEFT_SUPER)
        for modifier in modifiers:
            for shift in (False, True):
                picker.reset_mock()
                shortcut(app, modifier, shift=shift)
                picker.assert_called_once()
                assert not app.files.dialog and not app.files.job

    # Save from Layout after closing the motion preview. The command history survives.
    app.scene.define_prim("/Box", ke.scene.PrimType.XFORM)
    edit = app.open_motion()
    edit.command_doc.ui("motion.set_solver", lock_root=False)
    with patch.object(
        app, "create_standard_materials", side_effect=RuntimeError("GPU")
    ):
        with np.testing.assert_raises_regex(RuntimeError, "GPU"):
            app.open_motion()
    assert app.active == "Edit" and app.tools["Edit"] is edit
    assert (
        edit.command_doc.session is app.commands and app.project.motion is edit.document
    )
    assert app.playback_controller.get_targets() == [edit.timeline]
    app.close_motion()
    assert app.project.motion_dirty and "Edit" not in app.commands.documents
    doc = app.scene_edits.doc
    doc.ui("scene.set_state", path="/Box", visible=False)
    with (
        patch.object(ke.imgui, "open_save_dialog"),
        patch.object(
            ke.imgui, "display_file_dialog", return_value=(True, str(project))
        ),
    ):
        menu(app, "Save Project As...")
    finish_project(app)
    assert app.project.path == project and not app.project.dirty
    app.activate("Edit")
    assert edit.document.history.past and edit.command_doc.session is app.commands
    app.activate("Viewer")

    # Save A, edit B before replacement and return to A independently in both histories.
    doc.ui("scene.set_state", path="/Box", visible=True)
    edit.command_doc.ui("motion.set_solver", lock_root=True)
    captured = edit.edits
    job = app.save_project()
    app.update_and_draw()
    with np.testing.assert_raises_regex(RuntimeError, "file operation"):
        app.save_project()
    with np.testing.assert_raises_regex(RuntimeError, "file operation"):
        app.open_project(project)
    doc.ui("scene.set_state", path="/Box", visible=False)
    edit.command_doc.ui("motion.set_solver", lock_root=False)
    finish_project(app)
    assert app.commands.jobs[job]["status"] == "completed"
    assert app.project.dirty and doc.history.dirty and edit.has_unsaved_edits()
    doc.ui("history.undo")
    edit.command_doc.ui("history.undo")
    assert not app.project.dirty and edit.edits == captured

    data = project.read_bytes()
    app.save_project()
    app.update_and_draw()
    assert app._editor_action("cancel", "")
    assert project.read_bytes() == data
    assert doc.history.future and edit.document.history.future
    doc.ui("history.redo")
    with patch.object(Path, "replace", side_effect=OSError("blocked")):
        job = app.save_project()
        with patch.object(ke.imgui, "_project_prompt", return_value="Cancel"):
            while app.files.job:
                app.update_and_draw()
    assert app.commands.jobs[job]["status"] == "failed" and app.project.dirty
    assert project.read_bytes() == data and app.project.path == project
    with np.testing.assert_raises_regex(RuntimeError, "Unsaved"):
        app.open_project(project)

    # An export never consumes a project save or overwrites its destination.
    snapshot = directory / "copy.kscene"
    with (
        patch.object(ke.imgui, "open_save_dialog"),
        patch.object(
            ke.imgui, "display_file_dialog", return_value=(True, str(snapshot))
        ),
        patch.object(app, "_remember_editor_file") as remember,
    ):
        menu(app, "Export Scene...")
        remember.assert_not_called()
    assert snapshot.exists() and app.project.path == project and app.project.dirty
    assert not app._scene_path and project.read_bytes() == data
    menu(app, "New Project")
    assert app.files.intent
    press(app, ke.keys.ESCAPE)
    assert app.project.dirty and not app.files.intent
    with (
        patch.object(ke.imgui, "_project_prompt", return_value="Discard"),
        patch.object(app, "_show_grid", wraps=app._show_grid) as show_grid,
    ):
        menu(app, "New Project")
        app.update_and_draw()
        finish_project(app)
        show_grid.assert_called_once()
    assert (
        app.project.path is None
        and app.project.motion is None
        and not app.project.dirty
    )
    assert app.scene.get_prim_at_path("/Box") is None

    # Dispatch a recent project only once and install it outside the frame guard.
    app._welcome = True
    with patch.object(
        app, "_editor_welcome", return_value=("recent", str(project))
    ) as welcome:
        app.update_and_draw()
        app.update_and_draw()
        finish_project(app)
        welcome.assert_called_once()
    assert app.scene.get_prim_at_path("/Box").is_visible()
    assert app.project.path == project and app.project.motion.edits == captured
    assert app.tools["Edit"].stage is None
    app.activate("Edit")
    app.close_motion()
    app.remove_motion()
    assert app.project.motion_dirty and app.project.motion is None
    app.files.request("open", snapshot)
    with patch.object(ke.imgui, "_project_prompt", return_value="Save"):
        app.update_and_draw()
        finish_project(app)
        app.update_and_draw()
        finish_project(app)
    assert not app.project.path and not app.project.motion and not app.project.dirty
    assert not app.scene.get_prim_at_path("/Box").is_visible()
    with project.open("rb") as stream:
        assert read_project(stream).motion_metadata is None

    # A structural change during a save survives completion. A stale Open is rejected.
    app.save_project(directory / "copy.kproj")
    app.scene.define_prim("/Added", ke.scene.PrimType.XFORM)
    finish_project(app)
    assert app.project.dirty
    app.save_project()
    finish_project(app)
    current = app.project
    job = app.open_project(project)
    app.update_and_draw()
    app.scene.define_prim("/Newer", ke.scene.PrimType.XFORM)
    with patch.object(ke.imgui, "_project_prompt", return_value="Cancel"):
        while app.files.job:
            app.update_and_draw()
    assert app.commands.jobs[job]["status"] == "failed" and current is app.project
    assert app.scene.get_prim_at_path("/Newer") is not None
    assert app.project.dirty
    app.files.request("exit")
    with patch.object(ke.imgui, "_project_prompt", return_value="Cancel"):
        app.update_and_draw()
    assert not app.should_close() and app.project.dirty


def check_rigid_scale(app, directory):
    start_sample(app)
    app.save_project(directory / ("강체_실험_" + "long-project-name-" * 6 + ".kproj"))
    finish_project(app)
    doc = app.scene_edits.doc
    revision = doc.history.revision
    ball = app.scene.get_prim_at_path("/Ball")
    before = np.asarray(ball.compute_local_matrix()).copy()
    rejected = app.execute(
        doc.id,
        "scene.set_local_transform",
        {
            "path": "/Ball",
            "translation": [4, 0, 0],
            "scale": [2, 1, 1],
        },
    )
    assert rejected["code"] == "UNSUPPORTED", rejected
    app.set_interaction_mode(ke.InteractionMode.EDIT)
    app.set_gizmo_operation(ke.GizmoOperation.SCALE)
    app.update_and_draw()
    assert app.get_gizmo_operation() == ke.GizmoOperation.TRANSLATE_ROTATE
    # Inspector Scale X, above the rigid body section.
    drag(app, 1065, 579, 45, 0)
    np.testing.assert_array_equal(ball.compute_local_matrix(), before)
    assert doc.history.revision == revision and not app.project.dirty
    # Step
    click(app, 625, 30)
    app.update_and_draw()
    assert app._physics_preview_active and ball.get_world_translation().z < before[2, 3]
    # Stop
    click(app, 708, 30)
    assert not app._physics_preview_active
    app.save_project()
    finish_project(app)
    body = ball.get_rigid_body_component()
    assert app._editor_action("velocity", "/Ball")
    body.set_initial_velocity([0.2, 0, 0], [0, 0, 0])
    assert app._editor_action("velocity", "/Ball")
    body.set_initial_velocity([0.45, 0, 0], [0, 1, 0])
    app.scene_edits.finish()
    assert app.project.dirty
    doc.ui("history.undo")
    assert body.linear_velocity.x == body.angular_velocity.y == 0
    assert not app.project.dirty
    doc.ui("history.redo")
    assert np.isclose(body.linear_velocity.x, 0.45) and body.angular_velocity.y == 1
    doc.ui("history.undo")
    app.scene.define_prim("/NewCamera", ke.scene.PrimType.CAMERA).add_camera_component()
    app.update_and_draw()
    assert not doc.history.future


def check_pending_pose(app, directory):
    edit = app.open_motion()
    app.save_project(directory / "pose.kproj")
    finish_project(app)
    original = np.asarray(edit.handle.get_local_translation())
    edit.handle.set_local_translation(ke.Vec3(*(original + [0.03, 0, 0])))
    app.update_and_draw()
    assert edit.pending is not None
    app._panel_layout.select_workspace("Layout")
    with patch.object(ke.imgui, "_project_prompt", return_value="Review in Animation"):
        shortcut(app, ke.keys.LEFT_CONTROL)
    assert edit.pending is not None and app._panel_layout.workspace == "Animation"
    assert not edit.edits.targets
    with patch.object(ke.imgui, "_project_prompt", return_value="Apply and Save"):
        shortcut(app, ke.keys.LEFT_CONTROL)
    finish_project(app)
    assert edit.pending is None and edit.edits.targets and not app.project.dirty


def check_native_components(app, directory):
    material = app.create_pbr_material()
    obj = app.scene.add_mesh("/Cube", ke.geometry.create_cube_data(1), material)
    camera = app.scene.define_prim(
        "/Camera", ke.scene.PrimType.CAMERA
    ).add_camera_component()
    sun = app.scene.define_prim("/Sun", ke.scene.PrimType.LIGHT)
    sun.set_directional_light(ke.scene.DirectionalLight())
    path = directory / "components.kproj"
    app.save_project(path)
    finish_project(app)
    for change in (
        lambda: camera.set_perspective(39, 0.1, 90),
        lambda: setattr(material, "metallic", 0.42),
        lambda: obj.prim.set_visible(False),
        lambda: obj.prim.set_active(False),
        lambda: obj.set_casts_shadow(False),
        lambda: app.remove_prim("/Sun"),
    ):
        assert not app.project.dirty
        change()
        app.update_and_draw()
        assert app.project.dirty, change
        app.save_project()
        finish_project(app)
    app.open_project(path)
    finish_project(app)
    cube = app.scene.get_prim_at_path("/Cube")
    assert not cube.is_visible() and not cube.is_active()
    assert app.scene.get_prim_at_path("/Sun") is None
    assert np.isclose(cube.get_material().metallic, 0.42)


def check_external_edits(app, directory):
    first = app.scene.define_prim("/First", ke.scene.PrimType.XFORM)
    other = app.scene.define_prim("/Other", ke.scene.PrimType.XFORM)
    doc = app.scene_edits.doc
    doc.ui("scene.set_state", path="/First", visible=False)
    doc.ui("history.undo")

    # A native change between frames invalidates redo before revision checks.
    revision = doc.history.revision
    other.set_visible(False)
    result = app.execute(doc.id, "history.redo", expected_revision=revision)
    assert result["code"] == "REVISION_CONFLICT"
    assert first.is_visible() and not doc.history.future

    # Save the native value, then author the same command again.
    doc.ui("scene.set_state", path="/Other", visible=True)
    doc.ui("scene.set_state", path="/First", visible=False)
    first.set_visible(True)
    app.save_project(directory / "native.kproj")
    finish_project(app)
    assert not app.project.dirty
    doc.ui("scene.set_state", path="/First", visible=False)
    assert not first.is_visible() and app.project.dirty
    doc.ui("history.undo")
    assert first.is_visible() and not app.project.dirty
    doc.ui("history.undo")
    assert not other.is_visible() and app.project.dirty


def check_startup_error(app, directory):
    path = directory / "scene.KSCENE"
    path.write_text(
        "version: 1\nupAxis: Z\nmetersPerUnit: 1\nscene: {Added: {type: Xform}}\n"
    )
    app.args.edit = "invalid.ext"
    job_id = app.files.open(path, startup=True)
    deadline = time.monotonic() + 10
    while app.files.job:
        assert time.monotonic() < deadline
        app.update_and_draw()
    assert app.commands.jobs[job_id]["status"] == "completed"
    assert app.scene.get_prim_at_path("/Added") is not None
    assert "Could not start tool" in app.files.error


def check_startup(app, path):
    assert app.project.path == path and not app.project.dirty
    assert app.scene.get_prim_at_path("/Added") is not None
    assert not app._scene_path


if __name__ == "__main__":
    with isolated_preferences() as directory:
        run_session(["--workspace", "Layout"], check_files, directory, width=1280)
        path = directory / "copy.kproj"
        run_session([str(path)], check_startup, path)
        run_session([], check_native_components, directory)
        run_session([], check_external_edits, directory)
        run_session([], check_startup_error, directory)
        run_session([], check_rigid_scale, directory, width=1280, height=800)
        run_session([], check_pending_pose, directory)
    print("PASS: integrated project file commands and pending saves")
