"""Exercise scale handles, sheared local transforms and zero-scale recovery."""

import numpy as np

import kangengine as ke
from editor_workspace_smoke import (
    check_gizmo_drag, drag, drag_inspector_scale, draw_frames, finish_project, run_session,
    save_and_reopen, select_gizmo,
)
from remote_ui_smoke import click, isolated_preferences, pointer, press


def check_scale(app, directory):
    parent = app.scene.define_prim("/Group", ke.scene.PrimType.XFORM)
    parent.set_local_translation([1, 0, 0])
    parent.set_local_rotation_axis_angle([0, 0, 1], 0.7)
    parent.set_local_scale([2, 1, 1])
    ball = app.scene.add_mesh(
        "/Ball", ke.geometry.create_sphere_data(0.2, 12, 8), app.create_standard_materials().common
    ).prim
    ball.set_local_translation([0, 0, 1])
    select_gizmo(app, ball, ke.GizmoOperation.SCALE)
    draw_frames(app, 8)
    app.scene_edits.reparent("/Ball", "/Group")
    doc = app.scene_edits.doc
    original = np.asarray(ball.compute_world_matrix()).copy()

    # World is a read-only inspection mode. Switching back restores local editing.
    draw_frames(app, 3)
    click(app, 1884, 530)
    drag_inspector_scale(app, 0, 50)
    np.testing.assert_array_equal(ball.compute_world_matrix(), original)
    click(app, 1832, 530)

    # Layout at 1920 x 1080. Hit both the scale dots and the axis segments.
    for eye, x, y, dx, dy, axes in (
        ([0, -4, 1], 875, 557, 30, 0, [0]),
        ([0, -4, 1], 795, 477, 0, -30, [2]),
        ([4, 0, 1.8], 853, 557, 30, 0, [1]),
        ([1, -4, 1.8], 867, 554, 30, 0, [0]),
        ([0, -4, 1.8], 795, 557, 30, 0, [0, 1, 2]),
    ):
        app.set_camera_view(position=eye, target=[0, 0, 1])
        draw_frames(app, 3)
        _, moved = check_gizmo_drag(app, ball, x, y, dx, dy)
        assert moved[axes[0], axes[0]] > 1.1
        expected = original.copy()
        expected[axes, axes] = moved[axes[0], axes[0]]
        np.testing.assert_allclose(moved, expected, atol=1e-5)

    check_shear(app, ball, directory)

    # Flatten the group in the Inspector. A child drag must never write an
    # invalid preview, including the frames before the mouse button is released.
    app.select_prim(parent)
    app.set_gizmo_operation(ke.GizmoOperation.TRANSLATE)
    app.update_and_draw()
    before = np.asarray(parent.compute_local_matrix()).copy()
    drag_inspector_scale(app, 0, -200)
    flat = before.copy()
    flat[:, 0] = 0
    np.testing.assert_allclose(parent.compute_local_matrix(), flat, atol=1e-6)
    app.select_prim(ball)
    app.update_and_draw()
    local = np.asarray(ball.compute_local_matrix()).copy()
    for x, y, buttons in ((795, 557, 0), (795, 557, 1), (815, 542, 1), (815, 542, 0)):
        pointer(app, x, y, buttons)
        assert not doc.preview and not app._history_error
        np.testing.assert_array_equal(ball.compute_local_matrix(), local)

    # Reopen without undo history and restore just the collapsed axis.
    save_and_reopen(app, directory / "flat.kproj")
    parent = app.scene.get_prim_at_path("/Group")
    app.select_prim(parent)
    draw_frames(app, 3)
    drag_inspector_scale(app, 0, 200)
    np.testing.assert_allclose(parent.compute_local_matrix(), before, atol=1e-6)
    assert app.project.dirty
    app.scene_edits.doc.ui("history.undo")
    assert not app.project.dirty
    np.testing.assert_allclose(parent.compute_local_matrix(), flat, atol=1e-6)
    app.scene_edits.doc.ui("history.redo")
    app.scene_edits.reparent("/Group/Ball", "/")
    np.testing.assert_allclose(app.scene.get_prim_at_path("/Ball").compute_world_matrix(), original, atol=1e-5)


def check_shear(app, ball, directory):
    # Preserving the world pose under this parent makes the local axes oblique.
    doc = app.scene_edits.doc
    before = np.asarray(ball.compute_local_matrix()).copy()
    assert abs(before[:3, 0] @ before[:3, 1]) > 0.1
    project = directory / "shear.kproj"
    app.save_project(project)
    finish_project(app)
    count = len(doc.history.past)

    # An exact zero would lose a basis column. Esc must also leave no edit.
    for x, buttons in ((1860, 0), (1860, 1), (1760, 1), (1760, 0)):
        pointer(app, x, 685, buttons)
    np.testing.assert_array_equal(ball.compute_local_matrix(), before)
    for x, buttons in ((1700, 0), (1700, 1), (1732, 1)):
        pointer(app, x, 651, buttons)
    assert doc.preview
    press(app, ke.keys.ESCAPE)
    pointer(app, 1732, 651, 0)
    assert len(doc.history.past) == count and not app.project.dirty
    np.testing.assert_array_equal(ball.compute_local_matrix(), before)

    # Local Z rotation turns all three columns together around the same origin.
    drag(app, 1860, 651, 32, 0)
    angle = np.radians(3.2)
    c, s = np.cos(angle), np.sin(angle)
    expected = before.copy()
    expected[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ before[:3, :3]
    rotated = np.asarray(ball.compute_local_matrix()).copy()
    np.testing.assert_allclose(rotated, expected, atol=2e-5)
    assert len(doc.history.past) == count + 1 and app.project.dirty

    # Only the Y column changes. Undo and redo each gesture independently.
    drag_inspector_scale(app, 1, 32)
    scaled = np.asarray(ball.compute_local_matrix()).copy()
    ratio = np.linalg.norm(scaled[:3, 1]) / np.linalg.norm(rotated[:3, 1])
    assert ratio > 1.4 and len(doc.history.past) == count + 2
    np.testing.assert_allclose(scaled, rotated @ np.diag([1, ratio, 1, 1]), atol=1e-6)
    doc.ui("history.undo")
    np.testing.assert_array_equal(ball.compute_local_matrix(), rotated)
    doc.ui("history.undo")
    np.testing.assert_array_equal(ball.compute_local_matrix(), before)
    assert not app.project.dirty
    doc.ui("history.redo")
    doc.ui("history.redo")
    np.testing.assert_array_equal(ball.compute_local_matrix(), scaled)
    doc.ui("history.undo")
    doc.ui("history.undo")


def check_import(app):
    for path in ("/Custom", "/Matrix"):
        prim = app.scene.get_prim_at_path(path)
        app.select_prim(prim)
        draw_frames(app, 4)
        original = app._editor_prim(path)
        before = np.asarray(prim.compute_local_matrix()).copy()
        # Inspector recovery button
        click(app, 1640, 632)
        after = np.asarray(prim.compute_local_matrix())
        if path == "/Custom":
            np.testing.assert_allclose(after[:, 0], [np.sqrt(0.75), 0.5, 0, 0], atol=1e-6)
            np.testing.assert_array_equal(after[:, 1:], before[:, 1:])
        else:
            np.testing.assert_array_equal(after[:3, :3], np.eye(3))
            np.testing.assert_array_equal(after[:, 3], before[:, 3])
        app.scene_edits.doc.ui("history.undo")
        assert app._editor_prim(path) == original and not app.project.dirty


if __name__ == "__main__":
    with isolated_preferences() as directory:
        run_session(["--workspace", "Layout"], check_scale, directory, width=1920, height=1080)
        scene = directory / "flat.kscene"
        scene.write_text("""version: 1
upAxis: Z
metersPerUnit: 1
scene:
  Custom:
    type: Xform
    transform: {scale: [0, 2, 3], rotateXYZ: [0, 0, 30], order: [scale, rotateXYZ]}
  Matrix:
    type: Xform
    transform:
      matrix: [[0,0,0,0], [0,2,0,0], [0,0,3,0], [3,2,1,1]]
      scale: [0,0,0]
      order: [matrix]
""")
        run_session([str(scene), "--workspace", "Layout"], check_import, width=1920, height=1080)
    print("PASS: scale axes, camera capture, local shear, zero-scale recovery and history")
