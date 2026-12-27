"""Exercise scene playback, keyed editing and history across frames."""

import numpy as np

import kangengine as ke
from editor_workspace_smoke import (
    check_rotation_delta, drag, drag_inspector_scale, draw_frames, run_session, save_and_reopen, select_gizmo,
)
from remote_ui_smoke import click, click_button, isolated_preferences, pointer, press, widget_position


STATIC_SCENE = """version: 1
upAxis: Z
metersPerUnit: 1
resources:
  meshes:
    Box: {type: Cube, size: 0.28}
  materials:
    Paint: {type: PBR}
scene:
  Group:
    type: Xform
    children:
      Box: {type: Mesh, mesh: Box, material: Paint}
"""


def scene_with_keys(frames):
    header = STATIC_SCENE + f"""timeline:
  frame: 0
  endFrame: {frames[-1]}
  loop: true
  speed: 1
  tracks:
    /Group/Box:
"""
    return header + "".join(
        f"      {frame}: {{translate: [{frame / frames[-1]}, 0, 1], "
        "rotateQuaternion: [0, 0, 0, 1], scale: [1, 1, 1]}\n"
        for frame in frames
    )


SCENE = scene_with_keys((0, 60))


def select_box(app, *, height=5, operation=ke.GizmoOperation.TRANSLATE_ROTATE):
    box = app.scene.get_prim_at_path("/Group/Box")
    center = np.asarray(box.compute_world_matrix())[:3, 3]
    app.set_camera_view(position=(center + [0, -3, height]).tolist(), target=center.tolist())
    select_gizmo(app, box, operation)
    return box


def check_change(event, path, before, after):
    assert event["status"] == "applied"
    change, = event["changes"]
    assert change["path"] == path
    np.testing.assert_allclose(change["before"]["local"], before, atol=1e-6)
    np.testing.assert_allclose(change["after"]["local"], after, atol=1e-6)


def check_keys(app, project):
    box = select_box(app)
    path = box.get_path()
    doc = app.scene_edits.doc
    draw_frames(app, 5)
    revision = doc.history.revision
    assert not app._editor_action("transform", path)
    assert app._can_edit_scene_prim("/Group", True)
    assert app._can_edit_scene_prim(path, False)

    # Drag the Inspector translation and the viewport's usual X handle.
    drag(app, 1716, 645, 32, 0)
    drag(app, 852, 557, 32, 0)
    np.testing.assert_array_equal(box.get_local_translation(), [0, 0, 1])
    assert not doc.preview and not app._history_error
    app.set_scene_frame(30)
    for args in (dict(translation=[2, 0, 1]), dict(rotation_wxyz=[0, 1, 0, 0]), dict(scale=[2, 2, 2])):
        result = app.execute(doc.id, "scene.set_local_transform", dict(path=path, **args))
        assert result["code"] == "UNSUPPORTED" and "transform keys" in result["reason"]
    assert doc.history.revision == revision and not app.project.dirty

    # Each history entry must sample both tracks at the current playhead.
    before = np.asarray(box.compute_local_matrix()).copy()
    event = doc.ui("scene.move_keys", keys={path: [60]}, delta=-15)
    assert np.isclose(box.get_local_translation().x, 2 / 3)
    check_change(event, path, before, box.compute_local_matrix())
    app.set_scene_frame(15)
    for command, x in (("history.undo", 0.25), ("history.redo", 1 / 3), ("history.undo", 0.25)):
        before = np.asarray(box.compute_local_matrix()).copy()
        event = doc.ui(command)
        assert np.isclose(box.get_local_translation().x, x)
        check_change(event, path, before, box.compute_local_matrix())
    frozen = np.asarray(box.compute_local_matrix()).copy()
    event = doc.ui("scene.remove_keys", keys={path: [0, 60]})
    check_change(event, path, frozen, frozen)
    app.set_scene_frame(30)
    np.testing.assert_array_equal(box.compute_local_matrix(), frozen)
    event = doc.ui("history.undo")
    assert box.get_local_translation().x == 0.5
    check_change(event, path, frozen, box.compute_local_matrix())
    assert not app.project.dirty

    # A UI change spans multiple frames without restoring a stale local matrix.
    app.select_prim(box)
    app.update_and_draw()
    # State > Visible below the read-only transform.
    click(app, 1884, 816)
    assert not box.is_visible() and app.project.dirty
    app.set_scene_frame(45)
    state = app.commands.query("editor_inspect", document_id=doc.id)["state"]
    assert state[path]["local"][0][3] == 0.75
    doc.ui("history.undo")
    assert box.is_visible() and not app.project.dirty
    np.testing.assert_array_equal(box.get_local_translation(), [0.75, 0, 1])
    app.set_scene_frame(60)
    doc.ui("history.redo")
    assert not box.is_visible() and box.is_active()
    np.testing.assert_array_equal(box.get_local_translation(), [1, 0, 1])

    # The branch missed the seek while it was detached.
    assert app._editor_action("delete", "/Group")
    app.set_scene_frame(15)
    doc.ui("history.undo")
    app.update_and_draw()
    assert not box.is_visible() and not app._can_edit_scene_prim(path, True)
    np.testing.assert_array_equal(box.get_local_translation(), [0.25, 0, 1])
    doc.ui("history.undo")
    assert box.is_visible() and not app.project.dirty

    save_and_reopen(app, project)
    box = app.scene.get_prim_at_path(path)
    assert app.scene_frame == 15 and not app._can_edit_scene_prim(path, True)
    np.testing.assert_array_equal(box.get_local_translation(), [0.25, 0, 1])
    app.set_scene_frame(60)
    np.testing.assert_array_equal(box.get_local_translation(), [1, 0, 1])

    # Direct API writes still invalidate affected history entries.
    doc = app.scene_edits.doc
    doc.ui("scene.set_state", path=path, visible=False)
    box.set_local_translation([3, 4, 5])
    app.scene_edits.collect()
    assert not doc.history.past and app.project.dirty


def check_shared_track_history(app, _project):
    path = "/Group/Box"
    doc = app.scene_edits.doc
    timeline = app.scene_edits.timeline
    draw_frames(app, 3)
    timeline._refresh()
    rows = timeline._rows
    # One copy of this track exceeds the budget. Toggling visibility shares it.
    doc.history._budget = 64 * 1024
    assert app._editor_prim(path).track_bytes > doc.history._budget
    for step in range(32):
        doc.ui("scene.set_state", path=path, visible=bool(step % 2))
    timeline._refresh()
    assert len(doc.history.past) == 32 and timeline._rows is rows

    # Removing a key retains the old track and invalidates the cached rows.
    doc.ui("scene.remove_keys", keys={path: [1]})
    timeline._refresh()
    assert len(doc.history.past) == 1 and 1 not in timeline._rows[path]
    doc.ui("history.undo")
    timeline._refresh()
    assert timeline._rows == rows


def check_timeline(app, project):
    box = select_box(app)
    path = box.get_path()
    doc = app.scene_edits.doc
    draw_frames(app, 6)
    timeline = app.scene_edits.timeline
    panel = timeline.panel
    assert timeline.active and panel._frame_spec() == (61, 60)
    assert timeline.tracks.frames_on(path) == [0, 60]
    press(app, ke.keys.SPACE)
    assert panel.is_playing()
    panel._advance(0.2)
    app.update_and_draw()
    assert app.scene_frame == app.timeline_frame() > 0
    assert not app.project.dirty

    # Scrub the ruler, then drag the red handle at the interpolated position.
    _, toolbar_y = widget_position(app, "Auto Key", "_editor_button")
    ruler_y = toolbar_y + 79
    click(app, 840, ruler_y)
    assert not panel.is_playing() and app.scene_frame == 30
    assert box.get_local_translation().x == 0.5
    click_button(app, "Auto Key", colored=True)
    app.update_and_draw()
    assert timeline.auto_key and app._can_edit_scene_prim(path, True)
    before = np.asarray(box.compute_local_matrix()).copy()
    cursor = app.commands.query("editor_changes")["latest"]
    drag(app, 1070, 474, 28, 0)
    app.update_and_draw()
    moved = box.get_local_translation().x
    assert moved > 0.6 and len(doc.history.past) == 1
    assert app._scene_key_frames()[path] == [0, 30, 60]
    events = app.commands.query("editor_changes", after=cursor)["events"]
    auto, = (event for event in events if event["command"] == "scene.auto_key")
    check_change(auto, path, before, box.compute_local_matrix())
    doc.ui("history.undo")
    assert box.get_local_translation().x == 0.5 and not app.project.dirty
    doc.ui("history.redo")
    assert box.get_local_translation().x == moved

    # Inserting a sample preserves interpolation. Move the marker, then delete it.
    click(app, 480, ruler_y)
    assert app.scene_frame == 15 and box.get_local_translation().x == moved / 2
    click_button(app, "Insert Key", colored=True)
    drag(app, 480, ruler_y + 36, 119, 0)
    assert app.scene_frame == 20 and box.get_local_translation().x == moved / 2
    assert app._scene_key_frames()[path] == [0, 20, 30, 60]
    with np.testing.assert_raises_regex(ValueError, "already exists"):
        doc.ui("scene.move_keys", keys={path: [20]}, delta=10)
    click_button(app, "Delete Key", colored=True)
    assert app._scene_key_frames()[path] == [0, 30, 60]
    click_button(app, "Next Key", colored=True)
    assert app.scene_frame == 30

    # Cancel an Inspector drag before replacing the same key.
    for x, buttons in ((1716, 0), (1716, 1), (1749, 1)):
        pointer(app, x, 612, buttons)
    assert doc.preview
    press(app, ke.keys.ESCAPE)
    pointer(app, 1749, 612, 0)
    assert box.get_local_translation().x == moved and len(doc.history.past) == 4
    # Start away from the cancelled drag to avoid entering text mode on a double-click.
    drag(app, 1700, 612, 30, 0)
    app.update_and_draw()
    edited = box.get_local_translation().x
    assert edited > moved and app._scene_key_frames()[path] == [0, 30, 60]
    save_and_reopen(app, project)
    timeline = app.scene_edits.timeline
    assert not timeline.auto_key and not app._can_edit_scene_prim(path, True)
    assert not app.project.dirty
    assert app.scene_frame == app.timeline_frame() == 30
    assert app.scene.get_prim_at_path(path).get_local_translation().x == edited

    # The motion tool owns playback exclusively until the viewer resumes.
    timeline.auto_key = True
    app.open_motion()
    assert app.active == "Edit" and not timeline.active and not timeline.auto_key
    timeline.auto_key = True
    assert not timeline.auto_key and not app._can_edit_scene_prim(path, True)
    app.activate("Viewer")
    assert timeline.active and not timeline.auto_key and app.timeline_frame() == 30


def check_local_edits(app, project):
    doc = app.scene_edits.doc
    app.set_scene_frame(30)
    box = select_box(app)
    path = box.get_path()
    app.set_gizmo_space(ke.GizmoSpace.LOCAL)
    app.scene_edits.timeline.auto_key = True
    draw_frames(app, 6)

    # Start inside the red arrowhead, away from the rotation ring.
    x, y = 757, 619
    # Under the rotated parent, holding the pointer still must leave both
    # the preview and the committed key in place as the handle moves in depth.
    positions = []
    for hold in (0, 8):
        for dx, dy, buttons in ((0, 0, 0), (0, 0, 1), (-24, 34, 1), (-48, 69, 1)):
            pointer(app, x + dx, y + dy, buttons)
        assert doc.preview
        preview = np.asarray(box.compute_world_matrix()).copy()
        draw_frames(app, hold)
        np.testing.assert_allclose(box.compute_world_matrix(), preview, atol=1e-6)
        pointer(app, x - 48, y + 69, 0)
        app.update_and_draw()
        assert len(doc.history.past) == 1 and app._scene_key_frames()[path] == [0, 30, 60]
        np.testing.assert_allclose(box.compute_world_matrix(), preview, atol=1e-6)
        position = np.asarray(box.get_local_translation()).copy()
        assert position[0] < 0.4
        np.testing.assert_allclose(position[1:], [0, 1], atol=1e-6)
        positions.append(position)
        doc.ui("history.undo")
    np.testing.assert_allclose(positions[0], positions[1], atol=1e-6)

    # A reflection must only collapse the edited axis halfway between keys.
    for axis in range(3):
        drag_inspector_scale(app, axis, -200)
        app.update_and_draw()
        assert app._scene_key_frames()[path] == [0, 30, 60]
        for frame in (15, 45):
            app.set_scene_frame(frame)
            expected = np.eye(3)
            expected[axis, axis] = 0
            np.testing.assert_allclose(np.asarray(box.compute_local_matrix())[:3, :3], expected, atol=1e-6)
        doc.ui("history.undo")
        app.set_scene_frame(30)
        app.update_and_draw()

    # Edit Y while Z is mirrored, then check the interpolation after reload.
    doc.ui("history.redo")
    app.update_and_draw()
    drag_inspector_scale(app, 1, 200)
    app.update_and_draw()
    np.testing.assert_allclose(np.asarray(box.compute_local_matrix())[:3, :3], np.diag([1, 3, -1]))
    save_and_reopen(app, project)
    app.set_scene_frame(15)
    box = app.scene.get_prim_at_path(path)
    np.testing.assert_allclose(np.asarray(box.compute_local_matrix())[:3, :3], np.diag([1, 2, 0]), atol=1e-6)


def check_rotation_keys(app, project):
    doc = app.scene_edits.doc
    app.set_scene_frame(30)
    box = select_box(app, height=4, operation=ke.GizmoOperation.ROTATE)
    path = box.get_path()
    app.scene_edits.timeline.auto_key = True
    draw_frames(app, 6)
    before = np.asarray(box.compute_local_matrix()).copy()

    # World Z and the white screen ring would shear the local basis. Neither
    # should start a preview or create a key, even on a drag back to pickup.
    z_ring = (834, 634)
    screen_ring = (848, 640)
    for space, (x, y) in ((ke.GizmoSpace.WORLD, z_ring), (ke.GizmoSpace.LOCAL, screen_ring)):
        app.set_gizmo_space(space)
        for u, v, buttons in ((x, y, 0), (x, y, 1), (x + 22, y - 10, 1)):
            pointer(app, u, v, buttons)
        app.update_and_draw()
        assert not doc.preview
        np.testing.assert_array_equal(box.compute_local_matrix(), before)
        if space == ke.GizmoSpace.WORLD:
            pointer(app, x, y, 1)
            pointer(app, x, y, 0)
        else:
            pointer(app, x + 22, y - 10, 0)
        app.update_and_draw()
        assert not doc.history.past and not app.project.dirty
        assert not app._history_error and not app.scene_edits.timeline.error
        assert app._scene_key_frames()[path] == [0, 60]

    # World X is still valid because the parent's Y and Z scales match.
    for space, axis, motion in (
        (ke.GizmoSpace.WORLD, 0, (795, 601, 0, -28)),
        (ke.GizmoSpace.LOCAL, 2, (*z_ring, 22, -10)),
    ):
        app.set_gizmo_space(space)
        drag(app, *motion)
        app.update_and_draw()
        assert len(doc.history.past) == 1 and app._scene_key_frames()[path] == [0, 30, 60]
        after = np.asarray(box.compute_local_matrix()).copy()
        delta = check_rotation_delta(before, after, np.eye(3)[:, axis])
        assert np.linalg.norm(delta - np.eye(3)) > 0.1
        app.set_scene_frame(15)
        mid = np.asarray(box.compute_local_matrix())[:3, :3] @ np.linalg.inv(before[:3, :3])
        np.testing.assert_allclose(mid @ mid, delta, atol=1e-6)
        doc.ui("history.undo")
        app.set_scene_frame(30)
        np.testing.assert_array_equal(box.compute_local_matrix(), before)
        app.update_and_draw()

    doc.ui("history.redo")
    save_and_reopen(app, project)
    box = app.scene.get_prim_at_path(path)
    np.testing.assert_allclose(box.compute_local_matrix(), after, atol=1e-6)


def check_first_key(app, _project):
    path = "/Group/Box"
    box = app.scene.get_prim_at_path(path)
    app.select_prim(box)
    draw_frames(app, 5)
    assert not app.playback_controller.has_targets
    click_button(app, "Insert Key", colored=True)
    assert app._scene_key_frames() == {path: [0]}
    assert app.scene_end_frame == 240 and not app._can_edit_scene_prim(path, True)
    doc = app.scene_edits.doc
    assert app.execute(doc.id, "scene.seek", dict(frame=60))["status"] == "displayed"
    assert app.execute(doc.id, "scene.insert_key", dict(path=path))["status"] == "applied"
    assert app._scene_key_frames()[path] == [0, 60]
    edits = app.scene_edits
    edits.timeline.auto_key = True
    assert edits.begin("transform", path)
    box.set_local_translation([2, 0, 0])
    edits.finish()
    edits.collect()
    frozen = np.asarray(box.compute_local_matrix()).copy()
    doc.ui("scene.remove_keys", keys={path: [0, 60]})
    assert app._can_edit_scene_prim(path, True) and not app.playback_controller.has_targets
    event = doc.ui("history.undo")
    assert app.scene_frame == app.timeline_frame() == 60
    np.testing.assert_array_equal(box.compute_local_matrix(), frozen)
    check_change(event, path, frozen, frozen)
    assert app._scene_key_frames()[path] == [0, 60]
    doc.ui("history.undo")
    doc.ui("history.undo")
    doc.ui("history.undo")
    assert not app.project.dirty and not app.scene_end_frame and app.timeline_frame() is None
    doc.ui("history.redo")
    assert app.timeline_frame() == 0 and app._scene_key_frames() == {path: [0]}

    # Auto Key can create the first track on a static parent. Rejecting a
    # collapsed scale must restore its original ops without a history entry.
    parent = app.scene.get_prim_at_path("/Group")
    edits.timeline.auto_key = True
    revision = doc.history.revision
    assert edits.begin("transform", "/Group")
    parent.set_local_scale([0, 1, 1])
    with np.testing.assert_raises_regex(ValueError, "nonzero scale"):
        edits.finish()
    edits.collect()
    assert doc.history.revision == revision and not doc.preview
    np.testing.assert_array_equal(parent.compute_local_matrix(), np.eye(4))
    assert edits.begin("transform", "/Group")
    parent.set_local_translation([1, 2, 3])
    edits.finish()
    edits.collect()
    assert app._scene_key_frames()["/Group"] == [0] and doc.history.revision == revision + 1
    before = np.asarray(parent.compute_local_matrix()).copy()
    event = doc.ui("history.undo")
    assert "/Group" not in app._scene_key_frames()
    np.testing.assert_array_equal(parent.compute_local_matrix(), np.eye(4))
    check_change(event, "/Group", before, np.eye(4))


def run_scene(name, workspace, check, text=SCENE):
    with isolated_preferences() as directory:
        scene = directory / f"{name}.kscene"
        scene.write_text(text)
        run_session([str(scene), "--workspace", workspace], check, scene.with_suffix(".kproj"),
                    width=1920, height=1080)


if __name__ == "__main__":
    run_scene("keys", "Layout", check_keys)
    run_scene("shared", "Animation", check_shared_track_history, scene_with_keys(range(1024)))
    run_scene("animated", "Animation", check_timeline)
    rotated = SCENE.replace(
        "type: Xform", "type: Xform\n    transform: {rotateXYZ: [0, 0, 60], order: [rotateXYZ]}"
    )
    run_scene("local", "Layout", check_local_edits, rotated)
    mirrored = SCENE.replace("type: Xform", "type: Xform\n    transform: {scale: [2, 1, 1]}").replace(
        "scale: [1, 1, 1]", "scale: [-1, 2, 1]"
    )
    run_scene("rotation", "Layout", check_rotation_keys, mirrored)
    run_scene("static", "Animation", check_first_key, STATIC_SCENE)
    print("PASS: scene timeline, transform keys, visibility history and branch restore")
