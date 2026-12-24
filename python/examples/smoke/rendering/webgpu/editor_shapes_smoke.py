"""Build a collision course through Add and verify contacts after a project round trip."""

import time

import numpy as np

import kangengine as ke
from editor_workspace_smoke import finish_project, run_session
from remote_ui_smoke import capture, click, click_button, isolated_preferences, pointer, press, widget_position
from kangengine_editor.scene.shapes import AddShape, EditColliders, box_body, sphere_body


def open_shape(app, kind):
    click(app, 110, 10)  # Add
    x, y = widget_position(app, kind + "...", "_menu_item")
    click(app, x + 14, y + 8)
    app.update_and_draw()
    assert app._shape_dialog.kind == kind


def create(app):
    click_button(app, "Create", colored=True)
    app.update_and_draw()
    assert app._shape_dialog is None, app._shape_dialog.error


def remote(app, command, **args):
    result = app.automation.submit(command, **args)
    app.update_and_draw()
    return result.result(timeout=1)


def shortcut(app, key):
    app.send_key_event(key=ke.keys.LEFT_CONTROL, down=True)
    press(app, key)
    app.send_key_event(key=ke.keys.LEFT_CONTROL, down=False)
    app.update_and_draw()


def edit_colliders(app, path):
    app.select_prim(app.scene.get_prim_at_path(path))
    app.update_and_draw()
    click_button(app, "Edit colliders...", colored=True)
    app.update_and_draw()
    return app._shape_dialog


def check_history(app, project):
    for _ in range(4):
        app.update_and_draw()
    doc = app.scene_edits.doc
    get = app.scene.get_prim_at_path
    for kind in ("Box", "Stairs", "Sphere"):
        open_shape(app, kind)
        create(app)
    for _ in range(3):
        shortcut(app, ke.keys.Z)
    assert not app.project.dirty and get("/Stairs") is None
    for _ in range(3):
        shortcut(app, ke.keys.Y)
    assert app.get_scene_render_system().registration_count == 7

    box = get("/Box")
    original = box.get_mesh_data()
    dialog = edit_colliders(app, "/Box")
    dialog.sizes[0][2] = -1
    click_button(app, "Apply", colored=True)
    assert dialog.error and box.get_mesh_data() == original
    press(app, ke.keys.ESCAPE)
    assert len(doc.history.past) == 3
    dialog = edit_colliders(app, "/Box")
    dialog.sizes[0] = [1.0, 0.5, 1.2]
    click_button(app, "Apply", colored=True)
    assert app._shape_dialog is None
    resized = box.get_mesh_data()
    assert resized != original and np.isclose(abs(resized.vertices[0].z), 0.6)
    assert np.isclose(abs(original.vertices[0].z), 0.3)

    # Delete the box through the Scene context menu and reuse its path.
    for buttons in (0, 2, 0, 0):
        pointer(app, 1040, 164, buttons)
    click(app, 1063, 177)
    click(app, 665, 466)
    assert get("/Box") is None and not app.has_selection()
    open_shape(app, "Box")
    create(app)
    replacement = get("/Box")
    assert replacement != box
    for _ in range(3):
        doc.ui("history.undo")
    assert get("/Box") == box and box.get_mesh_data() == original
    for _ in range(3):
        doc.ui("history.redo")
    assert get("/Box") == replacement
    for _ in range(2):
        doc.ui("history.undo")
    assert get("/Box").get_mesh_data() == resized

    # Restore all five steps, including inactive children, and their saved edits.
    doc.ui("scene.set_state", path="/Stairs/Step_2", active=False)
    assert not doc.history.future
    app.save_project(project)
    finish_project(app)
    assert app._editor_action("delete", "/Stairs")
    assert get("/Stairs") is None and app.project.dirty
    assert app.get_scene_render_system().registration_count == 2
    doc.ui("history.undo")
    assert not app.project.dirty and not get("/Stairs/Step_2").is_active()
    assert app.get_scene_render_system().registration_count == 7
    doc.ui("history.undo")
    assert get("/Stairs/Step_2").is_active()
    doc.ui("history.redo")
    assert not app.project.dirty
    for kind in ("Camera", "Point"):
        path = app._add_scene_prim(kind)
        assert get(path) is not None
        doc.ui("history.undo")
        assert get(path) is None and not app.project.dirty
        doc.ui("history.redo")
        assert get(path) is not None
        doc.ui("history.undo")

    # Compound colliders can be edited together without replacing a visual.
    shapes = [box_body(1, 2, 3).collision_geoms[0], sphere_body(0.3).collision_geoms[0]]
    compound = app.scene.define_prim("/Compound", ke.scene.PrimType.XFORM)
    compound.set_rigid_body(ke.asset.RigidDesc(collision_geoms=shapes), dynamic=False)
    app.update_and_draw()
    change = EditColliders(app, "/Compound")
    assert not change.resize_mesh
    change.sizes[0][1] = 3
    change.sizes[1][0] = 0.4
    change.apply(app)
    np.testing.assert_allclose(app._editor_prim("/Compound").colliders, [[0.5, 1.5, 1.5], [0.4, 0, 0]])
    doc.ui("history.undo")
    np.testing.assert_allclose(app._editor_prim("/Compound").colliders, [[0.5, 1, 1.5], [0.3, 0, 0]])


def check_course(app, project, background):
    for _ in range(4):
        app.update_and_draw()
    open_shape(app, "Floor")
    press(app, ke.keys.ESCAPE)
    assert not app.project.dirty and app.scene.get_prim_at_path("/Floor") is None
    for kind in ("Floor", "Box", "Stairs", "Sphere", "Sphere", "Sphere"):
        open_shape(app, kind)
        create(app)
    assert app.project.dirty
    step = remote(app, "object_inspect", path="/Stairs/Step_5")["physics_metadata"]
    assert not step["dynamic"] and step["collider_count"] == 1
    np.testing.assert_allclose(step["colliders"][0]["half_extents"], [0.16, 0.6, 0.4])
    ball = remote(app, "object_inspect", path="/Sphere")["physics_metadata"]
    assert ball["dynamic"] and np.isclose(ball["colliders"][0]["radius"], 0.15)

    # Drop spheres on the box, the top tread and the floor respectively.
    doc = app.scene_edits.doc
    edits = [
        dict(command="scene.set_local_transform", args=dict(path=path, translation=[x, 0, z]))
        for path, x, z in (("/Box", -1.7, 0.3), ("/Sphere", -1.7, 2),
                           ("/Sphere_1", 0.64, 2), ("/Sphere_2", 1.7, 2))
    ]
    response = remote(app, "editor_execute", request=dict(
        app_session_id=app.automation.app_session_id, request_id="course", document_id=doc.id,
        expected_revision=doc.history.revision, command="history.batch", args=dict(commands=edits),
    ))
    assert response["status"] == "applied", response
    box = edit_colliders(app, "/Box")
    box.sizes[0][2] = 1.0
    click_button(app, "Apply", colored=True)
    sphere = edit_colliders(app, "/Sphere")
    sphere.sizes[0][0] = 0.2
    click_button(app, "Apply", colored=True)
    visible = app.scene.get_prim_at_path("/Sphere_2").get_mesh_data()
    floor_ball = edit_colliders(app, "/Sphere_2")
    floor_ball.resize_mesh = False
    floor_ball.sizes[0][0] = 0.24
    click_button(app, "Apply", colored=True)
    assert app.scene.get_prim_at_path("/Sphere_2").get_mesh_data() == visible
    app.save_project(project)
    finish_project(app)
    app.open_project(project)
    finish_project(app)
    background.append(capture(app)[200, 230])
    balls = [app.scene.get_prim_at_path(p) for p in ("/Sphere", "/Sphere_1", "/Sphere_2")]
    # This UV sphere has exact poles on Z, with no vertex on the equator.
    assert np.isclose(max(v.z for v in balls[0].get_mesh_data().vertices), 0.2)
    assert np.isclose(max(v.z for v in balls[2].get_mesh_data().vertices), 0.15)
    assert app._editor_action("delete", "/Stairs")
    app.scene_edits.doc.ui("history.undo")
    assert not app.project.dirty

    def heights():
        return [ball.get_world_translation().z for ball in balls]

    click(app, 595, 10)  # Play
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        app.update_and_draw()
        if np.allclose(heights(), [1.0, 0.95, 0.24], atol=0.001):
            break
    assert app._physics_preview_active
    np.testing.assert_allclose(heights(), [1.0, 0.95, 0.24], atol=0.001)
    click(app, 685, 10)  # Stop
    app.update_and_draw()
    assert not app._physics_preview_active and not app.project.dirty
    np.testing.assert_allclose(heights(), [2, 2, 2])


def check_reopen(app, background):
    for _ in range(4):
        app.update_and_draw()
    np.testing.assert_array_equal(capture(app)[200, 230], background[0])
    open_shape(app, "Box")
    click_button(app, "Visual only##physics", colored=True)
    create(app)
    assert not app.scene.get_prim_at_path("/Box_1").has_rigid_body_component()
    assert app.scene.get_prim_at_path("/Box").has_rigid_body_component()
    # The active motion owns the shortcuts. Scene history is still reachable.
    app.open_motion()
    app._panel_layout.select_workspace("Animation")
    for _ in range(3):
        app.update_and_draw()
    assert app._focused_document().name == "Edit"
    click(app, 65, 10)
    x, y = widget_position(app, "Undo Add /Box_1 (ui)##Scene", "_menu_item")
    click(app, x + 18, y + 8)
    assert app.scene.get_prim_at_path("/Box_1") is None


def check_y_up(app):
    assert app.up_axis == ke.UpAxis.Y
    capsule = EditColliders(app, "/Post")
    np.testing.assert_allclose(capsule.sizes[0][:2], [0.1, 0.5])
    capsule.sizes[0][:2] = [0.15, 1.2]
    capsule.apply(app)
    np.testing.assert_allclose(app._editor_prim("/Post").colliders, [[0.15, 0.6, 0]])
    app.scene_edits.doc.ui("history.undo")
    np.testing.assert_allclose(app._editor_prim("/Post").colliders, [[0.1, 0.25, 0]])
    stairs = AddShape(app, "Stairs")
    stairs.rise = 0
    with np.testing.assert_raises_regex(ValueError, "positive"):
        stairs.create(app)
    assert app.scene.get_prim_at_path("/Stairs") is None and not app.project.dirty
    stairs.rise, stairs.run, stairs.steps = 0.2, 0.4, 3
    stairs.position = [2, 1, 4]
    stairs.create(app)
    last = app.scene.get_prim_at_path("/Stairs/Step_3")
    np.testing.assert_allclose(last.get_world_translation(), [2.4, 1.3, 4])
    np.testing.assert_allclose(last.get_rigid_body().collision_geoms[0].size, [0.2, 0.3, 0.6])


if __name__ == "__main__":
    with isolated_preferences() as directory:
        run_session(["--workspace", "Layout"], check_history, directory / "history.kproj", width=1280)
        path = directory / "course.kproj"
        background = []
        run_session(["--workspace", "Layout"], check_course, path, background, width=1280)
        run_session([str(path)], check_reopen, background, width=1280)
        scene = directory / "y_up.kscene"
        scene.write_text("""version: 1
upAxis: Y
metersPerUnit: 1
scene:
  Post:
    type: Xform
    rigidBody:
      dynamic: false
      colliders:
        - {type: Capsule, radius: 0.1, halfHeight: 0.25}
""")
        run_session([str(scene)], check_y_up)
    print("PASS: object history, collider resizing, project round trip and simulation reset")
