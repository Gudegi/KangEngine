"""Drag scene rows between parents and verify history and saved paths."""

import numpy as np
from PIL import Image

import kangengine as ke
from editor_project_smoke import SCENE
from editor_workspace_smoke import drag, draw_frames, finish_project, run_session
from remote_ui_smoke import capture, click, isolated_preferences, pointer, press
from kangengine_editor.scene.shapes import AddShape


def check_preview_lock(app):
    path = f"{app._motion_preview_root()}/Subjects/Clip"
    clip = app.scene.define_prim(path, ke.scene.PrimType.XFORM)
    target = app.scene.define_prim("/Target", ke.scene.PrimType.XFORM)
    app.select_prim(clip)
    draw_frames(app, 6)

    # At 1280 x 850 both popups place their explanation below the last row.
    # Ignore the vertical offset between the tooltip and the context menu.
    def explanation():
        draw_frames(app, 3)
        text = capture(app)[266:316, 970:, 0] > 105
        return text[text.any(axis=1)]

    assert not explanation().size
    pointer(app, 1222, 212, 0)
    hover = explanation()
    assert hover.size
    for buttons in (0, 2, 0):
        pointer(app, 1128, 212, buttons)
    pointer(app, 400, 360, 0)
    np.testing.assert_array_equal(explanation(), hover)
    # Disabled Delete must leave the explanation open.
    click(app, 1030, 231)
    np.testing.assert_array_equal(explanation(), hover)
    press(app, ke.keys.ESCAPE)

    drag(app, 1128, 212, 0, 28)
    assert clip.get_path() == path
    click(app, 1250, 212)
    assert not clip.is_visible() and app.get_selection().prim is clip

    # The authored row beside the preview still supports deletion and Undo.
    for buttons in (0, 2, 0):
        pointer(app, 1128, 240, buttons)
    draw_frames(app, 3)
    click(app, 1160, 259)
    draw_frames(app, 3)
    click(app, 661, 459)
    assert app.scene.get_prim_at_path("/Target") is None
    app.scene_edits.doc.ui("history.undo")
    assert app.scene.get_prim_at_path("/Target") is target


def check_hierarchy_inspector(app):
    parent = app.scene.define_prim("/Group", ke.scene.PrimType.XFORM)
    branch = app.scene.define_prim("/Group/Branch", ke.scene.PrimType.XFORM)
    leaf = app.scene.define_prim("/Group/Branch/Leaf", ke.scene.PrimType.XFORM)
    leaf.set_attribute_string("value", "assets/test.shape")
    leaf.set_attribute_int("first", 12)
    app.select_prim(leaf)
    draw_frames(app, 7)

    # The inherited state mutes the row without changing the local eye.
    def leaf_row():
        pointer(app, 670, 345, 0)
        return capture(app)[196:216, 1045:1260]

    shown = leaf_row()
    click(app, 1250, 150)
    hidden = leaf_row()
    assert not parent.is_visible() and branch.is_visible() and leaf.is_visible()
    assert np.any(hidden[:, :40] != shown[:, :40])
    np.testing.assert_array_equal(hidden[:, -20:], shown[:, -20:])
    click(app, 1250, 150)
    np.testing.assert_array_equal(leaf_row(), shown)
    parent.set_active(False)
    np.testing.assert_array_equal(leaf_row(), hidden)
    parent.set_active(True)

    # Closing the State group must not edit the selected prim.
    draw_frames(app, 2)
    state = capture(app)[705:800, 976:1260]
    click(app, 1257, 682)
    assert np.any(capture(app)[705:800, 976:1260] != state)
    assert leaf.is_active() and leaf.is_visible()
    click(app, 990, 682)
    np.testing.assert_array_equal(capture(app)[705:800, 976:1260], state)

    # Keep Attributes expanded while values and then the set of keys change.
    click(app, 1257, 855)
    draw_frames(app, 3)
    initial = capture(app)[900:959, 970:]
    leaf.set_attribute_int("first", 85)
    draw_frames(app, 2)
    updated = capture(app)[900:959, 970:]
    assert np.any(initial[:, 135:] != updated[:, 135:])
    np.testing.assert_array_equal(initial[:, :120], updated[:, :120])
    drag(app, 1180, 916, 21, 0)
    assert leaf.get_attribute_int("first") != 85
    branch.set_attribute_string("branch", "Hello")
    branch.set_attribute_int("number", 23)
    app.select_prim(branch)
    draw_frames(app, 3)
    assert np.any(capture(app)[900:959, 970:1090] != initial[:, :120])
    drag(app, 1180, 946, 21, 0)
    assert branch.get_attribute_int("number") != 23


def check_drag(app, project):
    scene = app.scene
    group = scene.define_prim("/Group", ke.scene.PrimType.XFORM)
    group.set_local_translation([1, 3, 2])
    camera = scene.define_prim("/Group/Lens", ke.scene.PrimType.CAMERA)
    camera.add_camera_component()
    camera.set_local_translation([0, 1, 4])
    assert app.set_active_scene_camera(camera)
    parent = scene.define_prim("/Target", ke.scene.PrimType.XFORM)
    parent.set_local_translation([-2, 0, 1])
    parent.set_local_rotation_axis_angle([0, 0, 1], 0.7)
    parent.set_local_scale([2, 3, 4])
    for _ in range(4):
        app.update_and_draw()

    doc = app.scene_edits.doc
    doc.ui("scene.set_state", path="/Group/Lens", visible=False)
    app.save_project(project)
    finish_project(app)
    original = app._editor_prim("/Group")
    world = np.asarray(camera.compute_world_matrix()).copy()
    revision = doc.history.revision

    # Move a closed branch onto a leaf. The destination opens on the next frame.
    drag(app, 1056, 156, 0, 28)
    app.update_and_draw()
    assert doc.history.revision == revision + 1 and app.project.dirty
    assert scene.get_prim_at_path("/Group") is None
    assert scene.get_prim_at_path("/Target/Group/Lens") is camera
    assert app.active_scene_camera_path() == camera.get_path()
    assert app.get_selection().prim is group
    np.testing.assert_allclose(camera.compute_world_matrix(), world, atol=1e-5)
    doc.ui("scene.set_state", path=camera.get_path(), visible=True)
    doc.ui("history.undo")
    assert not camera.is_visible()

    # Drop the newly revealed row on the root target in the filter bar.
    drag(app, 1070, 184, 0, -90)
    app.update_and_draw()
    assert group.get_path() == "/Group"
    np.testing.assert_allclose(camera.compute_world_matrix(), world, atol=1e-5)
    doc.ui("history.undo")
    assert group.get_path() == "/Target/Group"
    doc.ui("history.undo")
    assert not app.project.dirty and original == app._editor_prim("/Group")
    assert group.get_parent().get_children()[-2:] == [group, parent]
    doc.ui("history.undo")
    assert camera.is_visible()
    doc.ui("history.redo")
    doc.ui("history.redo")
    assert app._editor_action("delete", "/Target")
    doc.ui("history.undo")
    assert app.active_scene_camera_path() == "/Target/Group/Lens"
    app.save_project()
    finish_project(app)
    app.open_project(project)
    finish_project(app)
    restored = app.scene.get_prim_at_path("/Target/Group/Lens")
    assert not restored.is_visible()
    np.testing.assert_allclose(restored.compute_world_matrix(), world, atol=1e-5)


def check_physics(app):
    get = app.scene.get_prim_at_path
    parent = app.scene.define_prim("/Parent", ke.scene.PrimType.XFORM)
    parent.set_local_translation([2, 3, 4])
    scaled = app.scene.define_prim("/Scaled", ke.scene.PrimType.XFORM)
    scaled.set_local_scale([2, 1, 1])
    AddShape(app, "Stairs").create(app)
    AddShape(app, "Box").create(app)
    step = get("/Stairs/Step_1")
    step.set_active(False)
    doc = app.scene_edits.doc
    doc.ui("scene.set_state", path=step.get_path(), visible=False)
    revision = doc.history.revision
    for target in ("/Stairs/Step_1", "/Box", "/Scaled", "/.Resources"):
        assert app._editor_reparent("/Stairs", target)
    assert doc.history.revision == revision
    assert not app._editor_reparent("/Stairs", "/Parent")
    assert step.get_path() == "/Parent/Stairs/Step_1" and not step.is_active()
    AddShape(app, "Stairs").create(app)
    assert app._editor_reparent("/Parent/Stairs", "/")
    doc.ui("history.undo")
    doc.ui("history.undo")
    assert step is get("/Stairs/Step_1") and not step.is_visible()
    doc.ui("history.undo")
    assert step.is_visible()

    # An external edit to a moved child also invalidates its pre-move edit.
    doc.ui("scene.set_state", path=step.get_path(), visible=False)
    app.scene_edits.reparent("/Stairs", "/Parent")
    step.set_visible(True)
    doc.ui("history.undo")
    assert step is get("/Stairs/Step_1") and step.is_visible()
    doc.ui("history.undo")
    assert get("/Box") is None

    # Replacing the moved root invalidates that move, not an unrelated edit.
    doc.ui("scene.set_state", path="/Scaled", visible=False)
    app.scene_edits.reparent("/Stairs", "/Parent")
    get("/Parent/Stairs").set_local_translation([1, 0, 0])
    doc.ui("history.undo")
    assert scaled.is_visible() and get("/Parent/Stairs") is not None


def check_animation(app, directory):
    get = app.scene.get_prim_at_path
    assert app._editor_reparent("/Rig/Bones", "/Static")
    assert app._editor_reparent("/Rig/Moving", "/Static")
    assert not app.project.dirty
    app.scene_edits.reparent("/Rig", "/Static")
    app.set_scene_frame(30)
    app.update_and_draw()
    np.testing.assert_allclose(get("/Static/Rig/Moving").get_world_translation(), [2, 0, 0])
    assert get("/Static/Rig/Skin").get_render_component()
    saved = app._capture_scene(str(directory))
    assert "/Static/Rig/Bones" in saved and "/Static/Rig/Skin" in saved
    app.scene_edits.doc.ui("history.undo")
    app.set_scene_frame(60)
    app.update_and_draw()
    np.testing.assert_allclose(get("/Rig/Moving").get_world_translation(), [3, 0, 0])


if __name__ == "__main__":
    with isolated_preferences(theme=3, font_size=14):
        run_session(["--workspace", "Layout"], check_hierarchy_inspector, width=1280, height=1000)
    with isolated_preferences(theme=3, font_size=14):
        run_session(["--workspace", "Layout"], check_preview_lock, width=1280, height=850)
    with isolated_preferences() as directory:
        run_session(["--workspace", "Layout"], check_drag, directory / "move.kproj", width=1280)
        run_session(["--workspace", "Layout"], check_physics, width=1280)
        (directory / "triangle.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        Image.new("RGB", (4, 2), "white").save(directory / "color.png")
        scene = directory / "rig.kscene"
        scene.write_text(SCENE.replace("      Bones:", "      Moving: {type: Xform}\n      Bones:") + """
timeline:
  frame: 0
  endFrame: 60
  loop: true
  speed: 1
  tracks:
    /Rig/Moving:
      0: {translate: [1, 0, 0], rotateQuaternion: [0, 0, 0, 1], scale: [1, 1, 1]}
      60: {translate: [3, 0, 0], rotateQuaternion: [0, 0, 0, 1], scale: [1, 1, 1]}
""")
        run_session([str(scene)], check_animation, directory)
    print("PASS: Scene drag and drop, root, history, camera, project and physics guards")
