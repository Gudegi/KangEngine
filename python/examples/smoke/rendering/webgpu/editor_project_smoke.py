"""Exercise project Open and rollback between frames in the integrated editor."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from time import monotonic
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import kangengine as ke
from kangengine.animation._editing.motion_document import Edits, MotionDocument, PoseKey
from kangengine.animation._editing.sample_motion import walking_clip
from kangengine.app.mcp.control import camera_get

from editor_workspace_smoke import finish_load, finish_project, run_session
from remote_ui_smoke import isolated_preferences
from kangengine_editor.project import PreparedProject
from kangengine_editor.project_io import LinkedScene, ProjectSnapshot, publish_project


EMPTY = "version: 1\nupAxis: Z\nmetersPerUnit: 1\nscene: {}\n"
SCENE = """version: 1
upAxis: Y
metersPerUnit: 1
viewport:
  position: [2, 3, 7]
  target: [0, 1, 0]
  scale: 2
  verticalFovDegrees: 38
  nearPlane: 0.125
  farPlane: 240
resources:
  textures:
    Color: {source: color.png, srgb: true, flip: false}
  materials:
    Paint: {type: PBR, baseColorTexture: Color}
  meshes:
    Triangle: {source: triangle.obj}
scene:
  Static: {type: Mesh, mesh: Triangle, material: Paint}
  Rig:
    type: Xform
    children:
      Bones: {type: Xform}
      Skin:
        type: Mesh
        mesh: Triangle
        material: Paint
        transform: {scale: [1, 1, 1], order: [scale]}
skeletonRoots: [/Rig]
skeletons:
  /Rig/Bones:
    - name: root
      parent: -1
      bind: &identity [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]]
      rest: *identity
skins:
  /Rig/Skin:
    skeleton: /Rig/Bones
    geometryBind: *identity
    jointIndices: [[0,0,0,0], [0,0,0,0], [0,0,0,0]]
    jointWeights: [[1,0,0,0], [1,0,0,0], [1,0,0,0]]
"""
ADDONS = {"addons/Review/notes.json": b'{"version":1,"data":["kept"]}'}


def check_native_install(app, directory):
    """A rejected thread or frame must leave the candidate available to its owner."""
    candidate = app._prepare_scene(EMPTY, str(directory))
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(app._install_scene, candidate)
        with np.testing.assert_raises_regex(RuntimeError, "creating thread"):
            result.result()

    def during_frame():
        with np.testing.assert_raises_regex(RuntimeError, "between frames"):
            app._install_scene(candidate)

    with patch.object(app, "pre_render", side_effect=during_frame) as render:
        app.update_and_draw()
        render.assert_called_once()

    with patch.object(app, "_remember_editor_file") as remember:
        app._install_scene(candidate)
        with np.testing.assert_raises_regex(RuntimeError, "consumed"):
            app._install_scene(candidate)
        remember.assert_not_called()


def check_rollback(app, path, old_path):
    """Keep both dirty documents and the active renderer intact across failed Opens."""
    box = app.scene.add_mesh(
        "/Box", ke.geometry.create_cube_data(1), app.create_pbr_material()
    ).prim
    app.save_scene(old_path)
    scene = app.scene_edits.doc
    scene.ui("scene.set_local_transform", path="/Box", translation=[1, 0, 0])
    edit = app.open_motion()
    edit.command_doc.ui("motion.set_solver", lock_root=False)
    app.select_prim(box)
    app.playback_controller.set_playing(True)
    previous = app.project
    view = camera_get(app)
    renderer = app.get_scene_render_system()
    count = renderer.registration_count
    discard = {"Scene", "Edit"}

    def check_previous():
        assert app.project is previous and previous.motion is edit.document
        assert app._scene_path == str(old_path)
        assert app.scene_edits.doc is scene and scene.history.dirty
        assert app.tools["Edit"] is edit and edit.has_unsaved_edits()
        assert app.commands.documents["Edit"] is edit.command_doc
        assert app.active == "Edit" and app.playback_controller.playing
        assert app.playback_controller.get_targets() == [edit.timeline]
        assert app.get_selection().prim is box and camera_get(app) == view
        assert renderer.registration_count == count
        assert renderer.is_registered(box.get_render_component())
        assert app.scene.get_prim_at_path("/Rig") is None

    # Discard approval for one document cannot authorize the other.
    with np.testing.assert_raises_regex(RuntimeError, "Unsaved edits in Edit"):
        app._prepare_project(path, discard={"Scene"})

    # An independent draft can become dirty without a scene or clip revision.
    tool = Mock()
    tool.has_unsaved_edits.return_value = False
    with patch.dict(app.tools, Review=tool):
        pending = app._prepare_project(path, discard=discard)
        tool.has_unsaved_edits.return_value = True
        with np.testing.assert_raises_regex(RuntimeError, "Unsaved edits in Review"):
            app._install_project(pending)
    check_previous()

    # Invalid edit values fail in motion evaluation before any live tool retires.
    bad = path.with_name("bad.kproj")
    if not ke.scene.has_usd_support():
        viewport = dict(
            position=[3, 2, 5],
            target=[0, 0, 0],
            verticalFovDegrees=45,
            nearPlane=0.1,
            farPlane=200,
        )
        linked = LinkedScene("source.usda", "#usda 1.0\n", viewport)
        publish_project(bad, ProjectSnapshot(linked))
        with np.testing.assert_raises_regex(RuntimeError, "USE_USD=ON"):
            app._prepare_project(bad, discard=discard)
        check_previous()

    motion = MotionDocument(walking_clip()).capture(path.parent)
    motion.metadata["edits"]["keys"] = [dict(frame=0, channel=-1, value=[1, 2])]
    publish_project(bad, ProjectSnapshot(EMPTY, motion))
    with np.testing.assert_raises(ValueError):
        app._prepare_project(bad, discard=discard)
    check_previous()

    missing = SCENE.replace("color.png", "missing.png")
    publish_project(bad, ProjectSnapshot(missing))
    with np.testing.assert_raises_regex(ValueError, "Missing texture"):
        app._prepare_project(bad, discard=discard)
    check_previous()

    # The skin fails during initial sampling after native registration.
    singular = SCENE.replace("scale: [1, 1, 1]", "scale: [0, 1, 1]")
    publish_project(bad, ProjectSnapshot(singular))
    failed = app._prepare_project(bad, discard=discard)
    with np.testing.assert_raises_regex(ValueError, "singular skin transform"):
        app._install_project(failed)
    with np.testing.assert_raises_regex(RuntimeError, "consumed"):
        app._install_scene(failed.scene)
    check_previous()

    # A newer request, a committed change or a live gesture invalidates an Open.
    first = app._prepare_project(path, discard=discard)
    second = app._prepare_project(path, discard=discard)
    with np.testing.assert_raises_regex(RuntimeError, "superseded"):
        app._install_project(first)
    scene.ui("scene.set_state", path="/Box", visible=False)
    scene.ui("history.undo")
    with np.testing.assert_raises_regex(RuntimeError, "changed"):
        app._install_project(second)

    cancelled = app._prepare_project(path, discard=discard)
    assert app._editor_action("cancel", "")
    with np.testing.assert_raises_regex(RuntimeError, "superseded"):
        app._install_project(cancelled)

    pending = app._prepare_project(path, discard=discard)
    assert app.scene_edits.begin("transform", "/Box")
    with np.testing.assert_raises_regex(RuntimeError, "Finish the current edit"):
        app._install_project(pending)
    app.scene_edits.cancel()
    assert len(scene.history.past) == len(scene.history.future) == 1
    assert len(edit.document.history.past) == 1
    check_previous()


def check_async_open(app, directory):
    """Cancel both CPU work and a partial upload without publishing resources."""
    path = directory / "async.kproj"
    (directory / "triangle.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    image = directory / "color.png"
    Image.new("RGB", (2048, 2304), "blue").save(image)
    publish_project(path, ProjectSnapshot(SCENE))
    previous = app.project
    count = app.get_scene_render_system().registration_count
    owner = get_ident()
    entered, release = Event(), Event()
    prepare = PreparedProject.prepare

    def delayed(*args):
        assert get_ident() != owner
        entered.set()
        assert release.wait(5)
        return prepare(*args)

    with patch.object(PreparedProject, "prepare", delayed):
        try:
            job = app.open_project(path)
            app.update_and_draw()
            assert entered.wait(5)
            app.update_and_draw()
            assert app.files.cancel()
            assert app.commands.jobs[job]["status"] == "cancelled"
        finally:
            release.set()

    # The decoded RGBA image exceeds a single frame's byte budget.
    app.open_project(path)
    deadline = monotonic() + 10
    while app.files._stage != "uploading":
        assert app.files.job and monotonic() < deadline, app.files.error
        app.update_and_draw()
    assert app._editor_action("cancel", "")
    assert app.project is previous and app.scene.get_prim_at_path("/Static") is None
    assert app.get_scene_render_system().registration_count == count

    def expect_failure(message):
        current = app.project
        registrations = app.get_scene_render_system().registration_count
        job = app.open_project(path)
        deadline = monotonic() + 10
        while app.files.job:
            assert monotonic() < deadline
            app.update_and_draw()
        assert app.commands.jobs[job]["status"] == "failed" and app.project is current
        assert app.get_scene_render_system().registration_count == registrations
        assert message in app.files.error, app.files.error
        app.files.error = ""

    image.write_bytes(b"invalid")
    expect_failure("color.png")

    Image.new("RGB", (4, 2), "white").save(image)
    app.open_project(path)
    finish_project(app)
    assert app.get_scene_render_system().registration_count == 2
    assert app.scene.get_prim_at_path("/Rig/Skin").get_material().base_color_texture.width == 4

    # A late registration failure must also retire the candidate's GPU buffers.
    singular = SCENE.replace("scale: [1, 1, 1]", "scale: [0, 1, 1]")
    publish_project(path, ProjectSnapshot(singular))
    expect_failure("singular skin transform")

    # Embedded RGB must remain RGB in the archive after an RGBA strip upload.
    embedded = SCENE.replace(
        "source: color.png", "width: 2, height: 1, channels: 3, pixels: !!binary /wAAAP8A"
    )
    native = directory / "embedded.kscene"
    native.write_text(embedded)
    app.open_project(native)
    finish_project(app)
    assert app.scene.get_prim_at_path("/Static").get_material().base_color_texture.width == 2
    assert "channels: 3" in app._capture_scene(str(directory))

    clip = directory / "saved.npz"
    MotionDocument(walking_clip()).save(clip)
    app.open_motion_async(clip)
    finish_load(app)
    assert app.project.motion is not None, app.loading.error


def check_open(app, directory):
    check_native_install(app, directory)
    empty = directory / "empty.kproj"
    publish_project(empty, ProjectSnapshot(EMPTY))
    app._install_project(app._prepare_project(empty))
    old_id = app.project.id

    # The project folder differs from the working directory.
    (directory / "triangle.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    Image.new("RGB", (4, 2), "white").save(directory / "color.png")
    path = directory / "walk.kproj"
    motion = MotionDocument(walking_clip())
    motion.commit(Edits(keys=(PoseKey(3, -1, (1.0, 2.0, 3.0)),)))
    publish_project(path, ProjectSnapshot(SCENE, motion.capture(directory), ADDONS))

    observed = []

    def notify(editor, event):
        observed.append((event, editor.project.path, editor.project.motion))
        assert editor.project.addons == ADDONS
        assert editor.tools["Edit"].document is editor.project.motion
        assert editor.commands.documents["Edit"].session is editor.commands

    with (
        patch.object(app.registry, "notify", side_effect=notify),
        patch.object(app, "_remember_editor_file") as remember,
    ):
        check_rollback(app, path, directory / "old.kscene")
        assert app.project.path == empty and not observed
        remember.assert_not_called()
        previous_scene = app.scene_edits.doc
        previous_edit = app.tools["Edit"].command_doc

        # The prepared candidate owns the decoded data even if the file changes.
        candidate = app._prepare_project(path, discard={"Scene", "Edit"})
        publish_project(path, ProjectSnapshot(EMPTY))
        app._install_project(candidate)
        remember.assert_called_once_with(str(path))
        assert observed == [("on_scene_replaced", path, app.project.motion)]

    assert app.project.id != old_id and not app._scene_path
    assert previous_scene.session is None and previous_edit.session is None
    assert not app.has_selection() and not app.playback_controller.has_targets
    for doc in app.commands.documents.values():
        assert not doc.history.dirty and not doc.history.past and not doc.history.future

    assert app.up_axis == ke.UpAxis.Y
    assert camera_get(app)["position"] == [2, 3, 7]
    camera = app.get_camera()
    np.testing.assert_allclose(
        [camera.get_fov(), camera.get_near_plane(), camera.get_far_plane()],
        [38, 0.125, 240],
    )
    skin = app.scene.get_prim_at_path("/Rig/Skin")
    assert skin.get_material().base_color_texture.width == 4
    assert app.get_scene_render_system().is_registered(skin.get_render_component())
    assert app.get_scene_render_system().registration_count == 2
    app.update_and_draw()

    # A bound skeleton cannot be deleted by itself. The complete rig can.
    assert not app._editor_action("delete", "/Rig/Bones")
    assert not app.project.dirty
    snapshot = app._capture_scene(str(directory))
    assert app._editor_action("delete", "/Rig")
    assert app.get_scene_render_system().registration_count == 1
    app.update_and_draw()
    app.scene_edits.doc.ui("history.undo")
    app.update_and_draw()
    assert app.get_scene_render_system().is_registered(skin.get_render_component())
    assert app._capture_scene(str(directory)) == snapshot and not app.project.dirty

    # A failed preview can be retried without reopening or losing the clip.
    edit = app.tools["Edit"]
    assert edit.stage is None and edit.source.fps() == 30
    assert edit.edits == motion.edits
    np.testing.assert_allclose(edit.result.matrices[3, 0, :3, 3], [1, 2, 3])
    with patch.object(
        app, "create_standard_materials", side_effect=RuntimeError("GPU")
    ):
        with np.testing.assert_raises_regex(RuntimeError, "GPU"):
            app.activate("Edit")
    assert app.active == "Viewer" and edit.stage is None
    assert edit.document is app.project.motion and not app.scene_edits.history.dirty
    assert not app.playback_controller.has_targets
    app.activate("Edit")
    assert app.playback_controller.get_targets() == [edit.timeline]
    edit.command_doc.ui("motion.set_solver", lock_root=False)
    app.update_and_draw()

    app._install_project(app._prepare_project(empty, discard={"Edit"}))
    assert app.project.path == empty and app.project.motion is None
    assert not app.project.addons and not app.tools
    assert not app.playback_controller.has_targets and not app._scene_open_warning()
    assert set(app.commands.documents) == {"Scene"}

    # Ordinary scene loading retires pending projects and keeps its own file path.
    pending = app._prepare_project(empty)
    old_path = directory / "old.kscene"
    app.load_scene(old_path)
    assert app.project.path is None and app._scene_path == str(old_path)
    with np.testing.assert_raises_regex(RuntimeError, "superseded"):
        app._install_project(pending)


if __name__ == "__main__":
    with isolated_preferences() as directory:
        run_session(["--workspace", "Layout"], check_open, directory)
        run_session(["--workspace", "Layout"], check_async_open, directory)
    print("PASS: project Open, rollback and lazy motion preview")
