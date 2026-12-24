"""Verify linked USD edits, history and project relocation in the editor."""

from dataclasses import replace
import json
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from kangengine.animation._editing.motion_document import Edits, MotionDocument, PoseKey
from kangengine.animation._editing.sample_motion import walking_clip
from kangengine.app.mcp.control import camera_get

from editor_project_smoke import SCENE
from editor_workspace_smoke import finish_project, run_session
from remote_ui_smoke import isolated_preferences
from kangengine_editor.project_io import ProjectSnapshot, publish_project


SOURCE = """#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 0.01
    defaultPrim = "World"
)
def Xform "World" {
    custom int KE:sceneVersion = 1
    def Xform "Rig" {
        double3 xformOp:translate = (10, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Camera "Lens" {
            custom string KE:originalName = "Main Camera"
            double3 xformOp:translate = (2, 3, 4)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
    }
    def Mesh "Shape" (references = @./part.usda@</Part>) {}
    def DistantLight "Sun" {
        float inputs:intensity = 5
        float inputs:exposure = 2
    }
    def Xform "Group" {
        token visibility = "invisible"
        def Cube "Child" {}
    }
    def Xform "Off" (active = false) {
        def Cube "Child" {}
    }
    def Scope "Contents" {}
    def Xform "Moving" {
        double3 xformOp:translate.timeSamples = {2: (1,0,0), 10: (4,0,0)}
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"""
PART = """#usda 1.0
def Mesh "Part" {
    point3f[] points = [(0,0,0), (100,0,0), (0,100,0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
    uniform token subdivisionScheme = "none"
}
"""
CAMERA = "/Rig/Main Camera"
ADDONS = {"addons/Review/notes.json": b'{"version":1,"data":["kept"]}'}


def layer(app):
    return app._capture_usd()[1]


def check_history(app, directory):
    """A native drag is a preview until release, even for a renamed USD camera."""
    doc = app.scene_edits.doc
    camera = app.scene.get_prim_at_path(CAMERA)
    mesh = app.scene.get_prim_at_path("/Shape")
    component = mesh.get_render_component()
    empty = layer(app)
    assert empty.strip() == "#usda 1.0"
    app._view_scene_camera(CAMERA)
    assert layer(app) == empty and doc.history.revision == 0
    assert not app.scene_edits.begin("transform", "/Contents")
    assert not app.scene_edits.begin("transform", "/Moving")
    assert not app.scene_edits.begin("state", "/Off/Child")
    assert not app.scene_edits.begin("tint", "/Shape")
    with np.testing.assert_raises(ValueError):
        doc.ui("scene.set_state", path="/Shape", active=False)
    assert mesh.is_active() and not doc.history.dirty

    assert app._editor_action("transform", CAMERA)
    camera.set_local_translation((50, 3, 4))
    with np.testing.assert_raises_regex(RuntimeError, "current edit"):
        app.project.capture(app, directory / "busy.kproj")
    assert app._editor_action("cancel", "")
    app.scene_edits.finish()
    assert camera.get_local_translation().x == 2 and layer(app) == empty

    for x in (20, 50, 102):
        assert app._editor_action("transform", CAMERA)
        camera.set_local_translation((x, 3, 4))
    app.scene_edits.finish()
    assert doc.history.revision == 1 and len(doc.history.past) == 1
    moved = layer(app)
    assert "Lens" in moved and "Main Camera" not in moved
    assert camera.get_world_translation().x == 112
    doc.ui("history.undo")
    assert layer(app) == empty and not doc.history.dirty
    doc.ui("history.redo")
    assert layer(app) == moved and camera.get_world_translation().x == 112
    doc.ui("scene.set_state", path=CAMERA, visible=False)
    assert "invisible" in layer(app)
    doc.ui("history.undo")
    assert layer(app) == moved and camera.is_visible()

    # A failed second native write and failed layer commit both leave history intact.
    batch = [
        dict(command="scene.set_state", args=dict(path=path, visible=False))
        for path in ("/Shape", "/Group/Child")
    ]
    revision = doc.history.revision
    restore = app._restore_editor_prim

    def fail_second(path, value):
        if path == "/Group/Child" and not value.visible:
            raise ValueError("Second write failed")
        restore(path, value)

    for method, failure in (
        ("_restore_editor_prim", fail_second),
        ("_apply_usd_edits", ValueError("Layer write failed")),
    ):
        with patch.object(app, method, side_effect=failure):
            with np.testing.assert_raises_regex(ValueError, "write failed"):
                doc.ui("history.batch", commands=batch)
        assert layer(app) == moved and doc.history.revision == revision
        assert (
            mesh.is_visible()
            and app.scene.get_prim_at_path("/Group/Child").is_visible()
        )

    with patch.object(app, "_apply_usd_edits", side_effect=ValueError("failed")):
        assert app._editor_action("transform", CAMERA)
        camera.set_local_translation((5, 3, 4))
        with np.testing.assert_raises(ValueError):
            app.scene_edits.finish()
    assert camera.get_world_translation().x == 112 and layer(app) == moved

    doc.ui("history.batch", commands=batch)
    assert doc.history.revision == revision + 1 and not mesh.is_visible()
    doc.ui("history.undo")
    child = app.scene.get_prim_at_path("/Group/Child")
    assert child.is_visible() and not child.is_visible_in_hierarchy()
    assert layer(app) == moved
    doc.ui("history.redo")
    assert not mesh.is_visible() and mesh.is_active()
    assert app.get_scene_render_system().is_registered(component)
    assert mesh.get_render_component() is component
    doc.ui("scene.set_local_transform", path="/Shape", translation=[1, 2, 3])
    app.update_and_draw()


def check_failures(app, directory, snapshot):
    project = app.project
    doc = app.scene_edits.doc
    camera = app.scene.get_prim_at_path(CAMERA)
    app.select_prim(camera)
    view = camera_get(app)
    previous = layer(app)
    path = directory / "bad.kproj"
    for text in (
        "broken",
        "#usda 1.0\n( subLayers = [@part.usda@] )\n",
        '#usda 1.0\nover "World" (active = false) {}\n',
        '#usda 1.0\nover "World" {\n    token visibility = "invisible"\n}\n',
        previous.replace('"Lens"', '"Missing"'),
        previous.replace("double3 xformOp:translate", "float3 xformOp:translate"),
        previous.replace("token visibility", "asset visibility"),
        previous.replace("visibility", "points"),
    ):
        invalid = replace(snapshot.scene, edits=text)
        publish_project(path, replace(snapshot, scene=invalid))
        with np.testing.assert_raises(ValueError):
            app._prepare_project(path)
        assert app.get_selection().prim is camera and app.project is project
        assert app.scene_edits.doc is doc and layer(app) == previous
        assert camera_get(app) == view

    invalid = replace(
        snapshot.scene, viewport=dict(snapshot.scene.viewport, nearPlane=-1)
    )
    publish_project(path, ProjectSnapshot(invalid))
    with np.testing.assert_raises_regex(ValueError, "viewport"):
        app._prepare_project(path)
    missing = replace(snapshot.scene, source="unavailable.usda")
    publish_project(path, ProjectSnapshot(missing))
    with np.testing.assert_raises_regex(ValueError, "unavailable.usda"):
        app._prepare_project(path)

    broken = directory / "broken.usda"
    broken.write_text(SOURCE.replace("part.usda", "unavailable.usda"))
    with np.testing.assert_raises((ValueError, RuntimeError)):
        app._prepare_project(broken)
    unsupported = directory / "Assets" / "unsupported.usda"
    unsupported.write_text(
        SOURCE.replace('def Scope "Contents"', 'def Cone "Contents"')
    )
    with np.testing.assert_raises_regex(ValueError, "unsupported USD type"):
        app._prepare_project(unsupported)

    # A late failure after GPU registration must preserve the current USD session.
    (directory / "triangle.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    Image.new("RGB", (4, 2), "white").save(directory / "color.png")
    singular = SCENE.replace("scale: [1, 1, 1]", "scale: [0, 1, 1]")
    publish_project(path, ProjectSnapshot(singular))
    count = app.get_scene_render_system().registration_count
    with np.testing.assert_raises_regex(ValueError, "singular skin transform"):
        app._install_project(app._prepare_project(path))
    assert app.get_scene_render_system().registration_count == count

    with patch("pathlib.Path.replace", side_effect=OSError("Publication failed")):
        with np.testing.assert_raises_regex(OSError, "Publication failed"):
            publish_project(project.path, snapshot)
    candidate = app._prepare_project(project.path)
    assert app._editor_action("cancel", "")
    with np.testing.assert_raises_regex(RuntimeError, "superseded"):
        app._install_project(candidate)
    assert app.project is project and app.scene_edits.doc is doc
    assert app.get_selection().prim is camera and camera_get(app) == view
    assert layer(app) == previous
    app.update_and_draw()


def check_project(app, directory):
    folder = directory / "original"
    assets = folder / "Assets"
    assets.mkdir(parents=True)
    source = assets / "base.usda"
    part = assets / "part.usda"
    source.write_text(SOURCE)
    part.write_text(PART)
    app._install_project(app._prepare_project(source))
    assert app._has_linked_stage and not app._scene_path and app.project.path is None
    check_history(app, directory)

    app.project.motion = MotionDocument(walking_clip())
    app.project.motion.commit(Edits(keys=(PoseKey(3, -1, (1.0, 2.0, 3.0)),)))
    app.project.addons.update(ADDONS)
    app.set_camera_view(position=[250, 150, 350], target=[2, 3, 4])
    view = camera_get(app)
    path = folder / "layout.kproj"
    with patch.object(
        app, "_capture_scene", side_effect=AssertionError("native capture")
    ):
        snapshot = app.project.capture(app, path)
        publish_project(path, snapshot)
    with ZipFile(path) as archive:
        assert "scene.kscene" not in archive.namelist()
        assert archive.read("scene/edits.usda").decode() == layer(app)
        assert (
            json.loads(archive.read("project.json"))["scene"]["source"]
            == "Assets/base.usda"
        )

    app._install_project(app._prepare_project(path, discard={"Scene", "Edit"}))
    assert camera_get(app) == view and app.project.addons == ADDONS
    assert app.scene.get_prim_at_path(CAMERA).get_world_translation().x == 112
    assert not app.scene.get_prim_at_path("/Shape").is_visible()
    np.testing.assert_allclose(
        app.tools["Edit"].result.matrices[3, 0, :3, 3], [1, 2, 3]
    )
    check_failures(app, folder, snapshot)
    doc = app.scene_edits.doc
    doc.ui("scene.set_local_transform", path=CAMERA, translation=[7, 8, 9])
    doc.ui("history.undo")
    assert layer(app) == snapshot.scene.edits and not doc.history.dirty

    other = folder / "Layouts" / "copy.kproj"
    publish_project(other, app.project.capture(app, other))
    with ZipFile(other) as archive:
        link = json.loads(archive.read("project.json"))["scene"]["source"]
        assert link == "../Assets/base.usda"
    output = other.with_suffix(".usda")
    app._export_usd_layer(str(output))
    assert "../Assets/base.usda" in output.read_text() and app.project.path == path
    for protected in (source, part):
        with np.testing.assert_raises_regex(ValueError, "overwrite"):
            app._export_usd_layer(str(protected))
    assert source.read_text() == SOURCE and part.read_text() == PART

    # Recompose the same opinions over a denser asset with the same prim paths.
    dense = directory / "dense"
    (dense / "Assets").mkdir(parents=True)
    (dense / "Assets/base.usda").write_text(SOURCE)
    geometry = PART.replace("[3]", str([3] * 256)).replace(
        "[0,1,2]", str([0, 1, 2] * 256)
    )
    (dense / "Assets/part.usda").write_text(geometry)
    publish_project(dense / path.name, snapshot)
    app._install_project(app._prepare_project(dense / path.name))
    assert (
        app.project.capture(app, dense / path.name).scene.edits == snapshot.scene.edits
    )

    native = directory / "empty.kproj"
    publish_project(
        native, ProjectSnapshot("version: 1\nupAxis: Z\nmetersPerUnit: 1\nscene: {}\n")
    )
    app._install_project(app._prepare_project(native))
    assert not app._has_linked_stage
    relocated = folder.rename(directory / "moved")
    app._install_project(app._prepare_project(relocated / "Layouts/copy.kproj"))
    assert layer(app) == snapshot.scene.edits and camera_get(app) == view
    assert app.project.addons == ADDONS
    assert app.scene.get_prim_at_path("/Shape").get_local_translation().z == 3
    assert app.scene.get_prim_at_path(CAMERA).get_world_translation().x == 112
    np.testing.assert_allclose(
        app.tools["Edit"].result.matrices[3, 0, :3, 3], [1, 2, 3]
    )
    app.update_and_draw()


if __name__ == "__main__":
    with isolated_preferences() as directory:
        run_session(["--workspace", "Layout"], check_project, directory)
    print("PASS: linked USD edits, rollback and project relocation")
