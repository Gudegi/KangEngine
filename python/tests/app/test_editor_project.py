"""Exercise the editor archive without an App, window or external assets."""

from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import Mock, patch
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pytest

from kangengine.animation._editing.motion_document import (
    AxisKey,
    Edits,
    FBXSkin,
    Hinge,
    MotionDocument,
    PoseKey,
    Target,
)
from kangengine.animation._editing.motion_evaluator import evaluate
from kangengine.animation._editing.sample_motion import walking_clip

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from kangengine_editor.project_io import (
    LinkedScene,
    ProjectSnapshot,
    publish_project,
    read_project,
    write_project,
)
from kangengine_editor.animation.motion_editor import MotionEditor


SCENE = "version: 1\nupAxis: Y\nmetersPerUnit: 1\nscene: {}\n"
MANIFEST = {"format": "kangengine.project", "version": 1, "scene": {"kind": "native"}}
VIEW = dict(
    position=[3, 2, 5],
    target=[0, 0, 0],
    verticalFovDegrees=45,
    nearPlane=0.1,
    farPlane=200,
)
LINK = dict(kind="usd", source="../Assets/scene.usdc", viewport=VIEW)
LAYER = {
    "scene/edits.usda": '#usda 1.0\nover "Root" {\n    token visibility = "invisible"\n}\n'
}


def step_motion():
    """Move a single root joint one meter along X from frame 0 to frame 1."""
    metadata = dict(
        version=5,
        name="Step",
        fps=30,
        names=["Root"],
        parents=[-1],
        edits=dict(keys=[], targets=[], lock_root=True, hinges=[], smoothing=1.0),
    )

    arrays = dict(
        offsets=np.zeros((1, 3), dtype="<f8"),
        bind_wxyz=np.array([[1, 0, 0, 0]], dtype="<f8"),
        roots=np.array([[0, 0, 0], [1, 0, 0]], dtype="<f4"),
        local_wxyz=np.array([[[1, 0, 0, 0]], [[1, 0, 0, 0]]], dtype="<f4"),
    )
    return metadata, arrays


def project_fixture(
    manifest=MANIFEST, arrays=None, *, scene=SCENE, extra=None, compression=ZIP_STORED
):
    """Build a .kproj stream independently of the editor's writer."""
    stream = BytesIO()
    with ZipFile(stream, "w", compression=compression) as archive:
        archive.writestr("project.json", json.dumps(manifest))
        if scene is not None:
            archive.writestr("scene.kscene", scene)

        for name, array in (arrays or {}).items():
            with archive.open(f"motion/{name}.npy", "w") as entry:
                np.save(entry, array, allow_pickle=False)

        for name, data in (extra or {}).items():
            archive.writestr(name, data)

    stream.seek(0)
    return stream


def test_scene_only(tmp_path):
    path = tmp_path / "empty.kproj"
    path.write_bytes(project_fixture().getvalue())
    with path.open("rb") as stream:
        data = read_project(stream)
    assert data.scene == SCENE
    assert data.motion_metadata is None
    assert data.arrays == {}
    assert data.addons == {}

    publish_project(path, ProjectSnapshot(data.scene))
    with ZipFile(path) as archive:
        assert set(archive.namelist()) == {"project.json", "scene.kscene"}
        assert json.loads(archive.read("project.json")) == MANIFEST
        assert archive.read("scene.kscene") == SCENE.encode()


def test_linked_fixture(tmp_path):
    """Read a linked archive without requiring USD or opening its source."""
    manifest = dict(MANIFEST, scene=LINK)
    data = read_project(project_fixture(manifest, scene=None, extra=LAYER))
    assert data.scene == LinkedScene(LINK["source"], LAYER["scene/edits.usda"], VIEW)
    path = tmp_path / "layout.kproj"
    publish_project(path, ProjectSnapshot(data.scene))
    with ZipFile(path) as archive:
        assert set(archive.namelist()) == {"project.json", "scene/edits.usda"}
        assert json.loads(archive.read("project.json")) == manifest
        assert archive.read("scene/edits.usda") == data.scene.edits.encode()


@pytest.mark.parametrize(
    "descriptor",
    [
        {"kind": "usd"},
        dict(LINK, source=""),
        dict(LINK, source="scene.kscene"),
        dict(LINK, path="extra"),
        dict(LINK, viewport=None),
        dict(LINK, viewport=dict(VIEW, position=[1, 2])),
        dict(LINK, viewport=dict(VIEW, target=["1", 2, 3])),
        dict(LINK, viewport=dict(VIEW, nearPlane=True)),
        dict(LINK, viewport=dict(VIEW, farPlane=float("inf"))),
    ],
)
def test_invalid_linked_manifest(descriptor):
    manifest = dict(MANIFEST, scene=descriptor)
    with pytest.raises(ValueError):
        read_project(project_fixture(manifest, scene=None, extra=LAYER))


def test_mixed_or_missing_scene_payload():
    manifest = dict(MANIFEST, scene=LINK)
    for extra in (None, LAYER):
        with pytest.raises(ValueError):
            read_project(project_fixture(manifest, extra=extra))


def test_step_without_source_file(tmp_path):
    meta, arrays = step_motion()
    data = read_project(project_fixture(dict(MANIFEST, motion=meta), arrays))
    doc = MotionDocument.from_snapshot(data.motion_metadata, data.arrays, tmp_path)

    assert doc.source.num_frames() == 2
    assert doc.source.fps() == 30
    assert doc.source.sample(1 / 30, loop=False).root_translation().x == 1
    assert doc.edits == Edits(smoothing=1.0)
    assert not doc.history.dirty


def test_walk_capture_and_reopen(tmp_path):
    """Reopen the captured pose even if the live document changed before publication."""
    doc = MotionDocument(walking_clip())
    foot = tuple(doc.source.global_positions()[30, 5].tolist())
    edits = Edits(
        keys=(
            PoseKey(0, -1, (1.0, 0.9, 0), "cubic", out_slope=(0.1, None, None)),
            PoseKey(8, -1, (0.0, 0.9, 0)),
            AxisKey(12, 25.0, "cubic", out_slope=0.5, channel=1, axis=0),
            AxisKey(22, 0.0, in_slope=-1.0, channel=1, axis=0),
        ),
        targets=(Target(30, 5, foot, 30, 34, pinned=True),),
        hinges=(Hinge(4, (1, 0, 0), 0, 2.6),),
        lock_root=False,
        smoothing=0.5,
    )
    doc.commit(edits)
    before = evaluate(doc.source, edits)

    # A later edit must stay dirty and out of the pending save.
    captured = doc.capture(tmp_path)
    doc.commit(replace(edits, lock_root=True))
    addons = {"addons/Review/notes.json": b'{ "version": 7, "data": [1,2] }\n'}
    path = tmp_path / "walk.kproj"
    publish_project(path, ProjectSnapshot(SCENE, captured, addons))
    assert doc.history.dirty
    assert doc.edits is not captured.edits

    # Check the wire format independently of read_project.
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        assert all(info.compress_type == ZIP_STORED for info in archive.infolist())
        assert set(archive.namelist()) == {
            "scene.kscene",
            "project.json",
            *addons,
            "motion/offsets.npy",
            "motion/bind_wxyz.npy",
            "motion/roots.npy",
            "motion/local_wxyz.npy",
        }

    with path.open("rb") as stream:
        data = read_project(stream)
    assert data.addons == addons
    assert data.scene == SCENE
    for name, array in captured.arrays.items():
        np.testing.assert_array_equal(data.arrays[name], array, strict=True)

    # The restored document starts clean and evaluates to the captured poses.
    restored = MotionDocument.from_snapshot(data.motion_metadata, data.arrays, tmp_path)
    assert restored.edits == edits
    assert restored.matches_rig(doc.source.skeleton_tree)
    assert not restored.history.dirty
    assert not restored.history.past
    after = evaluate(restored.source, restored.edits)
    np.testing.assert_allclose(after.matrices, before.matrices)


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5])
def test_import_legacy_single_frame(tmp_path, version):
    meta, arrays = step_motion()
    meta.update(version=version, fps=29.97, name="회전")
    if version == 1:
        del meta["edits"]["smoothing"]
        del meta["edits"]["hinges"]

    arrays["roots"] = arrays["roots"][:1]
    arrays["bind_wxyz"][0] = [0.5, 0.5, -0.5, 0.5]
    arrays["local_wxyz"] = arrays["bind_wxyz"][None].astype("<f4")
    path = tmp_path / "old.npz"
    np.savez(path, metadata=json.dumps(meta), **arrays)

    # The NPZ loader migrates old versions before the editor captures a project.
    original = MotionDocument.load(path)
    stream = BytesIO()
    write_project(stream, ProjectSnapshot(SCENE, original.capture(tmp_path)))
    data = read_project(stream)
    assert data.motion_metadata["version"] == 5

    restored = MotionDocument.from_snapshot(data.motion_metadata, data.arrays, tmp_path)
    assert restored.source.fps() == pytest.approx(29.97)
    assert restored.source.num_frames() == 1
    assert restored.source.motion_name() == "회전"
    assert restored.edits == original.edits
    assert restored.matches_rig(original.source.skeleton_tree)
    np.testing.assert_array_equal(
        restored.source.local_rotations_wxyz(), arrays["local_wxyz"]
    )


@pytest.mark.parametrize("missing", [True, False])
def test_unavailable_skin_keeps_link_on_save_as(tmp_path, missing):
    skin = FBXSkin(str(tmp_path / "person.fbx"), 0.01, clip_index=2)
    original = MotionDocument(walking_clip(), skin=skin)
    first = tmp_path / "linked.kproj"
    publish_project(first, ProjectSnapshot(SCENE, original.capture(first.parent)))
    with first.open("rb") as stream:
        data = read_project(stream)
    assert data.motion_metadata["skin"]["path"] == "person.fbx"

    # Both a missing FBX and an incompatible rig fall back to the stored skeleton.
    doc = MotionDocument.from_snapshot(data.motion_metadata, data.arrays, first.parent)
    app = Mock()
    app.scene.get_prim_at_path.return_value = None
    editor = MotionEditor(app, doc)
    editor.stage = Mock(path="/Preview")

    if not missing:
        Path(skin.path).touch()
    with patch("kangengine_editor.animation.motion_editor.read_clip") as load:
        load.return_value.motion.skeleton_tree.node_names.return_value = ["Other"]
        editor._setup_skin(None)
        assert load.called == (not missing)
    assert editor.surface is None
    assert "skeleton only" in editor.status
    assert doc.skin == skin
    assert doc.matches_rig(original.source.skeleton_tree)

    # Save As must keep pointing at the original FBX outside the new folder.
    other = tmp_path / "elsewhere" / "copy.kproj"
    publish_project(other, ProjectSnapshot(SCENE, doc.capture(other.parent)))
    with other.open("rb") as stream:
        assert read_project(stream).motion_metadata["skin"]["path"] == skin.path


@pytest.mark.parametrize(
    "invalid",
    [
        dict(scene=None),
        dict(manifest=dict(MANIFEST, version=2)),
        dict(manifest=dict(MANIFEST, scene={"kind": "unknown"})),
        dict(manifest=dict(MANIFEST, scene={"kind": "native", "source": "a.usd"})),
        dict(extra={"scene/edits.usda": b"#usda 1.0\n"}),
        dict(manifest=dict(MANIFEST, unknown=1)),
        dict(manifest=dict(MANIFEST, motion={})),
        dict(extra={"motion/roots.npy": b""}),
        dict(compression=ZIP_DEFLATED),
        dict(extra={"addons/../x.json": b""}),
        dict(extra={"addons/a/../../file": b""}),
        dict(extra={"/scene.kscene": b""}),
        dict(extra={"addons/a/foo/bar.json": b""}),
    ],
)
def test_reject_invalid_layout(invalid):
    with pytest.raises(ValueError):
        read_project(project_fixture(**invalid))


def test_duplicate_truncated_and_corrupt():
    with pytest.warns(UserWarning, match="Duplicate"):
        duplicate = project_fixture(extra={"scene.kscene": SCENE})
    with pytest.raises(ValueError, match="Duplicate"):
        read_project(duplicate)

    # Remove the ZIP end record or change scene bytes without updating the CRC.
    raw = project_fixture().getvalue()
    for broken in (raw[:-22], raw.replace(b"upAxis: Y", b"upAxis: Z")):
        with pytest.raises(BadZipFile):
            read_project(BytesIO(broken))


def test_reject_invalid_zip_directory():
    raw = project_fixture().getvalue()
    start = raw.index(b"PK\x01\x02")

    # Encrypted flag, then uncompressed size inconsistent with the stored entry.
    for offset, replacement in ((8, b"\x01\x00"), (24, b"\xff\xff\xff\x7f")):
        broken = bytearray(raw)
        broken[start + offset : start + offset + len(replacement)] = replacement
        with pytest.raises(ValueError):
            read_project(BytesIO(broken))


@pytest.mark.parametrize(
    "name,invalid",
    [
        ("roots", np.zeros((0, 3), "<f4")),
        ("roots", np.zeros((2, 3), "<f8")),
        ("roots", np.zeros((2, 3), ">f4")),
        ("roots", np.asfortranarray(np.zeros((2, 3), "<f4"))),
        ("local_wxyz", np.zeros((3, 1, 4), "<f4")),
        ("bind_wxyz", np.ones((1, 3), "<f8")),
        ("offsets", np.zeros((2, 3), "<f8")),
    ],
)
def test_reject_array_layout(name, invalid):
    meta, arrays = step_motion()
    arrays[name] = invalid
    with pytest.raises(ValueError, match=name):
        read_project(project_fixture(dict(MANIFEST, motion=meta), arrays))


@pytest.mark.parametrize(
    "dtype,shape,reason",
    [
        ("<f4", (10**12, 3), "byte count"),
        ("|O", (2, 3), "dtype"),
    ],
)
def test_bad_npy_rejected_before_allocation(dtype, shape, reason):
    meta, arrays = step_motion()
    del arrays["roots"]

    # A header alone can declare an array much larger than the stored entry.
    header = BytesIO()
    np.lib.format.write_array_header_1_0(
        header, dict(descr=dtype, fortran_order=False, shape=shape)
    )
    stream = project_fixture(
        dict(MANIFEST, motion=meta),
        arrays,
        extra={"motion/roots.npy": header.getvalue()},
    )

    with patch.object(np, "load", side_effect=AssertionError("unexpected allocation")):
        with pytest.raises(ValueError, match=reason):
            read_project(stream)


@pytest.mark.parametrize(
    "change",
    [
        dict(parents=[0]),
        dict(parents=[-1, 0]),
        dict(fps=0),
        dict(fps=float("inf")),
        dict(version=6),
        dict(keys=[dict(frame=-1, channel=0)]),
        dict(keys=[dict(frame=0, channel=-2)]),
        dict(keys=[dict(frame=0, channel=1)]),
        dict(keys=[dict(frame=0, channel=-1, axis=3)]),
        dict(targets=[dict(joint=0, frame=0, start=0, end=3)]),
        dict(targets=[dict(joint=0, frame=1, start=0, end=1)]),
        dict(hinges=[dict(joint=1)]),
    ],
)
def test_reject_invalid_motion(change):
    meta, arrays = step_motion()
    for key, value in change.items():
        record = meta if key in meta else meta["edits"]
        record[key] = value

    with pytest.raises(ValueError):
        read_project(project_fixture(dict(MANIFEST, motion=meta), arrays))


def test_failed_publication_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "walk.kproj"
    previous = project_fixture().getvalue()
    path.write_bytes(previous)
    capture = MotionDocument(walking_clip()).capture(tmp_path)
    snapshot = ProjectSnapshot(SCENE, capture)

    # Fail during serialization while the temporary archive is still open.
    capture.metadata["fps"] = float("nan")
    with pytest.raises(ValueError):
        publish_project(path, snapshot)
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]

    # Fail at replacement after the temporary archive is complete.
    def fail_replace(self, destination):
        assert self.parent == path.parent
        assert destination == path
        with ZipFile(self) as archive:
            assert archive.testzip() is None
        raise OSError("Cannot publish project")

    capture.metadata["fps"] = 30
    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="Cannot publish"):
        publish_project(path, snapshot)
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]
