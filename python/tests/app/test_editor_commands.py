"""Exercise one command path from direct edits, UI and serialized automation."""

from pathlib import Path
import sys
from unittest.mock import Mock, patch

import numpy as np
import pytest

import kangengine as ke
from kangengine._edit_history import EditHistory
from kangengine.animation._editing.motion_document import Edits, Target, pose_keys
from kangengine.animation._editing.sample_motion import walking_clip

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from kangengine_editor import ui
from kangengine_editor.animation.motion_editor import MotionDocument, MotionEditor
from kangengine_editor.commands import Command, Commands, _EVENT_LIMIT


def request(doc, command, args, request_id="req"):
    return dict(app_session_id="app", request_id=request_id, command=command, args=args,
                document_id=doc.id, expected_revision=doc.history.revision)


def test_motion_inspection_maps_meters_to_z_up_centimeters():
    app = Mock(up_axis=ke.UpAxis.Z, preview_units_per_meter=100.0)
    editor = MotionEditor(app, MotionDocument(walking_clip()))
    doc = editor.command_doc
    motion = doc.session.query("editor_inspect", document_id=doc.id)["state"]
    assert motion["up_axis"] == "Y" and motion["length_unit"] == "meter"
    np.testing.assert_allclose(
        np.asarray(motion["motion_to_scene"]) @ [-0.21, 1, -0.3, 1], [-21, 30, 100, 1]
    )


def test_contacts_are_views_and_pin_is_undoable(tmp_path):
    app = Mock(up_axis=ke.UpAxis.Y, preview_units_per_meter=1.0)
    editor = MotionEditor(app, MotionDocument(walking_clip()))
    doc = editor.command_doc
    commands = doc.session
    assert editor.contacts.data is None
    show = request(doc, "motion.set_contacts", dict(enabled=True))
    receipt = commands.remote("app", show)
    assert receipt["status"] == "displayed" and receipt["revision"] == 0
    state = commands.query("editor_inspect", document_id=doc.id, limit=1)["state"]["contacts"]
    assert state["interval_count"] > 1
    span, = state["intervals"]
    foot = editor.names.index("LeftFoot")
    assert span == dict(joint=foot, start=0, end=16)
    assert state["probes"][0]["planted"]
    assert editor.contacts.interval(foot, 16) is None
    assert editor.contacts.nearest(foot, 16) == (0, 16)
    samples = editor.contacts.data
    doc.ui("motion.set_contacts", speed=0.4)
    assert editor.contacts.data is samples and not editor.has_unsaved_edits()
    with pytest.raises(ValueError, match="height"):
        doc.ui("motion.set_contacts", height=-1)
    with pytest.raises(ValueError, match="detected"):
        doc.ui("motion.pin_contact", joint=foot, frame=24)
    doc.ui("motion.set_contacts", speed=0.35)
    pin = request(doc, "motion.pin_contact", dict(joint=foot, frame=5), "pin")
    result = commands.remote("app", pin)
    assert result["status"] == "applied" and commands.remote("app", pin) == result
    assert editor.contacts.data is not samples
    target, = editor.edits.targets
    assert target.pinned and (target.start, target.end, target.frame) == (0, 16, 5)
    editor.document.save(tmp_path / "contact.npz")
    assert MotionDocument.load(tmp_path / "contact.npz").edits == editor.edits
    with pytest.raises(ValueError, match="already"):
        doc.ui("motion.pin_contact", joint=foot, frame=5)
    doc.ui("history.undo")
    assert not editor.edits.targets
    doc.ui("motion.set_contacts", enabled=False)
    assert not editor.contacts.inspect(0, 5)["intervals"]
    doc.ui("history.redo")
    assert editor.edits.targets == (target,)


def test_contacts_require_mapped_joints():
    motion = Mock()
    motion.node_names.return_value = ["Hips", "Spine"]
    contacts = ui.MotionContacts(motion, Mock())
    doc = Commands().open("Review", None, contacts.commands())
    with pytest.raises(ValueError, match="No foot"):
        doc.ui("motion.set_contacts", enabled=True)
    motion.global_positions.assert_not_called()


def test_contact_rows_follow_shared_grid_and_visibility():
    panel = Mock(_motion_id=1)
    panel._frame_spec.return_value = (360, 60.0)
    panel.loop.return_value = True
    contacts = ui.MotionContacts(walking_clip(), panel)
    doc = Commands().open("Review", None, contacts.commands())
    doc.ui("motion.set_contacts", enabled=True)
    contacts.sync_timeline()
    contacts.sync_timeline()
    panel._set_contact_rows.assert_called_once()
    rows = dict(panel._set_contact_rows.call_args.args[0])
    assert (0, 31) in rows["LeftFoot"] and (180, 211) in rows["LeftFoot"]
    panel.loop.return_value = False
    contacts.sync_timeline()
    rows = dict(panel._set_contact_rows.call_args.args[0])
    assert (180, 211) not in rows["LeftFoot"]
    contacts.sync_timeline(visible=False)
    panel._set_contact_rows.assert_called_with([])
    contacts.sync_timeline()
    assert panel._set_contact_rows.call_args.args[0]


def test_mirror_preview_and_export_are_not_edits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = walking_clip()
    previews = []
    mirror = ui.MotionMirror(source, preview=previews.append, remote=True)
    commands = Commands()
    doc = commands.open("Viewer", None, mirror.commands(), inspect=mirror.inspect)
    info = commands.query("editor_inspect", document_id=doc.id, offset=1, limit=1)["state"]
    assert info["pair_count"] == 6 and info["pairs"] == [("LeftKnee", "RightKnee")]
    preview = request(doc, "motion.preview_mirror", dict(enabled=True))
    assert commands.remote("app", preview)["mirrored"]
    doc.ui("motion.preview_mirror", enabled=False)
    doc.ui("motion.preview_mirror", enabled=True)
    assert previews == [mirror.mirrored(), source, previews[0]]
    export = request(doc, "motion.export_mirrored", dict(filename="walk.bvh", both=True), "both")
    receipt = commands.remote("app", export)
    assert receipt["status"] == "exported"
    assert commands.remote("app", export) == receipt
    assert [Path(p).name for p in receipt["paths"]] == ["walk.bvh", "walk_mirrored.bvh"]
    assert not doc.history.past and not doc.history.dirty and doc.history.revision == 0
    commands.close("Viewer")
    assert commands.remote("app", dict(preview, request_id="closed"))["code"] == "STALE_DOCUMENT"


def test_mirror_exports_only_committed_evaluations(tmp_path, monkeypatch):
    from kangengine.asset import BVHLoader

    monkeypatch.chdir(tmp_path)
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    doc = editor.command_doc
    editor.mirror.mirrored()
    doc.ui("motion.put_keys", keys=[dict(frame=12, channel=-1, value=[1, 2, 3])])
    doc.ui("motion.set_solver", lock_root=False)
    doc.ui("history.undo")
    before = doc.info()
    export = request(doc, "motion.export_mirrored", dict(filename="edited.bvh"))
    reply = doc.session.remote("app", export)
    result = BVHLoader.load_motion(bvh_path=reply["paths"][0], scale=1, has_armature_joint=False)
    np.testing.assert_allclose(result.root_translations()[12], [-1, 2, 3])
    assert doc.info() == before and before["dirty"] and before["redo"]
    editor.result.failed[12] = True
    with pytest.raises(ValueError, match="IK failed"):
        doc.ui("motion.export_mirrored", filename="failed.bvh")
    assert not Path("failed.bvh").exists()


def test_mirror_rejects_unsafe_or_partial_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mirror = ui.MotionMirror(walking_clip(), remote=True)
    commands = Commands()
    doc = commands.open("Viewer", None, mirror.commands())
    for filename in ("../escape.bvh", str(tmp_path / "escape.bvh"), "bad.npz"):
        req = request(doc, "motion.export_mirrored", dict(filename=filename), filename)
        assert commands.remote("app", req)["code"] == "INVALID_ARGUMENT"
    with pytest.raises(ValueError, match="Only edits"):
        doc.ui("history.batch", commands=[
            dict(command="motion.export_mirrored", args=dict(filename="walk.bvh"))
        ])
    sibling = tmp_path / "walk_mirrored.bvh"
    sibling.write_bytes(b"existing")
    with pytest.raises(ValueError, match="exists"):
        doc.ui("motion.export_mirrored", filename="walk.bvh", both=True)
    assert sibling.read_bytes() == b"existing" and not Path("walk.bvh").exists()


def test_motion_transaction_and_replay(tmp_path, monkeypatch):
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    doc = editor.command_doc
    commands = doc.session
    h = doc.history
    doc.ui("motion.put_keys", keys=[
        dict(frame=f, channel=3, value=[1, 0, 0, 0]) for f in (12, 18)
    ])
    editor.document.save(tmp_path / "saved.npz")
    assert not h.dirty
    move = request(doc, "motion.move_keys", dict(
        keys=[dict(kind="pose", frame=12, channel=3)], delta_frames=4
    ))
    receipt = commands.remote("app", move)
    assert receipt["changes"] == [
        dict(kind="pose", channel=3, before_frame=12, after_frame=16)
    ]
    assert h.dirty and editor.result.edits is h.state
    assert commands.remote("app", move) == receipt
    assert h.revision == 2
    result = editor.result
    with monkeypatch.context() as patch:
        patch.setattr(doc, "prepare", Mock(side_effect=ValueError("IK failed")))
        failure = commands.execute(doc.id, "history.undo")
        assert failure["code"] == "EVALUATION_FAILED"
    assert h.revision == 2 and not h.future and editor.result is result
    undo = commands.remote("app", request(doc, "history.undo", {}, "undo"))
    assert undo["transaction_id"] == receipt["transaction_id"]
    assert not h.dirty and h.revision == 3
    assert commands.remote("app", dict(move, request_id="late"))["code"] == "REVISION_CONFLICT"

    collision = dict(command="motion.move_keys", args=dict(move["args"], delta_frames=6))
    batch = [dict(command="motion.set_solver", args=dict(lock_root=False)), collision]
    rejected = commands.execute(doc.id, "history.batch", {"commands": batch})
    assert rejected["item_index"] == 1 and h.state.lock_root and h.future
    doc.ui("history.redo")
    assert h.state.key(16, 3)
    doc.ui("history.undo")
    doc.ui("motion.set_solver", smoothing=4)
    assert not h.future and h.dirty
    with pytest.raises(ValueError):
        editor.document.save(tmp_path / "bad.bvh")
    assert h.dirty
    reopened = MotionDocument.load(tmp_path / "saved.npz")
    assert not reopened.history.past and reopened.edits.key(12, 3)


@pytest.mark.parametrize("mode", ["single", "step", "linear", "ease", "cubic"])
def test_addon_curve_insertion_preserves_shape_and_outer_tangents(mode):
    keys = [
        ui.CurveKey(2, 0, "cubic"), ui.CurveKey(9, 3, mode, out_slope=0.8),
        ui.CurveKey(25, 7, "cubic"), ui.CurveKey(36, 8),
    ]
    samples = np.sin(np.arange(40))
    curve = ui.ScalarCurve(keys)
    before = samples.copy()
    coverage = curve.apply(before)
    assert coverage[18] == curve.covers(18) == (mode != "single")
    changes = curve.insert(18, source_value=before[18])
    merged = {key.frame: key for key in keys}
    merged.update((key.frame, key) for key in changes)
    updated = ui.ScalarCurve(merged.values())
    assert updated.covers(18) and len(updated.keys) == 5
    updated.apply(samples)
    np.testing.assert_allclose(samples, before, atol=1e-12)


def test_angular_insert_keeps_short_arc_and_untouched_source():
    curve = ui.ScalarCurve([ui.CurveKey(3, 179, "ease"), ui.CurveKey(13, -179)], angular=True)
    before = np.zeros(20)
    curve.apply(before)
    assert abs(before[8]) == 180
    after = np.zeros_like(before)
    ui.ScalarCurve(curve.insert(8), angular=True).apply(after)
    np.testing.assert_allclose(after, before, atol=1e-10)


def test_axis_keys_preserve_other_components_and_sparse_motion(tmp_path):
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    doc = editor.command_doc
    channels = editor.channels
    channels.view = "Curves"
    editor.interpolation = "cubic"
    joint = editor.joint_idx
    source = channels.samples(editor).copy()
    for frame, value in ((18, -5), (46, -18), (30, 23)):
        channels.put(editor, frame, value)
    edited = channels.samples(editor)
    np.testing.assert_allclose(edited[:, 1:], source[:, 1:], atol=1e-4)
    np.testing.assert_array_equal(edited[:18], source[:18])
    np.testing.assert_array_equal(edited[47:], source[47:])
    assert set(editor.result.locked) == set(range(18, 47))

    before = editor.edits
    matrices = editor.result.matrices
    args = dict(frame=27, channel=joint, axis=0)
    reply = doc.session.remote("app", request(doc, "motion.insert_key", args))
    assert reply["revision"] == 4
    assert editor.edits.key(27, joint, 0).in_slope == pytest.approx(2.625)
    np.testing.assert_allclose(editor.result.matrices, matrices, atol=1e-5)
    doc.ui("history.undo")
    assert editor.edits == before
    doc.ui("history.redo")
    channels.axis = "Y"
    channels.put(editor, 27, 10)
    channels.put(editor, 35, -10)
    np.testing.assert_allclose(channels.samples(editor)[:, [0, 2]], edited[:, [0, 2]], atol=1e-4)
    editor._move_keys({("Rotation", 27)}, 3)
    assert editor.edits.key(30, joint, 1).value == 10
    assert editor.edits.key(30, joint, 0).value == 23
    assert editor.edits.key(27, joint, 0)
    editor._remove_keys({("Rotation", 30)})
    assert editor.edits.key(30, joint, 0) and not editor.edits.key(30, joint, 1)
    editor.document.save(tmp_path / "axes.npz")
    restored = MotionEditor(Mock(), MotionDocument.load(tmp_path / "axes.npz"))
    assert restored.edits == editor.edits
    np.testing.assert_allclose(restored.result.matrices, editor.result.matrices, atol=1e-5)


def test_axis_insert_on_reference_and_pose_overlay():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    channels = editor.channels
    channels.view, channels.track = "Curves", "Root"
    original = editor.result.matrices
    channels.insert(editor, 7)
    channels.insert(editor, 20)
    np.testing.assert_array_equal(editor.result.matrices, original)
    assert set(editor.result.locked) == {7, 20}
    editor.command_doc.ui("motion.put_keys", keys=[
        dict(frame=7, channel=-1, value=[1, 2, 3], interpolation="linear"),
        dict(frame=20, channel=-1, value=[4, 5, 6]),
    ])
    root = channels.samples(editor)
    np.testing.assert_allclose(root[7, 1:], [2, 3])
    np.testing.assert_allclose(root[7, 0], editor.source.root_translations()[7, 0])
    channels.insert(editor, 12)
    np.testing.assert_allclose(channels.samples(editor), root)
    channels.view = "Channels"
    editor._sync_key_tracks()
    label = editor.tracks.labels["Root", 0]
    assert len(editor._picked_keys({(label, 7)})) == 2
    editor._move_keys({(label, 7)}, 1)
    assert editor.edits.key(8, -1) and editor.edits.key(8, -1, 0)


@pytest.mark.parametrize("rotation", [False, True])
@pytest.mark.parametrize("drag", [False, True])
def test_pose_component_edit_preserves_underlying_axis(rotation, drag):
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    channels = editor.channels
    channels.view, channels.layer = "Curves", "Pose"
    channels.track = "Rotation" if rotation else "Root"
    channel = channels.channel(editor)
    value = [1, 0, 0, 0] if rotation else [1, 2, 3]
    doc = editor.command_doc
    doc.ui("motion.put_keys", keys=[
        dict(frame=12, channel=channel, value=value),
        dict(frame=12, channel=channel, axis=1, value=4),
    ])
    editor._sync_key_tracks()
    if drag:
        selection = {(channels.track, 12)}
        preview = editor._preview_keys(selection, 0, 1.5)
        editor._move_keys(selection, 0, 1.5)
        np.testing.assert_allclose(channels.samples(editor)[:, 0], preview, atol=1e-5)
    else:
        channels.put(editor, 12, 1.5)
    assert channels.samples(editor)[12, 1] == pytest.approx(4)
    doc.ui("motion.remove_keys", keys=[dict(kind="axis", channel=channel, axis=1, frame=12)])
    expected = [1.5, 0, 0] if rotation else [2.5 if drag else 1.5, 2, 3]
    np.testing.assert_allclose(channels.samples(editor)[12], expected, atol=1e-5)


def test_insert_only_rejects_new_locks_inside_ik_window():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    editor.channels.view = "Curves"
    joint = editor.joint_idx
    position = editor.source.global_positions()[10, joint] + [0.01, -0.02, 0.04]
    editor.command_doc.ui("motion.put_target", start=9, end=14, frame=10, joint=joint,
                          position=position.tolist(), pinned=True)
    before = editor.result.matrices.copy()
    with pytest.raises(ValueError, match="joint lock"):
        editor.channels.insert(editor, 10)
    editor.channels.insert(editor, 14)
    editor.channels.insert(editor, 80)
    np.testing.assert_allclose(editor.result.matrices, before, atol=1e-5)


def test_batch_insert_uses_previous_changes_and_rejects_invalid_axis():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    doc = editor.command_doc
    doc.ui("history.batch", commands=[
        dict(command="motion.put_keys", args=dict(keys=[
            dict(channel=-1, axis=0, frame=10, value=0, interpolation="ease"),
            dict(channel=-1, axis=0, frame=30, value=4),
        ])),
        dict(command="motion.insert_key", args=dict(channel=-1, axis=0, frame=15)),
    ])
    assert editor.edits.key(15, -1, 0).value == pytest.approx(0.625)
    with pytest.raises(ValueError, match="axis"):
        doc.ui("motion.insert_key", channel=-1, axis=3, frame=20)
    doc.ui("history.undo")
    assert not editor.edits.keys


def test_fk_gizmo_changes_displayed_axis_inside_cubic_span():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    editor.mode, editor.interpolation = "FK", "cubic"
    editor.channels.view = "Curves"
    for frame in (10, 20):
        editor.channels.put(editor, frame, 5)
    editor._seek(15)
    joint = editor.joint_idx
    matrix = editor.result.matrices[15, editor.parents[joint]].copy()
    editor._commit(editor._drag_edits(matrix))
    np.testing.assert_allclose(editor.channels.samples(editor)[15], [0, 0, 0], atol=1e-4)
    assert editor.edits.key(15, joint, 0)
    editor.command_doc.ui("history.undo")
    assert editor.channels.samples(editor)[15, 0] == pytest.approx(5, abs=1e-4)


def test_channel_curve_edits_round_trip(tmp_path):
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    doc = editor.command_doc
    channels = editor.channels
    channels.view = "Curves"
    joint = editor.joint_idx
    channels.track = "Root"
    channels.axis = "Y"
    channels.put(editor, 12, 1.125)
    root = editor.edits.key(12, -1, 1)
    assert root.value == 1.125
    assert channels.samples(editor)[12, 1] == pytest.approx(1.125)

    channels.track = "Rotation"
    editor._sync_key_tracks()
    for frame, angle in ((12, 10), (24, 40), (36, 55)):
        channels.put(editor, frame, angle)
    before = editor.edits
    selection = {("Rotation", 12), ("Rotation", 24)}
    assert editor.key_tracks.selection == {("Rotation", 36)}
    with pytest.raises(ValueError, match="already"):
        editor._validate_move(selection, 12, 5)
    with pytest.raises(ValueError, match="rotation"):
        editor._validate_move(selection, 0, 80)

    bounds = editor.timeline.panel._curve_bounds()
    assert bounds[0] <= 55 <= bounds[1]
    revision = doc.history.revision
    first = editor._preview_keys(selection, 2, 3)
    assert first[26] == pytest.approx(43, abs=1e-4)
    editor._preview_keys(selection, 0, 0)
    assert editor.display_result is editor.result and editor.edits is before
    preview = editor._preview_keys(selection, 3, 5)
    pose = editor.display_result.matrices[27].copy()
    assert doc.history.revision == revision and editor.edits is before
    assert editor.timeline.panel._curve_bounds() == bounds
    editor._move_keys(selection, 3, 5)
    editor._sync_key_tracks()
    assert editor.timeline.panel._curve_bounds() == bounds
    assert doc.history.revision == revision + 1 and editor.key_preview is None
    np.testing.assert_allclose(editor.result.matrices[27], pose, atol=1e-5)
    assert editor.edits.key(12, -1, 1) == root and not editor.edits.key(12, joint, 1)
    samples = channels.samples(editor)
    np.testing.assert_allclose(preview, samples[:, 1], atol=1e-4)
    np.testing.assert_allclose(samples[[15, 27, 36], 1], [15, 45, 55], atol=1e-4)
    doc.ui("history.undo")
    assert editor.edits == before
    doc.ui("history.redo")
    editor.document.save(tmp_path / "curve.npz")
    reopened = MotionEditor(Mock(), MotionDocument.load(tmp_path / "curve.npz"))
    np.testing.assert_allclose(reopened.channels.samples(reopened), samples, atol=1e-4)
    np.testing.assert_allclose(reopened.result.matrices, editor.result.matrices, atol=1e-5)


def test_curve_tangent_preview_matches_numeric_entry():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    channels = editor.channels
    channels.view, channels.track, channels.axis = "Curves", "Root", "Y"
    editor.interpolation = "cubic"
    for frame, height in ((10, 1), (22, 1.2), (35, 1)):
        channels.put(editor, frame, height)

    before = editor.edits
    preview = channels.edit_tangent(editor, 22, 1, -0.02, preview=True)
    assert editor.edits is before and preview[25] < channels.samples(editor)[25, 1]
    channels.edit_tangent(editor, 22, 1, None, preview=True)
    assert editor.key_preview is None and editor.edits is before
    channels.edit_tangent(editor, 22, 1, -0.02)
    np.testing.assert_allclose(channels.samples(editor)[:, 1], preview)

    channels.tangents.linked = False
    channels.edit_tangent(editor, 22, 0, 0.05)
    samples = channels.samples(editor)[:, 1]
    assert samples[18] < preview[18]
    np.testing.assert_allclose(samples[22:], preview[22:])


def test_graph_reads_strided_components_and_overlay_indices():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    tracks = editor.key_tracks
    xyz = np.full((editor.source.num_frames(), 3), np.nan, dtype=np.float32)
    xyz[:, 0] = np.linspace(-5, 5, len(xyz))
    xyz[:, 2] = np.linspace(-20, 30, len(xyz))
    tracks.set_curve("X", xyz[:, 0], [10], unit="deg", overlays={
        "Source": ui.CurveOverlay(xyz[:, 0], unit="deg", reference=True),
        "Z": ui.CurveOverlay(xyz[::-1, 2], [20], unit="deg", editable=True),
    })
    low, high = tracks.panel._curve_bounds()
    assert low <= -20 and high >= 30
    tracks.preview_overlay("Z", xyz[:, 2])
    tracks.select_curves()
    assert tracks.selection_unit() == "deg"
    tracks.set_curve("X", xyz[:, 0], [10], unit="deg", overlays={
        "Z": ui.CurveOverlay(xyz[:, 2], [20], unit="m", editable=True),
    })
    tracks.preview_overlay("Z", xyz[::-1, 2])
    assert tracks.selection_unit() is None


def test_addon_cubic_curve_uses_frame_spacing_and_preserves_turns():
    curve = ui.CubicCurve([0, 4, 16, 20], [0, 2, 4, 1])
    handles = curve.tangents()
    assert handles[0] == (None, 0) and handles[20] == (0, None)
    assert handles[16] == (0, 0)
    assert handles[4][0] == handles[4][1] > 0
    samples = curve.segment(1, np.arange(4, 17))
    assert samples[0] == 2 and samples[-1] == 4 and np.all(np.diff(samples) > 0)


def test_curve_transform_pivots_keep_selection_visible():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    channels = editor.channels
    channels.view, channels.track = "Curves", "Root"
    for frame, value in ((12, 0), (18, 2), (24, 1)):
        channels.put(editor, frame, value)
    editor.key_tracks.select(("Root", frame) for frame in (12, 18, 24))
    editor._seek(18)

    channels.apply_transform(editor, ui.KeyTransform(time_scale=2, value_scale=-1), "Center")
    assert editor.key_tracks.selection == {("Root", frame) for frame in (6, 18, 30)}
    np.testing.assert_allclose(channels.samples(editor)[[6, 18, 30], 0], [2, 0, 1])

    channels.apply_transform(editor, ui.KeyTransform(time_scale=0.5, value_scale=3), "Playhead")
    np.testing.assert_allclose(channels.samples(editor)[[12, 18, 24], 0], [6, 0, 3])
    assert editor.timeline.panel._curve_bounds()[1] >= 6


def test_graph_selection_across_joints_ignores_locked_and_reference_curves():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    doc = editor.command_doc
    hand = editor.joint_idx
    foot = editor.names.index("LeftFoot")
    channels = editor.channels
    channels.view, channels.source = "Curves", True
    tree = editor.tracks.tree
    tree.pinned.update({("Rotation", foot), ("Root", 0)})
    tree.locked.add(("Root", 0))
    doc.ui("motion.put_keys", keys=[
        dict(frame=frame, channel=channel, axis=axis, value=value, interpolation="cubic")
        for channel, axis, frame, value in (
            (hand, 0, 10, 5), (hand, 0, 14, 15), (hand, 1, 10, 20),
            (foot, 0, 10, 42), (foot, 0, 18, 52), (-1, 0, 10, 0.5),
        )
    ])
    editor._sync_key_tracks()
    tracks = editor.key_tracks
    tracks.select_curves()
    assert len(tracks.selection) == 5 and tracks.selection_unit() == "deg"
    assert not tracks.frames_on("Source") and not tracks.frames_on("X / Position")
    original = editor.edits
    revision = doc.history.revision
    with pytest.raises(ValueError, match="rotation"):
        channels.apply_transform(editor, ui.KeyTransform(value_offset=75), "First")
    assert doc.history.revision == revision and editor.edits == original
    with patch.object(Edits, "remap", autospec=True, side_effect=Edits.remap) as remap:
        channels.apply_transform(editor, ui.KeyTransform(frame_offset=1, value_scale=2), "First")
    assert remap.call_count == 1
    assert doc.history.revision == revision + 1
    assert editor.edits.key(15, hand, 0).value == pytest.approx(25, abs=1e-4)
    assert editor.edits.key(11, hand, 1).value == pytest.approx(20, abs=1e-4)
    assert editor.edits.key(19, foot, 0).value == pytest.approx(62, abs=1e-4)
    assert editor.edits.key(10, -1, 0) == original.key(10, -1, 0)
    doc.ui("history.undo")
    assert editor.edits == original
    tree.locked.clear()
    editor._sync_key_tracks()
    tracks.select_curves()
    assert len(tracks.selection) == 6 and tracks.selection_unit() is None
    with pytest.raises(ValueError, match="same unit"):
        channels.apply_transform(editor, ui.KeyTransform(value_offset=1), "First")
    channels.apply_transform(editor, ui.KeyTransform(frame_offset=3), "First")
    assert editor.edits.key(13, -1, 0).value == 0.5
    assert editor.edits.key(13, hand, 1).value == 20
    assert editor.edits.key(13, foot, 0).value == 42


def test_selection_summary_refreshes_after_edit_and_undo():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    channels, tracks = editor.channels, editor.key_tracks
    channels.view = "Curves"
    keys = [dict(channel=editor.joint_idx, frame=f, axis=axis, value=1)
            for f, axis in ((10, 0), (25, 0), (10, 1))]
    editor.command_doc.ui("motion.put_keys", keys=keys)
    editor._sync_key_tracks()
    tracks.select_curves()
    initial = channels._selection_summary(editor, tracks.selection)
    assert initial == ([("Rotation", (2, 10, 25)), ("Y", (1, 10, 10))], {"single"})
    assert channels._selection_summary(editor, tracks.selection) is initial
    editor.command_doc.ui("motion.put_keys", keys=[dict(keys[0], interpolation="linear")])
    editor._sync_key_tracks()
    assert channels._selection_summary(editor, tracks.selection)[1] == {"single", "linear"}
    editor.command_doc.ui("history.undo")
    editor._sync_key_tracks()
    assert channels._selection_summary(editor, tracks.selection) == initial
    tracks.select_curves({"Y"})
    assert channels._selection_summary(editor, tracks.selection)[0] == [("Y", (1, 10, 10))]


def test_paste_targets_checks_neighboring_intervals_once():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    paste = editor.command_doc.commands["motion.paste_keys"].apply
    targets = [dict(frame=f, joint=1, start=0, end=90, position=[0, 1, 0]) for f in range(80)]
    with patch.object(Target, "check_overlap", autospec=True, side_effect=Target.check_overlap) as check:
        edited = paste(Edits(), targets=targets[::-1])
    assert check.call_count == len(targets) - 1
    assert len(edited.targets) == len(targets)
    with pytest.raises(ValueError, match="Duplicate"):
        paste(edited, targets=[targets[0], targets[0]], overwrite=True)
    with pytest.raises(ValueError, match="occupied"):
        paste(edited, targets=targets)
    with pytest.raises(ValueError, match="pin"):
        paste(edited, targets=[dict(targets[0], frame=85, start=82, pinned=True)], overwrite=True)
    updated = paste(edited, targets=[dict(targets[0], position=[1, 2, 3])], overwrite=True)
    assert updated.targets[-1].position == (1, 2, 3)
    assert edited.targets[-1].position == (0, 1, 0)


def test_key_clipboard_preserves_sparse_axes_and_reflects_partner(tmp_path):
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    editor.handle = Mock()
    editor.channels.view = "Curves"
    right = editor.names.index("RightHand")
    left = editor.names.index("LeftHand")
    doc = editor.command_doc
    tracks = editor.key_tracks
    doc.ui("motion.put_keys", keys=[
        dict(frame=12, channel=right, axis=0, value=18),
        dict(frame=15, channel=right, axis=1, value=9, interpolation="cubic", out_slope=1.5),
        dict(frame=22, channel=right, axis=1, value=25, in_slope=-2),
    ])
    editor._sync_key_tracks()
    tracks.edit("all")
    tracks.edit("copy")
    assert doc.history.revision == 1
    tracks.edit("invert")
    assert editor.edits.key(15, right, 1).out_slope == -1.5
    # Changing the source after Copy must not change the snapshot.
    tracks.edit("paste", frame=27)
    assert editor.edits.key(30, right, 1).out_slope == 1.5
    assert tracks.selection == {("Rotation", 27), ("Y", 30), ("Y", 37)}
    before = editor.edits
    editor.tracks.tree.locked.add(("Rotation", left))
    with pytest.raises(ValueError, match="Unlock"):
        tracks.edit("flip", frame=40)
    editor.tracks.tree.locked.clear()
    with pytest.raises(ValueError, match="occupied"):
        tracks.edit("paste", frame=19)
    with pytest.raises(ValueError, match="fit"):
        tracks.edit("paste", frame=85)
    assert editor.edits is before and doc.history.revision == 3
    tracks.edit("flip", frame=40)
    assert editor.edits.key(40, left, 0).value == 18
    assert editor.edits.key(43, left, 1).value == -9
    assert editor.edits.key(43, left, 1).out_slope == -1.5
    assert editor.edits.key(50, left, 1).in_slope == 2
    assert not editor.edits.key(43, left, 0)
    assert len(tracks.selection) == 3
    saved = editor.edits
    tracks.edit("duplicate")
    assert editor.edits.key(51, left, 0) and editor.edits.key(61, left, 1)
    doc.ui("history.undo")
    assert editor.edits == saved
    doc.ui("history.undo")
    assert editor.edits == before
    doc.ui("history.redo")
    editor.document.save(tmp_path / "clipboard.npz")
    assert MotionDocument.load(tmp_path / "clipboard.npz").edits == saved


def test_mirror_segments_snap_and_replay():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    editor.channels.view = "Curves"
    doc = editor.command_doc
    tracks = editor.key_tracks
    hand = editor.joint_idx
    doc.ui("motion.put_keys", keys=[
        dict(frame=12, channel=hand, axis=0, value=1, interpolation="cubic", out_slope=0.5),
        dict(frame=16, channel=hand, axis=0, value=10, interpolation="ease", in_slope=1),
        dict(frame=22, channel=hand, axis=0, value=20),
    ])
    editor._sync_key_tracks()
    tracks.edit("all")
    samples = editor.channels.samples(editor).copy()
    tracks.edit("mirror")
    np.testing.assert_allclose(editor.channels.samples(editor)[12:23, 0], samples[22:11:-1, 0], atol=1e-4)
    assert editor.edits.key(18, hand, 0).out_slope == -1
    assert editor.edits.key(22, hand, 0).in_slope == -0.5
    tracks.tools.grid = 10
    with pytest.raises(ValueError, match="merge"):
        tracks.edit("snap")
    tracks.tools.grid = 4
    tracks.edit("snap")
    assert tracks.selection == {("Rotation", frame) for frame in (12, 20, 24)}
    tracks.edit("align", frame=40)
    assert tracks.selection == {("Rotation", frame) for frame in (40, 48, 52)}
    doc.ui("history.undo")
    editor._sync_key_tracks()
    assert tracks.selection == {("Rotation", frame) for frame in (12, 20, 24)}
    payload = dict(keys=[dict(frame=40, channel=hand, axis=0, value=17)])
    receipt = doc.session.remote("app", request(doc, "motion.paste_keys", payload))
    assert receipt["args"] == payload and editor.edits.key(40, hand, 0)
    revision = doc.history.revision
    remap = dict(keys=[dict(frame=40, from_frame=12, channel=hand, axis=0, value=3)])
    rejected = doc.session.remote("app", request(doc, "motion.remap_keys", remap, "collision"))
    assert rejected["code"] == "INVALID_ARGUMENT" and doc.history.revision == revision
    doc.ui("motion.paste_keys", keys=remap["keys"], overwrite=True)
    assert editor.edits.key(40, hand, 0).value == 3


def test_mirrored_root_pose_and_pinned_interval():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    editor.handle = Mock()
    doc = editor.command_doc
    right = editor.joint_idx
    left = editor.names.index("LeftHand")
    doc.ui("motion.put_keys", keys=[
        dict(frame=12, channel=-1, value=[1, 2, 3]),
        dict(frame=12, channel=right, value=[0.5] * 4, in_slope=[1, None, 3]),
    ])
    doc.ui("motion.put_target", joint=right, frame=17, start=16, end=20,
           position=[0.4, 1.0, 0.1], offset=[0.1, 0, 0], pinned=True, falloff_frames=1)
    editor._sync_key_tracks()
    tracks = editor.key_tracks
    tracks.edit("all")
    tracks.edit("copy")
    tracks.edit("flip", frame=24)
    assert editor.edits.key(24, -1).value == (-1, 2, 3)
    assert editor.edits.key(24, left).value == (0.5, 0.5, -0.5, -0.5)
    assert editor.edits.key(24, left).in_slope == (1, None, -3)
    pin = editor.edits.target(28, left)
    assert (pin.start, pin.frame, pin.end, pin.falloff_frames) == (28, 29, 32, 1)
    assert pin.position[0] == -0.4 and pin.offset[0] == -0.1
    tracks.edit("duplicate")
    assert editor.edits.target(36, left).end == 40
    tracks.edit("mirror")
    assert editor.edits.target(32, left).frame == 34 and editor.edits.key(39, -1)


def test_transform_pose_selection_is_atomic_and_replayable(tmp_path):
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    doc = editor.command_doc
    doc.ui("motion.put_keys", keys=[
        dict(frame=frame, channel=-1, interpolation="cubic", value=[frame, 1, 0],
             out_slope=[1, 2, None]) for frame in (10, 20, 30)
    ])
    before = editor.edits
    keys = [dict(kind="pose", channel=-1, frame=f) for f in (10, 20)]
    args = dict(keys=keys, pivot_frame=10, axis=0, pivot_value=10, value_scale=-1,
                value_offset=2, time_scale=1.5)
    for scale in (0, 0.01, 2, 10):
        with pytest.raises(ValueError):
            doc.ui("motion.transform_keys", **dict(args, time_scale=scale))
    with pytest.raises(ValueError, match="axis"):
        doc.ui("motion.transform_keys", **dict(args, axis=1.5))
    assert editor.edits is before
    reply = doc.session.remote("app", request(doc, "motion.transform_keys", args))
    assert reply["revision"] == 2
    transformed = editor.edits
    assert transformed.key(25, -1).value == (2, 1, 0)
    assert transformed.key(25, -1).out_slope == (-2 / 3, 4 / 3, None)
    assert transformed.key(30, -1) == before.key(30, -1)
    doc.ui("history.undo")
    assert editor.edits == before
    doc.ui("history.redo")
    editor.document.save(tmp_path / "cubic.npz")
    restored = MotionEditor(Mock(), MotionDocument.load(tmp_path / "cubic.npz"))
    assert restored.edits == transformed
    np.testing.assert_allclose(restored.result.matrices, editor.result.matrices, atol=1e-5)


def test_addon_channel_groups_preserve_identity_across_filters():
    tree = ui.ChannelTree({
        "a": ("Rig", "Hand", "Weight"),
        "b": ("Rig", "Foot", "Weight"),
        "c": ("Rig", "Hand", "Strength"),
    })
    counts = {"b": 2, "c": 1}
    tree.filter = "Rig"
    tree.collapsed.add(("Rig", "Hand"))
    assert tree.leaves((), counts) == ("a", "c", "b")
    assert tree.folded_groups() == {"a": ("Rig", "Hand"), "c": ("Rig", "Hand")}
    tree.filter = "Keyed"
    assert tree.leaves((), counts) == ("b", "c")
    tree.query = "hand weight"
    assert tree.leaves((), counts) == ("a",)


def test_collapsed_rig_summarizes_key_times_without_editing():
    clip = walking_clip()
    editor = MotionEditor(Mock(), MotionDocument(clip))
    editor._commit(editor.edits.put_keys(pose_keys(clip, 24)))
    editor.channels.view = "Channels"
    tree = editor.tracks.tree
    tree.filter = "Rig"
    root = editor.tracks.names[0]
    tree.collapsed.add((root,))
    editor._sync_key_tracks()
    summary = f"+ {root}"
    assert editor.key_tracks.frames_on(summary) == [24]
    editor.key_tracks.select(((summary, 24),))
    assert not editor.key_tracks.selection
    editor._activate_track(summary)
    editor._sync_key_tracks()
    assert not tree.collapsed and not editor.tracks.summaries
    assert editor.key_tracks.frames_on(editor.tracks.labels["Root", 0]) == [24]


def test_retime_hand_condition_keeps_contact_and_boundary_poses(tmp_path):
    clip = walking_clip()
    editor = MotionEditor(Mock(), MotionDocument(clip))
    hand = editor.names.index("RightHand")
    foot = editor.names.index("LeftFoot")
    positions = clip.global_positions()
    anchor = Target(30, foot, tuple(positions[30, foot].tolist()), 30, 49, pinned=True)
    goal = Target(40, hand, tuple(positions[40, hand] + [0.035, 0.08, 0.03]), 24, 57)
    edits = editor.edits.put_target(anchor).put_target(goal)
    for frame in (24, 56):
        edits = edits.put_keys(pose_keys(clip, frame))
    editor._commit(edits)

    # Only the two authored conditions should appear in this filtered view.
    editor.channels.view = "Channels"
    tracks = editor.tracks
    contact, target = ("Contact", foot), ("Target", hand)
    tracks.tree.pinned.update((contact, target))
    tracks.tree.filter = "Pinned"
    tracks.tree.locked.add(contact)
    editor._sync_key_tracks()
    selection = {(tracks.labels[target], 40)}
    editor.key_tracks.select(selection | {(tracks.labels[contact], 30)})
    assert editor.key_tracks.selection == selection
    assert editor.key_tracks.frames_on(tracks.labels[target]) == [40]
    assert editor.key_tracks.frames_on(tracks.labels[contact]) == [30]
    with pytest.raises(ValueError, match="Unlock"):
        editor._remove_keys({(tracks.labels[contact], 30)})

    revision = editor.command_doc.history.revision
    editor._preview_keys(selection, 6)
    assert editor.edits is edits and editor.key_preview.edits.target(46, hand)
    editor._move_keys(selection, 6)
    assert editor.command_doc.history.revision == revision + 1
    assert editor.edits.key(24, -1) and editor.edits.keys == edits.keys
    assert editor.edits.target(40, hand) is None and editor.edits.target(46, hand).position == goal.position
    assert editor.edits.target(30, foot) == anchor
    actual = editor.result.motion.global_positions()
    assert np.linalg.norm(actual[46, hand] - goal.position) < 0.005
    assert np.max(np.linalg.norm(actual[30:49, foot] - anchor.position, axis=1)) < 0.002
    np.testing.assert_array_equal(editor.result.motion.root_translations(), clip.root_translations())
    editor.command_doc.ui("history.undo")
    assert editor.edits == edits
    editor.command_doc.ui("history.redo")
    editor.document.save(tmp_path / "conditions.npz")
    assert MotionDocument.load(tmp_path / "conditions.npz").edits == editor.edits


def test_round_trip_move_preserves_save_point_and_redo():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    doc = editor.command_doc
    doc.ui("motion.put_keys", keys=[
        dict(frame=frame, channel=3, value=[1, 0, 0, 0]) for frame in (12, 18)
    ])
    doc.saved()
    doc.ui("motion.set_solver", smoothing=4)
    doc.ui("history.undo")
    revision = doc.history.revision
    result = editor.result
    commands = [
        dict(command="motion.move_keys", args=dict(
            keys=[dict(kind="pose", frame=frame, channel=3)], delta_frames=delta
        ))
        for frame, delta in ((12, 4), (16, -4))
    ]
    assert doc.ui("history.batch", commands=commands)["status"] == "unchanged"
    assert doc.history.revision == revision and not doc.history.dirty
    assert editor.result is result and doc.history.future
    for item in commands:
        doc.ui(item["command"], **item["args"])
    assert not doc.history.dirty


def test_listener_order_and_document_lifetime():
    commands = Commands()
    doc = commands.open("test", 0, {"inc": Command("Increase", {}, lambda state: state + 1)})
    seen = []

    def follow(event):
        if event["revision"] == 1:
            doc.ui("inc")

    remove = commands.subscribe(follow)
    commands.subscribe(lambda event: seen.append(event["revision"]))
    doc.ui("inc")
    remove()
    assert seen == [1, 2]
    commands.close(doc.name)
    assert commands.execute(doc.id, "inc")["code"] == "STALE_DOCUMENT"


def test_batch_prepares_once_and_rejects_request_id_reuse():
    commands = Commands()
    prepare = Mock(side_effect=lambda value: value)
    doc = commands.open("test", 0, {
        "add": Command("Add", {"delta": "int"}, lambda state, delta: state + delta, remote=True),
    }, prepare=prepare)
    batch = request(doc, "history.batch", dict(commands=[
        dict(command="add", args=dict(delta=delta)) for delta in (1, 2, 3)
    ]))
    receipt = commands.remote("app", batch)
    prepare.assert_called_once_with(6)
    assert receipt["revision"] == 1 and len(doc.history.past) == 1
    with pytest.raises(ValueError, match="Request ID"):
        commands.remote("app", request(doc, "history.undo", {}))
    assert doc.ui("add", delta=0)["status"] == "unchanged"
    assert prepare.call_count == 1 and doc.history.revision == 1
    doc.ui("history.undo")
    assert doc.history.state == 0 and not doc.history.dirty


def test_expired_cursor_and_private_documents():
    commands = Commands()
    doc = commands.open("test", 0, {"inc": Command("Add", {}, lambda state: state + 1, remote=True)})
    for _ in range(_EVENT_LIMIT):
        doc.ui("inc")
    private = commands.open("private", 0, {})
    page = commands.query("editor_changes", after=1, limit=2)
    assert page["gap"] and len(page["events"]) == 2
    cursor = page["cursor"]
    assert cursor == page["events"][-1]["event_id"]
    rest = commands.query("editor_changes", after=cursor, limit=_EVENT_LIMIT)
    assert not rest["gap"] and rest["cursor"] == rest["latest"]
    assert rest["events"][0]["event_id"] == cursor + 1
    assert all(event["document_id"] == doc.id for event in rest["events"])
    assert commands.changes(after=rest["latest"] - 1)["events"][0]["document_id"] == private.id


def test_mixed_addon_does_not_publish_local_changes():
    commands = Commands()
    doc = commands.open("test", 0, {
        "local": Command("Private", {}, lambda state: 1),
        "public": Command("Shared", {}, lambda state: 2, remote=True),
    })
    doc.ui("local")
    info = commands.query("editor_commands", document_id=doc.id)
    assert "public" in info["commands"] and "local" not in info["commands"]
    assert info["undo"] is None and "history.undo" not in info["commands"]
    assert not commands.query("editor_changes")["events"]
    assert commands.remote("app", request(doc, "history.undo", {}))["code"] == "UNAVAILABLE"


def test_history_prunes_whole_entries_without_losing_save_point():
    history = EditHistory(0, budget=1)
    history.commit(1)
    history.saved = history.state
    history.commit(2)
    history.commit(3)
    assert len(history.past) == 1
    history.undo()
    assert history.state == 2 and history.dirty
    history.commit(1)
    assert not history.dirty and not history.future
