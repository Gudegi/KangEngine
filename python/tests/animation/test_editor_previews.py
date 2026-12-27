"""Check editor playback with the native clock and no graphics context."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import kangengine as ke
from kangengine.adapters import pyroki
from kangengine.animation._editing.sample_motion import walking_clip
from kangengine.animation.retarget.ik import AuxiliaryRetargetPoint, IKEffectorMapping
from kangengine.animation.retarget.ik_profile import IKRetargetConfig
from kangengine.app.playback_controller import PlaybackController
from kangengine.exports import save_motion_bvh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from animation.dataset_motion_viewer import DatasetMotionViewer
from animation.view_articulation_motion import ArticulationMotionViewer
from kangengine_editor import ui
from kangengine_editor.animation import ik_retarget_editor
from kangengine_editor.animation.angle_retarget_editor import EditableSkeleton, RetargetEditor
from kangengine_editor.animation.clip_loading import LoadedClip
from kangengine_editor.animation.ik_retarget_editor import IKRetargetConfigEditor
from kangengine_editor.animation.motion_editor import MotionDocument, MotionEditor
from kangengine_editor.animation.motion_viewer import Clip, MotionTools
from kangengine_editor.animation.preview_stage import PreviewStage
from kangengine_editor.animation.retarget_commands import AngleEdits, Calibration, RobotEdits
from kangengine_editor.animation.retarget_editor_common import (
    PairBrowser, RetargetMotionPreview, RetargetReview, RetargetViewMode,
)
from kangengine_editor.animation.retarget_joints import auto_map_joints
from kangengine_editor.animation.retarget_pose import align_arms
from kangengine_editor.commands import Commands
from kangengine_editor.editor import Editor
from kangengine_editor.loading import Loading
from kangengine_editor.project_files import ProjectFiles


def frame_number_motion(count, fps):
    tree = walking_clip().skeleton_tree
    roots = np.zeros((count, 3), dtype=np.float32)
    roots[:, 0] = np.arange(count)
    rotations = np.tile((1., 0., 0., 0.), (count, tree.num_joints(), 1))
    return ke.animation.SkeletonMotion.from_arrays(tree, roots, rotations, fps)


@pytest.mark.parametrize("count", [31, 35, 50, 63, 64])
def test_viewer_samples_the_timeline_at_loop_boundaries(count):
    motion = frame_number_motion(count, 30)
    clip = Clip(Path("clip"), motion, Mock())
    panel = ke.MotionSequencerPanel()
    panel.set_motions(["clip", "fast"], [count, 600], [30, 60])
    panel.set_loop(True)
    for frame, expected in (
        (2 * count, 0), (2 * count + 1, 0.5), (6 * count, 0)
    ):
        panel.set_current_frame(frame)
        clip.apply(panel.current_time(), panel.loop())
        (state,) = clip.visual.apply_state.call_args.args
        assert panel._source_frame(count, 30) == int(expected)
        assert state.root_translation().x == pytest.approx(expected)
    for time, expected in ((-0.5 / 30, count - 1), ((count - 1e-7) / 30, count - 1)):
        motion.sample_into(time, state, loop=True)
        assert state.root_translation().x == pytest.approx(expected)
    for sign in (-1, 1):
        time = float(np.float32(sign * count / 30))
        assert motion.sample(time, loop=True).root_translation().x == 0
        clip.apply(time, True)
        assert clip.visual.apply_state.call_args.args[0].root_translation().x == 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("fps", [30, 60, 59.94])
def test_shared_seek_across_editors_samplers_and_matching(device, fps):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    count = 65 if fps == 30 else 129
    motion = frame_number_motion(count, fps)
    fps = motion.fps()
    db = ke.animation.MotionMatchingDatabase.from_motions(
        [motion], config=ke.animation.MotionMatchingConfig(
            position_joints=("Chest",), velocity_joints=("Pelvis", "Chest"),
            trajectory_times=(0.1,),
        )
    )
    matching = ke.animation.MotionMatchingController(db)
    search = ke.animation.MotionMatchingBatchSearch(db, device=device)
    library = ke.animation.MotionLibrary([motion], device=device)
    native = ke.animation.SkeletonMotionPlayer([motion])
    editor = MotionEditor(Mock(), MotionDocument(motion))
    player = editor.timeline.player
    player.loop = False
    panel = ke.MotionSequencerPanel()
    panel.set_motion("motion", count, fps)
    panel.set_loop(False)
    viewer = Mock(sequencer=panel, motion=motion, source_visual=None)
    viewer.get_delta_time.return_value = 0.0
    preview = Mock(motion=motion)
    preview.apply_time.side_effect = lambda t, loop: RetargetMotionPreview.apply_time(preview, t, loop=loop)
    viewer.source_preview = preview
    viewer.view_mode = RetargetViewMode.PREVIEW_SOURCE
    clip = Clip(Path("clip"), motion, Mock())
    viewer.clips = {"motion": clip}
    ik = IKRetargetConfigEditor(Mock())
    ik.app.get_delta_time.return_value = 0.0
    ik.sequencer = panel
    ik.source_motion = motion
    ik.source_visual = Mock(motion=motion)
    state = motion.frame(0)
    boundary = np.float32(47 / fps)
    previous = float(np.nextafter(boundary, np.float32(0)))
    for time, expected in (
        (0, 0), (previous, previous * fps), (float(boundary), 47),
        (47 / fps, 47), (47.5 / fps, 47.5), (motion.duration(), count - 1),
    ):
        panel.set_current_time(time)
        player.time = time
        ArticulationMotionViewer.pre_render(viewer)
        ik.pre_render()
        ik.source_visual.apply_frame.assert_called_with(int(expected))
        RetargetEditor._apply_preview_time(viewer, panel.current_time())
        preview.apply_frame.assert_called_with(int(expected))
        assert panel.current_frame() == editor.frame == viewer.frame == int(expected)
        MotionTools._apply_pose(viewer)
        dataset = DatasetMotionViewer._sample_with_offset(viewer, motion, time, (0, 0, 0))
        motion.sample_into(time, state, loop=False)
        native.reset_placed(
            motion_index=0, time=time, rotation_wxyz=(1, 0, 0, 0), translation=(0, 0, 0)
        )
        matching.reset(time=time)
        sample = library.sample_skel_state(0, time, loop=False)
        assert int(sample.frame_indices) == int(expected)
        assert float(sample.blend) == pytest.approx(expected % 1, abs=1e-7)
        for position in (
            clip.visual.apply_state.call_args.args[0].root_translation().x,
            dataset.root_translation().x,
            state.root_translation().x, motion.sample(time, loop=False).root_translation().x,
            native.root_position[0], db.root_position(0, time)[0], sample.root_pos[0].item(),
        ):
            assert position == pytest.approx(expected, abs=1e-5)
        assert matching.time == native.time
        if expected < db.num_frames:
            # Continuation search uses the nearest sample, including half-frame ties.
            nearest = int(expected + 0.5)
            for backend in ("native", "python"):
                result = db.search(
                    db.features[0], current_motion_index=0, current_time=time,
                    continuation_bias=1e6, backend=backend,
                )
                assert result.frame_index == nearest
            result = search.search(
                search.features[:1], current_motion_ids=search.motion_ids[:1],
                current_times=torch.tensor([time], device=device, dtype=torch.float64),
                continuation_bias=1e6,
            )
            assert result.frame_ids.item() == nearest


@pytest.fixture
def ik(monkeypatch):
    app = Mock()
    app.get_delta_time.return_value = 1 / 60
    app.playback_controller = PlaybackController()
    editor = IKRetargetConfigEditor(app)
    editor.stage = SimpleNamespace(path="/IK", app=app, up_axis=ke.UpAxis.Z,
                                   units_per_meter=1.0, display_state=lambda state: state)
    monkeypatch.setattr(ik_retarget_editor, "frame_subjects", Mock())
    app.scene.native.get_prim_at_path.return_value = None
    monkeypatch.setattr(ke.visual.SkeletalVisual, "define", Mock(side_effect=Mock))
    editor._source_loader = Mock(
        return_value=SimpleNamespace(load=lambda path: LoadedClip(walking_clip()))
    )
    editor._load_source_motion("a.bvh")
    editor.config = SimpleNamespace(
        source_profile=ke.animation.MotionSourceProfile("walk"),
        translation_scale=1.0,
        link_mappings=[],
        auxiliary_points=[],
        local_alignment_pairs=[],
        foot_shape_pairs=[],
        contact_links=[],
    )
    editor._current_config = lambda: editor.config
    editor.pyroki_model = Mock()
    editor.layout = Mock()
    monkeypatch.setattr(pyroki, "validate_profile", Mock())

    def solve(source, *args, **kwargs):
        motion = SimpleNamespace(num_frames=source.num_frames, fps=source.fps, q=[42])
        stats = SimpleNamespace(
            initial_position_rmse=0.1, position_rmse=0.01, iterations=2, converged=True
        )
        return SimpleNamespace(motion=motion, solve=stats)

    monkeypatch.setattr(pyroki, "retarget_motion_offline", Mock(side_effect=solve))
    return editor


def solve_frame(ik, frame):
    ik._solve(start=frame, count=1)
    if ik._pending_solve:
        ik._finish_solve()


def test_failed_source_replacement_keeps_solution_and_playback(ik):
    solve_frame(ik, 0)
    ik.sequencer.set_current_frame(7)
    before = ik.source_motion, ik.source_visual, ik.source_path, ik.solve_result
    ke.visual.SkeletalVisual.define.side_effect = RuntimeError("source preview")
    ik.source_path_text = "b.bvh"
    ik._try_load_source_motion()
    assert "source preview" in ik.status
    assert (ik.source_motion, ik.source_visual, ik.source_path, ik.solve_result) == before
    assert ik.frame == 7 and ik.app.playback_controller.get_targets() == [ik.sequencer]
    ik.app.remove_prim.assert_called_once_with("/IK/Source_1")
    ik.source_visual.visual.remove.assert_not_called()


def test_replacing_same_length_source_invalidates_result(ik):
    solve_frame(ik, 0)
    assert ik.solve_result is not None, ik.status
    solve_frame(ik, 0)
    assert pyroki.retarget_motion_offline.call_count == 1
    ik._load_source_motion("b.bvh")
    assert ik.solve_result is None
    solve_frame(ik, 0)
    assert pyroki.retarget_motion_offline.call_count == 2


def test_pending_ik_solve_allows_scrubbing_and_discards_late_result(ik):
    release = Event()
    solve = pyroki.retarget_motion_offline.side_effect

    def delayed(*args, **kwargs):
        assert release.wait(timeout=5)
        return solve(*args, **kwargs)

    pyroki.retarget_motion_offline.side_effect = delayed
    ik._solve(start=0, count=1)
    pending = ik._pending_solve
    try:
        ik.sequencer.set_current_frame(7)
        ik.pre_render()
        assert ik.frame == 7 and ik.solve_result is None
        ik._load_source_motion("replacement.bvh")
    finally:
        release.set()
    pending.future.result(timeout=5)
    ik.pre_render()
    assert ik._solution_range() is None and ik.solve_result is None


def test_ik_command_history_rejects_late_solve_after_undo(ik, mapped_ik):
    from kangengine_editor.animation.retarget_commands import RobotEdits
    from kangengine_editor.commands import Commands

    commands = Commands()
    ik.config = mapped_ik.config
    ik._saved_config = ik.config
    ik._current_config = IKRetargetConfigEditor._current_config.__get__(ik)
    ik._reset_all()
    ik.editing = RobotEdits(commands, ik)
    doc = ik.editing.doc
    task = commands.remote("app", dict(
        app_session_id="app", document_id=doc.id, expected_revision=0, request_id="solve",
        command="retarget.ik.solve", args={"start": 0, "count": 1},
    ))
    assert task["status"] == "started", task
    item = ik.link_mappings[0]
    doc.ui("retarget.ik.set_weight", source_joint=item.source_joint, target_link=item.target_link,
           position_weight=3)
    assert ik.link_mappings[0].position_weight == 3
    doc.ui("history.undo")
    assert ik.link_mappings[0] == item and not doc.history.dirty
    ik._finish_solve()
    job = commands.query("editor_job", job_id=task["job_id"])
    assert job["status"] == "discarded" and job["input_revision"] == 0
    assert (job["start"], job["end"]) == (0, 1)
    events = [event for event in commands.changes()["events"] if event.get("job_id") == task["job_id"]]
    assert [event["status"] for event in events] == ["started", "discarded"]
    assert all(event["origin"] == "mcp" and event["request_id"] == "solve" for event in events)
    assert ik.solve_result is None and ik._solution_range() is None

    # A slider produces one transaction even when sampled across multiple frames.
    for value in (0.2, 0.3, 0.4):
        ik.root_height_offset = value
        ik.editing.poll(dragging=True)
        assert commands.execute(doc.id, "history.redo")["code"] == "BUSY"
    ik.editing.sync()
    assert len(doc.history.past) == 1 and not doc.history.future
    doc.ui("history.undo")
    assert ik.root_height_offset == 0
    doc.ui("history.redo")
    assert ik.root_height_offset == 0.4


def test_ik_listener_undo_restores_controls_and_redo(mapped_ik):
    from kangengine_editor.animation.retarget_commands import RobotEdits
    from kangengine_editor.commands import Commands

    commands = Commands()
    binding = RobotEdits(commands, mapped_ik)
    doc = binding.doc

    def undo_first(event):
        if event["revision"] == 1:
            commands.execute(doc.id, "history.undo")

    commands.subscribe(undo_first)
    mapped_ik.root_height_offset = 0.25
    binding.poll(dragging=False)
    binding.poll(dragging=False)
    assert mapped_ik.root_height_offset == 0 and doc.history.revision == 2
    doc.ui("history.redo")
    assert mapped_ik.root_height_offset == 0.25


def test_ik_history_targets_exact_link(mapped_ik):
    from kangengine_editor.animation.retarget_commands import RobotEdits
    from kangengine_editor.commands import Commands

    tool = mapped_ik
    ankle = tool.link_mappings[0]
    tool.link_mappings.append(replace(ankle, target_link="foot"))
    binding = RobotEdits(Commands(), tool)
    doc = binding.doc
    doc.ui("retarget.ik.set_weight", source_joint=ankle.source_joint, target_link="foot",
           position_weight=2)
    assert tool.link_mappings[0] == ankle
    assert tool.link_mappings[1].position_weight == 2
    doc.ui("retarget.ik.set_config", contact_links=["foot"], root_height_offset=0.1)
    assert tool.contact_links == ["foot"] and tool.root_height_offset == 0.1
    doc.ui("history.undo")
    assert not tool.contact_links and tool.root_height_offset == 0.0
    doc.ui("history.undo")
    assert not doc.history.dirty

    points = [
        dict(name=name, source_joint=ankle.source_joint, target_link="foot", target_offset=[x, 0, 0])
        for name, x in (("heel", -0.1), ("toe", 0.1))
    ]
    doc.ui("retarget.ik.set_config", auxiliary_points=points)
    points[0]["weight"] = 2.0
    receipt = doc.ui("retarget.ik.set_config", auxiliary_points=points)
    assert len(receipt["changes"]) == 1 and receipt["changes"][0]["after"]["name"] == "heel"


def test_failed_ik_solve_keeps_inputs_and_drops_previous_result(ik):
    solve_frame(ik, 0)
    assert ik._solution_range() == range(1)
    motion, config = ik.source_motion, ik.config
    solve = pyroki.retarget_motion_offline.side_effect
    pyroki.retarget_motion_offline.side_effect = RuntimeError("solver failure")
    solve_frame(ik, 1)
    assert "solver failure" in ik.status
    assert ik._solution_range() is None and ik.solve_result is None
    assert ik.view_mode is RetargetViewMode.EDIT_MAPPING
    assert ik.source_motion is motion and ik.config is config
    pyroki.retarget_motion_offline.side_effect = solve
    solve_frame(ik, 1)
    assert ik._solution_range() == range(1, 2)


def test_ik_excerpt_distinguishes_source_joints_and_frames(ik, monkeypatch):
    solve_frame(ik, 5)
    source = ik.source_motion.node_names()[0]
    ik.link_mappings = [IKEffectorMapping(source, link) for link in ("ankle", "foot")]
    ik._cache_config(ik_retarget_editor._config_values(ik), ik.config)
    ik.sequencer = Mock()
    ik.sequencer.current_frame.return_value = 5
    controls = Mock()
    monkeypatch.setattr(ik_retarget_editor, "ui", controls)
    controls.ButtonRow.return_value.button.return_value = False
    monkeypatch.setattr(
        ik_retarget_editor, "retarget_button", lambda label, *args, **kwargs: label.startswith("Zoom")
    )
    monkeypatch.setattr(ik.dialogs, "save", Mock(return_value=None))
    ik._tracked_solution = range(5, 17)
    ik._render_solve_panel(ik._tracked_solution)
    controls.property_row.assert_called_once_with("Mapping", "Joints 1   /   Links 2")
    controls.status.assert_called_with(f"12 / {ik.source_motion.num_frames():,} frames solved", "warning")
    ik.sequencer._frame_range.assert_called_once_with(5, 16)


def test_changed_settings_block_stale_result_and_save(ik, monkeypatch):
    save = Mock()
    monkeypatch.setattr(ke.animation, "save_articulation_motion_npz", save)
    solve_frame(ik, 0)
    ik.detect_contacts = not ik.detect_contacts
    with pytest.raises(ValueError, match="current IK settings"):
        ik.check_output_range(range(1))
    ik._set_view_mode(RetargetViewMode.EDIT_MAPPING)
    ik._set_view_mode(RetargetViewMode.PREVIEW_RESULT)
    ik._save_solved_motion()
    save.assert_not_called()
    assert ik.view_mode is RetargetViewMode.EDIT_MAPPING

    ik.detect_contacts = not ik.detect_contacts
    ik._save_solved_motion()
    save.assert_called_once()
    assert "Saved IK excerpt (frames 0 - 0)" in ik.status


@pytest.fixture
def mapped_ik():
    editor = IKRetargetConfigEditor(Mock())
    editor.stage = Mock(up_axis=ke.UpAxis.Z, units_per_meter=1.0, display_state=lambda state: state)
    editor.app.get_delta_time.return_value = 0.0
    editor.source_motion = walking_clip()
    root, joint = editor.source_motion.node_names()[:2]
    editor.source_root_joint = root
    editor.target_root_link = "target"
    editor.link_mappings = [
        IKEffectorMapping(joint, "target", position_scale=(2.0, 2.0, 2.0))
    ]
    editor.config = IKRetargetConfig(
        Mock(), Mock(), tuple(editor.link_mappings), root, "target"
    )
    return editor


def test_mapping_issues_distinguish_shared_sources_and_duplicate_targets(mapped_ik):
    browser = PairBrowser()
    motion = mapped_ik.source_motion
    source, other = motion.node_names()[:2]
    targets = ("ankle", "foot")
    mappings = [IKEffectorMapping(source, link) for link in targets]
    browser.update(motion, targets, mappings)
    assert browser.issues == 0 and browser.mapped == 1
    assert browser.missing == motion.num_joints() - 1
    mapped_ik.link_mappings = mappings
    mapped_ik._select_pair(source, "foot")
    assert mapped_ik.selected_mapping == 1
    mappings.append(IKEffectorMapping(other, "ankle"))
    browser.update(motion, targets, mappings)
    assert browser.issues == 2
    mappings[-1] = IKEffectorMapping(other, "unknown")
    browser.update(motion, targets, mappings)
    assert browser.issues == 1 and browser.rows[2][2]


@pytest.mark.parametrize("up_axis", [ke.UpAxis.Y, ke.UpAxis.Z])
@pytest.mark.parametrize("scale", [1.0, 100.0])
def test_preview_floor_keeps_motion_and_vertical_travel(monkeypatch, up_axis, scale):
    app = Mock(up_axis=up_axis, preview_units_per_meter=scale)
    stage = PreviewStage(app, "Angle", ke.UpAxis.Y)
    monkeypatch.setattr(ke.visual.SkeletalVisual, "define", Mock())
    motion = walking_clip()
    roots = motion.root_translations().copy()
    preview = RetargetMotionPreview(stage, None, "/A", motion)
    preview.align_floor()
    first = preview.points()[0].copy()
    preview.apply_frame(25)
    np.testing.assert_allclose(
        (preview.points()[0] - first) / scale, stage.points(roots[25] - roots[0]) / scale, atol=1e-6
    )
    np.testing.assert_array_equal(motion.root_translations(), roots)


def test_ik_preview_follows_source_root(mapped_ik):
    editor = mapped_ik
    editor.pre_render()
    first = editor._target_preview_positions.copy()
    editor.pre_render()
    editor.app.log_debug_points.assert_called_once()
    assert editor.app.log_debug_points.call_args.args[2].shape == (1, 4)
    editor.clear_debug()
    editor.pre_render()
    assert editor.app.log_debug_points.call_count == 2
    editor.source_root_joint = editor.source_motion.node_names()[1]
    editor.pre_render()
    assert not np.array_equal(first, editor._target_preview_positions)
    config = editor._working_config()
    assert config is editor._working_config()
    editor.region_scales["arms"] = (1.0, 2.0, 1.0)
    assert editor._working_config() != config
    assert "arms" not in config.region_scales


@pytest.fixture
def g1_editor(monkeypatch):
    editor = IKRetargetConfigEditor(Mock())
    editor.stage = SimpleNamespace(path="/IK", app=editor.app, up_axis=ke.UpAxis.Z,
                                   units_per_meter=1.0, display_state=lambda state: state)
    editor.app.scene.native.get_prim_at_path.return_value = None
    pair = Path(__file__).resolve().parents[3] / "assets/retarget/ik/pairs"
    load = Mock(return_value=Mock())
    monkeypatch.setitem(sys.modules, "jax", Mock())
    monkeypatch.setattr(pyroki, "load_urdf_model", load)
    create = Mock(side_effect=Mock)
    monkeypatch.setattr(ke.visual.ArticulatedSurfaceAsset, "create", create)
    editor._load_config(pair / "mixamo_to_g1_ik_retarget.json")
    return editor


@pytest.mark.parametrize("pair", [
    "mixamo_to_kw5", "soma_to_kw5", "smpl_to_kw4", "smpl_to_kw5", "smpl_to_g1",
])
def test_angle_auto_mapping_matches_reference_pairs_in_both_directions(pair):
    directory = Path(__file__).resolve().parents[3] / "assets/retarget/angle/pairs"
    # Only the names go into the matcher. The saved pair is the expected result.
    data = json.loads((directory / f"{pair}_angle_retarget.json").read_text())
    sources = list(data["source_bind_local_wxyz"])
    targets = list(data["target_bind_local_wxyz"])
    expected = data["joint_map"]
    assert auto_map_joints(sources, targets, {}) == expected
    assert auto_map_joints(targets, sources, {}) == {v: k for k, v in expected.items()}
    assert auto_map_joints(sources, sources, {}) == {name: name for name in sources}


def test_angle_auto_mapping_keeps_manual_pairs_and_skips_ambiguous_names():
    sources = ["rig:LeftShoulder", "rig:LeftArm", "rig:LeftForeArm", "rig:LeftHand",
               "a:Neck", "b:Neck", "Root", "L_Toe", "Face|Jaw"]
    targets = ["LeftShoulder", "LeftElbow", "LeftWrist", "Neck", "Hips",
               "first:LeftToe", "second:LeftToe", "face/jaw"]
    existing = {"rig:LeftArm": "LeftElbow"}
    result = auto_map_joints(sources, targets, existing)
    assert existing == {"rig:LeftArm": "LeftElbow"}
    assert result == existing | {"rig:LeftHand": "LeftWrist", "Root": "Hips", "Face|Jaw": "face/jaw"}
    assert auto_map_joints(sources[::-1], targets[::-1], result) == result


def test_angle_auto_mapping_prefers_exact_paths_when_leaf_names_repeat():
    sources = ["Bone", "a:Tip", "b:Tip"]
    targets = ["Bone", "b:Tip", "c:Tip"]
    assert auto_map_joints(sources, targets, {}) == {"Bone": "Bone", "a:Tip": "c:Tip", "b:Tip": "b:Tip"}


def test_angle_pose_keeps_local_edit_when_bind_axes_change():
    # Old bind X90, local edit Y90, new bind Z90. The multiplication order
    # matters for all three rotations.
    h = np.sqrt(0.5)
    old_bind = {"arm": (h, h, 0, 0)}
    pose = {"arm": (0.5, 0.5, 0.5, 0.5)}
    rig = Mock(bind_local_wxyz={"arm": (h, 0, 0, h)})
    assert EditableSkeleton.load_retarget_pose(rig, old_bind, pose)
    (adjusted,) = rig.set_local_rotations.call_args.args
    np.testing.assert_allclose(adjusted["arm"], [0.5, -0.5, 0.5, 0.5], atol=1e-7)
    assert rig.bind_local_wxyz["arm"] == (h, 0, 0, h)


@pytest.mark.parametrize("pose, drop", [("T", 0), ("A", 0.5)])
def test_angle_aligns_bent_arms_in_a_rotated_frame(pose, drop):
    tree = walking_clip().skeleton_tree
    names = tree.node_names()
    bind = dict.fromkeys(names, (1, 0, 0, 0))
    rig = SimpleNamespace(tree=tree, names=names, bind_local_wxyz=bind, label="A")
    # Turn the character 90 degrees. Both elbows bend out of the shoulder plane.
    half = np.sqrt(0.5)
    current = bind | {
        "Pelvis": (half, 0, half, 0), "Chest": (0.8, 0.6, 0, 0),
        "LeftElbow": (half, half, 0, 0), "RightElbow": (half, -half, 0, 0),
        "LeftHand": (0.8, 0, 0.6, 0), "LeftKnee": (0.8, 0.6, 0, 0),
    }
    result = align_arms(rig, current, {}, pose)
    assert align_arms(rig, result, {}, pose) == result
    assert {k for k in names if result[k] != current[k]} == {
        "LeftShoulder", "LeftElbow", "RightShoulder", "RightElbow"
    }
    state = ke.animation.SkeletonState.from_rotation_and_root_translation(
        tree, [result[n] for n in names], (0, 0, 0)
    )
    points = state.compute_global_matrices()[:, :3, 3]
    for side, sign in (("Left", -1), ("Right", 1)):
        ids = [tree.index(side + part) for part in ("Shoulder", "Elbow", "Hand")]
        direction = [0, -drop, sign * np.sqrt(1 - drop**2)]
        np.testing.assert_allclose(np.diff(points[ids], axis=0),
                                   np.outer([0.30, 0.27], direction), atol=1e-6)


def test_angle_alignment_uses_pair_names_and_rejects_incomplete_chains_atomically():
    tree = walking_clip().skeleton_tree
    names = tree.node_names()
    bind = dict.fromkeys(names, (1, 0, 0, 0))
    source = SimpleNamespace(tree=tree, names=names, bind_local_wxyz=bind, label="A")
    # The target's arms end at the elbows and only the pair identifies them.
    aliases = ["root", "a", "b", "c", "d"]
    target_tree = ke.animation.SkeletonTree(
        aliases, [-1, 0, 1, 0, 3], [[0, 0, 0], [1, 1, 0], [0, -1, 0], [-1, 1, 0], [0, -1, 0]],
        np.tile([1., 0., 0., 0.], (5, 1)),
    )
    target_bind = dict.fromkeys(aliases, (1, 0, 0, 0))
    target = SimpleNamespace(tree=target_tree, names=aliases, bind_local_wxyz=target_bind, label="B")
    config = ke.animation.AngleRetargetConfig(
        {"LeftShoulder": "a", "LeftElbow": "b", "RightShoulder": "c"},
        source_bind_local_wxyz=bind, target_bind_local_wxyz=target_bind,
        source_retarget_local_wxyz=bind, target_retarget_local_wxyz=target_bind,
    )
    state = Calibration(config, bind["Pelvis"], target_bind["root"], 1., 1.)
    tool = SimpleNamespace(config=None, source_edit=source, target_edit=target)
    edits = AngleEdits(Commands(), tool)
    with pytest.raises(ValueError, match="Rig B.*right"):
        edits._align_pose(state, pose="T")
    assert config.source_retarget_local_wxyz == bind
    assert config.target_retarget_local_wxyz == target_bind

    mapped = edits._map(state, source_joint="RightElbow", target_joint="d")
    aligned = edits._align_pose(mapped, pose="T", side="target").config
    assert aligned.source_retarget_local_wxyz == bind
    assert {k for k in aliases if aligned.target_retarget_local_wxyz[k] != target_bind[k]} == {"a", "c"}


def test_scene_open_warns_for_unsaved_retarget_edits(tmp_path, g1_editor):
    angle = RetargetEditor(Mock(), tmp_path / "source.bvh", tmp_path / "target.bvh")
    angle._set_edit_mode = Mock()
    angle.source_edit = Mock(asset_path=tmp_path / "source.bvh")
    angle.target_edit = Mock(asset_path=tmp_path / "target.bvh")
    # A cancelled file selection must not change the saved rig references.
    angle.source_path_text = str(tmp_path / "cancelled.bvh")
    for side in (angle.source_edit, angle.target_edit):
        side.tree.node_names.return_value = ["root"]
        side.bind_local_wxyz = {"root": (1, 0, 0, 0)}
        side.local_rotations.side_effect = lambda: np.array([[1, 0, 0, 0]], np.float32)
        side.root_prim.get_local_quat.return_value = SimpleNamespace(w=1, x=0, y=0, z=0)
        side.uniform_root_scale.return_value = 1.0
        side.bind_root = (0.0, 0.0, 0.0)
    angle._check_loaded()
    assert angle.config.source_profile.reference_skeleton == angle.source_edit.asset_path
    app = SimpleNamespace(tools={"Angle": angle, "IK": g1_editor})
    assert not Editor._scene_open_warning(app)
    g1_editor.root_height_offset += 0.12
    assert "IK" in Editor._scene_open_warning(app)
    angle.config.joint_map["root"] = "root"
    assert "Angle" in Editor._scene_open_warning(app)
    g1_editor._reset_all()
    for side in (angle.source_edit, angle.target_edit):
        side.local_rotations.reset_mock()
    angle.save_config(tmp_path / "pair_angle_retarget.json")
    for side in (angle.source_edit, angle.target_edit):
        side.local_rotations.assert_called_once_with()
    assert not Editor._scene_open_warning(app), angle.status
    del angle.config.joint_map["root"]
    assert angle.has_unsaved_edits()
    angle.config.joint_map["root"] = "root"
    angle.target_edit.uniform_root_scale.return_value = 2.0
    assert "Angle" in Editor._scene_open_warning(app)
    angle.target_edit.uniform_root_scale.return_value = 1.0
    assert not Editor._scene_open_warning(app)


def test_open_pair_protects_unsaved_weights(monkeypatch, g1_editor, tmp_path):
    tool = g1_editor
    app = tool.app
    app.commands = Commands()
    app.loading = Loading(app.commands)
    app.files = ProjectFiles(app)
    app.tools = {"IK": tool}
    app.unsaved_documents.return_value = ["Scene", "Angle", "IK"]
    app._pending_project = app._installing_project = False
    app._tool_owns_input.return_value = False
    app.project.addon_data.bound = {}
    tool.editing = RobotEdits(app.commands, tool)
    doc = tool.editing.doc
    pair = tool.config_path_text
    output = tool.output_path_text
    doc.ui("retarget.ik.set_weight", source_joint="mixamorig:Hips", target_link="pelvis",
           position_weight=2.631)
    revision = doc.history.revision

    monkeypatch.setattr(ik_retarget_editor, "ui", Mock())
    monkeypatch.setattr(tool.source_panel, "choose", Mock(return_value=False))
    monkeypatch.setattr(ke.imgui, "open_save_dialog", Mock())
    prompt = Mock()
    monkeypatch.setattr(ke.imgui, "_project_prompt", prompt)

    def choose(path, decision):
        monkeypatch.setattr(tool.dialogs, "choose", Mock(return_value=str(path)))
        prompt.reset_mock()
        prompt.return_value = decision
        tool._render_inputs()
        app.files.draw()
        prompt.assert_called_once_with("Save unsaved IK changes?", ["Save", "Discard"])

    def check_draft():
        assert tool.editing.doc is doc and doc.history.revision == revision
        assert doc.history.dirty and tool.has_unsaved_edits()
        assert tool._working_config().link_mappings[0].position_weight == 2.631
        assert tool.config_path_text == pair and tool.output_path_text == output

    choose(pair, "Cancel")
    assert not app.files.intent
    check_draft()
    choose(tmp_path / "missing.json", "Discard")
    app.files.draw()
    assert "failed" in tool.status
    check_draft()

    choose(pair, "Save")
    dialog = Mock(return_value=(True, ""))
    monkeypatch.setattr(ke.imgui, "display_file_dialog", dialog)
    app.files.draw()
    assert not app.files.intent
    check_draft()

    choose(pair, "Save")
    saved = tmp_path / "copy_ik_retarget.json"
    dialog.return_value = (True, str(saved))
    with monkeypatch.context() as patch:
        patch.setattr(IKRetargetConfig, "save", Mock(side_effect=OSError("read-only")))
        app.files.draw()
    assert "read-only" in app.files.error
    check_draft()

    # Dismiss the error and retry the same pending open.
    prompt.return_value = "Cancel"
    app.files.draw()
    prompt.return_value = "Save"
    app.files.draw()
    app.files.draw()
    assert IKRetargetConfig.load(saved).link_mappings[0].position_weight == 2.631
    app.files.draw()
    assert tool.editing.doc is not doc and not tool.has_unsaved_edits()
    assert tool._working_config().link_mappings[0].position_weight == 1.0


def test_project_exit_resolves_independent_drafts(monkeypatch, g1_editor, tmp_path):
    angle = Mock()
    angle.has_unsaved_edits.return_value = True
    g1_editor.root_height_offset += 0.12
    app = SimpleNamespace(tools={"Angle": angle, "IK": g1_editor},
                          commands=SimpleNamespace(documents={}), request_close=Mock())
    app.unsaved_documents = lambda: Editor.unsaved_documents(app)
    files = ProjectFiles(app)
    assert app.unsaved_documents() == ["Angle", "IK"]

    # Discarding one draft leaves both tools alive while the next decision is pending.
    prompt = Mock(side_effect=["Discard", "Save", "Cancel", "Cancel", "Discard", "Save"])
    monkeypatch.setattr(ke.imgui, "_project_prompt", prompt)
    monkeypatch.setattr(ke.imgui, "open_save_dialog", Mock())
    path = tmp_path / "saved_ik_retarget.json"
    monkeypatch.setattr(ke.imgui, "display_file_dialog", Mock(return_value=(True, str(path))))
    files.request("exit")
    files.draw()
    files.draw()
    assert files.dialog == "IK"
    output = g1_editor.output_path_text
    with monkeypatch.context() as patch:
        patch.setattr(g1_editor, "_save", Mock(side_effect=OSError("read-only")))
        files.draw()
    assert "read-only" in files.error and g1_editor.has_unsaved_edits()
    assert g1_editor.output_path_text == output
    files.draw()
    assert files.intent
    files.draw()
    assert not files.intent and app.unsaved_documents() == ["Angle", "IK"]
    app.request_close.assert_not_called()

    files.request("exit")
    files.draw()
    files.draw()
    files.draw()
    assert path.exists() and app.unsaved_documents() == ["Angle"]
    files.draw()
    app.request_close.assert_called_once()


def test_target_profile_replacement_round_trips_and_rejects_mismatch(tmp_path, g1_editor):
    editor = g1_editor
    load = pyroki.load_urdf_model
    editor.root_height_offset = 0.12
    profile = replace(editor.target_profile, name="alternate")
    path = profile.save(tmp_path / "alternate_ik_target.json")
    editor._load_target_profile(path)
    assert editor.has_unsaved_edits()
    editor.save_config(tmp_path / "new_ik_retarget.json")
    assert not editor.has_unsaved_edits()
    saved = IKRetargetConfig.load(editor.output_path_text)
    assert saved.target_profile.name == editor.target_profile.name == "alternate"
    assert saved.target_profile_path == path
    assert saved.root_height_offset == 0.12
    assert load.call_args.args[0].target_profile == profile
    assert editor._target_path == "/IK/Target_1"
    editor.target_link_names = ("hip",)
    hit = Mock(hit=True)
    hit.prim.get_articulation_binding_component.return_value = SimpleNamespace(
        articulation_root_path=editor._target_path, body_name="hip"
    )
    editor.on_ray_picked(hit)
    assert editor.selected_target_link_name == "hip"

    old = editor.target_visual
    load.side_effect = ValueError("missing link")
    with pytest.raises(ValueError, match="missing link"):
        editor._load_target_profile(replace(profile, name="invalid").save(tmp_path / "bad_ik_target.json"))
    assert editor.target_visual is old
    assert editor._working_config().target_profile == profile


def test_target_replacement_preserves_solution_on_failure(tmp_path, g1_editor):
    editor = g1_editor
    path = editor.target_profile_path_text
    old = editor.target_visual
    editor.solve_result = result = object()
    bad_axes = replace(editor.target_profile, coordinate_system="y_up_z_forward")
    with pytest.raises(ValueError, match="z_up_x_forward"):
        editor._create_target(bad_axes, path, pair=replace(editor.config, target_profile=bad_axes))
    failed = Mock()
    failed.apply_state.side_effect = RuntimeError("initial pose")
    ke.visual.ArticulatedSurfaceAsset.create.side_effect = [RuntimeError("registration"), failed]
    for message in ("registration", "initial pose"):
        with pytest.raises(RuntimeError, match=message):
            editor._load_target_profile(path)
        editor.app.remove_prim.assert_called_with("/IK/Target_1")
        assert editor.solve_result is result
        assert editor.target_visual is old
        old.remove.assert_not_called()

    editor.source_path_text = str(tmp_path / "missing.bvh")
    with pytest.raises(RuntimeError, match="Failed to open BVH"):
        editor._load_config(editor.config_path_text)
    assert editor.solve_result is result
    assert editor.target_visual is old


def test_clear_restores_import_defaults_for_a_typed_bvh_path(g1_editor, tmp_path):
    path = save_motion_bvh(tmp_path / "walk.bvh", walking_clip())
    fresh = IKRetargetConfigEditor(Mock(), source_path=path)
    g1_editor.source_settings.has_armature_joint = True
    g1_editor._clear_all()
    g1_editor.source_path_text = str(path)
    assert g1_editor.source_settings == fresh.source_settings
    clip = g1_editor._source_loader(path, None, g1_editor.source_settings).load(path)
    np.testing.assert_allclose(clip.motion.root_translations()[0], [-0.87, 0, 0.882], atol=1e-6)


def test_replacing_ik_clip_restores_profile_units(ik):
    ik.source_settings.translation_unit_scale = 0.01
    ik._load_source_motion("a.bvh")
    assert ik.source_settings.translation_unit_scale == 0.01
    ik._load_source_motion("b.bvh")
    assert ik.source_settings.translation_unit_scale == 1


def test_source_replacement_enters_mapping_once(ik):
    ik.target_visual = Mock()
    ik._set_view_mode(RetargetViewMode.PREVIEW_SOURCE)
    ik.target_visual.set_visible.assert_called_once_with(False)
    ik._load_source_motion("b.bvh")
    assert ik.view_mode is RetargetViewMode.EDIT_MAPPING
    ik.target_visual.set_visible.assert_called_with(True)
    visual = ik.source_visual.visual
    visual.set_joint_pickable.assert_called_once_with(True)
    visual.set_visible.assert_not_called()
    ik._set_view_mode(RetargetViewMode.PREVIEW_SOURCE)
    visual.set_joint_pickable.assert_called_with(False)


def test_clear_then_load_source_stages_preview_at_unit_scale(g1_editor, monkeypatch):
    editor = g1_editor
    editor.app.playback_controller = PlaybackController()
    editor._multiply_source_scale(2)
    editor._clear_all()
    assert editor.source_scale == editor.default_source_scale == 1
    assert not editor.has_unsaved_edits()
    source = walking_clip()
    monkeypatch.setattr(ik_retarget_editor.RetargetSourceLoader, "load", lambda *_: LoadedClip(source))
    define = Mock(side_effect=[RuntimeError("source preview"), Mock()])
    monkeypatch.setattr(ke.visual.SkeletalVisual, "define", define)
    spec = editor.sequencer._frame_spec()
    editor.source_path_text = "new.bvh"
    editor._try_load_source_motion()
    assert "source preview" in editor.status
    assert editor.source_motion is editor.source_visual is editor.source_path is None
    assert not editor.app.playback_controller.has_targets
    assert editor.sequencer._frame_spec() == spec
    editor.app.remove_prim.assert_called_with("/IK/Source")
    editor._load_source_motion(editor.source_path_text)
    assert editor.source_visual.motion is editor._scaled_source() is source
    assert editor.app.playback_controller.get_targets() == [editor.sequencer]


def test_pair_stages_source_and_target_before_replacing_either(g1_editor, monkeypatch):
    editor = g1_editor
    editor.source_path_text = "source.bvh"
    monkeypatch.setattr(ik_retarget_editor.RetargetSourceLoader, "load", lambda *_: LoadedClip(walking_clip()))
    define = Mock(side_effect=[Mock(), RuntimeError("source preview"), Mock()])
    monkeypatch.setattr(ke.visual.SkeletalVisual, "define", define)
    editor._load_config(editor.config_path_text)
    source, target = editor.source_visual, editor.target_visual
    editor.sequencer.set_current_frame(4)
    with pytest.raises(RuntimeError, match="source preview"):
        editor._load_config(editor.config_path_text)
    assert editor.source_visual is source and editor.target_visual is target
    assert editor.frame == 4
    source.visual.remove.assert_not_called()
    target.remove.assert_not_called()
    editor._load_config(editor.config_path_text)
    assert editor.source_visual.path != source.path
    source.visual.remove.assert_called_once()
    target.remove.assert_called_once()


def test_ik_shares_scaled_source_and_only_copies_requested_rows(mapped_ik, monkeypatch):
    editor = mapped_ik
    editor.stage.app = editor.app
    monkeypatch.setattr(ik_retarget_editor, "frame_subjects", Mock())
    monkeypatch.setattr(ke.visual.SkeletalVisual, "define", Mock())
    editor.source_visual = editor._build_source_visual("/IK/Source/Skeleton", editor.source_motion)
    scale = Mock(wraps=ke.animation.scale_skeleton_motion)
    monkeypatch.setattr(ke.animation, "scale_skeleton_motion", scale)
    editor.source_scale = 1.1
    editor.pre_render()
    source = editor.source_visual.motion
    one = editor._source_slice(5, 6)
    full = editor._source_slice(0, source.num_frames())
    scale.assert_called_once()
    np.testing.assert_array_equal(one.root_translations(), source.root_translations()[5:6])
    np.testing.assert_array_equal(one.local_rotations_wxyz(), source.local_rotations_wxyz()[5:6])
    np.testing.assert_array_equal(full.root_translations(), source.root_translations())
    assert one.motion_name().endswith("_000005_000006")
    for bounds in [(-1, 2), (3, 3), (0, source.num_frames() + 1)]:
        with pytest.raises(IndexError):
            editor._source_slice(*bounds)


def test_preview_only_rebuilds_for_position_changes_and_retries_after_fix(mapped_ik, monkeypatch):
    editor = mapped_ik
    build = Mock(wraps=ik_retarget_editor.build_ik_target_motion)
    monkeypatch.setattr(ik_retarget_editor, "build_ik_target_motion", build)
    editor.pre_render()
    editor.contact_links.append("target")
    editor.pre_render()
    build.assert_called_once()
    editor.source_root_joint = "missing"
    for _ in range(10):
        editor.pre_render()
    assert build.call_count == 2
    assert "missing" in editor._preview_error
    editor.source_root_joint = editor.config.source_root_joint
    editor.pre_render()
    assert not editor._preview_error
    assert editor.app.log_debug_points.call_count == 2


def test_auxiliary_region_updates_only_the_affected_positions(mapped_ik):
    editor = mapped_ik
    editor.auxiliary_points.append(AuxiliaryRetargetPoint(
        "mark", editor.source_motion.node_names()[1], "target", (0, 0, 0), region="aux"
    ))
    editor.region_scales["aux"] = (1, 1, 1)
    editor.pre_render()
    previous = editor._target_preview_positions.copy()
    editor.region_scales["aux"] = (2, 2, 2)
    editor.pre_render()
    expected = ik_retarget_editor.build_ik_target_motion(
        editor._scaled_source(), editor._working_config()
    ).positions
    np.testing.assert_array_equal(editor._target_preview_positions, expected)
    np.testing.assert_array_equal(previous[:, 0], expected[:, 0])
    assert not np.array_equal(previous[:, 1], expected[:, 1])


def test_root_scale_moves_mapping_and_auxiliary_together(mapped_ik):
    editor = mapped_ik
    joint = editor.link_mappings[0].source_joint
    editor.link_mappings[0] = IKEffectorMapping(joint, "target")
    editor.auxiliary_points.append(AuxiliaryRetargetPoint("mark", joint, "target", (0, 0, 0)))
    editor.root_scale = (1.0, 1.0, 2.0)
    editor.pre_render()
    points = editor._target_preview_positions
    np.testing.assert_array_equal(points[:, 0], points[:, 1])


def test_preview_retries_transient_failure_and_caches_invalid_edits(mapped_ik, monkeypatch):
    editor = mapped_ik
    targets = ik_retarget_editor.build_ik_target_motion(
        editor.source_motion, editor._working_config()
    )
    build = Mock(side_effect=[RuntimeError("transient"), targets])
    monkeypatch.setattr(ik_retarget_editor, "build_ik_target_motion", build)
    editor.pre_render()
    assert "transient" in editor._preview_error
    editor.pre_render()
    assert not editor._preview_error
    editor.app.log_debug_points.assert_called_once()
    validate = Mock(wraps=replace)
    monkeypatch.setattr(ik_retarget_editor, "replace", validate)
    editor.source_root_joint = ""
    for _ in range(5):
        editor.pre_render()
    validate.assert_called_once()
    assert "root names" in editor._preview_error
    editor.app.clear_debug_points.assert_called_once()


def test_scale_buttons_and_reset_reuse_matching_solution(mapped_ik):
    editor = mapped_ik
    editor._solved_request_key = (editor._working_config(), 0, 1, editor.detect_contacts)
    editor._set_view_mode(RetargetViewMode.PREVIEW_RESULT)
    editor._multiply_source_scale(2)
    editor.pre_render()
    assert editor.view_mode is RetargetViewMode.EDIT_MAPPING
    assert editor._tracked_solution is None
    assert editor._solution_range() is None
    editor._reset_source()
    editor.pre_render()
    assert editor._tracked_solution == range(1)
    assert editor._solution_range() == range(1)


def test_idle_controls_keep_mapping_and_auxiliary_objects(mapped_ik, monkeypatch):
    editor = mapped_ik
    mapping = editor.link_mappings[0] = replace(editor.link_mappings[0], position_weight=0.1)
    point = AuxiliaryRetargetPoint("mark", mapping.source_joint, "target", (0, 0, 0), weight=0.1)
    editor.auxiliary_points.append(point)
    editor.selected_mapping = editor.selected_auxiliary = 0
    ui = Mock()
    ui.calc_text_size.return_value = (16, 16)
    ui.selectable.return_value = False
    ui.input_text.side_effect = ui.checkbox.side_effect = lambda label, value: (False, value)
    ui.slider_float.side_effect = lambda label, value, *_: (False, float(np.float32(value)))
    monkeypatch.setattr(ik_retarget_editor, "imgui", ui)
    monkeypatch.setattr(ik_retarget_editor.ui, "imgui", ui)
    monkeypatch.setattr(ik_retarget_editor, "retarget_button", Mock(return_value=False))
    editor._render_mapping_panel()
    editor._render_auxiliary_panel()
    assert editor.link_mappings[0] is mapping
    assert editor.auxiliary_points[0] is point


def test_ik_target_shares_one_mjcf_description(monkeypatch):
    app = Mock(up_axis=ke.UpAxis.Z)
    app.scene.native = ke.scene.create_backend(ke.scene.BackendType.NATIVE)
    editor = IKRetargetConfigEditor(app)
    editor.stage = SimpleNamespace(path="/IK", units_per_meter=1.0, points=np.asarray)
    mjcf = Path(ke.__file__).resolve().parent / "assets/characters/kw/kw5.xml"
    profile = SimpleNamespace(
        visual_skeleton=mjcf, joint_order=(), rest_configuration=(),
        coordinate_system="z_up_x_forward",
    )
    monkeypatch.setattr(pyroki, "load_urdf_model", Mock())
    load = Mock(wraps=ke.asset.MJCFLoader.load)
    from_data = Mock(wraps=ke.visual.ArticulationVisualAsset.from_data)
    monkeypatch.setattr(ke.asset.MJCFLoader, "load", load)
    monkeypatch.setattr(ke.visual.ArticulationVisualAsset, "from_data", from_data)
    editor._create_target(profile, "kw.json")
    load.assert_called_once()
    from_data.assert_called_once()
    root = app.scene.native.get_prim_at_path("/IK/Target")
    assert root.get_articulation_component().asset_path == str(mjcf)
    surface = editor.target_visual
    assert surface.asset.num_bodies == surface.skeleton_tree.num_joints()

    # The first frame must be ready even when no viewport UI is drawn.
    fit = Mock()
    monkeypatch.setattr(ik_retarget_editor, "frame_subjects", fit)
    editor.pre_render()
    editor.pre_render()
    fit.assert_called_once()
    assert ke.imgui._editor_mesh_floor(root, app.up_axis) == pytest.approx(0, abs=1e-5)


def test_preview_stage_points_keep_identity_and_convert_axes():
    app = Mock(up_axis=ke.UpAxis.Z, preview_units_per_meter=1.0)
    points = np.asarray([[1, 2, 3]], dtype=np.float32)
    assert PreviewStage(app, "Z", ke.UpAxis.Z).points(points) is points
    converted = PreviewStage(app, "Y", ke.UpAxis.Y).points(points)
    np.testing.assert_array_equal(converted, [[1, -3, 2]])


def test_ik_rest_pose_only_updates_when_placement_changes():
    editor = IKRetargetConfigEditor(Mock())
    editor.target_visual = Mock()
    editor._align_robot = Mock()
    editor.mapper = Mock()
    editor.rest_q = np.zeros(7)
    for _ in range(60):
        editor.pre_render()
    editor.mapper.to_skeleton_state.assert_called_once()
    editor.target_visual.apply_state.assert_called_once()
    editor.overlap_preview = not editor.overlap_preview
    editor.pre_render()
    assert editor.target_visual.apply_state.call_count == 2


def test_replacing_a_solution_updates_the_same_frame_once(ik):
    ik.target_visual = Mock()
    ik._align_robot = Mock()
    ik._robot_points = Mock()
    ik.mapper = Mock()
    for contacts in (True, False):
        ik.detect_contacts = contacts
        solve_frame(ik, 0)
        ik.solved_q = np.zeros((1, 7))
        ik.pre_render()
        ik.pre_render()
    assert ik.mapper.to_skeleton_state.call_count == 2
    assert ik.target_visual.apply_state.call_count == 2


def test_mapping_filter_tracks_edits_and_preserves_original_indices():
    table = ui.MappingList()
    rows = (("Hand", "", False), ("LeftArm", "Elbow", True), ("RightArm", "Wrist", False))
    table.query = " ARM "
    matches = table._matching_ids(rows)
    assert matches == [1, 2]
    assert table._matching_ids(rows) is matches
    table.filter = "Issues"
    assert table._matching_ids(rows) == [1]
    table.filter = "Mapped"
    mutable = list(rows)
    assert table._matching_ids(mutable) == [1, 2]
    mutable[1] = ("LeftArm", "", False)
    assert table._matching_ids(mutable) == [2]


def test_ik_panels_share_pose_inputs_and_follow_live_mapping_edits(mapped_ik, monkeypatch):
    editor = mapped_ik
    editor.target_link_names = ("target", "other")
    editor.pre_render()
    first = editor._panel_config()
    current = Mock(wraps=editor._current_config)
    update = Mock(wraps=editor.browser.update)
    monkeypatch.setattr(editor, "_current_config", current)
    monkeypatch.setattr(editor.browser, "update", update)
    for _ in range(3):
        editor.pre_render()
        for _ in range(4):
            assert editor._panel_config() is first
    assert current.call_count == 3
    update.assert_not_called()

    source = editor.link_mappings[0].source_joint
    editor.link_mappings.append(IKEffectorMapping(source, "other"))
    editor.pre_render()
    update.assert_called_once()
    assert editor._panel_config() is not first
    assert editor.browser.pairs[1] == (source, "other")


def test_viewer_tracks_keep_time_loop_and_pan_on_grid_change():
    panel = ke.MotionSequencerPanel()
    panel.set_motions(["fast", "slow"], [180, 90], [60, 30])
    panel.set_current_frame(52)
    panel.set_loop(True)
    panel.set_loop_range(20, 81)
    panel.set_playing(True)
    panel._set_view(12, True, 0, False)
    panel._replace_motion_tracks(["slow"], [90], [30])
    assert panel.is_playing() and panel.current_frame() == 26
    assert panel.loop_range() == (10, 40) and panel._view()[0] == 6
    panel._replace_motion_tracks(["short"], [32], [30])
    assert panel.loop_range() == (10, 31)
    panel._replace_motion_tracks(["short"], [8], [30])
    assert panel.loop_range() is None


@pytest.mark.parametrize("action", ["restore", "edit", "play"])
def test_viewer_hiding_long_track_preserves_offscreen_time_loop_and_pan(action):
    panel = ke.MotionSequencerPanel()
    panel.set_motions(["long", "short"], [180, 30], [30, 30])
    panel.set_loop(True)
    panel.set_loop_range(90, 120)
    panel.set_current_frame(100)
    panel._set_view(65, True, 0, False)
    panel._replace_motion_tracks(["short"], [30], [30], hidden_duration=6.0)
    assert panel.current_frame() == 10 and panel.loop_range() is None
    assert panel._view()[0] == 29
    if action == "edit":
        panel.set_current_frame(12)
        panel.set_loop_range(8, 15)
        panel._set_view(4, True, 0, False)
    elif action == "play":
        panel.set_playing(True)
        panel._advance(.1)
        panel.set_playing(False)
    panel._replace_motion_tracks(["long", "short"], [180, 30], [30, 30])
    assert panel.current_frame() == {"restore": 100, "edit": 12, "play": 13}[action]
    assert panel.loop_range() == ((8, 15) if action == "edit" else (90, 120))
    assert panel._view()[0] == (4 if action == "edit" else 65)


@pytest.mark.parametrize("hide_first", [False, True])
def test_viewer_unloading_long_track_discards_offscreen_time_loop_and_pan(hide_first):
    panel = ke.MotionSequencerPanel()
    panel.set_motions(["long", "short"], [180, 30], [30, 30])
    panel.set_loop(True)
    panel.set_loop_range(90, 120)
    panel.set_current_frame(100)
    panel._set_view(65, True, 0, False)
    if hide_first:
        panel._replace_motion_tracks(["short"], [30], [30], hidden_duration=6.0)
    panel._replace_motion_tracks(["short"], [30], [30])
    panel._replace_motion_tracks(["short", "other"], [30, 240], [30, 30])
    assert panel.current_frame() == 10 and panel.loop_range() is None
    assert panel._view()[0] == 29


def test_viewer_loop_round_trip_preserves_original_boundaries_until_edited():
    panel = ke.MotionSequencerPanel()
    panel.set_motion("fast", 120, 30)
    panel._set_view(10, True, 0, False)
    panel.set_loop_range(10, 29)
    panel._replace_motion_tracks(["slow"], [80], [20], hidden_duration=4.0)
    assert panel._view()[0] == 7
    assert panel.loop_range() == (7, 19)
    panel._replace_motion_tracks(["fast"], [120], [30])
    assert panel.loop_range() == (10, 29)
    assert panel._view()[0] == 10
    panel.set_loop_range(30, 59)
    panel._replace_motion_tracks(["slow"], [80], [20], hidden_duration=4.0)
    assert panel.loop_range() == (20, 39)
    panel.clear_loop_range()
    panel._replace_motion_tracks(["fast"], [120], [30])
    assert panel.loop_range() is None


def test_ik_hidden_parent_skips_result_poses_and_labels(ik, monkeypatch):
    scene = ke.scene.create_backend(ke.scene.BackendType.NATIVE)
    ik.app.scene.native = scene
    root = scene.define_prim("/IK", ke.scene.PrimType.XFORM)
    scene.define_prim(ik.source_visual.path, ke.scene.PrimType.XFORM)
    target = scene.define_prim("/IK/Robot", ke.scene.PrimType.XFORM)
    solve_frame(ik, 0)
    ik.review = RetargetReview(ik.stage, ik.source_visual, target.get_path(), Mock(), Mock())
    ik.frame_requested = False
    ik._apply_target_pose = Mock()
    ik._sync_source_visual = Mock()
    labels = Mock()
    monkeypatch.setattr(ik_retarget_editor.ui, "viewport_pair", labels)

    root.set_visible(False)
    ik.pre_render()
    ik.draw_viewport_overlay()
    labels.assert_not_called()
    ik._sync_source_visual.assert_not_called()
    ik._apply_target_pose.assert_not_called()

    root.set_visible(True)
    target.set_active(False)
    ik.pre_render()
    ik.draw_viewport_overlay()
    labels.assert_called_once_with(ik.app, "Source", "")
    ik._sync_source_visual.assert_called_once()
    ik._apply_target_pose.assert_not_called()
    target.set_active(True)
    ik.pre_render()
    ik._apply_target_pose.assert_called_once_with(42)


def test_result_track_preserves_source_playback():
    panel = ke.MotionSequencerPanel()
    panel.set_motion("Source", 104, 30)
    panel.set_loop_range(20, 80)
    panel.set_loop(True)
    panel.set_current_frame(52)
    panel.set_playing(True)
    source = panel._motion_id
    for bounds in ((48, 55), (0, 103), (24, 24), None):
        panel._set_result_track("IK Result", bounds, 3)
        assert panel._motion_id == source and panel._frame_spec() == (104, 30)
        assert panel.current_frame() == 52 and panel.loop_range() == (20, 80)
        assert panel.is_playing()
    with pytest.raises(ValueError, match="Result range"):
        panel._set_result_track("IK Result", (10, 104), 3)


def test_partial_solve_stays_on_source_frame(ik):
    ik.sequencer.set_loop_range(40, 55)
    ik.sequencer.set_current_frame(45)
    solve_frame(ik, 45)
    assert ik.solve_result is not None, ik.status
    assert ik.sequencer.current_frame() == 45
    assert ik.sequencer.loop_range() == (40, 55)
    ik.check_output_range(range(45, 47, 2))
    with pytest.raises(ValueError, match="IK result"):
        ik.check_output_range(range(45, 47))
    ik._apply_target_pose = Mock()
    ik.pre_render()
    ik._apply_target_pose.assert_called_once_with(42)
    ik.sequencer.set_current_frame(50)
    ik.pre_render()
    ik._apply_target_pose.assert_called_with()
    ik._set_view_mode(RetargetViewMode.EDIT_MAPPING)
    ik.check_output_range(range(45, 47))
    solve_frame(ik, 45)
    assert ik.sequencer.current_frame() == 45
    assert ik.view_mode is RetargetViewMode.PREVIEW_RESULT


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_retarget_seeks_exact_frames_and_stops(ik, fps):
    panel = ik.sequencer
    ik.config = None
    ik._source_loader.return_value.load = lambda _: LoadedClip(frame_number_motion(125, fps))
    ik._load_source_motion("long.bvh")
    panel.set_current_frame(123)
    ik.pre_render()
    assert ik.frame == panel.current_frame() == 123
    panel.set_loop(False)
    panel.set_playing(True)
    ik.app.get_delta_time.return_value = 0.1
    ik.pre_render()
    assert ik.frame == 124 and not panel.is_playing()


@pytest.mark.parametrize(
    "render",
    [
        MotionTools.pre_render,
        RetargetEditor.pre_render,
        DatasetMotionViewer.pre_render,
        ArticulationMotionViewer.pre_render,
    ],
)
def test_preview_end_and_loop_range(render):
    panel = ke.MotionSequencerPanel()
    panel.set_motion("Preview", 120, 30)
    tool = Mock(sequencer=panel, showing_result=True, frame_requested=False)
    tool.get_delta_time.return_value = tool.app.get_delta_time.return_value = 0.1
    tool.loaded = [Mock()]
    tool.motion = walking_clip()
    panel.set_loop(True)
    panel.set_current_frame(116)
    panel.set_playing(True)
    render(tool)
    assert panel.current_frame() == 119 and panel.is_playing()
    panel.set_loop_range(10, 19)
    panel.set_current_frame(18)
    panel.set_playing(True)
    render(tool)
    assert panel.current_frame() == 11 and panel.is_playing()
    panel.set_loop(False)
    panel.set_current_frame(118)
    panel.set_playing(True)
    render(tool)
    assert panel.current_frame() == 119 and not panel.is_playing()


@pytest.mark.parametrize("frame", [0, 60, 75, 89])
def test_entry_window_allows_ik_without_a_seek(frame):
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()), frame=frame)
    assert editor.frame == frame
    assert editor.range_end - editor.range_start == 60
    if frame <= 60:
        assert editor.range_start == 0
    target = editor._new_target(editor._control_path()[frame])
    editor._commit(editor.edits.put_target(target))
    assert editor.edits.target(frame, editor.joint_idx) == target


@pytest.mark.parametrize("loop", [True, False])
def test_mixed_rate_previews_use_the_source_clock(loop):
    panel = ke.MotionSequencerPanel()
    panel.set_motions(["source", "fast"], [25, 600], [24, 60])
    panel.set_loop(loop)
    panel.set_playing(False)
    motion = SimpleNamespace(fps=lambda: 24, num_frames=lambda: 25)
    preview = Mock(motion=motion)
    viewer = Mock(sequencer=panel, motion=motion, source_visual=None)
    viewer.get_delta_time.return_value = 1 / 60
    for sample, expected in ((24.75, 24), (25, 0), (75, 0), (78.75, 3)):
        panel.set_current_time(sample / 24)
        RetargetMotionPreview.apply_time(preview, panel.current_time(), loop=loop)
        ArticulationMotionViewer.pre_render(viewer)
        assert viewer.frame == (expected if loop else 24)
        preview.apply_frame.assert_called_with(viewer.frame)


@pytest.mark.parametrize("child", ["skin", "surface"])
def test_preview_samples_once_in_local_space_before_world_conversion(
    monkeypatch, child
):
    stage = Mock(units_per_meter=1.0)

    def world_space(state):
        state.set_root_translation((5.0, 6.0, 7.0))
        return state

    stage.display_state.side_effect = world_space
    clip = walking_clip()
    motion = Mock(wraps=clip)
    monkeypatch.setattr(ke.visual.SkeletalVisual, "define", Mock())
    preview = RetargetMotionPreview(stage, None, "/A", motion, offset=(1.5, 0.0, 0.0))
    attachment = Mock()
    setattr(preview, child, attachment)
    local = []
    attachment.apply_state.side_effect = lambda state: local.append(
        state.root_translation().x
    )
    buffer = preview.display_state
    motion.frame.reset_mock()
    preview.apply_time(123 / 30)
    preview.apply_time(123 / 30)
    index = 123 % clip.num_frames()
    motion.frame.assert_not_called()
    motion.sample_into.assert_called_once_with(index / clip.fps(), buffer, False)
    expected = clip.frame(index).root_translation().x + 1.5
    assert local == pytest.approx([expected])
    motion.local_rotations_wxyz.assert_not_called()
    (sample,) = attachment.apply_state.call_args.args
    np.testing.assert_allclose(sample.get_joint_quat(1), clip.local_rotations_wxyz()[index, 1])
    (world,) = preview.visual.apply_state.call_args.args
    assert world.root_translation().x == 5.0
    preview.offset = (0.0, 0.0, 0.0)
    preview.apply_frame(index)
    assert motion.sample_into.call_count == 2
    assert preview.display_state is buffer
    assert local[-1] == pytest.approx(expected - 1.5)
    preview.set_motion(clip)
    preview.set_motion(ke.animation.scale_skeleton_motion(clip, 2.0))
    preview.apply_frame(0)
    assert preview.visual.apply_state.call_count == 4
    retimed = ke.animation.SkeletonMotion.from_arrays(
        clip.skeleton_tree, clip.root_translations(), clip.local_rotations_wxyz(), 23.976
    )
    preview.set_motion(retimed)
    preview.apply_frame(index)
    assert local[-1] == pytest.approx(expected - 1.5)
    np.testing.assert_allclose(preview.display_state.get_joint_quat(1), retimed.local_rotations_wxyz()[index, 1])
    preview.set_visible(False)
    attachment.set_visible.assert_called_once_with(False)
    preview.remove()
    attachment.remove.assert_called_once()
