"""Exercise skeletal edits, constraints and motion round trips without a scene."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from kangengine.animation import SkeletonMotion, SkeletonTree
from kangengine.animation.IK import IKChain, solve_ik_motion, solve_full_body_ik
from kangengine.animation._editing.motion_document import (
    Edits,
    Hinge,
    MotionDocument,
    PoseKey,
    Target,
    pose_keys,
)
from kangengine.animation._editing.motion_evaluator import (
    Evaluation,
    control_points,
    evaluate,
)
from kangengine.animation._editing.sample_motion import walking_clip
from kangengine.asset import BVHLoader
from kangengine.exports import save_motion_bvh
from kangengine.utils.batched_rotations import (
    quat_wxyz_conjugate,
    quat_wxyz_multiply,
    quat_wxyz_to_rotation_vector,
)


def _bvh_roundtrip(path: Path, motion: SkeletonMotion) -> SkeletonMotion:
    exported = save_motion_bvh(path, motion)
    return BVHLoader.load_motion(
        bvh_path=str(exported), scale=1.0, has_armature_joint=False
    )


def _arm_motion(frames: int = 1) -> SkeletonMotion:
    tree = SkeletonTree(
        ["base", "arm", "hand"],
        [-1, 0, 1],
        [[0, 0, 0], [0, 1, 0], [0.6, 0, 0]],
        [[1, 0, 0, 0]] * 3,
    )
    return SkeletonMotion.from_arrays(
        tree, [[0, 0, 0]] * frames, [[[1, 0, 0, 0]] * 3] * frames, 30
    )


def test_root_lock_preserves_each_input_translation() -> None:
    motion = _arm_motion(2)
    positions = np.array([[0, 0, 0], [1, 2, -3]], np.float32)
    motion = SkeletonMotion.from_arrays(
        motion.skeleton_tree, positions, motion.local_rotations_wxyz(), 30
    )
    targets = (positions + [0.7, 1.0, 0.0])[:, None]
    chains = (IKChain("hand", (("arm", (0, 0, 1)),)),)

    free = solve_ik_motion(motion, targets, chains, control_root_rotation=False)
    locked = solve_ik_motion(
        motion, targets, chains, control_root_rotation=False, lock_root_translation=True
    )

    assert free.final_errors.max() < 0.002
    np.testing.assert_array_equal(locked.motion.root_translations(), positions)
    np.testing.assert_allclose(locked.final_errors, 0.1, atol=1e-6)

    _, _, errors, _ = solve_full_body_ik(
        motion.frame(1),
        targets[1],
        [2],
        [[0, 0, 0]],
        [1],
        [[0, 0, 1]],
        lock_root_translation=True,
    )
    np.testing.assert_allclose(errors, 0.1, atol=1e-6)


def test_cubic_slopes_and_eased_rotations():
    source = _arm_motion(11)
    edits = Edits(keys=(
        PoseKey(1, -1, (0, 0, 0), "cubic", out_slope=(1, None, None)),
        PoseKey(5, -1, (4, 4, 0), "ease"),
        PoseKey(9, -1, (8, 8, 0)),
        PoseKey(1, 1, (1, 0, 0, 0), "ease"),
        PoseKey(5, 1, (0, 0, 0, 1)),
    ))
    result = evaluate(source, edits).motion
    roots = result.root_translations()
    np.testing.assert_allclose(roots[3], [2.5, 2, 0])
    np.testing.assert_allclose(roots[6], [4.625, 4.625, 0])
    np.testing.assert_array_equal(roots[[0, 10]], np.zeros((2, 3)))
    angle = np.pi * 0.15625
    np.testing.assert_allclose(result.local_rotation(2, 1),
                               [np.cos(angle / 2), 0, 0, np.sin(angle / 2)], atol=1e-6)


def test_cubic_rotation_crosses_wrap_on_short_arc():
    source = _arm_motion(9)
    w, x = np.cos(np.deg2rad(89.5)), np.sin(np.deg2rad(89.5))
    edits = Edits(keys=(
        PoseKey(0, 1, (w, x, 0, 0), "cubic"),
        PoseKey(8, 1, (w, -x, 0, 0)),
    ))
    rotations = evaluate(source, edits).motion.local_rotations_wxyz()[:, 1]
    np.testing.assert_allclose(np.linalg.norm(rotations, axis=1), 1, atol=1e-6)
    assert np.max(abs(rotations[:, 0])) < 0.01


def test_interpolation_channels_and_edit_history() -> None:
    doc = MotionDocument(_arm_motion(5))
    doc.commit(
        doc.edits.put_keys(
            [
                PoseKey(1, 1, (1, 0, 0, 0), "linear"),
                PoseKey(3, 1, (0, 0, 0, 1)),
                PoseKey(1, -1, (0, 0, 0), "step"),
                PoseKey(3, -1, (2, 0, 0)),
            ]
        )
    )
    result = evaluate(doc.source, doc.edits)
    np.testing.assert_allclose(
        result.motion.global_positions()[2, 2], [0, 1.6, 0], atol=1e-6
    )
    np.testing.assert_array_equal(
        result.motion.root_translations()[:, 0], [0, 0, 0, 2, 0]
    )

    with pytest.raises(ValueError, match="Destination"):
        doc.edits.move([doc.edits.key(1, 1)], 2, 5)
    doc.commit(doc.edits.move([doc.edits.key(3, 1), doc.edits.key(3, -1)], 1, 5))
    assert doc.edits.key(4, 1) and doc.edits.key(4, -1)
    doc.undo()
    assert doc.edits.key(3, 1)
    doc.redo()
    assert doc.edits.key(4, 1)

    doc.undo()
    doc.commit(doc.edits.remove([doc.edits.key(1, 1)]))
    doc.redo()
    assert doc.edits.key(1, 1) is None


def test_walking_contact_retime_roundtrip(tmp_path: Path) -> None:
    source = walking_clip()
    original = source.local_rotations_wxyz().copy()
    positions = source.global_positions()
    edits = Edits()
    for frame in (24, 56):
        edits = edits.put_keys(pose_keys(source, frame))
    foot = Target(30, 5, tuple(positions[30, 5].tolist()), 30, 49, pinned=True)
    hand = Target(40, 14, tuple(positions[40, 14] + [0.035, 0.08, 0.03]), 24, 57)
    doc = MotionDocument(source, edits.put_target(foot).put_target(hand))

    doc.commit(doc.edits.move([hand], 6, 90))
    assert (
        doc.edits.target(40, 14) is None
        and doc.edits.target(46, 14).position == hand.position
    )
    assert doc.edits.target(48, 5) == foot and doc.edits.target(49, 5) is None
    with pytest.raises(ValueError):
        doc.edits.put_target(replace(hand, joint=5))

    result = evaluate(source, doc.edits)
    result.check_export()
    actual = result.motion.global_positions()
    assert np.linalg.norm(actual[46, 14] - hand.position) < 0.005
    assert np.max(np.linalg.norm(actual[30:49, 5] - foot.position, axis=1)) < 0.002
    np.testing.assert_array_equal(source.local_rotations_wxyz(), original)
    np.testing.assert_array_equal(
        result.motion.root_translations(), source.root_translations()
    )
    outside = np.r_[0:25, 56:90]
    np.testing.assert_array_equal(
        result.motion.local_rotations_wxyz()[outside], original[outside]
    )

    before = evaluate(source, edits.put_target(foot))
    preview, _ = before.preview(46, doc.edits.target(46, 14), True)
    # Single-frame sampling normalizes input quaternions before solving.
    np.testing.assert_allclose(
        preview.compute_global_matrices()[:, :3, 3], actual[46], atol=1e-5
    )

    path = tmp_path / "edit.npz"
    doc.save(path)
    reopened = MotionDocument.load(path)
    assert reopened.edits == doc.edits
    baked = evaluate(reopened.source, reopened.edits).motion
    np.testing.assert_allclose(baked.global_positions(), actual, atol=1e-6)

    # This rig lists the legs before the shoulders, unlike BVH channel order.
    exported = _bvh_roundtrip(tmp_path / "walk.bvh", baked)
    order = [exported.node_names().index(n) for n in source.node_names()]
    np.testing.assert_allclose(exported.global_positions()[:, order], actual, atol=2e-6)
    doc.undo()
    assert doc.edits.target(40, 14) == hand


def test_offset_pin_and_conflicting_full_pose() -> None:
    motion = _arm_motion()
    offset = (0.1, 0.0, 0.0)
    pin = Target(0, 2, (0.65, 1.12, 0.0), 0, 1, offset, pinned=True)
    edits = Edits().put_target(pin)
    result = evaluate(motion, edits)
    point = control_points(result.motion.global_matrices(), 2, offset)[0]
    assert np.linalg.norm(point - pin.position) < 0.005
    frozen = evaluate(motion, edits.put_keys(pose_keys(motion, 0)))
    np.testing.assert_array_equal(
        frozen.motion.local_rotations_wxyz(), motion.local_rotations_wxyz()
    )
    with pytest.raises(ValueError, match="frame 0"):
        frozen.check_export()


def test_temporal_ik_reduces_changes_in_angular_velocity(tmp_path: Path) -> None:
    source = walking_clip()
    positions = source.global_positions()
    foot = Target(
        30,
        5,
        tuple(positions[30, 5].tolist()),
        30,
        49,
        pinned=True,
        rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
        bend_direction=(0.0, 0.0, 1.0),
    )
    hand = Target(
        46,
        14,
        tuple(positions[40, 14] + [0.035, 0.08, 0.03]),
        24,
        57,
        bend_direction=(0.0, 0.0, -1.0),
    )
    doc = MotionDocument(source)
    edits = doc.edits.put_target(foot).put_target(hand)
    edits = edits.with_hinge(4, Hinge(4, (1.0, 0.0, 0.0), 0.0, 2.6))
    edits = edits.with_hinge(13, Hinge(13, (1.0, 0.0, 0.0), -2.6, 0.0))
    doc.commit(edits)
    original = torch.from_numpy(source.local_rotations_wxyz())

    def roughness(result: Evaluation) -> torch.Tensor:
        # RMS second difference of rotation corrections in rad/frame^2.
        solved = torch.from_numpy(result.motion.local_rotations_wxyz())
        delta = quat_wxyz_to_rotation_vector(
            quat_wxyz_multiply(solved, quat_wxyz_conjugate(original))
        )
        return torch.diff(delta[23:58], n=2, dim=0).square().sum(-1).mean().sqrt()

    independent = evaluate(source, replace(edits, smoothing=0.0))
    result = evaluate(source, edits)
    independent.check_export()
    result.check_export()
    assert roughness(result) < 0.8 * roughness(independent)
    assert result.errors.max() < 0.002
    assert result.angle_errors_deg.max() < 0.1
    np.testing.assert_array_equal(
        result.motion.root_translations(), source.root_translations()
    )
    outside = np.r_[0:25, 56:90]
    np.testing.assert_array_equal(
        result.motion.local_rotations_wxyz()[outside], original.numpy()[outside]
    )
    preview, error = result.preview(46, hand, True)
    assert error < 0.002
    np.testing.assert_allclose(
        preview.compute_global_matrices()[5, :3, :3], np.eye(3), atol=0.001
    )
    doc.commit(edits.with_hinge(4, None))
    doc.undo()
    path = tmp_path / "temporal.npz"
    doc.save(path)
    reopened = MotionDocument.load(path)
    assert reopened.edits == edits
    baked = evaluate(reopened.source, reopened.edits).motion
    np.testing.assert_allclose(
        baked.global_matrices(), result.motion.global_matrices(), atol=2e-6
    )
    exported = _bvh_roundtrip(tmp_path / "temporal.bvh", baked)
    order = [exported.node_names().index(n) for n in source.node_names()]
    np.testing.assert_allclose(
        exported.global_matrices()[:, order], result.motion.global_matrices(), atol=2e-6
    )


def test_hinge_bound_and_frozen_channels() -> None:
    source = _arm_motion(3)
    hinge = Hinge(1, (0.0, 0.0, 1.0), 0.0, np.pi / 6)
    keys = (PoseKey(1, 0, (1, 0, 0, 0)),)
    target = Target(1, 2, (0.0, 1.6, 0.0), 1, 2)
    edits = Edits(keys, (target,), hinges=(hinge,), smoothing=1.0)
    result = evaluate(source, edits)
    rotations_wxyz = result.motion.local_rotations_wxyz()
    np.testing.assert_allclose(
        rotations_wxyz[1, 1], (np.cos(np.pi / 12), 0, 0, np.sin(np.pi / 12)), atol=1e-6
    )
    np.testing.assert_array_equal(
        rotations_wxyz[:, 0], source.local_rotations_wxyz()[:, 0]
    )
    with pytest.raises(ValueError, match="5 mm at frame 1"):
        result.check_export()
    with pytest.raises(ValueError, match="minimum"):
        edits.with_hinge(1, replace(hinge, lower=hinge.upper))
    free = evaluate(source, replace(edits, lock_root=False))
    free.check_export()
    assert np.linalg.norm(free.motion.root_translations()[1]) > 0.5


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_pole_selects_elbow_side(sign: float) -> None:
    goal = Target(0, 2, (0.6, 1.0, 0.0), 0, 1, bend_direction=(0.0, 0.0, sign))
    result = evaluate(_arm_motion(), Edits(targets=(goal,), smoothing=1.0))
    result.check_export()
    assert sign * result.motion.global_positions()[0, 1, 2] > 0.45


def test_rotation_pin_sign_and_unreachable_orientation() -> None:
    source = _arm_motion(7)
    rotation = tuple(-np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2))
    goal = Target(1, 2, (0.6, 1.0, 0.0), 1, 6, pinned=True, rotation_wxyz=rotation)
    edits = Edits(targets=(goal,), smoothing=1.0)
    result = evaluate(source, edits)
    result.check_export()
    expected = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(
        result.motion.global_matrices()[1:6, 2, :3, :3],
        np.broadcast_to(expected, (5, 3, 3)),
        atol=0.004,
    )
    frozen = evaluate(source, edits.put_keys(pose_keys(source, 3)))
    assert frozen.angle_errors_deg[3] == pytest.approx(90)
    with pytest.raises(ValueError, match="Rotation error.*frame 3"):
        frozen.check_export()


def test_sparse_rotation_key_eases_in_only_on_unlocked_channels() -> None:
    source = _arm_motion(9)
    goal = Target(
        4, 2, (0.6, 1.0, 0.0), 0, 9, rotation_wxyz=(2**-0.5, 2**-0.5, 0.0, 0.0)
    )
    keys = tuple(
        PoseKey(frame_idx, joint_idx, (1, 0, 0, 0), "step")
        for frame_idx in (0, 8)
        for joint_idx in (0, 1)
    )
    result = evaluate(source, Edits(keys=keys, targets=(goal,), smoothing=1.0))
    result.check_export()
    rotations = result.motion.local_rotations_wxyz()
    np.testing.assert_array_equal(
        rotations[:, :2], source.local_rotations_wxyz()[:, :2]
    )
    twist = rotations[:, 2, 1]
    assert twist[0] == twist[-1] == 0
    assert np.all(np.diff(twist[:5]) > 0)
    assert np.all(np.diff(twist[4:]) < 0)


def test_hinge_axis_is_relative_to_bind_pose() -> None:
    bind = [(1, 0, 0, 0), (2**-0.5, 0, 2**-0.5, 0), (1, 0, 0, 0)]
    tree = SkeletonTree(
        ["base", "arm", "hand"], [-1, 0, 1], [[0, 0, 0], [0, 1, 0], [0.6, 0, 0]], bind
    )
    source = SkeletonMotion.from_arrays(tree, [[0, 0, 0]], [bind], 30.0)
    limit = Hinge(1, (0.0, 0.0, 1.0), 0.0, np.pi / 6)
    target = Target(0, 2, (0.0, 1.6, 0.0), 0, 1)
    keys = (PoseKey(0, 0, (1, 0, 0, 0)),)
    result = evaluate(source, Edits(keys, (target,), hinges=(limit,), smoothing=1.0))
    # Bind rotates the hinge's +Z axis onto world +X.
    np.testing.assert_allclose(
        result.motion.global_positions()[0, 2],
        (0.0, 1.3, -0.6 * np.cos(np.pi / 6)),
        atol=1e-6,
    )


def test_trail_group_preserves_pins_and_roundtrips(tmp_path: Path) -> None:
    source = walking_clip()
    pin = Target(
        30,
        5,
        tuple(source.global_positions()[30, 5].tolist()),
        30,
        49,
        pinned=True,
        rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
    )
    edits = Edits(targets=(pin,), smoothing=1.0).put_keys(pose_keys(source, 24))
    doc = MotionDocument(source, edits)
    path = evaluate(source, edits).motion.global_positions()[:, 14]
    frames = [34, 40, 46]
    delta = np.array([0.025, 0.055, 0.02])
    doc.commit(
        edits.translate_trail(
            frames,
            path,
            delta,
            joint=14,
            offset=(0.0, 0.0, 0.0),
            start=24,
            end=57,
            falloff_frames=6,
        )
    )
    assert len(doc.edits.targets) == 4
    assert doc.edits.target(40, 5) == pin
    assert doc.edits.keys == edits.keys
    result = evaluate(source, doc.edits)
    result.check_export()
    np.testing.assert_allclose(
        result.motion.global_positions()[frames, 14], path[frames] + delta, atol=0.0003
    )
    assert result.errors.max() < 0.002
    file = tmp_path / "trail.npz"
    doc.save(file)
    saved = MotionDocument.load(file)
    assert saved.edits == doc.edits
    np.testing.assert_allclose(
        evaluate(saved.source, saved.edits).motion.global_positions(),
        result.motion.global_positions(),
        atol=2e-6,
    )
    doc.undo()
    assert doc.edits == edits
    doc.redo()
    assert doc.edits == saved.edits


@pytest.mark.parametrize("radius", [0, 3])
def test_trail_radius_and_overlapping_weights(radius: int) -> None:
    motion = _arm_motion(15)
    path = motion.global_positions()[:, 2]
    delta = np.array([0.0, 0.08, 0.0])
    point = (2, (0.0, 0.0, 0.0))
    edits = Edits(smoothing=1.0).translate_trail(
        [5, 8],
        path,
        delta,
        joint=2,
        offset=point[1],
        start=0,
        end=15,
        falloff_frames=radius,
    )
    result = evaluate(motion, edits)
    result.check_export()
    affected = set(range(2, 12)) if radius else {5, 8}
    assert set(result.active) == affected
    outside = sorted(set(range(15)) - affected)
    np.testing.assert_array_equal(
        result.motion.local_rotations_wxyz()[outside],
        motion.local_rotations_wxyz()[outside],
    )
    if radius:
        # Halfway toward the left boundary the influence is 50%.
        np.testing.assert_allclose(result.active[3][point][0], path[3] + 0.5 * delta)
        # The two samples bracket these frames without doubling the translation.
        for frame in (6, 7):
            position, authored = result.active[frame][point]
            assert authored is None
            np.testing.assert_allclose(position, path[frame] + delta)


def test_trail_respects_existing_targets_and_rejects_conflicts() -> None:
    motion = _arm_motion(17)
    point = (2, (0.0, 0.0, 0.0))
    key = Target(
        4,
        2,
        (0.6, 1.06, 0.0),
        0,
        17,
        rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
        bend_direction=(0.0, 0.0, 1.0),
    )
    edits = Edits(targets=(key,), smoothing=1.0)
    before = evaluate(motion, edits)
    path = before.motion.global_positions()[:, 2]
    delta = np.array([0.0, 0.04, 0.0])
    options = dict(joint=2, offset=point[1], start=0, end=17, falloff_frames=2)
    after = edits.translate_trail([10], path, delta, **options)
    result = evaluate(motion, after)
    for frame in (1, 4, 5, 7, 13, 15):
        np.testing.assert_array_equal(
            before.active[frame][point][0], result.active[frame][point][0]
        )
    assert after.target(4, 2) == key
    moved = after.translate_trail([4, 10], path, delta, **options)
    assert moved.target(4, 2) == replace(
        key, position=tuple(np.asarray(key.position) + delta), falloff_frames=2
    )

    with pytest.raises(ValueError, match="offset"):
        after.translate_trail(
            [4, 10], path, delta, **{**options, "offset": (0.1, 0.0, 0.0)}
        )
    pin = replace(key, pinned=True)
    with pytest.raises(ValueError, match="pinned"):
        Edits(targets=(pin,)).translate_trail([4, 10], path, delta, **options)
    assert edits.targets == (key,)


def test_unrelated_npz_reports_a_project_error(tmp_path: Path) -> None:
    path = tmp_path / "robot.npz"
    np.savez(path, qpos=np.zeros(3))
    with pytest.raises(ValueError, match="motion project"):
        MotionDocument.load(path)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_old_project_keeps_position_only_ik(tmp_path: Path, version: int) -> None:
    path = tmp_path / "old.npz"
    goal = Target(0, 2, (0.6, 1.1, 0.0), 0, 1)
    edits = Edits(keys=(PoseKey(0, -1, (0, 0, 0)),), targets=(goal,))
    MotionDocument(_arm_motion(), edits).save(path)
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)

    meta = json.loads(str(arrays["metadata"]))
    meta["version"] = version
    for name in ("in_slope", "out_slope"):
        del meta["edits"]["keys"][0][name]
    del meta["edits"]["targets"][0]["falloff_frames"]
    if version == 1:
        for key in ("smoothing", "hinges"):
            del meta["edits"][key]
        for key in ("bend_direction", "rotation_wxyz"):
            del meta["edits"]["targets"][0][key]

    arrays["metadata"] = json.dumps(meta)
    np.savez(path, **arrays)
    assert MotionDocument.load(path).edits == edits


def test_preview_reuses_only_the_unedited_cursor_sample() -> None:
    source = walking_clip()
    matrices = source.global_matrices()
    result = evaluate(source, Edits(smoothing=1.0), source_matrices=matrices)
    original = matrices.copy()
    for frame in (40, 46, 40):
        key = PoseKey(frame, 13, (1.0, 0.0, 0.0, 0.0))
        result.preview(frame, key, True)
        target = Target(frame, 14, tuple(original[frame, 14, :3, 3]), 24, 57)
        preview, error = result.preview(frame, target, True)
        assert error < 1e-5
        np.testing.assert_allclose(
            preview.compute_global_matrices(), original[frame], atol=1e-5
        )
    np.testing.assert_array_equal(matrices, original)


def test_group_retime_preserves_metadata_and_rejects_collisions() -> None:
    first = Target(2, 2, (0.6, 1.0, 0.0), 0, 10, falloff_frames=2)
    second = replace(first, frame=3, rotation_wxyz=(1.0, 0.0, 0.0, 0.0))
    third = replace(first, frame=6)
    pin = replace(first, frame=12, start=12, end=15, pinned=True)
    keys = tuple(pose_keys(_arm_motion(16), 2))
    edits = Edits(keys=keys, targets=(pin, first, second, third))

    moved = edits.move([first, second, *keys], 1, 16)
    assert moved.target(3, 2) == replace(first, frame=3)
    assert moved.target(4, 2) == replace(second, frame=4)
    assert moved.keys == tuple(replace(key, frame=3) for key in keys)
    assert moved.target(13, 2) == pin
    with pytest.raises(ValueError, match="Destination"):
        edits.move([first, second], 3, 16)
    with pytest.raises(ValueError, match="pin"):
        edits.move([pin], -3, 16)
    assert edits.targets == (pin, first, second, third)


@pytest.mark.parametrize("smoothing", [0.0, 1.0])
def test_disconnected_windows_match_isolated_solves(smoothing) -> None:
    source = walking_clip()
    positions = source.global_positions()
    hand = Target(
        10,
        14,
        tuple(positions[10, 14] + [0.02, 0.04, 0.01]),
        8,
        14,
        rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
    )
    foot = Target(32, 5, tuple(positions[32, 5]), 30, 37, pinned=True)
    keys = tuple(pose_keys(source, 31))
    limits = (Hinge(4, (1.0, 0.0, 0.0), 0.0, 2.6),)
    edits = Edits(
        keys=keys,
        targets=(hand, foot),
        lock_root=False,
        hinges=limits,
        smoothing=smoothing,
    )
    combined = evaluate(source, edits)
    expected_rotations = source.local_rotations_wxyz()
    expected_roots = source.root_translations()
    for target in edits.targets:
        isolated = evaluate(source, replace(edits, targets=(target,)))
        span = slice(target.start, target.end)
        expected_rotations[span] = isolated.motion.local_rotations_wxyz()[span]
        expected_roots[span] = isolated.motion.root_translations()[span]
    assert not combined.failed.any()
    np.testing.assert_allclose(
        combined.motion.local_rotations_wxyz(), expected_rotations, atol=1e-6
    )
    np.testing.assert_allclose(
        combined.motion.root_translations(), expected_roots, atol=1e-6
    )


def test_trail_batch_does_not_modify_path_or_replace_unselected_keys() -> None:
    path = np.zeros((64, 3), dtype=np.float64)
    delta = np.array([0.02, 0.04, 0.01])
    first = Target(4, 2, (0.6, 1.0, 0.0), 0, 64, bend_direction=(0.0, 0.0, 1.0))
    keep = replace(first, frame=5)
    edits = Edits(targets=(first, keep))
    options = dict(joint=2, offset=first.offset, start=0, end=64, falloff_frames=3)
    moved = edits.translate_trail(range(0, 64, 2), path, delta, **options)
    assert moved.target(5, 2) == keep
    assert moved.target(4, 2) == replace(
        first, position=tuple(np.asarray(first.position) + delta), falloff_frames=3
    )
    assert moved.target(6, 2).position == tuple(delta)
    np.testing.assert_array_equal(path, 0)
    with pytest.raises(ValueError, match="range"):
        edits.translate_trail([4, 64], path, delta, **options)
