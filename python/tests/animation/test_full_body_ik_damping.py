"""Pose damping balances target accuracy against root displacement."""

import numpy as np

from kangengine.animation import SkeletonMotion, SkeletonTree
from kangengine.animation.IK import IKChain, solve_ik_motion


def test_batch_damping_preserves_default_and_controls_pose_displacement():
    tree = SkeletonTree(['root'], [-1], [[0, 0, 0]], [[1, 0, 0, 0]])
    motion = SkeletonMotion.from_arrays(tree, [[0, 0, 0]], [[[1, 0, 0, 0]]], 30)
    chains = (IKChain('root', (('root', (0, 0, 1)),)),)
    targets = np.array([[[1, 0, 0]]], np.float32)
    default = solve_ik_motion(motion, targets, chains, max_iterations=0)
    explicit = solve_ik_motion(motion, targets, chains, max_iterations=0, pose_damping=0.01)
    strong = solve_ik_motion(motion, targets, chains, max_iterations=0, pose_damping=0.5)
    np.testing.assert_array_equal(default.motion.root_translations(), explicit.motion.root_translations())
    np.testing.assert_allclose(strong.motion.root_translations(), [[0.5, 0, 0]], atol=1e-6)
    assert default.final_errors[0, 0] < strong.final_errors[0, 0]
    np.testing.assert_array_equal(motion.root_translations(), [[0, 0, 0]])


def test_parallel_batch_preserves_frame_order_and_single_frame_results():
    tree = SkeletonTree(
        ["root", "hand"], [-1, 0], [[0, 0, 0], [1, 0, 0]], [[1, 0, 0, 0]] * 2
    )
    frames = 37
    roots = np.zeros((frames, 3), np.float32)
    roots[:, 2] = np.arange(frames) * 0.01
    rotations = np.tile(np.array([1, 0, 0, 0], np.float32), (frames, 2, 1))
    targets = roots[:, None, :].copy()
    targets[:, 0, 0] = 0.95
    targets[:, 0, 1] = np.linspace(-0.4, 0.4, frames)
    chains = (IKChain("hand", (("root", (0, 0, 1)),)),)

    def solve(motion, goals):
        return solve_ik_motion(motion, goals, chains, lock_root_translation=True)

    source = SkeletonMotion.from_arrays(tree, roots, rotations, 30)
    expected = []
    for i in range(frames):
        sample = slice(i, i + 1)
        pose = SkeletonMotion.from_arrays(tree, roots[sample], rotations[sample], 30)
        expected.append(solve(pose, targets[sample]))

    batch = solve(source, targets)
    for field in ("iterations", "final_errors", "body_positions"):
        serial = np.concatenate([getattr(result, field) for result in expected])
        np.testing.assert_array_equal(getattr(batch, field), serial)
    np.testing.assert_array_equal(
        batch.motion.local_rotations_wxyz(),
        np.concatenate([result.motion.local_rotations_wxyz() for result in expected]),
    )
    np.testing.assert_array_equal(batch.motion.root_translations(), roots)
    np.testing.assert_array_equal(source.root_translations(), roots)
    np.testing.assert_array_equal(source.local_rotations_wxyz(), rotations)
