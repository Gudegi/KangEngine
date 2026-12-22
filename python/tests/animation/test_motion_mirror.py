"""Check left/right exchange against independent world-space transforms."""

import numpy as np
import pytest

from kangengine import animation
from kangengine.animation._editing.sample_motion import walking_clip


@pytest.mark.parametrize("axes", list(animation.CoordinateSystem))
def test_mirror_whole_clip(axes):
    default = animation.CoordinateSystem.Y_UP_Z_FORWARD
    motion = animation.transform_motion(
        walking_clip(), rotation_wxyz=(1, 0.2, 0.5, -0.4), translation=(1, 2, 3)
    )
    motion = animation.convert_motion_coordinates(motion, source=default, target=axes)
    before = motion.global_matrices()
    result = animation.mirror_motion(motion, coordinates=axes)
    assert result.node_names() == motion.node_names()
    assert result.fps() == motion.fps() and result.num_frames() == motion.num_frames()
    assert len(animation.mirror_joint_pairs(motion.skeleton_tree)) == 6

    reflection = np.eye(4)
    axis = 1 if axes == animation.CoordinateSystem.Z_UP_X_FORWARD else 0
    reflection[axis, axis] = -1
    # The sample has three center joints followed by the two limbs on each side.
    order = [0, 1, 2, *range(9, 15), *range(3, 9)]
    expected = reflection @ before[:, order] @ reflection
    np.testing.assert_allclose(result.global_matrices(), expected, atol=2e-6)
    restored = animation.mirror_motion(result, coordinates=axes)
    np.testing.assert_allclose(restored.global_matrices(), before, atol=2e-6)
    np.testing.assert_array_equal(motion.global_matrices(), before)


def test_mirror_validates_joint_names_and_parents():
    names = ["Root", "rig:Hand.L", "rig:Hand.R", "L_tip", "R_tip"]
    parents = [-1, 0, 0, 1, 2]
    offsets = [[0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 1, 0]]

    def pairs():
        tree = animation.SkeletonTree(names, parents, offsets, np.tile([1., 0., 0., 0.], (5, 1)))
        return animation.mirror_joint_pairs(tree)

    assert pairs() == [("rig:Hand.L", "rig:Hand.R"), ("L_tip", "R_tip")]
    names[-1] = "Tip"
    with pytest.raises(ValueError, match="No matching joint"):
        pairs()
    names[-1] = "R_tip"
    parents[-1] = 1
    with pytest.raises(ValueError, match="hierarchy"):
        pairs()


def test_mirror_keeps_asymmetric_bone_offsets():
    tree = animation.SkeletonTree(
        ["Root", "LeftHand", "RightHand"], [-1, 0, 0],
        [[0, 0, 0], [1, 0, 0], [-2, 0, 0]], np.tile([1., 0., 0., 0.], (3, 1)),
    )
    motion = animation.SkeletonMotion.from_arrays(
        tree, [[1, 0, 0]], [[[1, 0, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]]], 30,
    )
    mirrored = animation.mirror_motion(motion)
    np.testing.assert_allclose(mirrored.global_positions()[0, :, 0], [-1, 0, -3])
    np.testing.assert_allclose(np.abs(mirrored.local_rotations_wxyz()[0, 2]), [0, 0, 1, 0])
