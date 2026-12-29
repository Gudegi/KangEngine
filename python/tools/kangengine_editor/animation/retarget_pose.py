"""Align the editable Angle reference pose in the editor's Y-up frame."""

from math import dist

import numpy as np

from kangengine import animation, utils

from .retarget_joints import joint_roles


def same_rotation(left, right):
    return dist(left, right) < 1e-6 or dist(left, [-v for v in right]) < 1e-6


def pose_rotations(rig, rotations, previous):
    # Reading a prim decomposes its float matrix. Keep the original quaternion
    # for unchanged rotations so restoring history cannot create another edit.
    result = {}
    for (name, bind), rotation in zip(rig.bind_local_wxyz.items(), rotations.tolist()):
        for reference in (bind, previous.get(name)):
            if reference is not None and same_rotation(rotation, reference):
                result[name] = reference
                break
        else:
            result[name] = tuple(rotation)
    return result


def _arm_chains(rig, paired_names):
    """Resolve shoulder pivots, elbows and optional wrists, including mapped aliases."""
    parents = rig.tree.parent_indices()
    keys = joint_roles(rig.names)
    paired = joint_roles([paired_names.get(name, "") for name in rig.names])

    def find(side, part):
        for candidates in (keys, paired):
            matches = [idx for idx, key in enumerate(candidates) if key == f"{side}_{part}"]
            if len(matches) > 1:
                raise ValueError(f"Rig {rig.label} has multiple {side} {part} joints.")
            if matches:
                return matches[0]
        return None

    def descendant(child, ancestor):
        while child >= 0:
            child = parents[child]
            if child == ancestor:
                return True
        return False

    arms = []
    for side in ("left", "right"):
        shoulder = find(side, "shoulder")
        elbow = find(side, "elbow")
        wrist = find(side, "wrist")
        if shoulder is None or elbow is None:
            part = "upper arm" if shoulder is None else "elbow"
            raise ValueError(f"Rig {rig.label} needs a {side} {part}. Map it under Joints.")
        if not descendant(elbow, shoulder):
            raise ValueError(f"The {side} elbow on rig {rig.label} must descend from the upper arm.")
        # Some robot rigs terminate at the elbow. A nonterminal elbow needs a wrist.
        if wrist is None and elbow in parents:
            raise ValueError(f"Map the {side} wrist on rig {rig.label} under Joints.")
        if wrist is not None and not descendant(wrist, elbow):
            raise ValueError(f"The {side} wrist on rig {rig.label} must descend from the elbow.")
        arms.append((shoulder, elbow, wrist))

    left, right = (arm[0] for arm in arms)
    if left == right or descendant(left, right) or descendant(right, left):
        raise ValueError(f"Check the left and right shoulder mappings on rig {rig.label}.")
    return arms


def _unit(vector, label):
    length = np.linalg.norm(vector)
    if length < 1e-8:
        raise ValueError(f"Cannot determine the direction of {label}.")
    return vector / length


def _swing(start, end):
    # Keep sub-degree corrections on nearly straight limbs. Only a fully folded
    # arm needs a fallback axis for a 180-degree turn.
    scalar = 1 + np.dot(start, end)
    if scalar < 1e-12:
        return utils.quat_xyzw_to_wxyz(utils.quat_xyzw_from_two_vectors(start, end))
    return utils.normalize_vector((scalar, *np.cross(start, end)))


def align_arms(rig, rotations, paired_names, pose):
    """Swing upper arms and forearms in the current calibration, retaining local twist."""
    arms = _arm_chains(rig, paired_names)
    local = np.array([rotations[name] for name in rig.names], dtype=np.float32)

    def forward():
        state = animation.SkeletonState.from_rotation_and_root_translation(
            rig.tree, local, (0, 0, 0), True
        )
        return state.compute_global_matrices()

    # Horizontal follows the shoulder line, including any facing adjustment.
    world = forward()
    left, right = (arm[0] for arm in arms)
    lateral = world[left, :3, 3] - world[right, :3, 3]
    lateral[1] = 0
    lateral = _unit(lateral, f"rig {rig.label}'s shoulders")
    angle = np.deg2rad(30 if pose == "A" else 0)
    down = np.array([0, -np.sin(angle), 0])
    directions = (down + lateral * np.cos(angle), down - lateral * np.cos(angle))

    # Recompute the elbow frames after both shoulders have moved. Postmultiplying
    # in the pivot's frame also works with rotated parents and intervening twists.
    for segment in (0, 1):
        if segment:
            world = forward()
        for chain, direction in zip(arms, directions):
            pivot_idx, tip_idx = chain[segment:segment + 2]
            if tip_idx is None:
                continue
            offset = world[tip_idx, :3, 3] - world[pivot_idx, :3, 3]
            world_to_pivot = world[pivot_idx, :3, :3].T.astype(np.float64)
            start = _unit(world_to_pivot @ offset, f"{rig.label} / {rig.names[pivot_idx]}")
            end = _unit(world_to_pivot @ direction, "the arm target")
            rotated = utils.quat_wxyz_multiply_numpy(local[pivot_idx], _swing(start, end))
            local[pivot_idx] = utils.normalize_vector(rotated)
    return pose_rotations(rig, local, rotations)
