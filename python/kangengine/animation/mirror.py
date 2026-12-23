"""Reflect sampled skeletal motion across the character's sagittal plane."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from .._core import _ke
from ..utils import CoordinateSystem

if TYPE_CHECKING:
    from . import SkeletonMotion, SkeletonTree


_SIDE = re.compile(r"left|right|(?<=[._-])[lr](?=[._-]|$)|^[lr](?=[._-])", re.I)
_OPPOSITE = {"left": "right", "right": "left", "l": "r", "r": "l"}


def _joint_partners(names):
    index = {name.lower(): i for i, name in enumerate(names)}
    for joint, full in enumerate(names):
        namespace, separator, name = full.rpartition(":")
        match = _SIDE.search(name)
        if not match:
            yield joint
            continue
        other = name[:match.start()] + _OPPOSITE[match[0].lower()] + name[match.end():]
        yield index.get((namespace + separator + other).lower())


def _reflection_signs(coordinates):
    xyz = (1, -1, 1) if coordinates == CoordinateSystem.Z_UP_X_FORWARD else (-1, 1, 1)
    # Rotations are axial vectors. For reflection S, R' = S R S.
    return xyz, (1, *(-sign for sign in xyz))


def _mirror_order(tree, names):
    order = list(_joint_partners(names))
    parents = tree.parent_indices()
    for joint, other in enumerate(order):
        if other is None or order[other] != joint:
            raise ValueError(f"No matching joint for {names[joint]}")
        parent = parents[joint]
        if parents[other] != (-1 if parent < 0 else order[parent]):
            raise ValueError(f"Mirror hierarchy mismatch at {names[joint]}")
    if not any(joint != other for joint, other in enumerate(order)):
        raise ValueError("No left/right pairs found. Use Left/Right, .L/.R or L_/R_ names.")

    return order


def mirror_joint_pairs(tree: SkeletonTree) -> list[tuple[str, str]]:
    """Return each exchanged joint pair once, in skeleton order, excluding center joints."""
    names = tree.node_names()
    order = _mirror_order(tree, names)
    return [(names[joint], names[other]) for joint, other in enumerate(order) if joint < other]


def mirror_motion(
    motion: SkeletonMotion, *, coordinates: CoordinateSystem = CoordinateSystem.Y_UP_Z_FORWARD
) -> SkeletonMotion:
    """Mirror every frame on the same rig, including root travel.

    Reflect across X=0 for Y-up and Y=0 for Z-up/X-forward. Swap Left/Right
    or delimited L/R joint names and reflect center rotations in place.
    The original clip, skeleton, frame count and frame rate are preserved.
    Bone offsets are unchanged even for asymmetric rigs.

    Raises:
        ValueError: The rig has missing pairs or incompatible parents.
    """
    xyz, wxyz = _reflection_signs(coordinates)
    order = _mirror_order(motion.skeleton_tree, motion.node_names())
    roots = motion.root_translations()
    roots *= xyz
    rotations = np.take(motion.local_rotations_wxyz(), order, axis=1)
    rotations *= wxyz
    return _ke.animation.SkeletonMotion.from_arrays(
        skeleton_tree=motion.skeleton_tree,
        root_translations=roots,
        local_rotations_wxyz=rotations,
        fps=motion.fps(),
        motion_name=f"{motion.motion_name()}_mirrored",
    )
