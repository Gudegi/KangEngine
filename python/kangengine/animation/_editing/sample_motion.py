"""Build the editor's Y-up walking example without external assets."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..._core import _ke

if TYPE_CHECKING:
    from .. import SkeletonMotion


def walking_clip() -> SkeletonMotion:
    """Self-contained walking example with alternating stationary feet."""
    names = ["Pelvis", "Chest", "Head"]
    parents = [-1, 0, 1]
    offsets = [[0, 0, 0], [0, 0.46, 0], [0, 0.29, 0]]
    for side, sign in (("Left", 1), ("Right", -1)):
        names.extend(
            side + part for part in ("Hip", "Knee", "Foot", "Shoulder", "Elbow", "Hand")
        )
        base = len(parents)
        parents.extend([0, base, base + 1, 1, base + 3, base + 4])
        offsets.extend(
            [
                [sign * 0.11, 0, 0],
                [0, -0.44, 0],
                [0, -0.44, 0],
                [sign * 0.21, 0, 0],
                [0, -0.30, 0],
                [0, -0.27, 0],
            ]
        )
    identity = np.tile([1.0, 0.0, 0.0, 0.0], (len(names), 1))
    tree = _ke.animation.SkeletonTree(names, parents, offsets, identity)

    time = np.arange(90) / 30
    roots = np.column_stack(
        (time * 0, 0.87 + 0.012 * np.cos(4 * np.pi * time), 0.58 * (time - 1.5))
    )
    rotations = np.tile(identity, (len(time), 1, 1))

    # Each foot stays planted for half a cycle, then swings forward.
    for hip, shift in ((3, 0.0), (9, 0.5)):
        phase = (time + shift) % 1
        swing = np.maximum(0, 2 * phase - 1)
        forward = 0.58 * (0.25 - phase + swing * swing * (3 - 2 * swing))
        down = roots[:, 1] - 0.055 - 0.1 * np.sin(np.pi * swing)
        bend = np.arccos(np.hypot(forward, down) / 0.88)
        thigh = -np.arctan2(forward, down) - bend
        angles = [
            thigh,
            2 * bend,
            -thigh - 2 * bend,
            0.4 * np.cos(2 * np.pi * phase),
            -0.6,
        ]
        for joint, angle in zip((hip, hip + 1, hip + 2, hip + 3, hip + 4), angles):
            rotations[:, joint, 0] = np.cos(angle / 2)
            rotations[:, joint, 1] = np.sin(angle / 2)

    return _ke.animation.SkeletonMotion.from_arrays(
        tree, roots, rotations, 30.0, "Walk"
    )
