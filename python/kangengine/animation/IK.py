"""Name-based high-level adapters for KangEngine's native full-body IK."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .._core import _ke

if TYPE_CHECKING:
    from . import SkeletonMotion


solve_full_body_ik = _ke.animation.solve_full_body_ik
solve_full_body_ik_batch = _ke.animation.solve_full_body_ik_batch


@dataclass(frozen=True)
class IKChain:
    """One end effector and its locally expressed joint control axes."""

    effector_joint: str
    joints: tuple[tuple[str, tuple[float, float, float]], ...]
    effector_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class IKSolveResult:
    motion: SkeletonMotion
    body_positions: np.ndarray
    final_errors: np.ndarray
    iterations: np.ndarray


def solve_ik_motion(
    motion: SkeletonMotion,
    target_positions: npt.ArrayLike,
    chains: tuple[IKChain, ...],
    *,
    max_iterations: int = 20,
    control_root_rotation: bool = True,
    pose_damping: float = 0.01,
    lock_root_translation: bool = False,
) -> IKSolveResult:
    """Solve named full-body IK chains for every frame using native L-BFGS.

    Args:
        motion: Input poses and skeleton for the solve.
        target_positions: World-space positions [frames, chains, 3] in meters.
        chains: End effectors and their local control axes in target order.
        max_iterations: Iteration limit per frame. Zero runs until convergence.
        control_root_rotation: Include the three root rotation axes by default.
        pose_damping: Weight of squared displacement from the seed DOFs
            relative to half the squared effector error.
        lock_root_translation: Preserve each input root position independently
            of root rotation.
    """
    targets = np.ascontiguousarray(target_positions, dtype=np.float32)
    if targets.shape != (motion.num_frames(), len(chains), 3):
        raise ValueError("target_positions must have shape [frames, chains, 3]")
    if not chains:
        raise ValueError("chains must not be empty")

    name_to_idx = {name: idx for idx, name in enumerate(motion.node_names())}
    unknown = sorted(
        {
            name
            for chain in chains
            for name in (chain.effector_joint, *(item[0] for item in chain.joints))
            if name not in name_to_idx
        }
    )
    if unknown:
        raise ValueError(f"unknown IK joints: {unknown}")

    effectors = np.asarray(
        [name_to_idx[chain.effector_joint] for chain in chains], dtype=np.int32
    )
    offsets = np.ascontiguousarray(
        [chain.effector_offset for chain in chains], dtype=np.float32
    )

    # Preserve the first occurrence of each joint and axis pair.
    controls: list[tuple[int, tuple[float, float, float]]] = []
    seen: set[tuple[int, tuple[float, float, float]]] = set()
    if control_root_rotation:
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            controls.append((0, axis))
            seen.add((0, axis))
    for chain in chains:
        for name, axis_values in chain.joints:
            axis = tuple(float(value) for value in axis_values)
            if (
                len(axis) != 3
                or not np.isfinite(axis).all()
                or np.linalg.norm(axis) <= 1e-8
            ):
                raise ValueError(f"invalid IK axis for joint {name!r}")
            item = (name_to_idx[name], axis)
            if item not in seen:
                controls.append(item)
                seen.add(item)
    if not controls:
        raise ValueError("at least one IK control axis is required")

    corrected, positions, errors, iterations = _ke.animation.solve_full_body_ik_batch(
        motion,
        targets,
        effectors,
        offsets,
        np.asarray([item[0] for item in controls], dtype=np.int32),
        np.asarray([item[1] for item in controls], dtype=np.float32),
        max(0, int(max_iterations)),
        pose_damping,
        lock_root_translation=lock_root_translation,
    )
    return IKSolveResult(
        corrected,
        np.asarray(positions),
        np.asarray(errors),
        np.asarray(iterations),
    )
