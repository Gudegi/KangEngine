"""Full-body point IK with local control axes and world-space targets."""

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
import torch

from . import SkeletonMotion, SkeletonState

_Float32Array: TypeAlias = npt.NDArray[np.float32]

@dataclass(frozen=True)
class IKChain:
    effector_joint: str
    joints: tuple[tuple[str, tuple[float, float, float]], ...]
    effector_offset: tuple[float, float, float] = ...

@dataclass(frozen=True)
class IKSolveResult:
    motion: SkeletonMotion
    body_positions: _Float32Array
    final_errors: _Float32Array
    iterations: npt.NDArray[np.int32]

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
    """Fit world targets [F, E, 3] while optionally preserving the root path."""
    ...

def solve_full_body_ik(
    state: SkeletonState,
    targets: npt.ArrayLike | torch.Tensor,
    effector_joints: npt.ArrayLike | torch.Tensor,
    effector_offsets: npt.ArrayLike | torch.Tensor,
    control_joints: npt.ArrayLike | torch.Tensor,
    control_axes: npt.ArrayLike | torch.Tensor,
    max_iterations: int = 0,
    lock_root_translation: bool = False,
) -> tuple[SkeletonState, _Float32Array, _Float32Array, int]: ...
def solve_full_body_ik_batch(
    motion: SkeletonMotion,
    targets: npt.ArrayLike | torch.Tensor,
    effector_joints: npt.ArrayLike | torch.Tensor,
    effector_offsets: npt.ArrayLike | torch.Tensor,
    control_joints: npt.ArrayLike | torch.Tensor,
    control_axes: npt.ArrayLike | torch.Tensor,
    max_iterations: int = 0,
    pose_damping: float = 0.01,
    lock_root_translation: bool = False,
) -> tuple[SkeletonMotion, _Float32Array, _Float32Array, npt.NDArray[np.int32]]: ...
