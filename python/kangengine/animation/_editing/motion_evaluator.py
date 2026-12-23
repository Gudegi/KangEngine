"""Evaluate keyed channels, then solve world-space control points."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from ..._core import _ke
from ...utils.batched_rotations import quat_wxyz_slerp
from ...utils.math import quat_wxyz_to_matrix_numpy
from .curves import ScalarCurve, pose_spline
from .motion_document import AxisKey, Edits, PoseKey, Target, axis_curve, pose_keys

if TYPE_CHECKING:
    from .. import SkeletonMotion, SkeletonState

# Each joint-local point maps to its world position and optional authored goal.
_FrameGoals = dict[
    tuple[int, tuple[float, float, float]],
    tuple[np.ndarray | tuple[float, float, float], Target | None],
]


@dataclass
class Evaluation:
    """Hold one evaluated edit state and its reusable FK and preview samples."""

    motion: SkeletonMotion
    # Maximum world-space error (meters) across authored points in each frame.
    errors: np.ndarray
    failed: np.ndarray
    seed: SkeletonMotion
    locked: dict[int, set[int]]
    active: dict[int, _FrameGoals]
    edits: Edits
    angle_errors_deg: np.ndarray
    axis_curves: dict[tuple[int, int], ScalarCurve] = field(default_factory=dict)

    _matrices: np.ndarray | None = field(default=None, init=False, repr=False)
    _preview_frame: int | None = field(default=None, init=False, repr=False)
    _preview_root: np.ndarray = field(init=False, repr=False)
    _preview_rotations: np.ndarray = field(init=False, repr=False)

    @property
    def matrices(self) -> np.ndarray:
        """Share solved FK between error measurement and viewport display."""
        if self._matrices is None:
            self._matrices = self.motion.global_matrices()
        return self._matrices

    def preview(
        self, frame: int, change: PoseKey | Target, lock_root: bool
    ) -> tuple[SkeletonState, float]:
        """Solve one cursor pose using the pre-drag goals for other joints."""
        # Keep only the last cursor sample. A drag always starts from the same seed.
        if self._preview_frame != frame:
            pose = pose_keys(self.seed, frame)
            self._preview_root = np.asarray([next(pose).value], dtype=np.float32)
            self._preview_rotations = np.asarray(
                [[key.value for key in pose]], dtype=np.float32
            )
            self._preview_frame = frame

        root = self._preview_root
        rotations = self._preview_rotations
        locked = set(self.locked.get(frame, ()))
        goals = dict(self.active.get(frame, {}))
        if isinstance(change, PoseKey):
            if change.channel == -1:
                root = [change.value]
            else:
                rotations = rotations.copy()
                rotations[0, change.channel] = change.value
            locked.add(change.channel)
        else:
            goals[change.joint, change.offset] = (change.position, change)

        sample = _ke.animation.SkeletonMotion.from_arrays(
            self.seed.skeleton_tree,
            root,
            rotations,
            self.seed.fps(),
        )
        if not goals:
            return sample.frame(0), 0.0
        result = _solve(
            sample, {0: goals}, {0: locked}, self.edits, lock_root, preview=True
        )
        return result.motion.frame(0), float(result.errors[0])

    def check_export(self) -> None:
        if self.failed.any():
            raise ValueError(f"IK failed at frame {self.failed.argmax()}")
        if self.errors.max() > 0.005:
            raise ValueError(
                f"Target error exceeds 5 mm at frame {self.errors.argmax()}"
            )
        if self.angle_errors_deg.max() > 1:
            raise ValueError(
                f"Rotation error exceeds 1 degree at frame {self.angle_errors_deg.argmax()}"
            )


def _apply_keys(
    keys: tuple[PoseKey | AxisKey, ...], roots: np.ndarray, rotations: np.ndarray
) -> tuple[dict[int, set[int]], dict[tuple[int, int], ScalarCurve]]:
    channels = defaultdict(list)
    components = defaultdict(dict)
    locked = defaultdict(set)
    for key in keys:
        if key.axis is None:
            channels[key.channel].append(key)
        else:
            components[key.channel].setdefault(key.axis, []).append(key)

    for channel, track in channels.items():
        values = roots if channel == -1 else rotations[:, channel]
        track.sort(key=lambda item: item.frame)
        spline = None
        previous = None
        for idx, key in enumerate(track):
            values[key.frame] = key.value
            locked[key.frame].add(channel)

            if previous is not None and previous.interpolation != "single":
                start, end = previous.frame, key.frame
                frames = np.arange(start + 1, end)
                for frame_idx in frames:
                    locked[frame_idx].add(channel)

                if previous.interpolation == "step":
                    values[frames] = previous.value
                elif previous.interpolation == "cubic" and len(frames):
                    if spline is None:
                        spline = pose_spline(track)
                    xyz = spline.segment(idx - 1, frames)
                    values[frames] = xyz if channel == -1 else _ke.animation._curve_wxyz(xyz)
                elif len(frames):
                    blend = (frames - start) / (end - start)
                    if previous.interpolation == "ease":
                        blend = blend * blend * (3 - 2 * blend)
                    if channel == -1:
                        values[frames] = values[start] + blend[:, None] * (
                            values[end] - values[start]
                        )
                    else:
                        values[frames] = quat_wxyz_slerp(
                            torch.from_numpy(values[start]).expand(len(frames), 4),
                            torch.from_numpy(values[end]),
                            torch.from_numpy(blend),
                        ).numpy()
            previous = key

    # Compose independent curves over the original or keyed pose. Convert only
    # touched joints and leave quaternions outside the authored intervals intact.
    curves = {}
    for channel, axes in components.items():
        xyz = roots if channel == -1 else _ke.animation._curve_degrees(rotations[:, channel])
        covered = np.zeros(len(roots), dtype=bool)
        for axis, track in axes.items():
            curve = axis_curve(track, channel, axis)
            curves[channel, axis] = curve
            mask = curve.apply(xyz[:, axis])
            if channel >= 0 and axis == 1 and np.any(np.abs(xyz[mask, axis]) > 90):
                raise ValueError("Y rotation crosses 90 degrees. Reduce the tangent slope.")
            covered |= mask
        if channel >= 0:
            rotations[covered, channel] = _ke.animation._curve_wxyz(xyz[covered])
        # IK constraints currently lock whole joints, independently of key ownership.
        for frame in np.flatnonzero(covered):
            locked[int(frame)].add(channel)
    return locked, curves


def control_points(
    matrices: np.ndarray, joint: int, offset: tuple[float, float, float]
) -> np.ndarray:
    transforms = matrices[:, joint]
    if not any(offset):
        return transforms[:, :3, 3]
    return transforms[:, :3, 3] + transforms[:, :3, :3] @ np.asarray(offset, np.float32)


def _trail_weights(
    frame: int, left: int, right: int, radius: int | None
) -> Iterator[tuple[int, float]]:
    """Fade to zero at the next key, interval edge or first excluded frame."""
    yield frame, 1.0
    for edge, step in ((left, -1), (right, 1)):
        span = abs(edge - frame)
        if radius is not None:
            span = min(span, radius + 1)
        for distance in range(1, span):
            u = distance / span
            yield frame + step * distance, 1 - u * u * (3 - 2 * u)


def _guide_path(
    path: np.ndarray, keys: dict[int, Target], start: int, end: int
) -> dict[int, np.ndarray]:
    # Build the full-range track first. Adding a local key must not change
    # the interpolation of existing keys beyond its radius.
    base = sorted(
        frame_idx for frame_idx, target in keys.items() if target.falloff_frames is None
    )
    guidance = {}
    for local, frames in ((False, base), (True, sorted(keys))):
        knots = [start, *frames, end - 1]
        corrections = defaultdict(lambda: 0.0)

        for left, frame, right in zip(knots, knots[1:], knots[2:]):
            goal = keys[frame]
            if local and goal.falloff_frames is None:
                continue
            delta = goal.position - guidance.get(frame, path[frame])
            for frame_idx, weight in _trail_weights(
                frame, left, right, goal.falloff_frames
            ):
                corrections[frame_idx] += weight * delta

        for frame_idx, correction in corrections.items():
            guidance[frame_idx] = guidance.get(frame_idx, path[frame_idx]) + correction
    return guidance


def _targets(
    targets: tuple[Target, ...], seed: SkeletonMotion, matrices: np.ndarray | None
) -> dict[int, _FrameGoals]:
    # Only the IK backend expands sparse keys into a guidance path.
    tracks = defaultdict(dict)
    active = defaultdict(dict)
    for target in targets:
        point = (target.joint, target.offset)
        if target.pinned:
            for frame in range(target.start, target.end):
                active[frame][point] = (target.position, target)
        else:
            tracks[point, target.start, target.end][target.frame] = target

    if not tracks:
        return active
    if matrices is None:
        matrices = seed.global_matrices()
    for (point, start, end), keys in tracks.items():
        path = control_points(matrices, *point)
        for frame, position in _guide_path(path, keys, start, end).items():
            goal = keys.get(frame)
            active[frame][point] = (goal.position if goal else position, goal)
    return active


def evaluate(
    source: SkeletonMotion, edits: Edits, *, source_matrices: np.ndarray | None = None
) -> Evaluation:
    """Rebuild from the original clip, keeping only explicit targets hard."""
    seed, locked, curves = source, {}, {}
    if edits.keys:
        roots = source.root_translations()
        rotations = source.local_rotations_wxyz()
        locked, curves = _apply_keys(edits.keys, roots, rotations)
        seed = _ke.animation.SkeletonMotion.from_arrays(
            source.skeleton_tree, roots, rotations, source.fps(), source.motion_name()
        )

    active = (
        _targets(edits.targets, seed, source_matrices if seed is source else None)
        if edits.targets
        else {}
    )
    result = _solve(seed, active, locked, edits, edits.lock_root)
    result.axis_curves = curves
    if result.motion is source and source_matrices is not None:
        result._matrices = source_matrices
    if edits.targets:
        _measure_target_errors(result)
    return result


def _measure_target_errors(result: Evaluation) -> None:
    # Intermediate guidance can be unreachable (e.g. the chord of an arc).
    # Only actual pins and explicit keys constrain export.
    matrices = result.matrices
    result.errors.fill(0)
    for target in result.edits.targets:
        span = (
            slice(target.start, target.end)
            if target.pinned
            else slice(target.frame, target.frame + 1)
        )
        points = control_points(matrices[span], target.joint, target.offset)
        distance = np.linalg.norm(points - target.position, axis=1)
        result.errors[span] = np.maximum(result.errors[span], distance)

        if target.rotation_wxyz is not None:
            desired = quat_wxyz_to_matrix_numpy(target.rotation_wxyz)
            relative = matrices[span, target.joint, :3, :3] @ desired.T
            cosine = (np.trace(relative, axis1=1, axis2=2) - 1) / 2
            skew = relative - relative.transpose(0, 2, 1)
            sine = np.linalg.norm(skew, axis=(1, 2)) / np.sqrt(8)
            degrees = np.degrees(np.arctan2(sine, cosine))
            result.angle_errors_deg[span] = np.maximum(
                result.angle_errors_deg[span], degrees
            )

    result.failed |= ~np.isfinite(result.errors) | ~np.isfinite(result.angle_errors_deg)


def _solve(
    seed: SkeletonMotion,
    active: dict[int, _FrameGoals],
    locked: dict[int, set[int]],
    edits: Edits,
    lock_root: bool,
    *,
    preview: bool = False,
) -> Evaluation:
    count = seed.num_frames()
    errors = np.zeros(count, np.float32)
    failed = np.zeros(count, bool)
    result = Evaluation(
        motion=seed,
        errors=errors,
        failed=failed,
        seed=seed,
        locked=locked,
        active=active,
        edits=edits,
        angle_errors_deg=np.zeros_like(errors),
    )
    if not active:
        return result

    # Rotation, bend and hinge constraints require the temporal solver even for one frame.
    if (
        edits.smoothing
        or edits.hinges
        or any(
            target is not None
            and (target.rotation_wxyz is not None or target.bend_direction is not None)
            for goals in active.values()
            for _, target in goals.values()
        )
    ):
        _solve_temporal(result, lock_root, preview=preview)
    else:
        _solve_position_batches(result, lock_root)
    return result


def _solve_temporal(result: Evaluation, lock_root: bool, *, preview: bool) -> None:
    goal_rows = [
        (
            frame_idx,
            joint_idx,
            offset,
            position,
            target.rotation_wxyz if target else None,
            target.bend_direction if target else None,
            target is not None,
        )
        for frame_idx, goals in result.active.items()
        for (joint_idx, offset), (position, target) in goals.items()
    ]
    hinges = [
        (hinge.joint, hinge.axis, hinge.lower, hinge.upper)
        for hinge in result.edits.hinges
    ]
    locks = [
        (frame_idx, joint_idx)
        for frame_idx, channels in result.locked.items()
        for joint_idx in channels
    ]

    result.motion, failed_frame_ids = _ke.animation._solve_temporal_ik(
        result.seed,
        goal_rows,
        hinges,
        locks,
        lock_root,
        0.0 if preview else result.edits.smoothing,
    )
    result.failed[failed_frame_ids] = True

    if preview:
        matrices = result.matrices
        result.errors[0] = max(
            np.linalg.norm(control_points(matrices, joint_idx, offset)[0] - position)
            for _, joint_idx, offset, position, *_ in goal_rows
        )


def _solve_position_batches(result: Evaluation, lock_root: bool) -> None:
    seed = result.seed
    # Group independent frames by effectors, movable joints and root lock.
    roots = seed.root_translations()
    rotations = seed.local_rotations_wxyz()
    tree = seed.skeleton_tree
    parents = tree.parent_indices()
    batches = defaultdict(list)
    for frame, goals in result.active.items():
        # A joint's own rotation moves a nonzero local offset, but not its origin.
        controls = set()
        for joint_idx, offset in goals:
            ancestor_idx = joint_idx if any(offset) else parents[joint_idx]
            while ancestor_idx >= 0:
                controls.add(ancestor_idx)
                ancestor_idx = parents[ancestor_idx]

        channels = result.locked.get(frame, ())
        controls.difference_update(channels)
        fixed = lock_root or -1 in channels
        batches[tuple(sorted(goals)), tuple(sorted(controls)), fixed].append(frame)

    for (points, control_ids, lock_translation), frame_ids in batches.items():
        effector_ids, offsets = zip(*points)
        targets = [
            [result.active[frame_idx][point][0] for point in points]
            for frame_idx in frame_ids
        ]
        batch = _ke.animation.SkeletonMotion.from_arrays(
            tree, roots[frame_ids], rotations[frame_ids], seed.fps(), seed.motion_name()
        )
        solved, _, residuals, iterations = _ke.animation.solve_full_body_ik_batch(
            batch,
            targets,
            effector_ids,
            offsets,
            np.repeat(control_ids, 3).astype(np.int32),
            np.tile(np.eye(3, dtype=np.float32), (len(control_ids), 1)),
            max_iterations=60,
            pose_damping=0.0001,
            lock_root_translation=lock_translation,
        )

        if not lock_translation:
            roots[frame_ids] = solved.root_translations()
        if control_ids:
            rotations[np.ix_(frame_ids, control_ids)] = solved.local_rotations_wxyz()[
                :, control_ids
            ]
        result.errors[frame_ids] = residuals.max(axis=1)
        result.failed[frame_ids] = (iterations < 0) | ~np.isfinite(
            result.errors[frame_ids]
        )

    result.motion = _ke.animation.SkeletonMotion.from_arrays(
        tree, roots, rotations, seed.fps(), seed.motion_name()
    )
