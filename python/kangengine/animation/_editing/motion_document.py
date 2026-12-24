"""Store sparse motion edits with half-open intervals and distances in meters."""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np

from ..._core import _ke
from ..._edit_history import EditHistory
from ...utils import CoordinateSystem
from .curves import CurveKey, ScalarCurve

if TYPE_CHECKING:
    from .. import SkeletonMotion

Slope = tuple[float | None, float | None, float | None]


@dataclass(frozen=True)
class PoseKey:
    axis = None
    frame: int
    # -1 is root translation. Nonnegative channels store local WXYZ rotations.
    channel: int
    value: tuple[float, ...]
    interpolation: str = "single"
    # XYZ meters or local degrees per frame. None selects the automatic slope.
    in_slope: Slope = (None, None, None)
    out_slope: Slope = (None, None, None)


@dataclass(frozen=True, kw_only=True)
class AxisKey(CurveKey):
    """Override one local component after pose evaluation."""

    channel: int
    axis: int


def axis_curve(keys, channel, axis):
    return ScalarCurve(keys, angular=channel >= 0 and axis != 1)


def split_axis(curve, channel, axis, frame, *, source_value=None):
    for key in curve.insert(frame, source_value=source_value):
        if isinstance(key, AxisKey):
            yield key
        else:
            yield AxisKey(**vars(key), channel=channel, axis=axis)


@dataclass(frozen=True)
class Target:
    """World goal for a joint-local point over [start, end), in meters."""

    frame: int
    joint: int
    position: tuple[float, float, float]
    start: int
    end: int
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pinned: bool = False
    # Optional world orientation and world direction for the parent elbow/knee.
    rotation_wxyz: tuple[float, float, float, float] | None = None
    bend_direction: tuple[float, float, float] | None = None
    # Neighboring frames on each side. None uses the original full interval.
    falloff_frames: int | None = None

    @property
    def marker_frame(self) -> int:
        return self.start if self.pinned else self.frame

    def check_overlap(self, other: Target) -> None:
        """Overlapping targets on one joint must belong to the same trajectory."""
        if (
            self.joint != other.joint
            or self.end <= other.start
            or other.end <= self.start
        ):
            return
        if self.frame == other.frame:
            raise ValueError("Destination already has a target")
        if self.pinned or other.pinned:
            raise ValueError("This joint already has a pin or trajectory in the range")
        if (self.start, self.end, self.offset) != (
            other.start,
            other.end,
            other.offset,
        ):
            raise ValueError(
                "Use the same range and offset for overlapping trajectory keys"
            )


def _check_target_tracks(targets, joints):
    # Overlapping intervals on one joint must be identical unpinned ranges.
    ordered = sorted(
        (target for target in targets if target.joint in joints),
        key=lambda target: (target.joint, target.start, target.frame),
    )
    for previous, current in pairwise(ordered):
        previous.check_overlap(current)


@dataclass(frozen=True)
class Hinge:
    """Restrict an IK joint to one bind-local axis and a range in radians."""

    joint: int
    axis: tuple[float, float, float]
    lower: float
    upper: float


@dataclass(frozen=True)
class Edits:
    """Immutable edit state shared by evaluation and undo history."""

    keys: tuple[PoseKey | AxisKey, ...] = ()
    targets: tuple[Target, ...] = ()
    lock_root: bool = True
    hinges: tuple[Hinge, ...] = ()
    smoothing: float = 0.0

    def with_hinge(self, joint: int, hinge: Hinge | None) -> Edits:
        remaining = tuple(
            existing for existing in self.hinges if existing.joint != joint
        )
        if hinge is None:
            return replace(self, hinges=remaining)
        if hinge.lower >= hinge.upper:
            raise ValueError("Hinge minimum must be below maximum")
        return replace(self, hinges=remaining + (hinge,))

    def key(self, frame: int, channel: int, axis=None) -> PoseKey | AxisKey | None:
        return next(
            (key for key in self.keys if key.frame == frame and key.channel == channel and key.axis == axis),
            None,
        )

    def target(self, frame: int, joint: int) -> Target | None:
        return next(
            (
                target
                for target in self.targets
                if target.joint == joint
                and (
                    target.start <= frame < target.end
                    if target.pinned
                    else target.frame == frame
                )
            ),
            None,
        )

    def put_keys(self, keys: Iterable[PoseKey | AxisKey]) -> Edits:
        merged = {(key.frame, key.channel, key.axis): key for key in self.keys}
        merged.update(((key.frame, key.channel, key.axis), key) for key in keys)
        return replace(self, keys=tuple(merged.values()))

    def put_target(self, target: Target) -> Edits:
        if not target.start <= target.frame < target.end:
            raise ValueError("Target must be inside the edit range")

        old = self.target(target.frame, target.joint)
        if old is not None and old.pinned != target.pinned:
            raise ValueError("Remove the conflicting pin or target first")

        for other in self.targets:
            if other is not old:
                target.check_overlap(other)
        if old is None:
            return replace(self, targets=self.targets + (target,))
        return replace(self, targets=tuple(target if item is old else item for item in self.targets))

    def paste_targets(self, targets: Iterable[Target], *, overwrite: bool) -> Edits:
        """Merge a block by marker address. Only a matching span can replace a pin."""
        merged = {(t.joint, t.marker_frame): t for t in self.targets}
        incoming = set()
        for target in targets:
            if not target.start <= target.frame < target.end:
                raise ValueError("Target must be inside the edit range")
            address = target.joint, target.marker_frame
            if address in incoming:
                raise ValueError("Duplicate target in clipboard")
            incoming.add(address)
            old = merged.get(address)
            if old is not None:
                if old.pinned != target.pinned or (old.pinned and old.end != target.end):
                    raise ValueError("Pasted key overlaps a pin")
                if not overwrite:
                    raise ValueError("Destination occupied. Move the playhead or enable Overwrite on paste.")
            merged[address] = target
        _check_target_tracks(merged.values(), {joint for joint, _ in incoming})
        return replace(self, targets=tuple(merged.values()))

    def translate_trail(
        self,
        frames: Iterable[int],
        path: np.ndarray,
        delta: np.ndarray,
        *,
        joint: int,
        offset: tuple[float, float, float],
        start: int,
        end: int,
        falloff_frames: int | None,
    ) -> Edits:
        """Translate sparse world targets from the pre-drag path in one edit."""
        selected = set(frames)
        frame_ids = sorted(selected)
        if not frame_ids:
            return self
        if frame_ids[0] < start or frame_ids[-1] >= end:
            raise ValueError("Target must be inside the edit range")

        # Validate the shared interval once, then merge the selected keys as a batch.
        existing = {}
        for target in self.targets:
            if target.joint != joint or target.end <= start or end <= target.start:
                continue
            if target.pinned:
                raise ValueError("Deselect pinned frames before moving the trail")
            if (target.start, target.end, target.offset) != (start, end, offset):
                raise ValueError("Match the selected key's range and offset")
            existing[target.frame] = target

        positions = np.asarray(path)[frame_ids].astype(np.float64, copy=False)
        if existing:
            for idx, frame in enumerate(frame_ids):
                if frame in existing:
                    positions[idx] = existing[frame].position
        positions += delta
        targets = [
            target
            for target in self.targets
            if target.joint != joint or target.frame not in selected
        ]
        for frame, position in zip(frame_ids, positions.tolist()):
            old = existing.get(frame)
            if old is None:
                target = Target(
                    frame,
                    joint,
                    tuple(position),
                    start,
                    end,
                    offset,
                    falloff_frames=falloff_frames,
                )
            else:
                target = replace(
                    old, position=tuple(position), falloff_frames=falloff_frames
                )
            targets.append(target)
        return replace(self, targets=tuple(targets))

    def remove(self, items: Iterable[PoseKey | AxisKey | Target]) -> Edits:
        selected = set(items)
        return replace(
            self,
            keys=tuple(key for key in self.keys if key not in selected),
            targets=tuple(target for target in self.targets if target not in selected),
        )

    def move(
        self, items: Collection[PoseKey | AxisKey | Target], delta: int, frame_count: int
    ) -> Edits:
        """Move a group atomically without merging independent keys."""
        if not delta:
            return self

        # Replace in place in the ordering so moving back restores the saved state.
        moved_keys = {}
        moved_targets = {}
        for item in items:
            frame = item.frame + delta
            if not 0 <= frame < frame_count:
                raise ValueError("Key outside clip")
            if isinstance(item, (PoseKey, AxisKey)):
                moved_keys[item.channel, item.axis, item.frame] = replace(item, frame=frame)
                continue

            if item.pinned:
                start, end = item.start + delta, item.end + delta
                if start < 0 or end > frame_count:
                    raise ValueError("Pin outside clip")
            else:
                start, end = item.start, item.end
                if not start <= frame < end:
                    raise ValueError("Target must be inside the edit range")
            moved_targets[item.joint, item.frame] = replace(item, frame=frame, start=start, end=end)
        return self.remap(moved_keys, moved_targets)

    def remap(self, moved_keys, moved_targets) -> Edits:
        """Replace keys by their original addresses, preserving document order."""

        keys = self.keys
        if moved_keys:
            destinations = {(k.channel, k.axis, k.frame) for k in moved_keys.values()}
            if len(destinations) != len(moved_keys):
                raise ValueError("Destination already has a pose key")
            remaining = len(moved_keys)
            updated = []
            for key in keys:
                address = key.channel, key.axis, key.frame
                if address in moved_keys:
                    key = moved_keys[address]
                    remaining -= 1
                elif address in destinations:
                    raise ValueError("Destination already has a pose key")
                updated.append(key)
            if remaining:
                raise ValueError("Source key no longer exists")
            keys = tuple(updated)

        targets = self.targets
        if moved_targets:
            updated = []
            remaining = len(moved_targets)
            for item in targets:
                new = moved_targets.get((item.joint, item.frame))
                if new is not None:
                    remaining -= 1
                updated.append(new or item)
            if remaining:
                raise ValueError("Source target no longer exists")
            _check_target_tracks(updated, {joint for joint, _ in moved_targets})
            targets = tuple(updated)

        return replace(self, keys=keys, targets=targets)


def pose_key(
    motion: SkeletonMotion, frame: int, channel: int, interpolation: str = "single"
) -> PoseKey:
    if channel == -1:
        root = motion.root_translation(frame)
        value = (root.x, root.y, root.z)
    else:
        rotation = motion.local_rotation(frame, channel)
        value = (rotation.w, rotation.x, rotation.y, rotation.z)
    return PoseKey(frame, channel, value, interpolation)


def pose_keys(
    motion: SkeletonMotion, frame: int, interpolation: str = "single"
) -> Iterator[PoseKey]:
    for channel in range(-1, motion.num_joints()):
        yield pose_key(motion, frame, channel, interpolation)


def _edit_size(edits):
    # Count tuple slots and sparse records conservatively, even when shared.
    from sys import getsizeof

    return sum(
        getsizeof(items) + len(items) * (getsizeof(items[0]) + getsizeof(vars(items[0])))
        for items in (edits.keys, edits.targets, edits.hinges) if items
    )


@dataclass(frozen=True)
class FBXSkin:
    """Import settings for the optional visual, independent of the editable clip."""

    path: str
    scale: float
    clip_index: int = -1
    coordinates: CoordinateSystem = CoordinateSystem.Y_UP_Z_FORWARD


def _bind_pose(tree):
    translations, rotations = [], []
    for joint_idx in range(tree.num_joints()):
        translation = tree.local_translation(joint_idx)
        rotation = tree.local_rotation(joint_idx)
        translations.append([translation.x, translation.y, translation.z])
        rotations.append([rotation.w, rotation.x, rotation.y, rotation.z])
    return translations, rotations


@dataclass(frozen=True)
class MotionSnapshot:
    """Owned file data and the exact edit state to mark saved after publication."""

    metadata: dict
    arrays: dict[str, np.ndarray]
    edits: Edits


class MotionDocument:
    """Keep the immutable input clip out of the undo stack."""

    def __init__(
        self, source: SkeletonMotion, edits: Edits = Edits(smoothing=1.0), *,
        skin: FBXSkin | None = None,
    ) -> None:
        self.source = source
        self.skin = skin
        self.history = EditHistory(edits, measure=_edit_size)

    def matches_rig(self, tree) -> bool:
        source = self.source.skeleton_tree
        if source.node_names() != tree.node_names() or source.parent_indices() != tree.parent_indices():
            return False
        offsets, rotations = _bind_pose(source)
        other_offsets, other_rotations = _bind_pose(tree)
        # Opposite quaternion signs describe the same bind orientation.
        dots = np.einsum("ij,ij->i", rotations, other_rotations)
        return np.allclose(offsets, other_offsets, atol=1e-6) and np.allclose(abs(dots), 1)

    @property
    def edits(self):
        return self.history.state

    def commit(self, edits: Edits) -> None:
        self.history.commit(edits)

    def undo(self) -> None:
        self.history.undo()

    def redo(self) -> None:
        self.history.redo()

    def capture(self, folder: Path) -> MotionSnapshot:
        """Capture the rig, original motion and edits relative to the destination folder."""
        motion = self.source
        tree = motion.skeleton_tree
        translations, rotations = _bind_pose(tree)

        edits = self.edits
        metadata = dict(
            version=5,
            name=motion.motion_name(),
            fps=motion.fps(),
            names=tree.node_names(),
            parents=tree.parent_indices(),
            edits=asdict(edits),
        )
        if self.skin:
            metadata["skin"] = asdict(self.skin)
            source = Path(self.skin.path)
            if source.is_relative_to(folder):
                metadata["skin"]["path"] = str(source.relative_to(folder))

        arrays = dict(
            offsets=np.asarray(translations),
            bind_wxyz=np.asarray(rotations),
            roots=motion.root_translations(),
            local_wxyz=motion.local_rotations_wxyz(),
        )
        return MotionSnapshot(metadata, arrays, edits)

    def save(self, path: Path) -> None:
        """Atomically store JSON edits and the original rig and clip in one NPZ."""
        if path.suffix.lower() != ".npz":
            raise ValueError("Use a .npz project filename")
        snapshot = self.capture(path.resolve().parent)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as file:
            np.savez_compressed(file, metadata=json.dumps(snapshot.metadata), **snapshot.arrays)
            file.close()
            Path(file.name).replace(path)
        self.history.saved = snapshot.edits

    @classmethod
    def load(cls, path: Path) -> MotionDocument:
        with np.load(path, allow_pickle=False) as data:
            try:
                metadata = json.loads(str(data["metadata"]))
                return cls.from_snapshot(metadata, data, path.resolve().parent)
            except KeyError as error:
                raise ValueError(
                    f"{path.name} is missing required motion project data."
                ) from error

    @classmethod
    def from_snapshot(cls, meta: dict, data, folder: Path) -> MotionDocument:
        """Restore a clean document without retaining references to the file."""
        if meta["version"] not in (1, 2, 3, 4, 5):
            raise ValueError("Unsupported motion project version")
        tree = _ke.animation.SkeletonTree(
            meta["names"], meta["parents"], data["offsets"], data["bind_wxyz"]
        )
        source = _ke.animation.SkeletonMotion.from_arrays(
            tree, data["roots"], data["local_wxyz"], meta["fps"], meta["name"]
        )

        # Restore tuple-valued fields used as immutable keys and control points.
        def restore(record, *fields):
            values = record.copy()
            for field in fields:
                if values.get(field) is not None:
                    values[field] = tuple(values[field])
            return values

        # Version 1 projects retain their original independent-frame solution.
        raw = meta["edits"]
        edits = Edits(
            keys=tuple(
                AxisKey(**key) if "axis" in key
                else PoseKey(**restore(key, "value", "in_slope", "out_slope"))
                for key in raw["keys"]
            ),
            targets=tuple(
                Target(**restore(target, "position", "offset", "rotation_wxyz", "bend_direction"))
                for target in raw["targets"]
            ),
            lock_root=raw["lock_root"],
            hinges=tuple(Hinge(**restore(hinge, "axis")) for hinge in raw.get("hinges", ())),
            smoothing=raw.get("smoothing", 0.0),
        )
        skin = None
        if "skin" in meta:
            settings = meta["skin"].copy()
            settings["path"] = str(folder / settings["path"])
            skin = FBXSkin(**settings)
        return cls(source, edits, skin=skin)
