"""Resolve serialized motion keys against the committed clip."""

from dataclasses import asdict, replace
import math

from kangengine.animation._editing.motion_document import Hinge, PoseKey, Target

from ..commands import Command


def key_ref(item):
    if isinstance(item, PoseKey):
        return dict(kind="pose", frame=item.frame, channel=item.channel)
    return dict(kind="target", frame=item.frame, joint=item.joint)


def _resolve(edits, keys):
    if len(keys) == 1:
        ref = keys[0]
        if ref["kind"] == "pose":
            item = edits.key(ref["frame"], ref["channel"])
        elif ref["kind"] == "target":
            item = edits.target(ref["frame"], ref["joint"])
        else:
            raise ValueError("Expected a pose or target key")
        if item is None or item.frame != ref["frame"]:
            raise ValueError(f"Missing key at frame {ref['frame']}")
        return [item]

    # Group moves and removals preserve document order. Index only the selection.
    poses = {(ref["frame"], ref["channel"]) for ref in keys if ref["kind"] == "pose"}
    targets = {(ref["frame"], ref["joint"]) for ref in keys if ref["kind"] == "target"}
    items = []
    if poses:
        items.extend(key for key in edits.keys if (key.frame, key.channel) in poses)
    if targets:
        items.extend(item for item in edits.targets if (item.frame, item.joint) in targets)
    if len(items) != len(keys):
        raise ValueError("Missing or duplicate key in selection")
    return items


def _vector(value, size):
    if len(value) != size or not all(math.isfinite(v) for v in value):
        raise ValueError(f"Expected {size} finite numbers")
    if size == 4 and not math.isclose(math.hypot(*value), 1, abs_tol=1e-5):
        raise ValueError("Expected a unit WXYZ quaternion")
    return tuple(value)


def _solver(edits, *, lock_root=None, smoothing=None):
    if lock_root is not None:
        if not isinstance(lock_root, bool):
            raise ValueError("Expected a boolean lock_root")
        edits = replace(edits, lock_root=lock_root)
    if smoothing is not None:
        if smoothing < 0 or not math.isfinite(smoothing):
            raise ValueError("Expected nonnegative smoothing")
        edits = replace(edits, smoothing=smoothing)
    return edits


def motion_commands(frames, joints):
    def move(edits, *, keys, delta_frames):
        if type(delta_frames) is not int:
            raise ValueError("Expected integer delta_frames")
        return edits.move(_resolve(edits, keys), delta_frames, frames)

    def put(edits, *, keys):
        values = []
        for key in keys:
            frame, channel = key["frame"], key["channel"]
            if (type(frame) is not int or not 0 <= frame < frames
                    or type(channel) is not int or not -1 <= channel < joints):
                raise ValueError("Pose key outside clip or skeleton")
            mode = key.get("interpolation", "single")
            if mode not in ("single", "linear", "step"):
                raise ValueError("Unknown interpolation")
            values.append(PoseKey(frame, channel, _vector(key["value"], 3 if channel == -1 else 4), mode))
        return edits.put_keys(values)

    def target(edits, **values):
        item = Target(**values)
        if (any(type(i) is not int for i in (item.joint, item.start, item.end, item.frame))
                or not 0 <= item.joint < joints or not 0 <= item.start < item.end <= frames):
            raise ValueError("Target outside skeleton or clip")
        if type(item.pinned) is not bool:
            raise ValueError("Expected a boolean pinned flag")
        if item.falloff_frames is not None and (
            type(item.falloff_frames) is not int or item.falloff_frames < 0
        ):
            raise ValueError("Expected a nonnegative falloff")
        return edits.put_target(replace(
            item, position=_vector(item.position, 3), offset=_vector(item.offset, 3),
            rotation_wxyz=None if item.rotation_wxyz is None else _vector(item.rotation_wxyz, 4),
            bend_direction=None if item.bend_direction is None else _vector(item.bend_direction, 3),
        ))

    def hinge(edits, *, joint, axis=None, lower=None, upper=None):
        if type(joint) is not int or not 0 < joint < joints:
            raise ValueError("Expected a non-root joint")
        if axis is None:
            return edits.with_hinge(joint, None)
        direction = _vector(axis, 3)
        if not math.isclose(math.hypot(*direction), 1, abs_tol=1e-5):
            raise ValueError("Expected a unit hinge axis")
        if not math.isfinite(lower) or not math.isfinite(upper):
            raise ValueError("Expected finite limits in radians")
        return edits.with_hinge(joint, Hinge(joint, direction, lower, upper))

    refs = "array of {kind: pose, frame, channel} or {kind: target, frame, joint}"
    return {
        "motion.move_keys": Command("Move keys", {"keys": refs, "delta_frames": "int"}, move, True),
        "motion.remove_keys": Command("Delete keys", {"keys": refs},
                                      lambda e, keys: e.remove(_resolve(e, keys)), True),
        "motion.put_keys": Command("Key pose", {"keys": "array of {frame, channel, value, interpolation?}"},
                                   put, True),
        "motion.put_target": Command("Edit IK target", dict(
            frame="int", joint="int", start="int", end="exclusive int", position="world XYZ meters",
            offset="optional local XYZ", pinned="optional bool", rotation_wxyz="optional quaternion",
            bend_direction="optional XYZ", falloff_frames="optional int"), target, True),
        "motion.set_solver": Command("Edit solver", dict(lock_root="bool?", smoothing="float?"), _solver, True),
        "motion.set_hinge": Command("Edit hinge", dict(joint="int", axis="XYZ or null to remove",
                                                       lower="radians", upper="radians"), hinge, True),
        "motion.apply_preview": Command("Apply motion edit", {}, lambda state, edits: edits, kind="internal"),
    }


def inspect_motion(edits, offset, limit):
    return dict(
        lock_root=edits.lock_root, smoothing=edits.smoothing,
        keys=[asdict(key) for key in edits.keys[offset:offset + limit]],
        targets=[asdict(item) for item in edits.targets[offset:offset + limit]],
        hinges=[asdict(item) for item in edits.hinges[offset:offset + limit]],
        key_count=len(edits.keys), target_count=len(edits.targets), hinge_count=len(edits.hinges),
    )


def describe_motion(before, after):
    for field in ("keys", "targets", "hinges", "lock_root", "smoothing"):
        old, new = getattr(before, field), getattr(after, field)
        if old == new:
            continue
        if not isinstance(old, tuple):
            yield dict(kind=field, before=old, after=new)
        elif len(old) == len(new):
            for previous, current in zip(old, new):
                if previous is current or previous == current:
                    continue
                if (field == "keys" and previous.frame != current.frame
                        and replace(previous, frame=current.frame) == current):
                    yield dict(kind="pose", channel=previous.channel,
                               before_frame=previous.frame, after_frame=current.frame)
                else:
                    yield dict(kind=field, before=asdict(previous), after=asdict(current))
        else:
            for label, items, other in (("before", old, new), ("after", new, old)):
                existing = set(other)
                for item in items:
                    if item not in existing:
                        yield {"kind": field, label: asdict(item)}
