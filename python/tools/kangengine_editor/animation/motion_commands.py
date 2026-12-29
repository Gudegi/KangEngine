"""Resolve serialized motion keys against the committed clip."""

from dataclasses import asdict, replace
import math

from kangengine._core import _ke
from kangengine.animation._editing.curves import INTERPOLATIONS, KeyTransform
from kangengine.animation._editing.motion_document import (
    AxisKey, Hinge, PoseKey, Target, axis_curve, split_axis,
)

from ..commands import Command


def key_ref(item):
    if isinstance(item, AxisKey):
        return dict(kind="axis", frame=item.frame, channel=item.channel, axis=item.axis)
    if isinstance(item, PoseKey):
        return dict(kind="pose", frame=item.frame, channel=item.channel)
    return dict(kind="target", frame=item.frame, joint=item.joint)


def _resolve(edits, keys):
    if len(keys) == 1:
        ref = keys[0]
        if ref["kind"] in ("pose", "axis"):
            axis = ref["axis"] if ref["kind"] == "axis" else None
            item = edits.key(ref["frame"], ref["channel"], axis)
        elif ref["kind"] == "target":
            item = edits.target(ref["frame"], ref["joint"])
        else:
            raise ValueError("Expected an axis, pose or target key")
        if item is None or item.frame != ref["frame"]:
            raise ValueError(f"Missing key at frame {ref['frame']}")
        return [item]

    # Group moves and removals preserve document order. Index only the selection.
    poses = {(ref["frame"], ref["channel"], ref["axis"] if ref["kind"] == "axis" else None)
             for ref in keys if ref["kind"] in ("pose", "axis")}
    targets = {(ref["frame"], ref["joint"]) for ref in keys if ref["kind"] == "target"}
    items = []
    if poses:
        items.extend(key for key in edits.keys if (key.frame, key.channel, key.axis) in poses)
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


def _slope(values):
    if len(values) != 3 or any(v is not None and not math.isfinite(v) for v in values):
        raise ValueError("Expected three finite slopes or null for automatic")
    return tuple(values)


def check_angle(axis, value):
    limit = 90 if axis == 1 else 180
    if not -limit <= value <= limit:
        raise ValueError(f"{'XYZ'[axis]} rotation must be between {-limit} and {limit} degrees")


def pose_values(items, axis, transform, pivot_value=0):
    """Adjust authored XYZ components before the axis and IK layers are applied."""
    values = [key.value for key in items]
    rotation = items[0].channel != -1
    xyz = _ke.animation._curve_degrees(values) if rotation else values
    updated = []
    for row in xyz:
        value = transform.value(float(row[axis]), pivot_value)
        if rotation:
            check_angle(axis, value)
        elif not math.isfinite(value):
            raise ValueError("Expected a finite position")
        components = list(row)
        components[axis] = value
        updated.append(components)
    if rotation:
        updated = _ke.animation._curve_wxyz(updated).tolist()
    return map(tuple, updated)


def transform_replacements(items, transform, frames, pivot_frame, pivot_value, axis):
    if not items or any(isinstance(item, Target) for item in items):
        raise ValueError("Select pose keys to scale time or values")
    change_value = transform.value_scale != 1 or transform.value_offset != 0
    if change_value and (type(axis) is not int or axis not in (0, 1, 2)
                         or any(k.channel != items[0].channel or k.axis != items[0].axis for k in items)
                         or items[0].axis not in (None, axis)):
        raise ValueError("Value transforms require one channel and an XYZ axis")
    if transform.time_scale <= 0 or not math.isfinite(transform.time_scale):
        raise ValueError("Use a finite positive time scale")

    poses = pose_values(items, axis, transform, pivot_value) if change_value and items[0].axis is None else None

    def scaled(slopes):
        return _slope([
            None if slope is None else slope * (transform.value_scale if idx == axis else 1) / transform.time_scale
            for idx, slope in enumerate(slopes)
        ])

    factor = transform.value_scale / transform.time_scale
    for key in items:
        frame = transform.frame(key.frame, pivot_frame)
        if not 0 <= frame < frames:
            raise ValueError("Key outside clip")
        if key.axis is not None:
            value = transform.value(key.value, pivot_value) if change_value else key.value
            if key.channel >= 0:
                check_angle(key.axis, value)
            elif not math.isfinite(value):
                raise ValueError("Expected a finite position")
            yield replace(
                key, frame=frame, value=value,
                in_slope=None if key.in_slope is None else key.in_slope * factor,
                out_slope=None if key.out_slope is None else key.out_slope * factor,
            )
        else:
            yield replace(key, frame=frame, value=next(poses) if poses else key.value,
                          in_slope=scaled(key.in_slope), out_slope=scaled(key.out_slope))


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


def insert_conflict(result, frame, channel):
    if (frame in result.active and not (channel == -1 and result.edits.lock_root)
            and channel not in result.locked.get(frame, ())):
        return "Inserting a new joint lock can change IK. Use Set Key instead."


def motion_commands(frames, joints, evaluation):
    def move(edits, *, keys, delta_frames):
        if type(delta_frames) is not int:
            raise ValueError("Expected integer delta_frames")
        return edits.move(_resolve(edits, keys), delta_frames, frames)

    def transform(edits, *, keys, pivot_frame, pivot_value=0, axis=None, **changes):
        params = KeyTransform(**changes)
        if (type(params.frame_offset) is not int
                or not all(math.isfinite(v) for v in (pivot_frame, pivot_value,
                                                      params.value_offset, params.value_scale))):
            raise ValueError("Use finite values, a positive time scale and an integer frame offset")
        items = _resolve(edits, keys)
        if params.time_scale == 1 and params.value_scale == 1 and not params.value_offset:
            return edits.move(items, params.frame_offset, frames)
        updated = transform_replacements(items, params, frames, pivot_frame, pivot_value, axis)
        return edits.remap({(k.channel, k.axis, k.frame): new for k, new in zip(items, updated)}, {})

    def check_key(frame, channel, axis):
        if (type(frame) is not int or not 0 <= frame < frames
                or type(channel) is not int or not -1 <= channel < joints):
            raise ValueError("Pose key outside clip or skeleton")
        if axis is not None and (type(axis) is not int or axis not in (0, 1, 2)):
            raise ValueError("Expected an XYZ axis")

    def insert(edits, *, frame, channel, axis):
        check_key(frame, channel, axis)
        if axis is None:
            raise ValueError("Select an axis to insert a key")
        result = evaluation(edits)
        curve = result.axis_curves.get((channel, axis))
        if curve is None:
            curve = axis_curve((), channel, axis)
        conflict = insert_conflict(result, frame, channel)
        if conflict:
            raise ValueError(conflict)
        if channel == -1:
            value = result.seed.root_translation(frame)
            sample = (value.x, value.y, value.z)[axis]
        else:
            rotation = result.seed.local_rotation(frame, channel)
            sample = float(_ke.animation._curve_degrees([rotation])[0, axis])
        return edits.put_keys(split_axis(curve, channel, axis, frame, source_value=sample))

    def read_keys(keys):
        values = []
        for key in keys:
            frame, channel = key["frame"], key["channel"]
            axis = key.get("axis")
            check_key(frame, channel, axis)
            mode = key.get("interpolation", "single")
            if mode not in INTERPOLATIONS:
                raise ValueError("Unknown interpolation")
            if axis is not None:
                item = AxisKey(frame, key["value"], mode, key.get("in_slope"), key.get("out_slope"),
                               channel=channel, axis=axis)
                if not math.isfinite(item.value) or any(s is not None and not math.isfinite(s)
                                                        for s in (item.in_slope, item.out_slope)):
                    raise ValueError("Expected a finite value and finite or automatic slopes")
                if channel >= 0:
                    check_angle(axis, item.value)
                values.append(item)
                continue
            slopes = {side: _slope(key[side]) for side in ("in_slope", "out_slope") if side in key}
            values.append(PoseKey(frame, channel, _vector(key["value"], 3 if channel == -1 else 4),
                                  mode, **slopes))
        return values

    def put(edits, *, keys):
        return edits.put_keys(read_keys(keys))

    def read_target(**values):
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
        return replace(
            item, position=_vector(item.position, 3), offset=_vector(item.offset, 3),
            rotation_wxyz=None if item.rotation_wxyz is None else _vector(item.rotation_wxyz, 4),
            bend_direction=None if item.bend_direction is None else _vector(item.bend_direction, 3),
        )

    def target(edits, **values):
        return edits.put_target(read_target(**values))

    def paste(edits, *, keys=(), targets=(), overwrite=False):
        if type(overwrite) is not bool:
            raise ValueError("Expected a boolean overwrite flag")
        values = read_keys(keys)
        if len({(k.channel, k.axis, k.frame) for k in values}) != len(values):
            raise ValueError("Duplicate key in clipboard")
        updated = edits.put_keys(values) if values else edits
        if not overwrite and len(updated.keys) != len(edits.keys) + len(keys):
            raise ValueError("Destination occupied. Move the playhead or enable Overwrite on paste.")
        if targets:
            return updated.paste_targets((read_target(**data) for data in targets), overwrite=overwrite)
        return updated

    def remap(edits, *, keys=(), targets=()):
        # Match by the original address so a swap never overwrites its other half.
        if any(type(data["from_frame"]) is not int for group in (keys, targets) for data in group):
            raise ValueError("Expected an integer from_frame")
        poses = {(k.channel, k.axis, data["from_frame"]): k
                 for data, k in zip(keys, read_keys(keys))}
        goals = {}
        for data in targets:
            values = dict(data)
            previous = values.pop("from_frame")
            item = read_target(**values)
            if not item.start <= item.frame < item.end:
                raise ValueError("Target must be inside the edit range")
            goals[item.joint, previous] = item
        if len(poses) != len(keys) or len(goals) != len(targets):
            raise ValueError("Duplicate source key")
        return edits.remap(poses, goals)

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

    refs = "array of {kind: pose, frame, channel}, {kind: axis, frame, channel, axis} or {kind: target, frame, joint}"
    return {
        "motion.paste_keys": Command("Paste keys", dict(
            keys="motion.put_keys array?", targets="array of motion.put_target arguments?",
            overwrite="bool, default false"), paste, True),
        "motion.remap_keys": Command("Edit selected keys", dict(
            keys="motion.put_keys array with from_frame?", targets="motion.put_target array with from_frame?"),
            remap, True),
        "motion.move_keys": Command("Move keys", {"keys": refs, "delta_frames": "int"}, move, True),
        "motion.transform_keys": Command("Transform keys", dict(
            keys=refs, pivot_frame="number", frame_offset="int?", time_scale="positive number?",
            axis="0..2?", pivot_value="number?", value_offset="number?", value_scale="number?"),
            transform, True),
        "motion.remove_keys": Command("Delete keys", {"keys": refs},
                                      lambda e, keys: e.remove(_resolve(e, keys)), True),
        "motion.insert_key": Command("Insert key", dict(frame="int", channel="int", axis="0..2"), insert, True),
        "motion.put_keys": Command("Set keys", {
            "keys": "array of {frame, channel, axis?, value, interpolation?, in_slope?, out_slope?}"
        }, put, True),
        "motion.put_target": Command("Edit IK target", dict(
            frame="int", joint="int", start="int", end="exclusive int",
            position="XYZ meters in Y-up motion space (see editor_inspect.state.motion_to_scene)",
            offset="optional joint-local XYZ meters", pinned="optional bool",
            rotation_wxyz="optional motion-space quaternion",
            bend_direction="optional motion-space XYZ", falloff_frames="optional int"), target, True),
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
                    ref = key_ref(previous)
                    ref["before_frame"] = ref.pop("frame")
                    yield dict(ref, after_frame=current.frame)
                else:
                    yield dict(kind=field, before=asdict(previous), after=asdict(current))
        else:
            for label, items, other in (("before", old, new), ("after", new, old)):
                existing = set(other)
                for item in items:
                    if item not in existing:
                        yield {"kind": field, label: asdict(item)}
