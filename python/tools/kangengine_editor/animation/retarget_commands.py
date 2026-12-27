"""Commit retarget controls on release and restore the same inputs for Undo."""

from copy import copy
from dataclasses import asdict, dataclass, replace
from itertools import islice, zip_longest
from math import isfinite
from operator import attrgetter
from sys import getsizeof
from uuid import uuid4

import kangengine as ke
from kangengine._edit_history import EditHistory
from kangengine.animation.retarget.ik_profile import _auxiliary_from_dict, _mapping_from_dict

from ..commands import Command, Rejected
from .retarget_joints import auto_map_joints
from .retarget_pose import align_arms


class RetargetEdits:
    """Keep native manipulation transient until the current widget is released."""

    def __init__(self, commands, tool):
        self.commands = commands
        self.tool = tool
        self.pending = False
        self.doc = None
        self._live = None
        self.reopen()

    def reopen(self):
        self.pending = False
        if self.doc:
            # Replacement has already removed the previous preview prims.
            self.commands.close(self.name)
            self.doc = None
        if self.tool.config is None:
            return
        state = self.snapshot()
        operations = self.operations()
        operations[self.edit] = Command(
            self.label, {}, lambda previous, value: value, kind="internal"
        )
        history = EditHistory(state, measure=self.measure, content=attrgetter("config"))
        if self.tool._saved_config is not None:
            history.saved = replace(state, config=self.saved_config())
        self.doc = self.commands.open(
            self.name, history, operations, install=self.install, busy=lambda: self.pending,
            cancel=self.cancel, describe=self.describe, inspect=self.inspect,
        )

    def saved_config(self):
        return self.tool._saved_config

    def cancel(self):
        self.pending = False
        self.restore(self.doc.history.state)

    def sync(self):
        if not self.doc:
            return
        self.pending = False
        try:
            self._commit_live()
        except ValueError as error:
            self.cancel()
            self.tool.status = str(error)

    def _commit_live(self):
        state = self.snapshot()
        if state == self.doc.history.state:
            return
        self._live = state
        try:
            self.doc.ui(self.edit, value=state)
        finally:
            self._live = None

    def before_save(self):
        if self.pending:
            raise ValueError("Finish the current edit before saving")
        self._commit_live()

    def saved(self):
        self.doc.saved()

    def file_failed(self, command, error):
        self.commands.record(self.doc, command, "failed", reason=str(error))


@dataclass(frozen=True)
class Calibration:
    config: object
    facing: tuple
    root_rotation: tuple
    source_scale: float
    target_scale: float


class AngleEdits(RetargetEdits):
    name = "Angle"
    edit = "retarget.angle.calibrate"
    label = "Edit calibration"
    _pose_maps = ("source_retarget_local_wxyz", "target_retarget_local_wxyz")

    @staticmethod
    def measure(state):
        config = state.config
        return sum(getsizeof(data) + sum(map(getsizeof, data.values())) for data in (
            config.joint_map, config.source_retarget_local_wxyz, config.target_retarget_local_wxyz
        ))

    def operations(self):
        pose = Command(
            "Edit retarget pose", dict(side="source or target", joint="name", rotation_wxyz="local WXYZ"),
            self._pose, True,
        )
        return {
            "retarget.angle.map_joint": Command(
                "Map joint", dict(source_joint="name", target_joint="name or null to remove"),
                self._map, True,
            ),
            "retarget.angle.auto_map": Command("Auto-map joints", {}, self._auto_map, True),
            "retarget.angle.set_retarget_pose": pose,
            "retarget.angle.align_pose": Command(
                "Align retarget pose", dict(pose="T or A", side="source, target or both (default)"),
                self._align_pose, True,
            ),
            # Recorded commands from older editors also set the calibration.
            "retarget.angle.set_bind": pose,
            "retarget.angle.set_calibration": Command(
                "Calibrate rigs", dict(source_bind_root="XYZ?", target_bind_root="XYZ?",
                                       facing="target WXYZ?", output_coordinate_system="name?"),
                self._calibrate, True,
            ),
            "retarget.angle.set_scale": Command(
                "Scale rig", dict(side="source or target", scale="positive multiplier"), self._scale, True,
            ),
        }

    def saved_config(self):
        config = copy(self.tool._saved_config)
        config.source_profile_path = config.target_profile_path = ""
        return config

    def poll(self, dragging):
        if not self.doc:
            return
        # Native edits mark themselves pending. Import options are shared with the source panel.
        config = self.doc.history.state.config
        source = config.source_profile
        tool = self.tool
        if (tool.source_coordinates.value != source.coordinate_system
                or tool.source_translation_unit_scale != source.translation_unit_scale
                or tool.source_has_armature_joint != source.has_armature_joint
                or tool.target_coordinates.value != config.target_profile.coordinate_system
                or tool.output_coordinates.value != config.output_coordinate_system):
            self.pending = True
        if self.pending and not dragging:
            self.sync()

    def snapshot(self):
        state = self.tool._calibration()
        # Save As may relocate both profile files without changing calibration.
        state.config.source_profile_path = state.config.target_profile_path = ""
        return state

    def _map(self, state, *, source_joint, target_joint):
        from .angle_retarget_editor import _mapped_joints

        config = copy(state.config)
        if source_joint not in config.source_bind_local_wxyz:
            raise ValueError("Unknown source joint")
        if target_joint is not None and target_joint not in config.target_bind_local_wxyz:
            raise ValueError("Unknown target joint")
        config.joint_map = _mapped_joints(config.joint_map, source_joint, target_joint)
        return replace(state, config=config)

    def _auto_map(self, state):
        config = copy(state.config)
        config.joint_map = auto_map_joints(
            self.tool.source_edit.names, self.tool.target_edit.names, config.joint_map
        )
        return replace(state, config=config)

    def _pose(self, state, *, side, joint, rotation_wxyz):
        from .angle_retarget_editor import _quat_tuple
        from .motion_commands import _vector

        if side not in ("source", "target"):
            raise ValueError("Expected source or target")
        key = side + "_retarget_local_wxyz"
        rotations = getattr(state.config, key).copy()
        if joint not in rotations:
            raise ValueError("Unknown joint")
        rotations[joint] = _quat_tuple(ke.Quat(*_vector(rotation_wxyz, 4)))
        if side == "target" and joint == self.tool.target_edit.tree.node_name(0):
            # The stored root includes facing. Keep the raw control value separately.
            import torch
            from kangengine.utils.batched_rotations import quat_wxyz_multiply

            state = replace(state, root_rotation=rotations[joint])
            rotations[joint] = tuple(quat_wxyz_multiply(
                torch.tensor(state.facing), torch.tensor(rotations[joint])
            ).tolist())
        config = copy(state.config)
        setattr(config, key, rotations)
        return replace(state, config=config)

    def _align_pose(self, state, *, pose, side="both"):
        if pose not in ("T", "A") or side not in ("source", "target", "both"):
            raise ValueError("Expected pose T or A and side source, target or both")

        # Resolve both changes against the same snapshot before touching either rig.
        config = copy(state.config)
        if side in ("source", "both"):
            config.source_retarget_local_wxyz = align_arms(
                self.tool.source_edit, config.source_retarget_local_wxyz, config.joint_map, pose
            )
        if side in ("target", "both"):
            reverse = {target: source for source, target in config.joint_map.items()}
            config.target_retarget_local_wxyz = align_arms(
                self.tool.target_edit, config.target_retarget_local_wxyz, reverse, pose
            )
        return replace(state, config=config)

    def _calibrate(self, state, *, source_bind_root=None, target_bind_root=None,
                   facing=None, output_coordinate_system=None):
        from .angle_retarget_editor import _quat_tuple
        from .motion_commands import _vector

        config = copy(state.config)
        if source_bind_root is not None:
            config.source_bind_root = _vector(source_bind_root, 3)
        if target_bind_root is not None:
            config.target_bind_root = _vector(target_bind_root, 3)
        if output_coordinate_system is not None:
            config.output_coordinate_system = ke.utils.CoordinateSystem(output_coordinate_system).value
        state = replace(state, config=config)
        if facing is None:
            return state
        state = replace(state, facing=_quat_tuple(ke.Quat(*_vector(facing, 4))))
        return self._pose(state, side="target", joint=self.tool.target_edit.tree.node_name(0),
                          rotation_wxyz=state.root_rotation)

    def _scale(self, state, *, side, scale):
        # Compare with native float precision on the next widget release.
        scale = ke.Vec3(scale, scale, scale).x
        if side not in ("source", "target") or not isfinite(scale) or scale <= 0:
            raise ValueError("Expected a rig side and positive scale")
        state = replace(state, **{side + "_scale": scale})
        config = copy(state.config)
        config.translation_scale = state.source_scale / state.target_scale
        return replace(state, config=config)

    def install(self, state):
        if self.tool._result_config != state.config:
            self.tool._invalidate_result()
        self.restore(state, previous=self.doc.history.state)

    def restore(self, state, *, previous=None):
        tool, config = self.tool, state.config
        current = tool._copy_config(config)
        current.source_profile_path = tool.config.source_profile_path
        current.target_profile_path = tool.config.target_profile_path
        tool.config = current
        if previous and previous.config.joint_map != config.joint_map:
            tool.status = ""
            # Follow the selected row through automatic pairing and history navigation.
            if tool.selected_side == "A":
                tool._select_source(tool.selected_source_joint)
        if state is self._live:
            # Gizmo and reset actions have already updated the scene handles.
            return

        # Mapping edits leave both rigs and the camera alignment untouched.
        if previous is None or previous.config.source_profile != config.source_profile:
            tool.source_settings.apply_profile(config.source_profile)
        tool.target_coordinates = ke.utils.CoordinateSystem(config.target_profile.coordinate_system)
        tool.output_coordinates = ke.utils.CoordinateSystem(config.output_coordinate_system)
        for side, rig in (("source", tool.source_edit), ("target", tool.target_edit)):
            pose = side + "_retarget_local_wxyz"
            root = side + "_bind_root"
            scale = getattr(state, side + "_scale")
            rotations = getattr(config, pose)
            facing_changed = side == "target" and (previous is None or state.facing != previous.facing)
            pose_changed = previous is None or rotations != getattr(previous.config, pose)
            root_changed = previous is None or getattr(config, root) != getattr(previous.config, root)
            scale_changed = previous is None or scale != getattr(previous, side + "_scale")
            if not (facing_changed or pose_changed or root_changed or scale_changed):
                continue
            if facing_changed:
                rig.root_prim.set_local_quat_wxyz(ke.Quat(*state.facing))
            if pose_changed or facing_changed:
                if side == "target":
                    rotations = rotations.copy()
                    rotations[rig.tree.node_name(0)] = state.root_rotation
                rig.set_local_rotations(rotations)
            if root_changed:
                rig.set_bind_root(getattr(config, root))
            if scale_changed:
                rig.root_prim.set_local_scale(ke.Vec3(scale, scale, scale))
            rig.align_floor()
            tool.preview_needs_rebuild = True

    def describe(self, before, after):
        for key in ("joint_map", *self._pose_maps):
            old, new = getattr(before.config, key), getattr(after.config, key)
            if old != new:
                for name in sorted(old.keys() | new.keys()):
                    if old.get(name) != new.get(name):
                        yield dict(kind=key, joint=name, before=old.get(name), after=new.get(name))
        for key in ("source_bind_root", "target_bind_root", "translation_scale", "output_coordinate_system"):
            old, new = getattr(before.config, key), getattr(after.config, key)
            if old != new:
                yield dict(kind=key, before=old, after=new)

    def inspect(self, state, offset, limit):
        config = state.config
        return dict(
            **{
                key: dict(islice(getattr(config, key).items(), offset, offset + limit))
                for key in ("joint_map", "source_bind_local_wxyz", "target_bind_local_wxyz", *self._pose_maps)
            },
            output_coordinate_system=config.output_coordinate_system, root_rotation=state.root_rotation,
            source_scale=state.source_scale, target_scale=state.target_scale, facing=state.facing,
            source_bind_root=config.source_bind_root, target_bind_root=config.target_bind_root,
        )


@dataclass(frozen=True)
class RobotSettings:
    config: object
    detect_contacts: bool


class RobotEdits(RetargetEdits):
    name = "IK"
    edit = "retarget.ik.configure"
    label = "Edit robot settings"

    @staticmethod
    def measure(state):
        config = state.config
        return getsizeof(state) + sum(
            getsizeof(items) + sum(map(getsizeof, items))
            for items in (config.link_mappings, config.auxiliary_points, config.local_alignment_pairs,
                          config.foot_shape_pairs, config.contact_links, config.region_scales)
        )

    def operations(self):
        return {
            "retarget.ik.set_weight": Command(
                "Edit link weight", dict(source_joint="name", target_link="name",
                                         position_weight="float?", rotation_weight="float?"),
                self._weight, True,
            ),
            "retarget.ik.set_config": Command(
                "Edit robot settings",
                dict(translation_scale="float?", root_position_scale="XYZ?", root_height_offset="meters?",
                     source_root_joint="name?", target_root_link="name?", contact_links="names?",
                     region_scales="name to XYZ?", detect_contacts="bool?", link_mappings="mapping array?",
                     auxiliary_points="point array?", local_alignment_pairs="pairs?", foot_shape_pairs="pairs?"),
                self._configure, True,
            ),
            "retarget.ik.solve": Command(
                "Solve robot motion", dict(start="frame", count="frame count or null"),
                self.solve, True, "job",
            ),
        }

    def poll(self, dragging):
        if not self.doc:
            return
        config = self.tool._current_config()
        state = self.doc.history.state
        changed = config != state.config or self.tool.detect_contacts != state.detect_contacts
        self.pending = dragging and changed
        if changed and not dragging:
            self.sync()

    def snapshot(self):
        return RobotSettings(self.tool._working_config(), self.tool.detect_contacts)

    def _weight(self, state, *, source_joint, target_link, position_weight=None, rotation_weight=None):
        mappings = list(state.config.link_mappings)
        for idx, item in enumerate(mappings):
            if (item.source_joint, item.target_link) == (source_joint, target_link):
                mappings[idx] = replace(
                    item,
                    position_weight=item.position_weight if position_weight is None else position_weight,
                    rotation_weight=item.rotation_weight if rotation_weight is None else rotation_weight,
                )
                return replace(state, config=replace(state.config, link_mappings=tuple(mappings)))
        raise ValueError("Unknown joint and link pair")

    def _configure(self, state, **values):
        from .ik_retarget_editor import _CONFIG_FIELDS

        contacts = values.pop("detect_contacts", state.detect_contacts)
        if type(contacts) is not bool or values.keys() - set(_CONFIG_FIELDS) - {
            "translation_scale", "root_position_scale"
        }:
            raise ValueError("Unknown robot setting or invalid contact flag")
        for key, parse in (("link_mappings", _mapping_from_dict), ("auxiliary_points", _auxiliary_from_dict)):
            if key in values:
                values[key] = tuple(parse(item, key) for item in values[key])
        for key in ("local_alignment_pairs", "foot_shape_pairs"):
            if key in values:
                values[key] = tuple(tuple(pair) for pair in values[key])
        if "contact_links" in values:
            values["contact_links"] = tuple(values["contact_links"])
        return RobotSettings(replace(state.config, **values), contacts)

    def install(self, state):
        if state is self._live:
            self._live = None
        else:
            self.tool._validate_profile(state.config)
            self.restore(state)
        self.tool._sync_solution(self.tool._solution_range())

    def restore(self, state):
        from .ik_retarget_editor import _CONFIG_FIELDS, _config_values

        tool, config = self.tool, state.config
        tool.detect_contacts = state.detect_contacts
        tool.source_scale = config.translation_scale
        tool.root_scale = config.root_position_scale
        for name in _CONFIG_FIELDS:
            value = getattr(config, name)
            if name == "region_scales":
                value = dict(value)
            elif isinstance(value, tuple):
                value = list(value)
            setattr(tool, name, value)
        tool._select_pair(tool.selected_source_joint_name, tool.selected_target_link_name)
        tool.selected_auxiliary = min(tool.selected_auxiliary, len(tool.auxiliary_points) - 1)
        tool._cache_config(_config_values(tool), config)

    def solve(self, *, start, count=None):
        tool = self.tool
        if tool._pending_solve:
            raise Rejected("BUSY", "A solve is already running")
        if not tool.source_motion or type(start) is not int or not 0 <= start < tool.source_motion.num_frames():
            raise ValueError("Expected a valid source frame")
        if count is not None and (type(count) is not int or count < 1):
            raise ValueError("Expected a positive frame count")
        tool._start_solve(start=start, count=count)
        if tool._pending_solve:
            return dict(job_id=tool._pending_solve.job_id, start=start, end=tool._pending_solve.request_key[2])
        solved = tool._solution_range()
        if solved is None:
            raise RuntimeError(tool.status)
        return dict(job_id=uuid4().hex, start=solved.start, end=solved.stop, reused=True)

    def describe(self, before, after):
        from .ik_retarget_editor import _CONFIG_FIELDS

        for key in (*_CONFIG_FIELDS, "translation_scale", "root_position_scale"):
            old, new = getattr(before.config, key), getattr(after.config, key)
            if old == new:
                continue
            if key in ("link_mappings", "auxiliary_points"):
                # Several auxiliary offsets may share one joint and link.
                for idx, (left, right) in enumerate(zip_longest(old, new)):
                    if left != right:
                        yield dict(kind=key, index=idx, before=asdict(left) if left else None,
                                   after=asdict(right) if right else None)
            else:
                if key == "region_scales":
                    old, new = dict(old), dict(new)
                yield dict(kind=key, before=old, after=new)
        if before.detect_contacts != after.detect_contacts:
            yield dict(kind="detect_contacts", before=before.detect_contacts, after=after.detect_contacts)

    def inspect(self, state, offset, limit):
        config = state.config
        return dict(
            translation_scale=config.translation_scale, root_position_scale=config.root_position_scale,
            root_height_offset=config.root_height_offset, detect_contacts=state.detect_contacts,
            contact_links=config.contact_links, region_scales=dict(config.region_scales),
            link_mappings=[asdict(item) for item in config.link_mappings[offset:offset + limit]],
            auxiliary_points=[asdict(item) for item in config.auxiliary_points[offset:offset + limit]],
            local_alignment_pairs=config.local_alignment_pairs, foot_shape_pairs=config.foot_shape_pairs,
            source_root_joint=config.source_root_joint, target_root_link=config.target_root_link,
        )
