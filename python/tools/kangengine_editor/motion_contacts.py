"""Detect support intervals on a sampled clip and review them without editing keys."""

from bisect import bisect_right
import math

import numpy as np

from kangengine import imgui
from kangengine.animation._editing.motion_document import Target
from kangengine.motion_module import ContactData
from kangengine.motion_module.editor import _CONTACT_HEIGHT, _CONTACT_SPEED
from kangengine.utils import JointMapper

from .commands import Command


_CONFIGURE = "motion.set_contacts"
_PIN = "motion.pin_contact"
_MAX_HEIGHT = 0.2
_MAX_SPEED = 2.0


def _intervals(flags):
    # Include runs touching either end. Solver ranges have an exclusive end.
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return [(int(start), int(end)) for start, end in edges.reshape(-1, 2)]


def _containing(spans, frame):
    idx = bisect_right(spans, (frame, math.inf)) - 1
    if idx >= 0 and frame < spans[idx][1]:
        return spans[idx]


class MotionContacts:
    """Cache foot and toe probes for a clip in meters. The panel owns playback."""

    def __init__(self, motion, panel, *, up_axis=1, remote=False):
        self.panel = panel
        self.remote = remote
        self.up_axis = up_axis
        self.enabled = False
        self._settings = False
        self.height = _CONTACT_HEIGHT
        self.speed = _CONTACT_SPEED
        mapper = JointMapper.from_motion(motion)
        self._names = mapper.joint_names
        self._probe_ids = mapper.default_contact_indices()
        self.labels = [self._names[i].rsplit(":", 1)[-1] for i in self._probe_ids]
        self._grid = None
        self.update(motion)

    def update(self, motion, *, positions=None):
        """Replace samples after a commit or a preview change on the same rig."""
        self.motion = motion
        self.selected_joint = None
        self.data = None
        self.rows = {}
        self._intervals = []
        if self.enabled:
            self._detect(positions)

    def _detect(self, positions=None):
        if self.data is None:
            self.data = ContactData._from_positions(
                self.motion.global_positions() if positions is None else positions,
                self.motion.fps(), self._names, self._probe_ids, self.up_axis,
            )
        self.mask = self.data.contacts(self.height, self.speed)
        self.rows = {joint: _intervals(flags)
                     for joint, flags in zip(self.data.foot_indices, self.mask.T)}
        self._intervals = sorted((start, end, joint) for joint, spans in self.rows.items()
                                 for start, end in spans)
        self._grid = ()

    def commands(self, *, evaluation=None):
        operations = {
            _CONFIGURE: Command("Show foot contacts", dict(
                enabled="bool?", height="meters above minimum, 0..0.2?",
                speed="maximum speed in m/s, 0..2?",
            ), self._configure, remote=self.remote, kind="view"),
        }
        if evaluation:
            def pin(edits, *, joint, frame):
                if type(joint) is not int or type(frame) is not int:
                    raise ValueError("Expected a joint index and frame")
                result = evaluation(edits)
                span = self.interval(joint, frame, result.motion)
                if span is None:
                    raise ValueError("Select a detected contact first")
                start, end = span
                if edits.target(frame, joint):
                    raise ValueError("This joint already has a target at the selected frame")
                position = result.matrices[frame, joint, :3, 3]
                return edits.put_target(Target(frame, joint, tuple(position.tolist()), start, end, pinned=True))

            operations[_PIN] = Command("Pin contact", dict(
                joint="probe joint index", frame="frame inside the contact",
            ), pin, remote=self.remote)
        return operations

    def _configure(self, origin, /, **args):
        if not args or args.keys() - {"enabled", "height", "speed"}:
            raise ValueError("Expected enabled, height or speed")
        enabled = args.get("enabled", self.enabled)
        height = args.get("height", self.height)
        speed = args.get("speed", self.speed)
        if (type(enabled) is not bool or type(height) not in (float, int)
                or type(speed) not in (float, int) or not 0 <= height <= _MAX_HEIGHT
                or not 0 <= speed <= _MAX_SPEED):
            raise ValueError("Expected a boolean, height 0..0.2 m and speed 0..2 m/s")
        if enabled and not self._probe_ids:
            raise ValueError("No foot, heel or toe joints found")
        changed = (height, speed) != (self.height, self.speed)
        self.height, self.speed = height, speed
        if enabled and (changed or not self.enabled):
            self._detect()
        self.enabled = enabled
        if not enabled:
            self.selected_joint = None
        return dict(enabled=enabled, height=height, speed=speed,
                    interval_count=len(self._intervals) if enabled else 0)

    def interval(self, joint, frame, motion=None):
        if not self.enabled or joint not in self.rows:
            return None
        if motion is None or motion is self.motion:
            return _containing(self.rows[joint], frame)
        # An earlier batch item may have changed the pose without installing it.
        return _containing(self._joint_spans(motion, joint), frame)

    def _joint_spans(self, motion, joint):
        data = ContactData.from_motion(
            motion, foot_indices=[joint], foot_semantics=[], up_axis=self.up_axis
        )
        return _intervals(data.contacts(self.height, self.speed)[:, 0])

    def nearest(self, joint, frame):
        spans = (self.rows[joint] if self.enabled and joint in self.rows
                 else self._joint_spans(self.motion, joint))
        if not spans:
            raise ValueError("No contact detected for this joint")
        return min(spans, key=lambda span: max(span[0] - frame, frame - span[1] + 1, 0))

    def inspect(self, offset, limit):
        spans = self._intervals if self.enabled else ()
        probes = []
        frame = self.frame()
        if self.enabled and self.rows:
            probes = [dict(joint=joint, name=name, planted=bool(flag))
                      for joint, name, flag in zip(self.rows, self.data.foot_names, self.mask[frame])]
        return dict(enabled=self.enabled, height=self.height, speed=self.speed, probes=probes, frame=frame,
                    interval_count=len(spans), intervals=[
                        dict(joint=joint, start=start, end=end)
                        for start, end, joint in spans[offset:offset + limit]
                    ])

    def frame(self):
        return self.panel._source_frame(self.motion.num_frames(), self.motion.fps())

    def sync_timeline(self, *, visible=True):
        """Install read-only rows before drawing the panel, preserving authored tracks."""
        show = visible and self.enabled and bool(self.rows)
        if not show:
            if self._grid is not None:
                self.panel._set_contact_rows([])
                self._grid = None
            return
        key = self.panel._motion_id, self.panel.loop()
        if self._grid == key:
            return
        count, fps = self.panel._frame_spec()
        rows = self.rows.values()
        if (count, fps) != (self.motion.num_frames(), self.motion.fps()):
            # A robot can set a faster or longer shared grid than the character.
            samples = np.arange(count) * (self.motion.fps() / fps)
            ids = np.floor(np.nextafter(samples, np.inf)).astype(np.intp)
            if self.panel.loop():
                ids %= self.motion.num_frames()
            else:
                np.minimum(ids, self.motion.num_frames() - 1, out=ids)
            rows = (_intervals(flags) for flags in self.mask[ids].T)
        tracks = [(label, [(start, end - 1) for start, end in spans])
                  for label, spans in zip(self.labels, rows)]
        self.panel._set_contact_rows(tracks)
        self._grid = key

    def clicked_joint(self):
        row = self.panel._contact_row()
        if row >= 0:
            self.selected_joint = self._probe_ids[row]
            return self.selected_joint

    def draw_overlay(self, app, to_world=None):
        if self.enabled and self.rows:
            frame = self.frame()
            points = self.data.positions[frame]
            if to_world:
                points = to_world(points)
            imgui._contact_points(app, points, self.mask[frame], self.labels)

    def draw(self, doc, *, compact=False):
        from . import ui

        if not self._probe_ids:
            return
        if not compact:
            ui.section("Contacts")
        enabled, settings = ui.toggle("Foot contacts", self.enabled, action="Thresholds")
        if enabled != self.enabled:
            doc.ui(_CONFIGURE, enabled=enabled)
        if not self.enabled:
            return
        if settings:
            self._settings = not self._settings
        if self._settings:
            ui.hint("Maximum height above each joint's lowest point")
            ui.field_label("Height (m)")
            imgui.set_next_item_width(-1)
            changed, height = imgui.slider_float("##Height", self.height, 0.0, _MAX_HEIGHT)
            ui.field_label("Speed (m/s)")
            imgui.set_next_item_width(-1)
            speed_changed, speed = imgui.slider_float("##Speed", self.speed, 0.0, _MAX_SPEED)
            if ui.button("Defaults", wide=True):
                doc.ui(_CONFIGURE, height=_CONTACT_HEIGHT, speed=_CONTACT_SPEED)
            elif changed or speed_changed:
                doc.ui(_CONFIGURE, height=min(height, _MAX_HEIGHT), speed=speed)
        ui.property_row("Markers", "Solid = contact   Ring = free")
