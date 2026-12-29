"""Edit independent scalar curves over the clip and full pose keys."""

from dataclasses import replace

from kangengine import imgui
from kangengine.animation._editing.curves import INTERPOLATIONS, pose_spline
from kangengine.animation._editing.motion_document import AxisKey, pose_key

from .. import ui
from .motion_commands import check_angle, insert_conflict, key_ref, pose_values, transform_replacements
from .motion_tracks import pose_track

_MIN_SPAN = {"m": 0.1, "deg": 10.0}
_VIEWS = {
    "Keys": (ui.MotionIcon.key, "Pose keys and IK paths"),
    "Channels": (ui.MotionIcon.channels, "Browse and edit individual joint channels"),
    "Curves": (ui.MotionIcon.curve, "Edit values and interpolation over time"),
}


class MotionChannels:
    def __init__(self):
        self.view = "Keys"
        self.track = "Rotation"
        self.axis = "X"
        self.layer = "Axis"
        self.pinned = None
        self.xyz = True
        self.source = False
        self.solo = False
        self.normalize = False
        self._source_channel = None
        self._pinned_axes = {}
        self._overlays = {}
        self.tangents = ui.TangentControls()
        self.transform = ui.KeyTransformEditor()
        self.invalidate()

    def invalidate(self):
        self._summary_selection = None
        self._samples = {}
        self._slopes = {}
        self.preview_samples = None

    def channel(self, editor, track=None):
        if (track or self.track) == "Root":
            return -1
        return self.pinned if self.pinned is not None else editor.rotation_joint

    def label(self, editor):
        channel = self.channel(editor)
        name = editor.names[max(0, channel)].rsplit(":", 1)[-1]
        prop = "Root Position" if channel == -1 else "Local Rotation"
        return f"{name} > {prop}"

    def activate(self, editor, track):
        editor.tracks.activate(editor, (track, 0 if track == "Root" else editor.rotation_joint))

    def _choose_source(self, editor, label):
        track = ui.choice(label, ("Rotation", "Root"), self.track, stretch=label == "property")
        if track != self.track:
            self.activate(editor, track)

    @property
    def unit(self):
        return "m" if self.track == "Root" else "deg"

    @property
    def min_span(self):
        return _MIN_SPAN[self.unit]

    @property
    def component(self):
        return "XYZ".index(self.axis)

    @property
    def key_axis(self):
        return self.component if self.view == "Curves" and self.layer == "Axis" else None

    def component_id(self, editor, label):
        if label == self.track:
            return self.channel(editor), self.key_axis
        return self._overlays[label]

    def keys(self, editor, label=None):
        return editor.tracks.components.get(self.component_id(editor, label or self.track), {})

    def _read(self, motion, channel):
        return motion.root_translations() if channel == -1 else imgui._rotation_samples(motion, channel)

    def samples(self, editor):
        channel = self.channel(editor)
        if channel not in self._samples:
            self._samples[channel] = self._read(editor.result.motion, channel)
        return self._samples[channel]

    def display_options(self, editor):
        layer = ui.choice("curve_layer", ("Axis", "Pose"), self.layer, caption="Keys")
        if self.layer != layer:
            self.layer = layer
            editor.key_tracks.select(())
        channel = self.channel(editor)
        if layer == "Axis":
            detail = "    ".join(f"{name} {len(editor.tracks.components.get((channel, idx), ()))}"
                                 for idx, name in enumerate("XYZ"))
        else:
            detail = f"Shared XYZ keys    {len(self.keys(editor))}"
        ui.property_row("Key count", detail)
        row = ui.ButtonRow(("XYZ", "Source", "Solo", "Normalize"))
        self.xyz = row.toggle("XYZ", self.xyz)
        self.source = row.toggle("Source", self.source)
        self.solo = row.toggle("Solo", self.solo)
        self.normalize = row.toggle("Normalize", self.normalize)

    def view_state(self, editor):
        return (self.channel(editor), self.layer, self.axis, self.xyz, self.source, self.solo,
                self.normalize, self.tangents.linked)

    def overlays(self, editor):
        channel = self.channel(editor)
        pins = editor.tracks.tree.pinned
        self._pinned_axes = {
            key: self._pinned_axes.get(key, self.component)
            for key in sorted(pins) if key[0] in ("Rotation", "Root")
        }
        self._overlays.clear()
        lines = {}
        if self.solo:
            return lines
        if self.source:
            if self._source_channel != channel:
                self._source_samples = self._read(editor.source, channel)
                self._source_channel = channel
            lines["Source"] = ui.CurveOverlay(
                self._source_samples[:, self.component], unit=self.unit, reference=True,
            )
        visible = [(channel, axis) for axis in range(3)] if self.xyz else []
        visible.extend((-1 if kind == "Root" else joint, axis)
                       for (kind, joint), axis in self._pinned_axes.items())
        for other, axis in visible:
            if (other, axis) == (channel, self.component):
                continue
            root = other == -1
            name = "Position" if root else editor.tracks.names[other]
            label = "XYZ"[axis] if other == channel else f"{'XYZ'[axis]} / {name}"
            if other not in self._samples:
                self._samples[other] = self._read(editor.result.motion, other)
            frames = editor.tracks.components.get((other, axis if self.layer == "Axis" else None), {})
            unit = "m" if root else "deg"
            lines[label] = ui.CurveOverlay(
                self._samples[other][:, axis], tuple(frames),
                unit, axis if other == channel else -1, _MIN_SPAN[unit],
                editable=self.layer == "Axis" and pose_track(other) not in editor.tracks.tree.locked,
            )
            self._overlays[label] = other, axis
        return lines

    def activate_overlay(self, editor, label):
        channel, axis = self._overlays[label]
        editor.key_tracks.select(())
        self.axis = "XYZ"[axis]
        editor.tracks.activate(editor, pose_track(channel))

    def _current_value(self, editor):
        samples = self.preview_samples if self.preview_samples is not None else self.samples(editor)
        return float(samples[editor.frame, self.component])

    def preview(self, editor, motion):
        channel = self.channel(editor)
        self.preview_samples = self._read(motion, channel)
        evaluated = {channel: self.preview_samples}
        for label, (other, axis) in self._overlays.items():
            if other not in evaluated:
                evaluated[other] = self._read(motion, other)
            editor.key_tracks.preview_overlay(label, evaluated[other][:, axis])
        return self.preview_samples[:, self.component]

    def slopes(self, editor):
        channel = self.channel(editor)
        axis = self.component
        cache_key = channel, self.layer, axis
        if cache_key in self._slopes:
            return self._slopes[cache_key]
        keys = self.keys(editor)
        handles = {}
        if any(key.interpolation == "cubic" for key in keys.values()):
            if self.key_axis is not None:
                handles = editor.result.axis_curves[channel, axis].spline.tangents()
            else:
                handles = pose_spline([keys[frame] for frame in sorted(keys)]).tangents(axis)
        self._slopes[cache_key] = handles
        return handles

    def edit_tangent(self, editor, frame, side, slope, *, preview=False):
        if preview and slope is None:
            editor._set_key_preview(None)
            return
        key = self.keys(editor)[frame]
        editor.tracks.check_unlocked((key,))
        changes = {}
        for idx, field in enumerate(("in_slope", "out_slope")):
            if side is None or self.tangents.linked or side == idx:
                if key.axis is not None:
                    changes[field] = slope
                    continue
                values = list(getattr(key, field))
                values[self.component] = slope
                changes[field] = tuple(values)
        updated = replace(key, **changes)
        if preview:
            editor._set_key_preview(editor._prepare(editor.edits.put_keys([updated])))
            return self.preview(editor, editor.key_preview.motion)
        editor.command_doc.ui("motion.put_keys", keys=[vars(updated)])

    def apply_transform(self, editor, transform, pivot):
        selection = editor.key_tracks.selection
        items = editor._picked_keys(selection)
        frames = [frame for _, frame in selection]
        if pivot == "Playhead":
            at = editor.frame
        elif pivot == "Center":
            at = (min(frames) + max(frames)) / 2
        else:
            at = min(frames)
        base = dict(pivot_frame=at, **vars(transform))
        if self.view == "Curves" and (transform.value_scale != 1 or transform.value_offset):
            if editor.key_tracks.selection_unit() is None:
                raise ValueError("Select curves with the same unit to transform values")
            # Time has one pivot across all channels. Scale each signal around
            # its own level so unrelated joints keep their offsets.
            groups = {}
            for key in items:
                axis = self.component if key.axis is None else key.axis
                groups.setdefault((key.channel, axis), []).append(key)
            updates = []
            for (channel, axis), group in groups.items():
                values = self._samples[channel][:, axis]
                if pivot == "Center":
                    selected = values[[key.frame for key in group]]
                    value = (selected.min() + selected.max()) / 2
                else:
                    value = values[editor.frame if pivot == "Playhead" else min(key.frame for key in group)]
                if len(groups) == 1:
                    editor.command_doc.ui("motion.transform_keys", keys=[key_ref(k) for k in group],
                                          axis=axis, pivot_value=float(value), **base)
                else:
                    changed = transform_replacements(group, transform, editor.last_frame + 1, at, float(value), axis)
                    updates.extend(dict(vars(new), from_frame=old.frame) for old, new in zip(group, changed))
            if updates:
                editor.command_doc.ui("motion.remap_keys", keys=updates)
        else:
            editor.command_doc.ui("motion.transform_keys", keys=[key_ref(item) for item in items], **base)
        if editor.frame in frames:
            editor._seek(transform.frame(editor.frame, at))
        self.reveal_selection(editor, editor.key_tracks.selection)

    def reveal_selection(self, editor, selection):
        reveal = editor.frame
        if self.view == "Curves":
            bounds = editor.timeline.panel._curve_bounds()
            if bounds:
                values = self.samples(editor)[:, self.component]
                for _, frame in selection:
                    if not bounds[0] <= values[frame] <= bounds[1]:
                        reveal = frame
                        break
        editor._sync_key_tracks(reveal_frame=reveal)

    def _selection(self, editor):
        # The inspector can draw before the timeline refreshes after undo or a view change.
        if editor._track_state is None or editor._track_state[0] != self.view:
            return ()
        return editor.key_tracks.selection

    def transform_controls(self, editor):
        selection = self._selection(editor)
        if not selection or editor.key_tracks.dragging:
            return
        retime = self.view == "Curves" or all(
            name == "Pose" or (name != "Path" and editor.tracks.by_label[name][0] in ("Root", "Rotation"))
            for name, _ in selection
        )
        unit = editor.key_tracks.selection_unit()
        if self.view == "Curves":
            groups, _ = self._selection_summary(editor, selection)
            if unit is None:
                ui.hint("Mixed units    /    Time only")
            elif len(groups) > 1:
                ui.hint(f"{len(groups)} curves    /    Value pivot per curve")
        self.transform.draw(selection, lambda edit, pivot: self.apply_transform(editor, edit, pivot),
                            unit=unit, retime=retime)

    def updates(self, keys, frames, delta):
        if keys[0].axis is None:
            values = pose_values(keys, self.component, ui.KeyTransform(value_offset=delta))
            for key, value in zip(keys, values):
                yield replace(key, frame=key.frame + frames, value=value)
            return
        for key in keys:
            value = key.value + delta
            if key.channel >= 0:
                check_angle(key.axis, value)
            yield replace(key, frame=key.frame + frames, value=value)

    def change(self, editor, keys, frames, delta):
        updated = self.updates(keys, frames, delta)
        editor.command_doc.ui("motion.remap_keys", keys=[
            dict(vars(new), from_frame=old.frame) for old, new in zip(keys, updated)
        ])

    def insert(self, editor, frame):
        channel = self.channel(editor)
        if pose_track(channel) in editor.tracks.tree.locked:
            raise ValueError("Unlock this channel before inserting a key")
        editor.command_doc.ui("motion.insert_key", frame=frame, channel=channel, axis=self.key_axis)
        editor._sync_key_tracks(reveal_frame=frame)
        editor.key_tracks.select(((self.track, frame),))

    def put(self, editor, frame, value=None):
        channel = self.channel(editor)
        key = self.keys(editor).get(frame)
        if self.key_axis is not None:
            if value is None:
                value = float(self.samples(editor)[frame, self.component])
            key = replace(key, value=value) if key else AxisKey(
                frame, value, editor.interpolation, channel=channel, axis=self.component,
            )
        elif key is None:
            key = pose_key(editor.result.motion, frame, channel, editor.interpolation)
        editor.tracks.check_unlocked((key,))
        if value is not None and key.axis is None:
            absolute = ui.KeyTransform(value_scale=0, value_offset=value)
            key = replace(key, value=next(pose_values([key], self.component, absolute)))
        editor.command_doc.ui("motion.put_keys", keys=[vars(key)])
        if self.view == "Keys":
            self.view = "Channels"
        editor._sync_key_tracks(reveal_frame=frame if value is not None else None)
        label = self.track if self.view == "Curves" else editor.tracks.labels[pose_track(channel)]
        editor.key_tracks.select(((label, frame),))

    def _input(self, editor, label):
        commit, value = ui.curve_value(label, self._current_value(editor))
        if commit:
            try:
                self.put(editor, editor.frame, value)
            except ValueError as error:
                editor.status, editor.status_tone = str(error), "danger"
        return commit

    def select_view(self, editor):
        previous = self.view
        self.view = ui.choice("timeline", _VIEWS, self.view, tools=_VIEWS)
        if self.view != previous:
            self.pinned = None
            if self.view == "Curves":
                self.activate(editor, self.track)
            else:
                self.track = "Root" if editor.mode == "Root" else "Rotation"

    def toolbar(self, editor, *, inline, compact=False):
        graph = editor.key_tracks.graph
        active = editor.tracks.active(editor)
        condition = self.view == "Channels" and active[0] in ("Target", "Contact")
        if self.view == "Curves":
            if inline:
                ui.same_line_if_fits("Rotation")
            self._choose_source(editor, "source")
            ui.same_line_if_fits("X")
            axis = ui.choice("component", "XYZ", self.axis)
            if axis != self.axis:
                self.axis = axis
                editor.key_tracks.select(())
            ui.same_line_if_fits("Pin curve", checkbox=True)
            changed, pin = imgui.checkbox("Pin curve", self.pinned is not None)
            if changed:
                self.pinned = self.channel(editor) if pin else None
                if not pin:
                    editor.key_tracks.select(())
                    self.activate(editor, "Root" if editor.mode == "Root" else "Rotation")
            ui.toolbar_divider()
            if graph.maximized and graph.channels:
                detail = self.unit
            else:
                name = editor.names[max(0, self.channel(editor))].rsplit(":", 1)[-1]
                detail = f"{name}  /  {self.axis} ({self.unit})"
        elif condition:
            detail = editor.tracks.labels[active]
        else:
            detail = self.label(editor) if self.view == "Channels" else "All pose keys"
        if not compact and (self.view != "Keys" or not imgui._editor_brand()):
            if inline or self.view == "Curves":
                ui.same_line_if_fits(detail)
            ui.hint(detail, align=True)
        locked = active in editor.tracks.tree.locked
        imgui.begin_disabled(editor.command_doc.preview or editor.timeline.player.playing or locked)
        try:
            if self.view == "Curves":
                width = imgui.calc_text_size("-000.00000")[0]
                ui.same_line_if_fits("", width)
                imgui.set_next_item_width(width)
                self._input(editor, "##curve_value")
                ui.toolbar_divider()
            if self.view == "Keys":
                if inline:
                    ui.same_line_if_fits("Key pose", ui.row_height())
                if ui.button("Key pose", "primary", symbol=ui.MotionIcon.add_key,
                             tooltip="Key all joint rotations and root position"):
                    editor._key_pose(editor.frame)
            elif condition:
                pin = active[0] == "Contact"
                action = "Pin range" if pin else "Add target"
                ui.same_line_if_fits(action)
                in_range = editor.range_start <= editor.frame <= editor.range_end
                imgui.begin_disabled(not in_range or editor._current_target() is not None)
                add = ui.button(f"{action}##channel", "primary", tooltip=detail)
                imgui.end_disabled()
                if add:
                    editor._put_target(editor._new_target(editor._control_path()[editor.frame], pin))
            else:
                action = "Set Key" if self.key_axis is not None else (
                    "Key root" if self.track == "Root" else "Key rotation"
                )
                ui.same_line_if_fits(action)
                keyed = editor.frame in self.keys(editor)
                imgui.begin_disabled(keyed)
                hint = ("Key this axis at its current value" if self.key_axis is not None
                        else "Key the complete rotation or root position")
                add = ui.button(action, "primary", tooltip=hint)
                imgui.end_disabled()
                if add:
                    self.put(editor, editor.frame)
                if self.key_axis is not None:
                    ui.same_line_if_fits("Insert Key")
                    conflict = insert_conflict(editor.result, editor.frame, self.channel(editor))
                    imgui.begin_disabled(keyed or conflict is not None)
                    insert = ui.button("Insert Key", tooltip=conflict or "Split this curve without changing its shape")
                    imgui.end_disabled()
                    if insert:
                        self.insert(editor, editor.frame)
        finally:
            imgui.end_disabled()

    def inspector(self, editor):
        selection = self._selection(editor)
        if self.view == "Curves" and selection and (
            len(selection) > 1 or next(iter(selection))[0] != self.track
        ):
            self._selection_inspector(editor, selection)
            return
        full = editor.key_tracks.graph.maximized
        brand = imgui._editor_brand()
        toolbar_visible = self.view == "Curves" and editor.app._panel_layout.is_panel_open("Timeline")
        if not full and not toolbar_visible:
            ui.section("Pinned curve" if self.pinned is not None else "Keyframe")
            if brand:
                frame_label = f"Frame {editor.frame}"
                ui.align_end((frame_label,))
                ui.hint(frame_label)
            self._choose_source(editor, "property")
        elif not full and self.pinned is not None:
            ui.section(f"Pinned curve   /   {self.label(editor)}")
        frame = editor.frame
        channel = self.channel(editor)
        if editor.key_preview is not None:
            ui.property_row("State", "Preview")
            if self.preview_samples is not None:
                ui.hint(f"{self.label(editor)} > {self.axis}   /   {self._current_value(editor):.4f} {self.unit}")
            return
        # The pose and the individual axes can both have keys at this frame.
        items = editor.tracks.by_frame.get(frame, ())
        axes = "".join(name for idx, name in enumerate("XYZ") if (channel, idx) in items)
        keyed = (channel, None) in items
        if brand:
            imgui._key_summary(keyed, axes)
        else:
            ui.property_row("Pose key", "Keyed" if keyed else "None")
            ui.property_row("Axis keys", axes or "None")
        if pose_track(channel) in editor.tracks.tree.locked:
            ui.hint("Locked in the channel browser")
            return
        key = self.keys(editor).get(frame)
        if self.view == "Curves":
            if self.layer == "Pose":
                curve = editor.result.axis_curves.get((channel, self.component))
                if curve and curve.covers(frame):
                    ui.hint("Axis keys override this component here.")
            if not full:
                ui.field_label(f"{self.axis} ({self.unit})")
                imgui.set_next_item_width(-1)
                if self._input(editor, "##channel"):
                    return
            if not key:
                return
        else:
            label = "Key root" if channel == -1 else "Key rotation"
            actions = ("Show curve",) if key else ("Show curve", label)
            row = ui.ButtonRow(actions)
            show = row.button("Show curve", "primary" if axes else "neutral", symbol=ui.MotionIcon.curve)
            add = not key and row.button(label, "neutral" if axes else "primary", symbol=ui.MotionIcon.add_key)
            if show:
                self.view = "Curves"
                self.layer = "Pose" if key else "Axis"
                if axes and not key and self.axis not in axes:
                    self.axis = axes[0]
                self.activate(editor, self.track)
                editor.app._panel_layout.set_panel_open("Timeline", True)
                return
            if not key:
                if add:
                    self.put(editor, frame)
                return
        ui.section(f"{self.axis} interpolation" if self.key_axis is not None else "Pose interpolation")
        mode = ui.choice("interpolation", INTERPOLATIONS, key.interpolation, stretch=True)
        if mode != key.interpolation:
            editor.command_doc.ui("motion.put_keys", keys=[vars(replace(key, interpolation=mode))])
            return
        if self.view == "Curves" and frame in self.slopes(editor):
            self.tangents.draw(self.slopes(editor)[frame], self.unit,
                               lambda side, slope: self.edit_tangent(editor, frame, side, slope))
        remove = f"Remove {self.axis} key" if self.key_axis is not None else "Remove pose key"
        if ui.button(remove, "quiet", wide=True, tooltip="Remove only this channel at this frame"):
            editor.command_doc.ui("motion.remove_keys", keys=[key_ref(key)])

    def _selection_summary(self, editor, selection):
        # Selection is immutable. A new evaluation also invalidates interpolation modes.
        if selection is self._summary_selection:
            return self._summary
        groups = {}
        modes = set()
        for label, frame in selection:
            if label in groups:
                count, first, last = groups[label]
                groups[label] = count + 1, min(first, frame), max(last, frame)
            else:
                groups[label] = 1, frame, frame
            modes.add(self.keys(editor, label)[frame].interpolation)
        self._summary = sorted(groups.items()), modes
        self._summary_selection = selection
        return self._summary

    def _selection_inspector(self, editor, selection):
        ui.section("Selected keys")
        groups, modes = self._selection_summary(editor, selection)
        for label, (count, first, last) in groups:
            name = self.axis if label == self.track else label
            times = str(first) if count == 1 else f"{first} - {last}"
            ui.property_row(name, f"{count}   /   f {times}")
        ui.hint("Interpolation for selected keys")
        current = next(iter(modes)) if len(modes) == 1 else ""
        mode = ui.choice("interpolation", INTERPOLATIONS, current, stretch=True)
        if mode != current:
            editor.command_doc.ui("motion.put_keys", keys=[
                vars(replace(key, interpolation=mode)) for key in editor._picked_keys(selection)
            ])
            return
        if self.key_axis is not None and "cubic" in modes:
            ui.hint("Tangents for selected axes")
            for name, slope in (("Auto", None), ("Flat", 0.0)):
                if name == "Flat":
                    ui.same_line_if_fits(name)
                if ui.button(name):
                    editor.command_doc.ui("motion.put_keys", keys=[
                        vars(replace(key, in_slope=slope, out_slope=slope))
                        for key in editor._picked_keys(selection)
                    ])
                    return
        if ui.button("Remove selected", "danger"):
            editor._remove_keys(selection)
