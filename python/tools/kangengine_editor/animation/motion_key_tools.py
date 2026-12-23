"""Adapt timeline key tools to sparse FK, trajectory and contact conditions."""

from dataclasses import replace

from kangengine.animation import CoordinateSystem
from kangengine.animation._editing.motion_document import AxisKey, Target
from kangengine.animation.mirror import _joint_partners, _reflection_signs

from .. import ui
from .motion_tracks import marker, track_of


def _track(key):
    return ("target", key.joint) if isinstance(key, Target) else (key.channel, key.axis)


def _duration(key):
    return key.end - key.start if isinstance(key, Target) and key.pinned else 1


def _place(key, frame, reverse):
    if isinstance(key, Target) and key.pinned:
        offset = key.end - 1 - key.frame if reverse else key.frame - key.start
        return replace(key, start=frame, end=frame + _duration(key), frame=frame + offset)
    # Free trajectory keys stay in their original solve window, like a drag.
    return replace(key, frame=frame)


def _signed(values, signs):
    if values is not None:
        return tuple(None if value is None else value * s for value, s in zip(values, signs))


def _reflect(key, partner):
    xyz, wxyz = _reflection_signs(CoordinateSystem.Y_UP_Z_FORWARD)
    if isinstance(key, Target):
        return replace(key, joint=partner(key.joint), position=_signed(key.position, xyz),
                       offset=_signed(key.offset, xyz), bend_direction=_signed(key.bend_direction, xyz),
                       rotation_wxyz=_signed(key.rotation_wxyz, wxyz))
    root = key.channel == -1
    channel = -1 if root else partner(key.channel)
    signs = xyz if root else wxyz[1:]
    if isinstance(key, AxisKey):
        sign = signs[key.axis]
        return replace(key, channel=channel, value=sign * key.value,
                       in_slope=None if key.in_slope is None else sign * key.in_slope,
                       out_slope=None if key.out_slope is None else sign * key.out_slope)
    return replace(key, channel=channel, value=_signed(key.value, xyz if root else wxyz),
                   in_slope=_signed(key.in_slope, signs), out_slope=_signed(key.out_slope, signs))


def motion_key_tools(editor):
    pairs = list(_joint_partners(editor.names))

    def partner(joint):
        other = pairs[joint]
        if other is None or pairs[other] != joint:
            raise ValueError(f"No matching joint for {editor.names[joint]}")
        return other

    def read(selection):
        return {(_track(k), marker(k)): k for k in editor._picked_keys(sorted(selection))}

    def flip(track, key):
        other = _reflect(key, partner)
        return _track(other), other

    def commit(action, before, after, overwrite):
        editor.tracks.check_unlocked(after.values())
        keys, targets = [], []
        original = iter(before.values())
        for key in after.values():
            values = vars(key)
            if before:
                values = dict(values, from_frame=next(original).frame)
            (targets if isinstance(key, Target) else keys).append(values)
        if before:
            editor.command_doc.ui("motion.remap_keys", keys=keys, targets=targets)
        else:
            editor.command_doc.ui("motion.paste_keys", keys=keys, targets=targets, overwrite=overwrite)
        return _show_keys(editor, after, follow=action in ("flip", "paste"))

    return ui.KeyTools(read, commit, flip=flip, duration=_duration, place=_place)


def _show_keys(editor, after, *, follow):
    channels = editor.channels
    items = after.values()
    editor._track_frames = editor.selected_frames = frozenset()
    if follow:
        # Follow the destination even when the opposite hand was hidden.
        first = next(iter(items))
        if isinstance(first, Target) and channels.view == "Curves":
            channels.view = "Channels"
        if channels.view == "Curves":
            channels.layer = "Pose" if first.axis is None else "Axis"
            if first.axis is not None:
                channels.axis = "XYZ"[first.axis]
            if channels.channel(editor) != first.channel:
                editor.tracks.activate(editor, track_of(first))
        elif channels.view == "Channels" or isinstance(first, Target):
            editor.tracks.activate(editor, track_of(first))
    channels.reveal_selection(editor, after)
    if channels.view == "Curves":
        labels = {channels.component_id(editor, name): name
                  for name in (channels.track, *channels._overlays)}
        return [(labels.get(track), frame) for track, frame in after]
    if channels.view == "Channels":
        return [(editor.tracks.labels[track_of(k)], marker(k)) for k in items]
    return [("Path" if isinstance(k, Target) else "Pose", marker(k)) for k in items
            if not isinstance(k, Target) or k.joint == editor.rotation_joint]
