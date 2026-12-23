"""Index authored conditions separately from evaluated animation samples."""

from collections import Counter, defaultdict

from kangengine import imgui
from kangengine.animation._editing.motion_document import Target

from .. import ui


def pose_track(channel):
    return ("Root", 0) if channel == -1 else ("Rotation", channel)


def track_of(item):
    if not isinstance(item, Target):
        return pose_track(item.channel)
    return ("Contact" if item.pinned else "Target", item.joint)


def marker(item):
    return item.marker_frame if isinstance(item, Target) else item.frame


class MotionTracks:
    def __init__(self, names, parents):
        short = [name.rsplit(":", 1)[-1] for name in names]
        counts = Counter(short)
        self.names = [name if counts[name] == 1 else f"{name} [{idx}]" for idx, name in enumerate(short)]
        paths = {}
        joints = []
        for idx, (name, parent) in enumerate(zip(self.names, parents)):
            path = (*joints[parent], name) if parent >= 0 else (name,)
            joints.append(path)
            paths["Rotation", idx] = (*path, "Local Rotation")
            if idx == 0:
                paths["Root", 0] = (*path, "Root Position")
            paths["Target", idx] = (*path, "IK Target")
            paths["Contact", idx] = (*path, "Contact")
        self.tree = ui.ChannelTree(paths)
        self.labels = {key: f"{self.names[key[1]]} / {key[0]}" for key in paths}
        self.by_label = {name: key for key, name in self.labels.items()}
        self.summaries = {}
        self.active_constraint = "Target"

    def index(self, edits):
        # Only explicit keys and targets are editable. Interpolated samples stay free.
        keys = defaultdict(dict)
        self.components = defaultdict(dict)
        self.by_frame = defaultdict(dict)
        for item in edits.keys:
            # One Channels marker can represent a pose and several independent axes.
            keys[track_of(item)].setdefault(item.frame, []).append(item)
            self.components[item.channel, item.axis][item.frame] = item
            self.by_frame[item.frame][item.channel, item.axis] = item
        for item in edits.targets:
            keys[track_of(item)][marker(item)] = [item]
        self.keys = dict(keys)
        self.counts = {key: len(values) for key, values in keys.items()}

    def active(self, editor):
        if editor.channels.view != "Curves" and editor.mode == "IK":
            return self.active_constraint, editor.joint_idx
        return pose_track(editor.channels.channel(editor))

    def focused(self, editor):
        joint = editor.rotation_joint
        focus = (("Rotation", joint), ("Root", 0), ("Target", joint), ("Contact", joint))
        pinned = editor.channels.pinned
        if pinned is not None and pinned >= 0 and pinned != joint:
            return (pose_track(pinned), *focus)
        return focus

    def draw(self, editor):
        curves = editor.channels.view == "Curves"
        ui.section("Curve display" if curves else "Channel browser")
        if curves:
            editor.channels.display_options(editor)
        full = editor.key_tracks.graph.maximized
        selected = self.tree.draw(
            "channels", self.active(editor), self.focused(editor), self.counts,
            height=0 if full else imgui.calc_text_size("M")[1] * 13,
        )
        if selected is not None:
            self.activate(editor, selected)

    def activate(self, editor, key, *, keep_selection=False):
        kind, joint = key
        editor.channels.pinned = None
        if kind in ("Target", "Contact"):
            self.active_constraint = kind
            editor._select_joint(joint, "IK", keep_selection=keep_selection)
        else:
            editor._select_joint(joint, "Root" if kind == "Root" else "FK", keep_selection=keep_selection)

    def rows(self, keys):
        folded = self.tree.folded_groups()
        self.summaries.clear()
        grouped = defaultdict(set)
        rows = {}
        for key in keys:
            values = self.keys.get(key, {})
            if key in folded:
                path = folded[key]
                label = f"+ {path[-1]}"
                self.summaries[label] = path
                rows.setdefault(label, [])
                grouped[label].update(values)
                continue
            rows[self.labels[key]] = [
                (start, items[0].end - 1 if key[0] == "Contact" else start)
                for start, items in values.items()
            ]
        for label, frames in grouped.items():
            rows[label] = [(frame, frame) for frame in sorted(frames)]
        return rows

    def check_unlocked(self, items):
        if self.tree.locked:
            for item in items:
                key = track_of(item)
                if key in self.tree.locked:
                    raise ValueError(f"Unlock {self.labels[key]} in Motion Tools first")
