"""Document-local key clipboard and time operations for timeline tools."""

from dataclasses import replace
import sys

from kangengine import imgui


def _place(key, frame, reverse):
    return replace(key, frame=frame)


def _negative(value):
    if isinstance(value, tuple):
        return tuple(_negative(v) for v in value)
    return None if value is None else -value


def _reverse_segments(keys):
    # Interpolation belongs to the segment's left endpoint. Keep the mode
    # leading out of the selected range at its chronological end.
    groups = {}
    for (track, frame), key in keys.items():
        if hasattr(key, "interpolation"):
            groups.setdefault(track, []).append(frame)
    result = dict(keys)
    for track, frames in groups.items():
        frames.sort()
        for index, frame in enumerate(frames):
            key = keys[track, frame]
            result[track, frame] = replace(
                key, interpolation=keys[track, frames[index - 1]].interpolation,
                in_slope=_negative(key.out_slope), out_slope=_negative(key.in_slope),
            )
    return result


class KeyTools:
    """Edit frozen key records identified by (stable channel, marker frame).

    read(selection) returns a mapping from identities to authored keys.
    commit(action, before, after, overwrite) installs one atomic edit and
    returns the visible selection. An empty before inserts new keys.
    Optional flip(channel, key) returns the opposite channel and reflected key.
    For intervals, provide duration(key) and place(key, first, reverse).
    """

    def __init__(self, read, commit, *, flip=None, duration=None, place=_place):
        self.read = read
        self.commit = commit
        self.flip = flip
        self.duration = duration
        self.place = place
        self.clipboard = {}
        self.overwrite = False
        self.grid = 5
        self.snap_drag = False

    def snap(self, frame):
        return ((frame + self.grid // 2) // self.grid) * self.grid

    def apply(self, action, selection, frame, frame_count):
        paste = action in ("paste", "flip")
        keys = self.clipboard if paste else self.read(selection)
        if not keys:
            raise ValueError("Copy keys first" if paste else "Select keys first")
        if action == "copy":
            self.clipboard = dict(keys)
            return selection
        first = min(at for _, at in keys)
        last = max(at + (self.duration(key) - 1 if self.duration else 0)
                   for (_, at), key in keys.items())
        insert = paste or action == "duplicate"
        reverse = action == "mirror"
        before = {} if insert else keys
        if reverse:
            keys = _reverse_segments(keys)
        if action == "duplicate":
            frame = last + 1

        result = {}
        for (track, at), key in keys.items():
            if action == "flip":
                track, key = self.flip(track, key)
            width = self.duration(key) if self.duration else 1
            if reverse:
                dest = first + last - at - width + 1
            elif action == "snap":
                dest = self.snap(at)
            elif insert or action == "align":
                dest = frame + at - first
            elif action == "invert":
                if not hasattr(key, "interpolation") or isinstance(key.value, tuple):
                    raise ValueError("Select scalar axis keys to mirror values")
                dest = at
                key = replace(key, value=-key.value, in_slope=_negative(key.in_slope),
                              out_slope=_negative(key.out_slope))
            else:
                raise ValueError("Unknown key action")
            if dest < 0 or dest + width > frame_count:
                raise ValueError(f"Keys must fit within frames 0 to {frame_count - 1}")
            if (track, dest) in result:
                raise ValueError(f"Keys would merge at frame {dest}. Reduce grid spacing.")
            result[track, dest] = self.place(key, dest, reverse)

        return self.commit(action, before, result, paste and self.overwrite)

    def menu(self, selection, frame):
        mod = "Cmd" if sys.platform == "darwin" else "Ctrl"
        selected = bool(selection)
        count = len(self.clipboard)
        if imgui._menu_item("Copy", selected, f"{mod}+C"):
            return "copy"
        if imgui._menu_item(f"Paste at {frame}  ({count})", bool(count), f"{mod}+V"):
            return "paste"
        if self.flip and imgui._menu_item("Paste mirrored L/R", bool(count), f"{mod}+Shift+V"):
            return "flip"
        if imgui._menu_item("Duplicate after selection", selected, f"{mod}+D"):
            return "duplicate"
        _, self.overwrite = imgui.checkbox("Overwrite on paste", self.overwrite)
        imgui.separator()
        if imgui._menu_item("Mirror time", selected, f"{mod}+M"):
            return "mirror"
        if imgui._menu_item("Mirror values around zero", selected):
            return "invert"
        if imgui._menu_item(f"Move start to {frame}", selected):
            return "align"
        if imgui._menu_item("Snap to grid", selected, f"{mod}+G"):
            return "snap"
        imgui.set_next_item_width(imgui.calc_text_size("000000")[0])
        self.grid = max(1, imgui._input_int("Grid (frames)", self.grid))
        imgui.same_line()
        _, self.snap_drag = imgui.checkbox("Snap drag", self.snap_drag)
        imgui.separator()
        if imgui._menu_item("Select all visible", True, f"{mod}+A"):
            return "all"
        if imgui._menu_item("Deselect", selected, f"{mod}+Shift+A"):
            return "clear"
