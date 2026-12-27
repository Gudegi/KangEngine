"""Shared selection and gestures for the editor's native timeline."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from collections.abc import Sequence

from kangengine import imgui


@dataclass(frozen=True)
class CurveOverlay:
    """A sampled comparison curve. References use the active scale when units match."""

    samples: Sequence[float]
    frames: Sequence[int] = ()
    unit: str = ""
    axis: int = -1
    min_span: float = 1.0
    reference: bool = False
    editable: bool = False


class GraphEditor:
    """Expand a timeline without changing the workspace's dock layout."""

    # Reserve nearly two thirds of a maximized graph for the curves and transport.
    _CHANNEL_FRACTION = 0.17
    _INSPECTOR_FRACTION = 0.18
    _CHANNEL_MAX_EM = 20
    _INSPECTOR_MAX_EM = 22

    def __init__(self, tracks):
        self.tracks = tracks
        self.maximized = False
        self.channels = True
        self.inspector = True

    def button(self):
        from . import ui

        if not self.maximized and ui.button("Maximize", tooltip="Open Graph Editor with channels and properties"):
            self.maximized = True

    @staticmethod
    def _column(name, width, draw):
        visible = imgui.begin_child(name, width=width, border=True)
        try:
            if visible:
                draw()
        finally:
            imgui.end_child()

    def draw(self, plot, *, channels=None, inspector=None):
        from . import ui

        if not self.maximized:
            plot()
            return
        visible = imgui._begin_graph_editor()
        try:
            if not visible:
                return
            ui.heading("Graph Editor")
            ui.toolbar_divider()
            if self.tracks.tools:
                self.tracks.quick_actions()
            panels = ("Channels",) if channels else ()
            if inspector:
                panels += ("Inspector",)
            ui.align_end((*panels, "Restore"))
            if channels:
                if ui.button("Channels", "selected" if self.channels else "neutral"):
                    self.channels = not self.channels
                imgui.same_line()
            if inspector:
                if ui.button("Inspector", "selected" if self.inspector else "neutral"):
                    self.inspector = not self.inspector
                imgui.same_line()
            if ui.button("Restore", tooltip="Return to the workspace (Esc)"):
                self.maximized = False
            imgui.separator()

            width = imgui.content_region_avail()[0]
            em = imgui.calc_text_size("M")[1]
            left = right = 0
            if self.channels and channels:
                left = min(width * self._CHANNEL_FRACTION, self._CHANNEL_MAX_EM * em)
            if self.inspector and inspector:
                right = min(width * self._INSPECTOR_FRACTION, self._INSPECTOR_MAX_EM * em)
            if left:
                self._column("Graph channels", left, channels)
                imgui.same_line()
            self._column("Graph plot", -right - em if right else 0, plot)
            if right:
                imgui.same_line()
                self._column("Graph properties", 0, inspector)
        finally:
            imgui._end_graph_editor()


class TimelineTracks:
    """Display inclusive intervals. A marker is identified by (track label, start frame)."""

    def __init__(self, panel):
        self.panel = panel
        self.graph = GraphEditor(self)
        self.tools = None
        self._tool_error = ""
        self._series = {}
        self._unit_selection = None
        self.selection = frozenset()
        self._markers = {}
        self._curve = None
        self._curve_id = None
        self._preview_move = None
        self._box = None
        self._frames = []
        self._drag = None
        self.was_dragging = False
        self._handle = None
        self._context = None
        self._menu = None
        self._remove = None
        self._range = None
        self._activate = None
        self._legend = ()
        self._locked = frozenset()

    @property
    def has_keys(self):
        return bool(self._frames)

    @property
    def dragging(self):
        return self._drag is not None or self._box is not None or self._handle is not None

    def set_tracks(self, rows, *, move=None, validate=None, preview=None, remove=None, menu=None,
                   activate=None, locked=()):
        """Install labeled rows when the document changes.

        Pass {label: [(first, last), ...]} with unique starts per row.
        validate(selection, delta) raises ValueError for a rejected destination.
        preview(selection, delta) displays a temporary move. Zero restores the document.
        move(selection, delta) commits once on release. remove(selection)
        handles Delete while the timeline has focus. menu(label, frame, selection)
        draws context actions for the clicked markers or an empty selection.
        activate(label) handles legend clicks. Locked labels are navigable but not editable.
        """
        self.cancel()
        self._move, self._validate, self._menu = move, validate, menu
        self._remove = remove
        self._context = None
        self._markers.clear()
        self._series.clear()
        self._curve = None
        self._curve_id = None
        self._preview_move = preview
        self._activate = activate
        self._legend = tuple(rows)
        self._locked = frozenset(locked)
        tracks = []
        for row, (label, intervals) in enumerate(rows.items()):
            values = list(intervals)
            tracks.append((label, None, values))
            for index, (start, _) in enumerate(values):
                self._markers[label, start] = (row, index)
        self._frames = sorted({start for _, start in self._markers})
        self.panel._set_key_tracks(tracks, self._locked)
        self.select(self.selection)

    def set_curve(self, label, samples, frames, *, unit="", axis=-1, min_span=1.0,
                  move=None, validate=None, remove=None, menu=None, preview=None,
                  view_id=None, reveal_frame=None, overlays=None, normalized=False, activate=None,
                  locked=False, tangents=None, tangent=None, preview_tangent=None, linked=False):
        """Plot one evaluated scalar per frame and mark only the authored frames.

        A curve passes (selection, frame_delta, value_delta) to move and validate.
        preview receives the same arguments and returns evaluated samples.
        Zero offsets restore the committed state on cancellation or conflict.
        Change view_id when switching between sources with the same label.
        Pass reveal_frame after numeric entry to bring an offscreen value into view.
        overlays maps unique legend labels to CurveOverlay objects. Clicking an
        non-reference overlay calls activate(label). Editable overlays share selection,
        move and delete callbacks. Selections with different units only move in time.
        tangents maps key frames to (incoming, outgoing) slopes per frame.
        A missing side has no handle. tangent(frame, side, slope) commits on release.
        preview_tangent returns updated samples and receives None on cancellation.
        Axis 0/1/2 uses the theme's X/Y/Z color. Use -1 for a scalar.
        """
        overlays = overlays or {}
        curve_id = label, unit, axis, view_id, tuple(overlays), normalized
        bounds = self.panel._curve_bounds() if self._curve_id == curve_id else None
        if bounds and reveal_frame is not None and not bounds[0] <= samples[reveal_frame] <= bounds[1]:
            bounds = None
        frames = sorted(frames)
        rows = {label: [(frame, frame) for frame in frames]}
        lines = []
        for name, line in overlays.items():
            if name == label:
                raise ValueError("Choose distinct active and overlay labels")
            editable = line.editable and not line.reference
            rows[name] = [(at, at) for at in sorted(line.frames)] if editable else []
            lines.append((name, line.samples, line.unit, line.axis, line.min_span,
                          line.reference, () if editable else line.frames))
        self.set_tracks(rows, move=move, validate=validate, preview=preview, remove=remove,
                        menu=menu, activate=activate, locked=(label,) if locked else ())
        self._legend = tuple(overlays)
        for idx, (name, line) in enumerate(overlays.items()):
            self._series[name] = line.samples, line.unit, idx
        self._series[label] = samples, unit, -1
        self._tangent = tangent
        self._preview_tangent = preview_tangent
        handles = [tangents.get(frame, (None, None)) for frame in frames] if tangents and tangent else []
        self.panel._set_curve(samples, unit, axis, min_span, bounds, lines, normalized, handles, linked)
        self._curve_id = curve_id
        self._curve = samples, unit

    def preview_overlay(self, label, samples):
        """Refresh a dependent overlay from a curve preview callback."""
        self.panel._set_curve_preview(samples, self._series[label][2])

    def set_edit_range(self, first, last):
        if self._range != (first, last):
            self.panel._set_edit_range((first, last))
            self._range = first, last

    def frame_range(self, first, last):
        """Fit an inclusive frame range without changing selection or playback."""
        self.panel._frame_range(first, last)

    def select(self, keys):
        self.selection = frozenset(key for key in keys if key in self._markers and key[0] not in self._locked)
        self.panel._set_key_selection([self._markers[key] for key in self.selection])

    def selection_unit(self):
        """Return None for time-only edits or mixed units."""
        if not self._curve or not self.selection:
            return None
        if self._unit_selection is not self.selection:
            units = {self._series[label][1] for label, _ in self.selection}
            self._unit = next(iter(units)) if len(units) == 1 else None
            self._unit_selection = self.selection
        return self._unit

    def jump(self, *, forward):
        """Seek the next or previous marker, wrapping at the clip ends."""
        if self._frames:
            frame = self.panel.current_frame()
            index = (
                bisect_right(self._frames, frame) if forward
                else bisect_left(self._frames, frame) - 1
            )
            self.panel.set_current_frame(self._frames[index % len(self._frames)])

    def frames_on(self, label):
        return [frame for track, frame in self._markers if track == label]

    def select_curves(self, labels=None):
        """Select all visible editable keys, optionally limited to the named curves."""
        self.select(key for key in self._markers if labels is None or key[0] in labels)

    def cancel(self):
        if self._handle is not None:
            self._finish_tangent(False)
            return
        if self._box is not None:
            previous, selection, _ = self._box
            self._box = None
            self.select(selection)
            self.panel.set_current_frame(previous)
            return
        if self._drag is None:
            return
        _, previous, selection = self._drag
        self._drag = None
        self._clear_preview()
        self.select(selection)
        self.panel.set_current_frame(previous)

    def _offset(self):
        return (self._delta, self._value_delta) if self._curve else (self._delta,)

    def _clear_preview(self):
        if self._preview_move:
            offset = (0, 0.0) if self._curve else (0,)
            self._preview_move(self.selection, *offset)
        self.panel._set_key_preview(0, False, 0.0, "")

    def _preview(self, frame, value_delta):
        anchor, _, _ = self._drag
        if self.tools and self.tools.snap_drag and frame != anchor:
            # A pin can be grabbed in the middle. Snap its start, keeping the grab offset.
            offset = anchor - self._drag_start
            frame = self.tools.snap(frame - offset) + offset
            self.panel.set_current_frame(frame)
        if self._curve and self._time_only:
            value_delta = 0.0
        delta = frame - anchor
        if delta == self._delta and value_delta == self._value_delta:
            return
        self._single_click = None
        self._delta, self._value_delta, self._error = delta, value_delta, ""
        if not delta and not value_delta:
            self._clear_preview()
            return

        try:
            if self._validate:
                self._validate(self.selection, *self._offset())
            if self._preview_move:
                samples = self._preview_move(self.selection, *self._offset())
                if self._curve:
                    self.panel._set_curve_preview(samples, -1)
        except ValueError as error:
            self._error = str(error)
            self._clear_preview()

        count = len(self.selection)
        title = f"{count} key{'s' if count > 1 else ''}    {anchor} -> {frame} ({delta:+d})"
        if self._curve:
            samples, unit, _ = self._series[self._drag_label]
            title += ("    /    Mixed units: time only" if self._time_only else
                      f"    /    {self._drag_label}    {samples[anchor] + value_delta:.3f} {unit} ({value_delta:+.3f})")
        detail = self._error or "Release to apply    /    Esc to cancel"
        self.panel._set_key_preview(delta, bool(self._error), value_delta, f"{title}    /    {detail}")

    def _release(self):
        if self._error:
            self.cancel()
            return
        drag, self._drag = self._drag, None
        if not self._delta and not self._value_delta:
            if self._single_click:
                self.select((self._single_click,))
            return
        self.panel._set_key_preview(0, False, 0.0, "")
        # The install callback may immediately replace the tracks.
        selection = self.selection
        self.selection = frozenset((track, start + self._delta) for track, start in selection)
        try:
            self._move(selection, *self._offset())
        except Exception:
            self._drag = drag
            self.cancel()
            raise

    def _finish_tangent(self, commit):
        frame, side, original, slope = self._handle
        self._handle = None
        self.panel._set_key_preview(0, False, 0.0, "")
        if commit and slope != original:
            try:
                self._tangent(frame, side, slope)
                return
            except Exception:
                if self._preview_tangent:
                    self._preview_tangent(frame, side, None)
                raise
        if self._preview_tangent:
            self._preview_tangent(frame, side, None)

    def _drag_tangent(self, frame, side, slope, pressed, released):
        if pressed:
            self.panel.set_playing(False)
            self._handle = frame, side, slope, slope
        if self._handle is None:
            return
        start, edge, original, last = self._handle
        if released or (start, edge) != (frame, side):
            self._finish_tangent(released)
            return
        if slope == last:
            return
        self._handle = start, edge, original, slope
        label = "Out" if side else "In"
        status = f"{label}   {slope:.4f} {self._curve[1]}/frame    /    Release to apply    /    Esc to cancel"
        self.panel._set_key_preview(0, False, 0.0, status)
        if self._preview_tangent:
            try:
                samples = self._preview_tangent(start, edge, slope)
                self.panel._set_curve_preview(samples, -1)
            except ValueError:
                self.cancel()
                raise

    def edit(self, action, *, selection=None, frame=None):
        """Run the same key operation as the focused keyboard shortcut."""
        if self.dragging:
            return
        if action == "all":
            self.select_curves()
        elif action == "clear":
            self.select(())
        elif self.tools and (action != "flip" or self.tools.flip):
            result = self.tools.apply(
                action, self.selection if selection is None else selection,
                self.panel.current_frame() if frame is None else frame, self.panel._frame_spec()[0],
            )
            self.select(result)
            if action in ("paste", "duplicate", "flip", "align") and self.selection:
                self.panel.set_current_frame(min(at for _, at in self.selection))

    def _dispatch(self, action, **kwargs):
        self._tool_error = ""
        try:
            self.edit(action, **kwargs)
        except ValueError as error:
            self._tool_error = str(error)

    def quick_actions(self, *, compact=False):
        from . import ui

        tools = self.tools
        selected = bool(self.selection)
        copied = bool(tools.clipboard)
        for action, label, enabled, hint in (
            ("copy", "Copy", selected, "Copy selected keys and tangents"),
            ("paste", "Paste", copied, "Paste at the playhead on the original channels"),
            ("duplicate", "Duplicate", selected, "Place a copy after the last selected frame"),
            ("flip", "Paste L/R", copied, "Reflect across X = 0 and swap left and right"),
            ("mirror", "Mirror time", selected, "Reverse keys around the selection midpoint"),
            ("snap", f"Snap {tools.grid}f", selected, "Snap each key to the nearest grid frame"),
        ):
            if compact and action in ("flip", "mirror"):
                continue
            if action == "flip" and not tools.flip:
                continue
            if action == "snap" and not compact:
                ui.toolbar_divider()
            ui.same_line_if_fits(ui.icons.get(action, label))
            imgui.begin_disabled(self.dragging or not enabled)
            if action in ui.icons:
                clicked = ui.icon_button(label, action, tooltip=f"{label}    /    {hint}")
            else:
                clicked = ui.button(label, tooltip=hint)
            imgui.end_disabled()
            if clicked:
                self._dispatch(action)
            if action == "duplicate":
                ui.toolbar_divider()
        self.snap_toggle()

    def snap_toggle(self):
        from . import ui

        ui.same_line_if_fits("Snap drag", checkbox=True)
        _, self.tools.snap_drag = imgui.checkbox("Snap drag", self.tools.snap_drag)

    def edit_label(self):
        tools = self.tools
        label = "Edit keys"
        if tools.snap_drag and not self.graph.maximized:
            label += f"  /  {tools.grid}f"
        if tools.overwrite:
            label += "  /  Overwrite"
        return label

    def edit_button(self, *, inline=False):
        from . import ui

        tools = self.tools
        if not tools:
            return
        label = self.edit_label()
        if inline:
            ui.same_line_if_fits(label)
        # Keep the neighboring navigation and history icons stationary after copying.
        hint = "Clipboard, mirror, snapping and shortcuts"
        if tools.clipboard:
            hint += f"    /    Copied keys  {len(tools.clipboard)}"
        clicked = ui.button(label + "###key_tools", "warning" if tools.overwrite else "neutral", tooltip=hint)
        if clicked:
            self.panel.set_playing(False)
        if imgui._begin_key_menu(clicked, "Key tools"):
            try:
                action = tools.menu(self.selection, self.panel.current_frame())
            finally:
                imgui._end_key_menu()
            if action:
                self._dispatch(action)
        if self._tool_error:
            ui.status(self._tool_error, "danger")

    def handle(self, track, pressed, previous):
        """Consume the current draw's native hit once, after the sequencer seeks."""
        # Native Escape can end the gesture before the app routes the same key.
        self.was_dragging = self.dragging
        can_remove = self._remove is not None and bool(self.selection) and not self.dragging
        (context, additive, released, action, start, value_delta, box, legend,
         side, slope) = self.panel._key_input(can_remove, self.tools is not None and not self.dragging)
        if side >= 0 or self._handle is not None:
            self._drag_tangent(start, side, slope, pressed, released)
            return
        if legend >= 0 and self._activate:
            self._box = None
            self._activate(self._legend[legend])
            return
        frame = self.panel.current_frame()
        if action:
            if action == "delete":
                self._tool_error = ""
                self._remove(self.selection)
            else:
                self._dispatch(action)
            return
        hit = (track, start) if start >= 0 else None
        if self._box is not None:
            if released:
                self._box = None
            elif box is None and not track:
                self.cancel()
        if box is not None:
            if self._box is None:
                self._box = previous, self.selection, additive
            _, before, extend = self._box
            selected = before.union(box) if extend else frozenset(box)
            if selected != self.selection:
                self.select(selected)
            return
        if track in self._locked and not self.dragging:
            return
        if pressed and track:
            self._tool_error = ""
            before = self.selection
            self._single_click = None
            if hit is None:
                self._box = previous, before, additive
                if not additive:
                    self.select(())
            elif additive:
                self.select(before ^ {hit})
            elif hit not in before or not self._move:
                self.select((hit,))
            elif len(before) > 1:
                # Keep the group intact until a click can be distinguished from a drag.
                self._single_click = hit
            if hit in self.selection and self._move:
                self._drag = frame, previous, before
                self._drag_start = start
                self._drag_label = track
                self._time_only = self.selection_unit() is None
                self._delta, self._value_delta, self._error = 0, 0.0, ""
        if self._drag is not None:
            if released:
                self._release()
            elif track:
                self._preview(frame, value_delta)
            else:
                self.cancel()

        if context and (self._menu or self.tools):
            keys = self.selection if hit in self.selection else frozenset()
            if hit and not keys:
                keys = frozenset((hit,))
            self._context = track, frame, keys
        if self._context is not None:
            if imgui._begin_key_menu(context, "Timeline key"):
                try:
                    label, at, keys = self._context
                    imgui.text_disabled(f"{label}    /    Frame {at}")
                    imgui.separator()
                    if self._menu:
                        self._menu(label, at, keys)
                    if self.tools and self._context:
                        imgui.separator()
                        action = self.tools.menu(keys, at)
                        if action:
                            self._dispatch(action, selection=keys, frame=at)
                finally:
                    imgui._end_key_menu()
            else:
                self._context = None
