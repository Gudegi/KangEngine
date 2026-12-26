"""Drive the scene's local transform tracks with the shared editor sequencer."""

import kangengine as ke
from kangengine import imgui

from .. import ui


class SceneTimeline:
    def __init__(self, edits):
        self.edits = edits
        self.app = edits.editor
        self.panel = None
        self.error = ""
        self._revision = None
        self._rows = {}

    @property
    def active(self):
        return self.panel is not None and self.panel in self.app.playback_controller.get_targets()

    def attach(self):
        app = self.app
        if not app.scene_end_frame:
            if self.panel is not None:
                self.suspend()
                self.panel = self.tracks = None
                self._rows = {}
                self._revision = None
            return
        if app.active != "Viewer" or app.playback_controller.has_targets or app._physics_preview_active:
            return
        if self.panel is None:
            self.panel = ke.MotionSequencerPanel()
            self.tracks = ui.TimelineTracks(self.panel)
            fps, loop, speed = app._scene_timeline()
            self.panel.set_motion("Scene", app.scene_end_frame + 1, fps)
            self.panel.set_loop(loop)
            self.panel.set_time_scale(speed)
            self._sampled = app.scene_frame
            self.panel.set_current_frame(self._sampled)
        app.playback_controller.add_target(self.panel, initial_playing=False)

    @property
    def auto_key(self):
        return self.app._scene_auto_key

    @auto_key.setter
    def auto_key(self, enabled):
        self.app._scene_auto_key = enabled and self.active and not self.app._has_linked_stage
        self.error = ""

    def seek(self, origin, *, frame):
        self.attach()
        if not self.active:
            raise ValueError("Open a scene timeline first.")
        if type(frame) is not int or not 0 <= frame <= self.app.scene_end_frame:
            raise ValueError("Frame outside scene range.")
        self.panel.set_current_frame(frame)
        self._sample()
        return dict(frame=frame)

    def suspend(self):
        if self.active:
            self.auto_key = False
            self.tracks.cancel()
            self.panel.set_playing(False)
            self.app.playback_controller.remove_target(self.panel)

    def advance(self):
        # External seeks take precedence. Panel seeks also drive offline render frames.
        if self.app.scene_frame != self._sampled:
            self.panel.set_current_frame(self.app.scene_frame)
            self._sampled = self.app.scene_frame
        if self.edits.gesture:
            self.panel.set_playing(False)
            return
        self.panel._advance(self.app.get_delta_time())
        self._sample()

    def _sample(self):
        frame = self.panel.current_frame()
        if frame != self.app.scene_frame:
            self.app.set_scene_frame(frame)
        self._sampled = frame

    def _select(self, path):
        prim = self.app.scene.get_prim_at_path(path)
        if prim is not None:
            self.app.select_prim(prim)

    def _refresh(self):
        history = self.edits.history
        revision = history.structural_revision, history.track_revision
        if self._revision == revision:
            return
        self._revision = revision
        self._rows = self.app._scene_key_frames()
        rows = {path: [(frame, frame) for frame in frames] for path, frames in self._rows.items()}
        if self.app._has_linked_stage:
            self.tracks.set_tracks(rows, activate=self._select, locked=rows)
        else:
            self.tracks.set_tracks(rows, activate=self._select, validate=self._validate,
                                   move=self._change, remove=self._change)

    def _validate(self, selection, delta):
        for path, frame in selection:
            dest = frame + delta
            if not 0 <= dest <= self.app.scene_end_frame:
                raise ValueError("Key outside scene range.")
            if dest in self._rows[path] and (path, dest) not in selection:
                raise ValueError("A key already exists at that frame.")

    def _change(self, selection, delta=None):
        keys = {}
        for path, frame in selection:
            keys.setdefault(path, []).append(frame)
        command = "scene.remove_keys" if delta is None else "scene.move_keys"
        self.edits.doc.ui(command, keys=keys, delta=delta)
        self.error = ""

    def _controls(self):
        app = self.app
        if app._has_linked_stage:
            imgui.text_disabled("Scene   /   Linked USD animation is read-only")
            return

        ui.heading("Scene")
        ui.toolbar_divider()
        ui.same_line_if_fits("Insert Key")
        prim = app.get_selection().prim if app.has_selection() else None
        path = prim.get_path() if prim is not None else None
        frame = app.scene_frame
        keyed = frame in self._rows.get(path, ())
        imgui.begin_disabled(not path or keyed)
        insert = ui.button("Insert Key", "primary", tooltip="Key the selected object's local transform")
        imgui.end_disabled()
        if insert:
            if self.panel:
                self.panel.set_playing(False)
            self.edits.doc.ui("scene.insert_key", path=path)
            self.error = ""
        if self.panel is None:
            imgui.same_line()
            ui.hint("Select a scene object to start a transform track.")
            return

        ui.same_line_if_fits("Delete Key")
        imgui.begin_disabled(not keyed)
        remove = ui.button("Delete Key", tooltip="Delete the selected object's key at the playhead")
        imgui.end_disabled()
        if remove:
            self.panel.set_playing(False)
            self._change([(path, frame)])
            if self.panel is None:
                return
        ui.same_line_if_fits("Auto Key")
        if ui.button("Auto Key", "selected" if self.auto_key else "neutral",
                     tooltip="Record a transform key when a gizmo or Inspector edit finishes"):
            self.auto_key = not self.auto_key
        for name, forward in (("Prev Key", False), ("Next Key", True)):
            ui.same_line_if_fits(name)
            if ui.button(name, "quiet"):
                self.tracks.jump(forward=forward)
        if path:
            ui.same_line_if_fits(path)
            imgui.text_disabled(path)

    def draw(self):
        busy = bool(self.app._document_busy() or self.edits.gesture)
        imgui.begin_disabled(busy)
        try:
            if self.error:
                ui.status(self.error, "danger")
            if self.panel:
                self._refresh()
            self._controls()
            if self.panel:
                self._refresh()
                previous = self.panel.current_frame()
                track, pressed = self.panel._build_timeline()
                if pressed and track in self._rows:
                    self._select(track)
                self.tracks.handle(track, pressed, previous)
                if not busy and self.panel:
                    self._sample()
        except (ValueError, RuntimeError) as error:
            self.error = str(error)
        finally:
            imgui.end_disabled()
