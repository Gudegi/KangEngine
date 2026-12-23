"""Synchronize motion playback controls and the application's simulation clock."""

import weakref

from .._core import _ke


def _motion_frame(motion, time, loop):
    """Resolve a clip's local frame on a shared, possibly mixed-rate timeline."""
    return _ke.MotionSequencerPanel._frame_at_time(
        time, motion.fps(), motion.num_frames(), loop
    )


class PlaybackController:
    def __init__(self, app=None):
        self.playing = True
        self._targets = []
        self._app = weakref.ref(app) if app is not None else lambda: None
        self._setting_playing = False

    @property
    def has_targets(self) -> bool:
        return bool(self._targets)

    def get_targets(self) -> list:
        return self._targets

    def enable_hotkeys(self) -> None:
        """Use Space for motion playback, including viewers without a panel."""
        app = self._app()
        if app is not None:
            self.playing = not app.is_simulation_paused()
            app._set_playback_toggle_callback(self.toggle_play)

    @staticmethod
    def _panel(target):
        if isinstance(target, _ke.MotionSequencerPanel):
            return target
        panel = getattr(target, "panel", None)
        return panel if isinstance(panel, _ke.MotionSequencerPanel) else None

    def add_target(self, target, *, initial_playing: bool | None = None) -> None:
        """The first target follows the app clock unless given an initial state."""
        if target in self._targets:
            return
        if not self._targets:
            self.enable_hotkeys()
            if initial_playing is not None:
                self.set_playing(initial_playing)
        self._targets.append(target)
        target.set_playing(self.playing)
        panel = self._panel(target)
        if panel is not None:
            # Native callbacks must not keep the controller and its targets alive.
            owner = weakref.ref(self)

            def playing_changed(playing):
                controller = owner()
                if controller is not None:
                    controller.set_playing(playing)

            panel.set_playing_changed_callback(playing_changed)
            if self._app() is not None:
                panel._set_playback_managed(True)

    def remove_target(self, target) -> None:
        """Detach a closed preview without changing the simulation clock."""
        if target not in self._targets:
            return
        self._targets.remove(target)
        panel = self._panel(target)
        if panel is not None:
            panel.set_playing_changed_callback(None)
            panel._set_playback_managed(False)
        app = self._app()
        if not self._targets and app is not None:
            app._set_playback_toggle_callback(None)

    def detach_targets(self) -> tuple:
        """Disconnect all targets in playback order without changing the clock."""
        targets = tuple(self._targets)
        for target in targets:
            self.remove_target(target)
        return targets

    def set_playing(self, playing: bool):
        if self._setting_playing:
            return
        self._setting_playing = True
        try:
            self.playing = bool(playing)
            for target in self._targets:
                target.set_playing(self.playing)
            app = self._app()
            if app is not None:
                app.set_simulation_paused(not self.playing)
        finally:
            self._setting_playing = False

    def toggle_play(self):
        self.set_playing(not self.playing)
        return self.playing
