"""Keyboard and standard gamepad input facades."""

from .gamepad import Gamepad, GamepadState
from .locomotion import LocomotionInput


class Keyboard:
    """Query held keys and key transitions in the current application frame."""

    def __init__(self, app):
        self._app = app

    def down(self, key: int) -> bool:
        """Return whether the key is currently held."""
        return self._app.is_key_down(key)

    def pressed(self, key: int) -> bool:
        """Return whether the key transitioned to down this frame."""
        return self._app.was_key_pressed(key)

    def released(self, key: int) -> bool:
        """Return whether the key transitioned to up this frame."""
        return self._app.was_key_released(key)


class Input:
    """Access the keyboard and indexed gamepads attached to an application."""

    def __init__(self, app):
        self.keyboard = Keyboard(app)
        self._app = app
        self._gamepads = {}

    def gamepad(self, index: int = 0) -> Gamepad:
        """Return the cached controller for a zero-based device index."""
        index = int(index)
        if index not in self._gamepads:
            self._gamepads[index] = Gamepad(self._app, index)
        return self._gamepads[index]


from .gamepad_visualizer import GamepadVisualizer
from .keyboard_visualizer import KeyboardVisualizer


__all__ = [
    "Gamepad",
    "GamepadState",
    "GamepadVisualizer",
    "KeyboardVisualizer",
    "Input",
    "Keyboard",
    "LocomotionInput",
]
