"""Lifecycle for a document sharing the editor's viewport and timeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import kangengine as ke

if TYPE_CHECKING:
    from .editor import Editor


class EditorTool:
    def __init__(self, editor: Editor, path: str):
        self.editor = editor
        self.path = path
        self.sequencer = ke.MotionSequencerPanel()
        self._callback_error = ""
        self.command_doc = None
        self._subscriptions = []

    def bind_commands(self, state, *, install, prepare=None, describe=None):
        """Bind immutable authored state during setup. Install only prepared results."""
        editor = self.editor
        name = next(key for key, tool in editor.tools.items() if tool is self)
        commands = {key: op for key, (owner, op) in editor.registry.commands.items() if owner == name}
        self.command_doc = editor.commands.open(
            name, state, commands, prepare=prepare, install=install, describe=describe
        )
        return self.command_doc

    def on_change(self, listener):
        self._subscriptions.append(self.editor.commands.subscribe(listener))

    def _detach_commands(self):
        for remove in self._subscriptions:
            remove()
        self._subscriptions.clear()
        if self.command_doc:
            self.editor.commands.close(self.command_doc.name)
            self.command_doc = None

    def setup(self) -> None:
        """Create preview resources below path and configure the sequencer."""

    def has_unsaved_edits(self) -> bool:
        return self.command_doc is not None and self.command_doc.history.dirty

    def poll(self) -> None:
        """Collect background work even when the document is suspended."""

    def pre_render(self) -> None:
        """Evaluate the current pose after the editor advances playback."""

    def draw_viewport_header(self) -> None:
        """Draw controls above the viewport image."""

    def draw_viewport_overlay(self) -> None:
        """Draw non-interactive annotations over the viewport image."""

    def draw_timeline(self) -> None:
        """Append tracks to the native timeline."""

    def draw_inspector(self, prim) -> None:
        """Append selection details to the inspector."""

    def hover_label(self, result: ke.RayPickResult) -> str:
        """Name an instance under the pointer, or leave the scene name in place."""
        return ""

    def owns_input(self) -> bool:
        """Reserve playback shortcuts while a tool gesture is pending."""
        return False

    def on_ray_picked(self, result) -> None:
        """Handle a viewport pick when this document is active."""

    def clear_debug(self) -> None:
        """Clear overlays on suspension or scene replacement."""

    def close(self) -> None:
        """Release workers and non-scene resources, including after failed setup."""
