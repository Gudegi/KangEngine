"""Lifecycle for a document sharing the editor's viewport and timeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import kangengine as ke

from .timeline import TimelineTracks

if TYPE_CHECKING:
    from .editor import Editor


class EditorTool:
    def __init__(self, editor: Editor, path: str):
        self.editor = editor
        self.path = path
        self.sequencer = ke.MotionSequencerPanel()
        self.key_tracks = TimelineTracks(self.sequencer)
        self._callback_error = ""
        self.command_doc = None
        self._project_data = None
        self._contacts = None
        self._subscriptions = []

    def bind_commands(self, state, *, install, prepare=None, describe=None, mirror=None, contacts=None):
        """Bind immutable authored state during setup. Install only prepared results."""
        editor = self.editor
        name = next(key for key, tool in editor.tools.items() if tool is self)
        commands = {key: op for key, (owner, op) in editor.registry.commands.items() if owner == name}
        if mirror is not None:
            commands.update(mirror.commands())
        self._contacts = contacts
        if contacts is not None:
            commands.update(contacts.commands())

        def inspect(value, offset, limit):
            info = mirror.inspect(value, offset, limit) if mirror and mirror.remote else {}
            if contacts and contacts.remote:
                info["contacts"] = contacts.inspect(offset, limit)
            return info

        codec = editor.registry.project_data.get(name)
        if codec:
            data = editor.project.addon_data
            state = data.restore(codec, state, prepare, install)
        self.command_doc = editor.commands.open(
            name, state, commands, prepare=prepare, install=install, describe=describe,
            inspect=inspect if mirror or contacts else None,
            busy=lambda: self.key_tracks.dragging, cancel=self.key_tracks.cancel,
        )
        if codec:
            data.bind(codec, self.command_doc)
            self._project_data = data
        return self.command_doc

    def on_change(self, listener):
        self._subscriptions.append(self.editor.commands.subscribe(listener))

    def _detach_commands(self):
        for remove in self._subscriptions:
            remove()
        self._subscriptions.clear()
        if self.command_doc:
            if self._project_data:
                self._project_data.detach(self.command_doc.name)
                self._project_data = None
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
        """Append controls below the native timeline and its key tracks."""

    def _draw_tracks(self):
        self.key_tracks.graph.draw(self._draw_sequence, channels=self.draw_graph_channels,
                                   inspector=self.draw_graph_inspector)

    def draw_graph_channels(self):
        """Draw the add-on's channel browser in the maximized graph."""

    def draw_graph_inspector(self):
        """Draw the add-on's key properties in the maximized graph."""

    def _draw_sequence(self):
        self.key_tracks.edit_button()
        if self._contacts:
            self._contacts.sync_timeline()
        previous = self.sequencer.current_frame()
        track, pressed = self.sequencer._build_timeline()
        self.key_tracks.handle(track, pressed, previous)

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
