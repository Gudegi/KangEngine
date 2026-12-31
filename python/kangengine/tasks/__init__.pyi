"""Shared sessions and handles for native CPU tasks."""

from __future__ import annotations

from collections.abc import Callable
from os import PathLike
from ..app import App

class TaskPriority:
    """Scheduling preference among ready jobs in a session."""

    PREFETCH: TaskPriority
    NORMAL: TaskPriority
    INTERACTIVE: TaskPriority

class TaskStatus:
    """Execution status independent of result delivery."""

    QUEUED: TaskStatus
    RUNNING: TaskStatus
    SUCCEEDED: TaskStatus
    FAILED: TaskStatus
    CANCELLED: TaskStatus

class BackgroundTasks:
    """Allow 1–8 concurrent CPU jobs and up to 8 waiting in this session."""

    def __init__(self, *, workers: int = 2) -> None: ...
    def __enter__(self) -> BackgroundTasks: ...
    def __exit__(self, *args: object) -> None: ...
    def close(self) -> None:
        """Cancel unfinished work and drain this session. Safe to call twice."""
        ...

class TaskHandle:
    """A request owned by the caller. Hold it until result delivery."""

    def status(self) -> TaskStatus: ...
    def done(self) -> bool: ...
    def wait(self) -> None:
        """Block without holding the GIL. Use done() in an interactive loop."""
        ...
    def cancel(self) -> None:
        """Request cancellation or discard an undelivered result."""
        ...
    def error(self) -> str | None: ...
    def on_error(self, callback: Callable[[str], None]) -> None: ...
    def cancellation_requested(self) -> bool:
        """Return whether cancellation has been requested.

        The task can continue until it reaches a cancellation point.
        """
    def progress(self) -> tuple[str, int, int]:
        """Return stage, completed units and total units. Zero total means unknown."""
        ...

class TextureBatch:
    """Bounded CPU decoding and frame-by-frame uploads to native OpenGL or WebGPU."""

    def __init__(
        self, app: App, tasks: BackgroundTasks, *, bytes_per_frame: int = 8388608,
        priority: TaskPriority = TaskPriority.NORMAL,
    ) -> None: ...
    def add(self, path: str | PathLike[str], *, flip: bool = True, srgb: bool = False) -> None: ...
    def advance(self) -> bool: ...
    def progress(self) -> tuple[str, int, int]: ...
    def cancel(self) -> None: ...
