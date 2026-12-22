"""App-managed scene imports. All delivery happens on the App thread."""

from __future__ import annotations

from collections.abc import Callable
from os import PathLike
from typing import Generic, TYPE_CHECKING, TypeVar

from .._core import _ke
from ..tasks import TaskPriority, TaskStatus

if TYPE_CHECKING:
    from ..app import App
    from ..scene import Prim
    from ..visual import SkinVisual


_T = TypeVar("_T")


class AssetJob(Generic[_T]):
    """Optional handle for observing or cancelling an App-owned import."""

    def __init__(self, native, deliver=None, *, read=None):
        self._read = native.result if read is None else read
        self._native = native
        self._deliver = deliver
        self._value = None

    def status(self) -> TaskStatus:
        """Return the status across all import stages."""
        return self._native.status()

    def done(self) -> bool:
        """Return whether the job succeeded, failed or was cancelled."""
        return self._native.done()

    def progress(self) -> tuple[str, int, int]:
        """Return stage, completed units and total units (zero if unknown)."""
        return self._native.progress()

    def cancel(self) -> None:
        """Roll back an unfinished import on the App thread."""
        self._native.cancel()

    def result(self) -> _T | None:
        """Return the synchronous value, or None after cancellation.

        Raises:
            RuntimeError: The import is pending, failed or detached.
        """
        root = self._read()
        if root is None or self._deliver is None:
            return root
        if self._value is None:
            self._value = self._deliver(self._native, root)
        return self._value

    def error(self) -> str | None:
        """Read the failure message without raising or consuming the result."""
        return self._native.error()

    def on_error(self, callback: Callable[[str], None]) -> None:
        """Report the failure once on the App thread, including late registration."""
        self._native.on_error(callback)

    def on_ready(self, callback: Callable[[_T], None]) -> None:
        """Set the success callback. An already loaded asset is delivered now."""
        self._native.on_ready(lambda: callback(self.result()))


class AssetManager:
    """Submit imports serviced automatically by the App's render loop."""

    def __init__(self, app: App):
        self._app = app

    def load(
        self, path: str, source: str | PathLike[str], *, scale: float | None = None,
    ) -> Prim:
        """Import static geometry immediately and return the root prim."""
        return _ke.asset._load_scene(self._app, path, source, scale, None).result()

    def load_async(
        self, path: str, source: str | PathLike[str], *,
        scale: float | None = None, priority: TaskPriority = TaskPriority.NORMAL,
    ) -> AssetJob[Prim]:
        """Add static FBX, USD, OBJ, STL or triangle PLY geometry at a new path."""
        return AssetJob(_ke.asset._load_scene(self._app, path, source, scale, priority))

    def load_character(
        self, path: str, fbx_path: str | PathLike[str], *,
        bind_fbx_path: str | PathLike[str] | None = None,
        clip_index: int = -1, fps: float = -1.0, scale: float | None = None,
    ) -> SkinVisual:
        """Import a skinned FBX and apply the first pose immediately."""
        return _ke.asset._load_character(
            self._app, path, fbx_path, bind_fbx_path, clip_index, fps, scale, None
        ).take_character()

    def load_character_async(
        self, path: str, fbx_path: str | PathLike[str], *,
        bind_fbx_path: str | PathLike[str] | None = None,
        clip_index: int = -1, fps: float = -1.0, scale: float | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
    ) -> AssetJob[SkinVisual]:
        """Add an FBX character using the default clip and source rate by default."""
        native = _ke.asset._load_character(
            self._app, path, fbx_path, bind_fbx_path, clip_index, fps, scale, priority
        )
        return AssetJob(native, lambda job, root: job.take_character())

    def frame_usage(self) -> tuple[int, int]:
        """Return texture bytes uploaded and meshes registered in the latest frame."""
        return _ke.asset._asset_frame_usage(self._app)
