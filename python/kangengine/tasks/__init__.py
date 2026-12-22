"""Shared sessions and handles for native CPU tasks."""

from .._core import _ke
from .._public import export_public_module

__all__ = export_public_module(_ke.tasks, globals())


def _publish_textures(app, files):
    # Another batch may have finished the same key during decoding.
    for key, texture in files:
        if app._cached_texture(key) is not None:
            continue
        path, flip, srgb = key
        handle = _ke.tasks._register_texture_file(app, texture, path, flip, srgb)
        app._textures_by_uri[key] = app._remember_scene_texture(
            texture, handle, path, srgb, flip
        )


class TextureBatch:
    """Decode files in a shared session and upload one strip per frame.

    Call add() before the first advance(). Use the App thread throughout.
    The byte budget allows at least one full row per frame. Keep the session
    open until the batch finishes. Start a fresh batch to retry.
    """

    def __init__(
        self, app, tasks: BackgroundTasks, *, bytes_per_frame: int = 8 * 1024 * 1024,
        priority: TaskPriority = TaskPriority.NORMAL,
    ):
        self._app = app
        self._batch = _ke.tasks._TextureBatch(app, tasks, bytes_per_frame, priority)

    def add(self, path, *, flip: bool = True, srgb: bool = False) -> None:
        """Request a file with the same orientation and color space as App.load_texture."""
        from ..app.application import _texture_path_candidate

        key = (str(_texture_path_candidate(path).resolve()), bool(flip), bool(srgb))
        if self._app._cached_texture(key) is None:
            self._batch.add(*key)

    def advance(self) -> bool:
        """Call from pre_render(). Return True once App.load_texture can reuse all files."""
        files = self._batch.advance()
        if files is None:
            return False
        _publish_textures(self._app, files)
        return True

    def progress(self) -> tuple[str, int, int]:
        """Return the current stage, finished uploads and total uncached files."""
        return self._batch.progress()

    def cancel(self) -> None:
        """Discard all unpublished textures and request cancellation of active decodes."""
        self._batch.cancel()


__all__.append("TextureBatch")
