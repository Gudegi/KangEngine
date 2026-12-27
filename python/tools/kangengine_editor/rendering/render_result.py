"""Compare the last two successful camera exports without touching the scene."""

from dataclasses import dataclass
from pathlib import Path

from kangengine import imgui

from .. import ui


def _file_version(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


@dataclass
class _Result:
    path: Path
    frame: int | None
    motion_id: int | None
    video_index: int | None
    texture: object = None
    has_alpha: bool = False
    error: str = ""

    def __post_init__(self):
        self.display = (
            str(self.path),
            self.path.parent.as_uri(),
            self.frame if self.frame is not None else -1,
        )
        try:
            self.version = _file_version(self.path)
        except OSError as error:
            self.version = None
            self.error = str(error)

    def load(self, app):
        # Read the published file only when this tab and this result are visible.
        try:
            import imageio.v2 as imageio

            if self.version is not None and _file_version(self.path) != self.version:
                raise OSError("The file has changed since export.")
            if self.video_index is None:
                pixels = imageio.imread(self.path)
            else:
                with imageio.get_reader(self.path) as video:
                    pixels = video.get_data(self.video_index)
            self.texture = app._result_texture(pixels)
            self.has_alpha = pixels.shape[2] == 4
        except (ImportError, OSError, ValueError, RuntimeError, IndexError) as error:
            self.error = str(error).partition("\n")[0] or type(error).__name__


class RenderResults:
    def __init__(self):
        self.clear()

    def clear(self):
        self.latest = self.previous = self._view = None

    def publish(self, path, frame, timeline, *, video_index=None):
        motion_id = timeline.motion_id if timeline else None
        result = _Result(path.absolute(), frame, motion_id, video_index)
        last = self.latest
        comparable = (
            last is not None
            and last.frame == frame
            and last.motion_id == motion_id
            and last.path != result.path
        )
        self.previous = last if comparable else None
        self.latest = result
        self._view = None

    def draw(self, app):
        if not self.latest:
            if imgui._editor_brand():
                ui.header("No render yet", "Save the same frame twice to compare.", "", ui.MotionIcon.camera)
                ui.hint("Use Save PNG or Render Animation in Render Output.")
                return
            imgui._section("No render yet")
            imgui.text_wrapped("Save a PNG or render an animation in Render Output.")
            imgui.text_disabled("Render the same frame twice to compare.")
            return

        if self._view is None:
            self._view = imgui._RenderResultView()
        previous = self._view.select(self.previous is not None)
        result = self.previous if previous else self.latest
        if result.texture is None and not result.error:
            result.load(app)
        self._view.draw(result.texture, *result.display, result.has_alpha)
        if result.error:
            imgui.text_wrapped(f"Preview unavailable. {result.error}")
            if imgui.button("Retry"):
                result.error = ""
