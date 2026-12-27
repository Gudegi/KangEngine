"""Output controls for the desktop editor. The app owns live capture."""

from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path

from kangengine import imgui
from kangengine.recording import VideoRecorder
from kangengine.recording.app_video_capture import _output_paths

from .. import ui
from .render_result import RenderResults


_SIZES = {
    "HD   1280 x 720": (1280, 720),
    "FHD  1920 x 1080": (1920, 1080),
    "QHD  2560 x 1440": (2560, 1440),
    "4K   3840 x 2160": (3840, 2160),
    "Custom": None,
}
_RATES = {str(fps): fps for fps in (24, 30, 60, 90, 120)} | {"Custom": None}
_FORMATS = {name: name for name in ("MP4", "PNG Sequence")}
_QUALITY = {"Standard": None, "High": 8, "Maximum": 10}
_RANGES = {name: name for name in ("Loop Range", "Full Motion", "Custom")}


def _frame_range(start, end, step, count):
    if not 0 <= start <= end < count:
        raise ValueError(f"Choose a range within frames 0–{count - 1}, start first.")
    if step < 1:
        raise ValueError("Step must be at least 1.")
    return range(start, end + 1, step)


def _frame_suffix(frame):
    return f"_{frame:06d}.png"


def _release_empty_partial(path):
    if path.is_dir():
        if not any(path.iterdir()):
            path.rmdir()
    elif path.stat().st_size == 0:
        path.unlink()


def _reserve_animation(base, suffix):
    base.parent.mkdir(parents=True, exist_ok=True)
    for path in _output_paths(base, suffix):
        name = path.name.removesuffix(suffix)
        partial = path.with_name(f"{name}.partial{suffix}")
        try:
            # Reserve before the encoder opens its file on the first frame.
            if suffix:
                partial.touch(exist_ok=False)
            else:
                partial.mkdir()
        except FileExistsError:
            continue
        # A previous owner may have published between lookup and reservation.
        if not path.exists(follow_symlinks=False):
            return path, partial
        _release_empty_partial(partial)


@dataclass
class _Animation:
    frames: range
    timeline: object
    time: float
    playing: bool
    path: Path
    partial: Path
    recorder: VideoRecorder | None
    prefix: str
    last_png: str = ""
    done: int = 0
    prepared: bool = False

    @property
    def frame(self):
        return self.frames[self.done]

    def finish(self, *, complete):
        if self.recorder:
            self.recorder.close()
        if not complete:
            if not self.done:
                _release_empty_partial(self.partial)
            return

        if self.recorder:
            # imageio can close silently after a short write. Verify the saved stream.
            from imageio_ffmpeg import count_frames_and_secs

            try:
                count, _ = count_frames_and_secs(self.partial)
            except RuntimeError as error:
                raise OSError("Cannot read the encoded MP4.") from error
            if count != len(self.frames):
                raise OSError(f"MP4 contains {count} of {len(self.frames)} frames.")
        if self.path.exists(follow_symlinks=False):
            raise FileExistsError(self.path)
        self.partial.rename(self.path)


def _choice(label, current, options):
    values = tuple(options.values())
    idx = values.index(current) if current in values else values.index(None)
    return values[imgui._combo(ui.input_label(label), idx, tuple(options))]


class RenderOutput:
    def __init__(self, app, capture):
        self.capture = capture
        self.results = RenderResults()
        self._preferred_format = "MP4"
        self.include_debug = False
        self.transparent_png = False
        self.pending = None
        self.status = ""
        self.recording_error = ""
        self._draft = None
        self._custom_size = False
        self._custom_rate = False
        self._camera_settings = None
        self.range_mode = None
        self.custom_range = None
        self.step = 1
        self.animation = None
        self._progress_open = False
        self._sync_camera(app, self._size(app))

    def _size(self, app):
        return self.capture.max_resolution or (
            app.get_render_width(),
            app.get_render_height(),
        )

    def _sync_camera(self, app, size):
        settings = (*size, self.include_debug)
        if settings != self._camera_settings:
            self.available = app._configure_camera_output(*settings)
            self._camera_settings = settings

    @property
    def _base(self):
        return self.capture.output_dir / self.capture.filename_prefix

    @property
    def _animation_suffix(self):
        return ".mp4" if self.format == "MP4" else ""

    def request_image(self, frame=None):
        self.pending = self._base, frame

    @staticmethod
    def _video_error(size):
        if any(value % 2 for value in size):
            return "MP4 export needs even width and height. PNG accepts odd sizes."
        return ""

    @property
    def format(self):
        size = self.capture.max_resolution or self._camera_settings[:2]
        return "PNG Sequence" if self._video_error(size) else self._preferred_format

    @format.setter
    def format(self, value):
        self._preferred_format = value

    def _camera_output(self, app, png_path=None):
        size = self._size(app)
        if png_path is None and (error := self._video_error(size)):
            raise ValueError(error)
        self._sync_camera(app, size)
        if png_path is None:
            return app._capture_camera_output()
        app._capture_camera_output(
            png_path=str(png_path), transparent=self.transparent_png
        )

    def write_video_frame(self, app, recorder):
        """Append one camera frame after UI submission without advancing playback."""
        recorder.write(self._camera_output(app))

    def _range_mode(self, loop):
        return self.range_mode or ("Loop Range" if loop else "Full Motion")

    def _animation_frames(self, app, count, loop):
        mode = self._range_mode(loop)
        if mode == "Loop Range" and not loop:
            raise ValueError("Set a loop range in Timeline or choose Full Motion.")
        bounds = (0, count - 1) if mode == "Full Motion" or not loop else loop
        if mode == "Custom" and self.custom_range:
            bounds = self.custom_range
        frames = _frame_range(*bounds, self.step, count)
        if app.active == "Edit" and app.tools["Edit"].pending is not None:
            raise ValueError("Apply or discard the current pose edit first.")
        if app.active == "IK":
            app.tools["IK"].check_output_range(frames)
        return frames

    def start_animation(self, app):
        timeline = app._active_timeline()
        if timeline is None or not self.available:
            raise ValueError("Load a motion in the native editor to render animation.")
        count, _ = timeline.panel._frame_spec()
        frames = self._animation_frames(app, count, timeline.panel.loop_range())
        self._begin_export(app, timeline, frames)

    def _begin_export(self, app, timeline, frames):
        if self.animation or self.capture.is_recording or self.pending:
            raise ValueError("Finish the current capture first.")
        self._sync_camera(app, self._size(app))
        suffix = self._animation_suffix
        path, partial = _reserve_animation(self._base, suffix)
        recorder = None
        if suffix:
            try:
                recorder = VideoRecorder(
                    partial,
                    fps=self.capture.recording_fps(app),
                    quality=self.capture.quality,
                ).start()
            except Exception:
                _release_empty_partial(partial)
                raise
        self.animation = _Animation(
            frames,
            timeline,
            timeline.panel.current_time(),
            app.playback_controller.playing,
            path,
            partial,
            recorder,
            self.capture.filename_prefix,
        )
        app.playback_controller.set_playing(False)
        self.status = ""

    def prepare_frame(self, app):
        job = self.animation
        if job is None:
            # Recording APIs can resize Camera View while another tab is visible.
            try:
                self._sync_camera(app, self._size(app))
            except (ValueError, RuntimeError) as error:
                self.status = str(error)
            if self._progress_open:
                imgui._animation_progress(0, 0, 0, "")
                self._progress_open = False
            return False
        self._progress_open = True
        if imgui._animation_progress(
            job.done, len(job.frames), job.frame, str(job.path)
        ):
            self.cancel_animation(app)
            return True
        try:
            if job.timeline != app._active_timeline():
                raise RuntimeError("The active timeline changed.")
            job.timeline.panel.set_current_frame(job.frame)
            app._evaluate_motion()
            job.prepared = True
        except Exception as error:
            self._finish(app, f"Render failed: {error}")
        return True

    def reset(self, app, *, scene_replaced=False):
        self.cancel_animation(app, scene_replaced=scene_replaced)
        self.pending = None
        self.status = ""
        self.results.clear()

    def cancel_animation(self, app, *, scene_replaced=False):
        if self.animation:
            self._finish(app, "Cancelled", scene_replaced=scene_replaced)

    def _finish(self, app, reason="", *, scene_replaced=False):
        job, self.animation = self.animation, None
        try:
            job.finish(complete=not reason)
        except Exception as error:
            reason = (
                f"{reason} Finalization failed: {error}"
                if reason
                else f"Render failed: {error}"
            )

        if reason:
            self.status = f"{reason} ({job.done}/{len(job.frames)})"
            if job.partial.exists():
                self.status += f"   Incomplete: {job.partial}"
        else:
            self.status = f"Saved {job.done} frames to {job.path}"
            self.results.publish(
                job.path if job.recorder else job.path / job.last_png,
                job.frames[-1],
                job.timeline,
                video_index=job.done - 1 if job.recorder else None,
            )

        if not scene_replaced and job.timeline == app._active_timeline():
            try:
                job.timeline.panel.set_current_time(job.time)
                app._evaluate_motion()
            except Exception as error:
                self.status += f"   Could not restore pose: {error}"
            finally:
                app.playback_controller.set_playing(job.playing)

    def save_pending(self, app):
        # The start button is submitted after pose evaluation. Skip that first draw.
        job = self.animation
        if job and job.prepared:
            job.prepared = False
            try:
                if job.recorder:
                    self.write_video_frame(app, job.recorder)
                else:
                    job.last_png = job.prefix + _frame_suffix(job.frame)
                    self._camera_output(app, job.partial / job.last_png)
                job.done += 1
            except Exception as error:
                self._finish(app, f"Render failed: {error}")
            else:
                if job.done == len(job.frames):
                    self._finish(app)
            return
        if self.pending is None:
            return
        base, frame = self.pending
        self.pending = None
        try:
            base.parent.mkdir(parents=True, exist_ok=True)
            suffix = ".png" if frame is None else _frame_suffix(frame)
            path = next(_output_paths(base, suffix))
            self._camera_output(app, path)
            timeline = app._active_timeline()
            if frame is None:
                if timeline:
                    frame = timeline.panel.current_frame()
                elif app.scene_end_frame:
                    frame = app.scene_frame
            self.results.publish(path, frame, timeline)
            self.status = f"Saved {path}"
        except (OSError, ValueError, RuntimeError) as error:
            self.status = str(error)

    def _fields(self, folder, name, size, fps):
        _, folder = imgui.input_text(ui.input_label("Folder"), folder)
        _, name = imgui.input_text(ui.input_label("Name"), name)
        preset = _choice("Size", None if self._custom_size else size, _SIZES)
        self._custom_size = preset is None
        if self._custom_size:
            size = (
                imgui._input_int(ui.input_label("Width"), size[0]),
                imgui._input_int(ui.input_label("Height"), size[1]),
            )
        else:
            size = preset
        ui.section("Encoding" if imgui._editor_brand() else "Animation settings")
        rate = _choice("FPS", None if self._custom_rate else fps, _RATES)
        self._custom_rate = rate is None
        if self._custom_rate:
            # Preserve fractional rates set by the app until the user edits them.
            changed, value = ui.curve_value(ui.input_label("Custom FPS"), fps, enter=False)
            if changed:
                fps = value
        else:
            fps = rate
        if error := self._video_error(size):
            # Keep the user's format choice when an intermediate edit is odd.
            imgui.text_disabled("Format   PNG Sequence")
            imgui.text_wrapped(error)
        else:
            self._preferred_format = _choice("Format", self._preferred_format, _FORMATS)
            if self._preferred_format == "MP4":
                self.capture.quality = _choice(
                    "Quality", self.capture.quality, _QUALITY
                )
        return folder, name, size, fps

    def _apply(self, app, current, fields):
        folder, name, size, fps = fields
        if fields == current:
            return
        if (
            not folder.strip()
            or not name.strip()
            or Path(name).name != name
            or name == ".."
        ):
            raise ValueError("Choose a folder and a file name without directories.")
        directory = Path(folder).expanduser()
        if directory.exists() and not directory.is_dir():
            raise ValueError("Choose a directory for the output folder.")
        if not isfinite(fps) or fps <= 0:
            raise ValueError("Output FPS must be positive.")
        self._sync_camera(app, size)
        old_folder, old_name, old_size, old_fps = current
        if folder != old_folder:
            app.set_video_recording_dir(directory)
        if name != old_name:
            self.capture.filename_prefix = name.strip()
        if fps != old_fps:
            app.set_video_recording_fps(fps)
        if size != old_size:
            app.set_video_recording_resolution(*size)
        self.status = ""

    def _record_button(self, app, *, inline=False, row=None):
        label = "Stop recording" if self.capture.is_recording else "Start recording"
        if row:
            clicked = row.button(label, "danger" if self.capture.is_recording else "neutral",
                                 tooltip="Record the viewport as MP4 (Shift+T)")
        else:
            if inline:
                ui.same_line_if_fits(label)
            clicked = imgui.button(label)
        if clicked:
            try:
                app.toggle_video_recording()
                self.recording_error = ""
            except (OSError, ValueError, RuntimeError) as error:
                self.recording_error = str(error)

    def draw_recording(self, app):
        if imgui._editor_brand():
            ui.header("Viewport recording", "Toggle recording with Shift+T", "MP4", ui.MotionIcon.camera)
            self._record_button(app, row=ui.ButtonRow(("Start recording",)))
        else:
            self._record_button(app)
            imgui.same_line()
            ui.hint("Shift+T")
        self._recording_details(app)

    def _recording_details(self, app):
        capture = self.capture
        width, height = capture.recording_resolution(app) or (
            app.get_render_width(),
            app.get_render_height(),
        )
        fps = capture.recording_fps(app)
        ui.hint(f"Viewport MP4   {width} x {height}   {fps:g} FPS")
        if capture.is_recording:
            self.recording_error = ""
            imgui.text_wrapped(str(capture.output_path))
        else:
            if self.recording_error:
                imgui.text_wrapped(self.recording_error)
            imgui.text_wrapped(
                str(capture.output_dir / f"{capture.filename_prefix}_<time>.mp4")
            )
            if capture.output_path:
                imgui.text_wrapped(f"Last recording: {capture.output_path}")

    def draw(self, app):
        capture = self.capture
        timeline = app._active_timeline() if self.available else None
        brand = imgui._editor_brand()
        if brand:
            width, height = self._size(app)
            detail = f"{width} x {height}   ·   {capture.recording_fps(app):g} fps"
            formats = self.format if timeline is not None else "PNG + MP4"
            ui.header("Camera output" if self.available else "Viewport recording", detail,
                      formats if self.available else "MP4", ui.MotionIcon.camera)
        imgui.begin_disabled(self._draft is not None and not capture.is_recording)
        if timeline is not None:
            imgui.begin_disabled(capture.is_recording or self.animation is not None)
            render = ui.button("Render Animation", "primary", wide=True)
            if self.format == "MP4" and self.step > 0:
                _, rate = timeline.panel._frame_spec()
                target = rate / self.step
                fps = capture.recording_fps(app)
                if not isclose(fps, target, rel_tol=1e-6):
                    if brand:
                        ui.hint(f"Playback  {fps / target:.3g}x", align=True)
                        ui.align_end(("Match source speed",))
                    else:
                        imgui.text_wrapped(f"MP4 playback {fps / target:.3g}x at {fps:g} FPS")
                    if ui.button("Match source speed", tooltip=f"Set output to {target:g} FPS"):
                        app.set_video_recording_fps(target)
                        self._custom_rate = False
                        self.status = ""
            imgui.end_disabled()
        row = None
        if brand:
            row = ui.ButtonRow(("Save PNG", "Start recording") if self.available else ("Start recording",))
        if self.available:
            save = row.button if row else ui.button
            if save("Save PNG", "primary" if timeline is None else "neutral"):
                self.request_image()
        self._record_button(app, inline=self.available, row=row)
        if not self.available:
            imgui.text_wrapped("Camera output requires the native renderer.")
        elif self.format == "PNG Sequence" and timeline is not None:
            frame = timeline.panel.current_frame()
            if ui.button(f"Save frame {frame}"):
                self.request_image(frame)
        imgui.end_disabled()
        if self.status:
            if brand and self.status.startswith("Saved "):
                ui.status(self.status, "success", single_line=True)
            else:
                imgui.text_wrapped(self.status)
        if brand and (capture.is_recording or self.recording_error):
            self._recording_details(app)

        ui.section("Destination" if brand else "Output")
        imgui.begin_disabled(capture.is_recording)
        current = (
            str(capture.output_dir),
            capture.filename_prefix,
            self._size(app),
            capture.recording_fps(app),
        )
        fields = self._fields(*(self._draft or current))
        if not brand or imgui._editor_disclosure("Image options"):
            if brand:
                self.include_debug = ui.option("Include debug", self.include_debug)
            else:
                ui.section("Image options")
                _, self.include_debug = imgui.checkbox("Include debug", self.include_debug)
                imgui.same_line()
            imgui.begin_disabled(not self.available)
            if brand:
                self.transparent_png = ui.option("Transparent PNG", self.transparent_png)
            else:
                _, self.transparent_png = imgui.checkbox("Transparent PNG", self.transparent_png)
            imgui.end_disabled()
        imgui.end_disabled()
        if not capture.is_recording:
            try:
                self._apply(app, current, fields)
                self._draft = None
            except (OSError, ValueError, RuntimeError) as error:
                self._draft = fields
                imgui.text_wrapped(str(error))
                return
        if timeline is not None:
            self._animation_settings(app, timeline, render)
        elif app._physics_preview_active:
            imgui.text_wrapped("Live physics uses Live recording.")
        if not brand:
            ui.section("Live recording")
            self._recording_details(app)
        elif not (capture.is_recording or self.recording_error) and imgui._editor_disclosure(
            "Live recording", "Shift+T"
        ):
            self._recording_details(app)

    def _range_fields(self, count, loop):
        mode = self._range_mode(loop)
        brand = imgui._editor_brand()
        if not brand:
            imgui.set_next_item_width(120)
        selected = _choice("Range", mode, _RANGES)
        if selected != mode:
            self.range_mode = selected
            self.custom_range = None
        if not brand:
            imgui.same_line()
            imgui.set_next_item_width(48)
        self.step = imgui._input_int(ui.input_label("Step"), self.step)
        if selected == "Custom":
            start, end = self.custom_range or loop or (0, count - 1)
            if not brand:
                imgui.set_next_item_width(83)
            start = imgui._input_int(ui.input_label("Start"), start)
            if not brand:
                imgui.same_line()
                imgui.set_next_item_width(83)
            end = imgui._input_int(ui.input_label("End"), end)
            self.custom_range = start, end

    def _animation_settings(self, app, timeline, render):
        ui.section("Frame range")
        imgui.begin_disabled(self.capture.is_recording or self.animation is not None)
        try:
            count, rate = timeline.panel._frame_spec()
            loop = timeline.panel.loop_range()
            self._range_fields(count, loop)
            frames = self._animation_frames(app, count, loop)
            fps = self.capture.recording_fps(app)
            imgui.text_wrapped(
                f"{frames.start} to {frames.stop - 1}   {len(frames)} frames   {len(frames) / fps:.2f} s"
            )
            if frames.step != 1 or not isclose(fps, rate, rel_tol=1e-6):
                imgui.text_disabled(
                    f"Source {rate:g} FPS   Playback speed {fps * frames.step / rate:.3g}x"
                )
            if render:
                self._begin_export(app, timeline, frames)
            imgui.text_wrapped(
                self.capture.filename_prefix + (self._animation_suffix or "/")
            )
        except (ValueError, RuntimeError, OSError) as error:
            imgui.text_wrapped(str(error))
        finally:
            imgui.end_disabled()
