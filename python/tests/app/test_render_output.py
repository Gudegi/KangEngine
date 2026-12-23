"""Exercise export failures and concurrent jobs without a graphics context."""

from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest

import kangengine as ke
from kangengine.app.playback_controller import PlaybackController
from kangengine.recording import VideoCaptureController

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from kangengine_editor.editor import Editor
from kangengine_editor.rendering.render_output import RenderOutput


def make_app(folder):
    panel = ke.MotionSequencerPanel()
    panel.set_motion("motion", 31, 29.97)
    panel.set_current_frame(4)
    app = Mock(active="Viewer", _physics_preview_active=False)
    app.playback_controller = PlaybackController()
    app.playback_controller.add_target(panel, initial_playing=True)
    app._active_timeline = lambda: Editor._active_timeline(app)
    app._capture_camera_output.return_value = np.zeros((32, 32, 3), dtype=np.uint8)
    app.output = RenderOutput(app, VideoCaptureController(folder))
    return app


def draw(app):
    app.output.prepare_frame(app)
    app.output.save_pending(app)


def test_hidden_edit_timeline_exports_and_restores_shared_time(tmp_path):
    app = make_app(tmp_path)
    controller = app.playback_controller
    panel = controller.get_targets()[0]
    controller.remove_target(panel)
    clip = Mock()
    clip.fps.return_value = 24
    clip.num_frames.return_value = 25
    clip.duration.return_value = 1.0
    edit = ke.motion_module.MotionEditor(clip)
    edit.panel.set_motions(["source", "fast"], [25, 200], [24, 60])
    controller.add_target(edit, initial_playing=False)
    app.active = "Edit"
    app.tools = {"Edit": Mock(pending=None)}
    edit.player.time = 35.75 / 60
    assert Editor.timeline_frame(app) == 35
    app._capture_camera_output.side_effect = lambda **kwargs: Path(
        kwargs["png_path"]
    ).touch()
    output = app.output
    output.request_image()
    draw(app)
    assert output.results.latest.frame == 35

    output.format = "PNG Sequence"
    output.range_mode = "Custom"
    output.custom_range = (63, 63)
    output.start_animation(app)
    output.prepare_frame(app)
    assert Editor.timeline_frame(app) == 63 and edit.player.frame_index == 0
    assert edit.player.time == edit.panel.current_time() == 63 / 60
    output.save_pending(app)
    assert output.animation is None and output.results.latest.frame == 63
    assert edit.player.time == edit.panel.current_time() == 35.75 / 60


def test_same_panel_new_motion_cannot_compare_identical_frame_numbers(tmp_path):
    app = make_app(tmp_path)
    output = app.output
    panel = app._active_timeline().panel
    app._capture_camera_output.side_effect = lambda **kwargs: Path(
        kwargs["png_path"]
    ).touch()

    def save():
        output.request_image()
        output.save_pending(app)
        assert output.results.latest.frame == 4

    save()
    save()
    assert output.results.previous is not None
    panel.set_motion("motion", 31, 29.97)
    panel.set_current_frame(4)
    save()
    assert output.results.previous is None


def test_replaced_result_is_never_decoded_as_the_previous_image(tmp_path):
    import imageio.v2 as imageio

    app = make_app(tmp_path)
    results = app.output.results
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    imageio.imwrite(first, np.zeros((4, 4, 3), dtype=np.uint8))
    results.publish(first, None, None)
    imageio.imwrite(second, np.full((4, 4, 3), 215, dtype=np.uint8))
    results.publish(second, None, None)
    first.replace(tmp_path / "original.png")
    first.write_bytes(second.read_bytes())
    results.previous.load(app)
    assert "changed" in results.previous.error
    app._result_texture.assert_not_called()

    # A new export can reuse a name after the old file is moved.
    first.replace(second)
    results.publish(second, None, None)
    assert results.previous is None
    results.latest.load(app)
    assert not results.latest.error
    np.testing.assert_array_equal(app._result_texture.call_args.args[0], 215)


@pytest.mark.parametrize("fmt", ["MP4", "PNG Sequence"])
def test_overlapping_exports_reserve_names_before_first_frame(tmp_path, fmt):
    first, second = make_app(tmp_path), make_app(tmp_path)
    for app in (first, second):
        app.output.format = fmt
        app.output.start_animation(app)
    a, b = first.output.animation, second.output.animation
    assert a.partial.exists() and b.partial.exists()
    assert a.path != b.path and a.partial != b.partial
    assert len(a.frames) == 31
    for app in (second, first):
        app.output.cancel_animation(app)
    assert not list(tmp_path.iterdir())


def test_failed_encoder_setup_releases_name(tmp_path):
    app = make_app(tmp_path)
    app.output.capture.default_fps = 0
    with pytest.raises(ValueError, match="fps"):
        app.output.start_animation(app)
    assert not list(tmp_path.iterdir())
    assert app.playback_controller.playing


def test_late_collision_preserves_both_files(tmp_path):
    app = make_app(tmp_path)
    output = app.output
    output.range_mode = "Custom"
    output.custom_range = (2, 2)
    output.start_animation(app)
    job = output.animation
    job.path.write_bytes(b"another export")
    draw(app)
    assert job.path.read_bytes() == b"another export"
    assert job.partial.stat().st_size > 0 and "Incomplete" in output.status


def test_restore_failure_does_not_hide_export_error(tmp_path):
    app = make_app(tmp_path)
    panel = app.playback_controller.get_targets()[0]
    app._evaluate_motion.side_effect = [RuntimeError("pose"), RuntimeError("restore")]
    app.output.start_animation(app)
    draw(app)
    assert app.output.animation is None
    assert panel.is_playing() and panel.current_frame() == 4
    assert "pose" in app.output.status and "restore" in app.output.status
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("truncated", [True, False])
def test_incomplete_video_is_not_published(tmp_path, truncated):
    app = make_app(tmp_path)
    output = app.output
    output.range_mode = "Custom"
    output.custom_range = (0, 1)
    output.start_animation(app)
    job = output.animation
    draw(app)
    # Simulate a silent encoder failure after one frame or during finalization.
    job.recorder.close()
    if truncated:
        with job.partial.open("r+b") as stream:
            stream.truncate(64)
    draw(app)
    assert output.animation is None and "failed" in output.status.lower()
    assert job.partial.exists() and not job.path.exists()
    assert app.playback_controller.playing
