"""Render inclusive motion ranges and verify the decoded video and restored editor."""

from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import imageio.v2 as imageio
import numpy as np

import kangengine as ke
from kangengine.app.mcp.control import camera_get
from webgpu.remote_ui_smoke import click_button, isolated_preferences

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from kangengine_editor.editor import Editor, parse_args


@contextmanager
def editor(folder, backend, *args):
    app = Editor(parse_args(["--workspace", "Rendering", *args]))
    try:
        app.initialize(
            width=1440,
            height=900,
            headless=True,
            up_axis=ke.UpAxis.Y,
            graphics_backend_type=backend,
        )
        app.setup()
        app.set_render_hz(5)
        app.set_video_recording_dir(folder)
        app.set_video_recording_fps(60)
        app.set_video_recording_resolution(320, 240)
        for _ in range(5):
            app.update_and_draw()
        yield app
    finally:
        app.close()


def finish(app):
    output = app.output
    job = output.animation
    assert job is not None, output.status
    for _ in job.frames:
        if not output.animation:
            break
        app.update_and_draw()
    assert output.animation is None and job.path.exists(), output.status
    assert not job.partial.exists()
    return job.path


def check_edits(app, *, remote_ui):
    output = app.output
    tool = app.tools["Edit"]
    edits = tool.document.edits
    panel = tool.timeline.panel
    panel.set_loop_range(45, 50)
    tool._seek(8)
    output.step = 2
    output.capture.filename_prefix = "walk"
    camera = camera_get(app)
    app.update_and_draw()

    # Only the windowless backend accepts injected pointer and key events.
    if remote_ui:
        click_button(app, "Render Animation", colored=True)
    else:
        output.start_animation(app)
    assert output.animation is not None, output.status
    assert list(output.animation.frames) == [45, 47, 49]
    clip = finish(app)
    results = output.results
    assert results.latest.path == clip and results.latest.frame == 49
    assert results.latest.video_index == 2 and results.latest.texture is None
    assert app.timeline_frame() == panel.current_frame() == 8
    assert app.is_simulation_paused() and panel.loop_range() == (45, 50)
    app.update_and_draw()
    output.format = "PNG Sequence"
    output.start_animation(app)
    output.capture.filename_prefix = "next_export"
    sequence = finish(app)
    output.capture.filename_prefix = "walk"
    assert results.latest.path == sequence / "walk_000049.png"
    assert results.previous.path == clip
    for result in (results.latest, results.previous):
        result.load(app)
        assert not result.error, result.error
        assert not result.has_alpha
        assert (result.texture.get_width(), result.texture.get_height()) == (320, 240)
    assert sorted(p.name for p in sequence.iterdir()) == [
        f"walk_{i:06d}.png" for i in (45, 47, 49)
    ]
    with imageio.get_reader(clip) as reader:
        assert reader.get_meta_data()["fps"] == 60
        assert reader.count_frames() == 3
        for i, frame in enumerate((45, 47, 49)):
            image = imageio.imread(sequence / f"walk_{frame:06d}.png")
            assert (
                np.abs(np.asarray(reader.get_data(i), dtype=float) - image).mean() < 6
            )

    # A one-frame interval can lie outside the playback loop.
    output.range_mode = "Custom"
    output.custom_range = (6, 5)
    with np.testing.assert_raises_regex(ValueError, "range"):
        output.start_animation(app)
    output.custom_range = (3, 3)
    output.step = 0
    with np.testing.assert_raises_regex(ValueError, "Step"):
        output.start_animation(app)
    assert output.animation is None and app.timeline_frame() == 8
    output.step = 1
    output.transparent_png = True
    output.start_animation(app)
    one = finish(app)
    assert results.latest.frame == 3 and results.previous is None
    last_result = results.latest
    last_result.load(app)
    assert last_result.has_alpha and last_result.texture is not None, last_result.error
    with np.testing.assert_raises_regex(ValueError, "contiguous"):
        app._result_texture(np.zeros((4, 4, 3), dtype=np.uint8)[:, ::2])
    assert one != sequence and imageio.imread(one / "walk_000003.png").shape == (
        240,
        320,
        4,
    )
    assert camera_get(app) == camera and tool.document.edits is edits
    assert app.get_render_hz() == 5

    # Cancellation and I/O failures must restore a playing source at its subframe.
    output.range_mode = "Full Motion"
    output.format = "MP4"
    tool.timeline.player.time = 1.525
    app.playback_controller.set_playing(True)
    output.start_animation(app)
    job = output.animation
    app.update_and_draw()
    app.update_and_draw()
    if remote_ui:
        app.send_key_event(key=ke.keys.ESCAPE, down=True)
        app.update_and_draw()
        app.send_key_event(key=ke.keys.ESCAPE, down=False)
    else:
        output.cancel_animation(app)
    assert output.animation is None and "Cancelled" in output.status, output.status
    assert results.latest is last_result
    assert (
        job.partial.exists() and not job.path.exists() and not job.recorder.is_active()
    )
    assert tool.timeline.player.time == 1.525 and panel.is_playing()
    assert not app.is_simulation_paused() and panel.loop_range() == (45, 50)

    app.update_and_draw()
    output.start_animation(app)
    job = output.animation
    with patch.object(job.recorder, "write", side_effect=OSError("disk full")):
        app.update_and_draw()
    assert output.animation is None and "disk full" in output.status
    assert results.latest is last_result
    assert panel.is_playing() and not job.recorder.is_active() and not job.path.exists()
    assert tool.timeline.player.time == job.time and tool.document.edits is edits
    output.range_mode = "Custom"
    output.custom_range = (4, 4)
    output.start_animation(app)
    assert finish(app) != clip


def check_viewer(app):
    output = app.output
    panel = app.sequencer
    panel.set_current_frame(17)
    panel.set_time_scale(2)
    panel.set_loop_range(3, 5)
    output.range_mode = "Full Motion"
    output.capture.filename_prefix = "source"
    app.set_video_recording_resolution(192, 128)
    app.set_background_color([0, 0, 0, 1])
    app.set_camera_view(position=[0.75, 1, 3], target=[0.75, 1, 0])
    output.format = "PNG Sequence"
    output.start_animation(app)
    sequence = finish(app)
    assert len(list(sequence.glob("*.png"))) == 301
    output.format = "MP4"
    output.start_animation(app)
    clip = finish(app)
    assert panel.current_frame() == 17 and panel.time_scale() == 2
    assert panel.loop_range() == (3, 5) and not panel.is_playing()

    # Follow the moving skeleton in both formats, independently of codec noise.
    def center(image):
        image = np.asarray(image, dtype=int)
        foreground = np.max(np.abs(image - image[0, 0]), axis=2) > 35
        assert foreground.any()
        return np.nonzero(foreground)[1].mean()

    with imageio.get_reader(clip) as reader:
        assert reader.get_meta_data()["fps"] == 60
        assert reader.count_frames() == 301
        positions = []
        for frame, pixels in enumerate(reader):
            expected = imageio.imread(sequence / f"source_{frame:06d}.png")
            positions.append(center(expected))
            assert abs(center(pixels) - positions[-1]) < 2, frame
        assert len(positions) == 301 and np.ptp(positions) > 20
        # Every sample has a known horizontal position, including the last.
        steps = (np.array(positions) - min(positions)) * 30 / np.ptp(positions)
        np.testing.assert_allclose(steps, np.arange(301) * 11 % 31, atol=0.6)


def main():
    backend = (
        ke.render.BackendType.WEBGPU
        if "--webgpu" in sys.argv
        else ke.render.BackendType.OPENGL
    )
    with isolated_preferences() as folder:
        with editor(folder, backend, "--edit") as app:
            check_edits(app, remote_ui=backend == ke.render.BackendType.WEBGPU)
        motion = folder / "move.bvh"
        motion.write_text(
            "HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n"
            " CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
            " JOINT Chest\n {\n  OFFSET 0 1 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "  End Site\n  {\n   OFFSET 0 1 0\n  }\n }\n}\n"
            "MOTION\nFrames: 301\nFrame Time: 0.0333333333\n"
            + "".join(f"{(i * 11 % 31) / 20} 0 0 0 0 0 0 0 0\n" for i in range(301))
        )
        with editor(folder, backend, "--motion", str(motion)) as app:
            check_viewer(app)
    print(
        "PASS: animation ranges, decoded frame order, cancel, retry and playback restoration"
    )


if __name__ == "__main__":
    main()
