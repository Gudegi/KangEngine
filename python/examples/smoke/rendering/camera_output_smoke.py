"""Verify camera-sized stills and video frames independently of the viewport."""

from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np

import kangengine as ke
from kangengine.app.mcp.control import camera_get
from webgpu.remote_ui_smoke import isolated_preferences

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from kangengine_editor.editor import Editor, parse_args


def check_output(app, folder):
    app.set_video_recording_dir(folder)
    app.set_camera_view(position=[0, -5, 0], target=[0, 0, 0])
    app.get_camera().set_fov(45)
    mesh = ke.geometry.create_cube_data(0.6)
    modes = ke.render.AlphaMode
    for name, height, color, mode in (
        ("Top", 0.85, [1, 0, 0.25, 0.6], modes.OPAQUE),
        ("Center", 0, [0, 1, 0, 0.5], modes.BLEND),
        ("Bottom", -0.85, [0, 0, 1, 0.6], modes.MASK),
    ):
        material = app.create_pbr_material(base_color=color)
        material.unlit = True
        view = app.scene.add_mesh(f"/{name}", mesh, material)
        view.prim.set_local_translation(ke.Vec3(0, 0, height))
        view.set_alpha_mode(mode, cutoff=0.5)

    for _ in range(4):
        app.update_and_draw()
    output = app.output
    camera = camera_get(app)
    viewport = app.read_rgb_pixels().copy()
    assert viewport.shape == (720, 1280, 3)
    for size in ((1, 720), (1280, 8193)):
        with np.testing.assert_raises_regex(ValueError, "2 to 8192"):
            output._sync_camera(app, size)

    def save(name, width, height, transparent, frame=None):
        app.set_video_recording_resolution(width, height)
        output.capture.filename_prefix = name
        output.transparent_png = transparent
        output.request_image(frame)
        app.update_and_draw()
        assert output.status.startswith("Saved "), output.status
        path = folder / (f"{name}.png" if frame is None else f"{name}_{frame:06d}.png")
        pixels = imageio.imread(path)
        assert pixels.shape == (height, width, 4 if transparent else 3)
        top, bottom = (
            pixels[height * 3 // 10, width // 2],
            pixels[height * 7 // 10, width // 2],
        )
        np.testing.assert_allclose(top[:2], [255, 0], atol=2)
        np.testing.assert_allclose(bottom[:3], [0, 0, 255], atol=2)
        if transparent:
            assert pixels[0, 0, 3] == 0 and top[3] == bottom[3] == 255
            np.testing.assert_allclose(
                pixels[height // 2, width // 2], [0, 255, 0, 128], atol=2
            )
            # The centered cube's front face is 0.6 units wide at depth 4.7.
            span = height * 0.6 / (2 * 4.7 * np.tan(np.deg2rad(45 / 2)))
            row = pixels[height // 2, :, 1]
            col = pixels[:, width // 2, 1]
            np.testing.assert_allclose(
                [np.count_nonzero(row), np.count_nonzero(col)], span, atol=2
            )
        return pixels

    rgb = save("wide", 1920, 1080, False)
    app.select_prim(view.prim)
    np.testing.assert_array_equal(rgb, save("selected", 1920, 1080, False, 7))
    app.clear_selection()
    large = save("large", 3840, 2160, True)
    # A partial material alpha must not brighten an opaque sample.
    np.testing.assert_array_equal(large[648, 1920, :3], rgb[324, 960])
    square = save("square", 513, 513, True, 8)
    prim = app.scene.define_prim("/capture", ke.scene.PrimType.CAMERA)
    prim.set_local_translation(ke.Vec3(0, -5, 0))
    prim.set_local_rotation_axis_angle(ke.Vec3(1, 0, 0), np.pi / 2)
    prim.add_camera_component().set_perspective(45, 0.1, 100)
    rgba = np.empty((2, *square.shape), dtype=np.uint8)
    app.render_camera_batch(["/capture", "/capture"], out=rgba)
    for image in rgba:
        np.testing.assert_array_equal(image, square)
    assert output.format == "PNG Sequence"
    with ke.recording.VideoRecorder(retain_frames=True) as recorder:
        with np.testing.assert_raises_regex(ValueError, "even"):
            output.write_video_frame(app, recorder)
        assert recorder.get_num_frames() == 0

    # RGB animation frames and PNGs share the same camera and post-processing.
    app.set_video_recording_resolution(1920, 1080)
    assert output.format == "MP4"
    clip = folder / "camera.mp4"
    with ke.recording.VideoRecorder(
        output_path=clip, fps=24, retain_frames=True
    ) as recorder:
        output.write_video_frame(app, recorder)
        np.testing.assert_array_equal(recorder.get_frames()[0], rgb)
    with imageio.get_reader(clip) as reader:
        assert reader.get_data(0).shape == rgb.shape

    app.update_and_draw()
    assert (app.get_render_width(), app.get_render_height()) == (1280, 720)
    assert camera_get(app) == camera
    np.testing.assert_array_equal(app.read_rgb_pixels(), viewport)


def main():
    with isolated_preferences() as folder:
        app = Editor(parse_args(["--workspace", "Rendering"]))
        try:
            backend = (
                ke.render.BackendType.WEBGPU
                if "--webgpu" in sys.argv
                else ke.render.BackendType.OPENGL
            )
            app.initialize(
                width=1280,
                height=720,
                headless=True,
                up_axis=ke.UpAxis.Z,
                graphics_backend_type=backend,
            )
            app.setup()
            check_output(app, folder)
        finally:
            app.close()
    print("PASS: camera output sizes, orientation, alpha, MP4 and viewport restoration")


if __name__ == "__main__":
    main()
