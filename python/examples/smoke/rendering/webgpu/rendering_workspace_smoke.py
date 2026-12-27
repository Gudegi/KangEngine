"""Check the Rendering workspace with real camera pixels and live video."""

from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

import imageio.v2 as imageio
import numpy as np

import kangengine as ke
from kangengine.app.mcp.control import camera_get
from remote_ui_smoke import (
    capture, click, click_button, isolated_preferences, pointer, press, widget_position,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
from kangengine_editor.editor import Editor, parse_args


def settle(app):
    for _ in range(3):
        app.update_and_draw()


def check_framing(preview, saved):
    # Compare the cube's silhouette independently of antialiasing and shadows.
    def silhouette(image):
        background = image[0, 0].astype(float)
        return np.max(np.abs(image - background), axis=2) > 20

    rows, cols = np.indices(preview.shape[:2])
    sample = silhouette(saved)[
        ((rows + 0.5) * saved.shape[0] / preview.shape[0]).astype(int),
        ((cols + 0.5) * saved.shape[1] / preview.shape[1]).astype(int),
    ]
    assert sample.mean() > 0.02
    assert np.mean(sample != silhouette(preview)) < 0.01


def shortcut(app):
    click(app, 500, 410)  # Give the viewport keyboard focus.
    app.send_key_event(key=ke.keys.LEFT_SHIFT, down=True)
    press(app, ke.keys.T)
    app.send_key_event(key=ke.keys.LEFT_SHIFT, down=False)
    app.update_and_draw()


def check_output(app, folder):
    output = app.output
    app.set_video_recording_dir(folder)
    output.capture.filename_prefix = "cube"
    app.scene.add_mesh(
        "/Cube", ke.geometry.create_cube_data(1), app.create_pbr_material()
    )
    app.set_camera_view(position=[2, -3, 2], target=[0, 0, 0])
    app.get_camera().set_fov(48)
    app.set_render_hz(30)
    settle(app)
    layout = app._panel_layout
    for name in (
        "Camera View", "Render Result", "Render Output", "Render Settings",
        "Timeline", "Scene", "Inspector",
    ):
        assert layout.is_panel_open(name)

    # The standalone panel must show its own errors even if Render Output is closed.
    with (
        patch.object(ke.imgui, "button", return_value=True),
        patch.object(ke.imgui, "text_wrapped") as text,
        patch.object(app, "toggle_video_recording", side_effect=OSError("disk full")),
    ):
        app._draw_panel("Recording")
        text.assert_any_call("disk full")

    # Set output FPS independently, then stop the panel recording with Shift+T.
    x, y = widget_position(app, "FPS", "_combo")
    click(app, x + 8, y + 10)
    click(app, x + 8, y + 36)
    assert output.capture.recording_fps(app) == 24 and app.get_render_hz() == 30
    click_button(app, "Start recording")
    assert app.is_video_recording() and not output.recording_error
    settle(app)
    shortcut(app)
    assert not app.is_video_recording()
    path = app.get_video_recording_path()
    assert path.parent == folder and path.name.startswith("cube_")
    with imageio.get_reader(path) as reader:
        assert reader.get_meta_data()["fps"] == 24
        assert reader.get_data(0).shape == (900, 1440, 3)
    shortcut(app)
    assert app.is_video_recording()
    click_button(app, "Stop recording")
    assert not app.is_video_recording() and app.get_video_recording_path() != path

    with chdir(folder):
        click(app, 500, 410)
        press(app, ke.keys.T)
    (screenshot,) = (folder / "tmp").glob("*.png")
    assert imageio.imread(screenshot).shape == (900, 1440, 3)

    # The preview's own aspect and debug overlays must not leak into PNGs.
    def image(name):
        output.capture.filename_prefix = name
        output.request_image()
        app.update_and_draw()
        path = folder / f"{name}.png"
        assert path.exists(), output.status
        return imageio.imread(path)

    click_button(app, "Save PNG", colored=True)
    wide = imageio.imread(folder / "cube.png")
    assert wide.shape == (1080, 1920, 3) and wide.std() > 5
    check_framing(capture(app)[631:815, 8:336], wide)
    with chdir(folder):
        click(app, 18, 540)  # Use Camera View's independent FHD capture.
        click(app, 190, 588)
        click(app, 18, 540)
    (camera_png,) = (folder / "tmp/camera_view").glob("camera_view_*.png")
    np.testing.assert_array_equal(imageio.imread(camera_png), wide)
    click(app, 18, 516)  # Lock the viewport camera.
    app.set_camera_view(position=[4, 2, 1], target=[0, 0, 0])
    np.testing.assert_array_equal(wide, image("locked"))
    click(app, 18, 516)
    assert not np.array_equal(wide, image("unlocked"))

    # A camera under a transformed parent must still match the viewport.
    parent = app.scene.define_prim("/cameras", ke.scene.PrimType.XFORM)
    parent.set_local_translation(ke.Vec3(1, 2, 3))
    click(app, 56, 492)
    prim = app.scene.get_prim_at_path(app.active_scene_camera_path())
    camera = prim.get_camera_component()
    np.testing.assert_allclose(np.asarray(camera.position()), [4, 2, 1], atol=1e-5)
    assert camera.vertical_fov_degrees() == 48
    scene_view = image("scene")
    click(app, 110, 516)  # Thirds are drawn only in ImGui.
    app.set_camera_view(position=[1, -4, 3], target=[0, 0, 0])
    np.testing.assert_array_equal(scene_view, image("held"))
    assert output.status.startswith("Saved")
    output.request_image()
    app.update_and_draw()
    np.testing.assert_array_equal(imageio.imread(folder / "held_1.png"), scene_view)
    click(app, 110, 516)

    # Changing the Inspector's active camera cannot relabel a locked shot.
    click(app, 18, 516)
    label = capture(app)[459:477, 10:206].copy()
    app.clear_active_scene_camera()
    settle(app)
    np.testing.assert_array_equal(label, capture(app)[459:477, 10:206])
    np.testing.assert_array_equal(scene_view, image("locked_scene"))
    click(app, 18, 516)
    assert not np.array_equal(scene_view, image("viewport"))
    assert app.set_active_scene_camera(prim)

    # An App API change must be picked up without editing any output fields.
    app.set_video_recording_resolution(512, 512)
    app.log_debug_points("/point", [[0, 0, 0]], [[1, 0, 0, 1]], 40, overlay=True)
    square = image("square")
    assert square.shape == (512, 512, 3)
    output.include_debug = True
    debug = image("debug")
    assert np.count_nonzero(debug != square) > 100
    output.include_debug = False
    np.testing.assert_array_equal(image("clean"), square)
    settle(app)
    check_framing(capture(app)[559:887, 8:336], square)
    assert (app.get_render_width(), app.get_render_height()) == (1440, 900)

    def toggle_transparency():
        # A long temporary path in the save message can push the checkbox below the panel.
        output.status = ""
        x, y = widget_position(app, "Transparent PNG", "checkbox")
        click(app, x + 8, y + 8)

    toggle_transparency()
    assert output.transparent_png
    assert image("transparent")[0, 0, 3] == 0
    toggle_transparency()
    np.testing.assert_array_equal(image("opaque"), square)

    # Compare the preset widget and manual exposure after returning to this tab.
    click(app, 60, 54)  # Render Settings
    # The preview must follow the API even while Render Output is behind another tab.
    app.set_video_recording_resolution(640, 360)
    settle(app)
    assert output._camera_settings[:2] == (640, 360)
    app.set_video_recording_resolution(512, 512)
    settle(app)
    assert output._camera_settings[:2] == (512, 512)
    click(app, 152, 82)
    click(app, 44, 124)
    click(app, 134, 130)
    settle(app)
    click(app, 500, 410)
    before = capture(app)[74:90, 8:66].copy()
    adjusted = image("adjusted")
    assert not np.array_equal(square, adjusted)
    layout.select_workspace("Layout")
    settle(app)
    layout.select_workspace("Rendering")
    settle(app)
    assert layout.is_panel_open("Renderer Debug")
    assert layout.is_panel_open("Performance")
    np.testing.assert_array_equal(before, capture(app)[74:90, 8:66])
    np.testing.assert_array_equal(adjusted, image("restored"))
    click(app, 193, 54)  # Render Output

    # The prior perspective FOV cannot affect orthographic shadow cascades.
    camera.set_orthographic(3, 0.1, 50)
    ortho = image("ortho")
    camera.set_perspective(80, 0.1, 50)
    camera.set_orthographic(3, 0.1, 50)
    np.testing.assert_array_equal(ortho, image("ortho_again"))

    # Prime a different shadow map before each non-RGB viewport capture.
    renderer = app.get_renderer()
    modes = ke.render.RenderViewMode
    for mode in (modes.DEPTH, modes.NORMALS, modes.OBJECT_IDS):
        camera.set_perspective(75, 0.1, 50)
        settle(app)
        renderer.set_view_mode(mode)
        camera.set_orthographic(3, 0.1, 50)
        np.testing.assert_array_equal(ortho, image(f"ortho_{mode.name}"))
        assert renderer.view_mode == mode
        renderer.set_view_mode(modes.RGB)

    edit = app.open_motion()
    edit._seek(45)
    output.format = "MP4"
    output.step = 2
    settle(app)
    assert output.capture.recording_fps(app) == 24
    click_button(app, "Match source speed", colored=True)
    settle(app)
    assert output.capture.recording_fps(app) == 15
    output.step = 1
    click_button(app, "Match source speed", colored=True)
    settle(app)
    assert output.capture.recording_fps(app) == 30 and edit.frame == 45
    output.format = "PNG Sequence"
    output.capture.filename_prefix = "walk"
    settle(app)
    assert app.timeline_frame() == edit.frame == 45
    click_button(app, "Save frame 45", colored=True)
    app.update_and_draw()
    assert (folder / "walk_000045.png").exists(), output.status
    assert edit.frame == 45
    saved = output.results.latest
    assert saved.frame == 45 and saved.texture is None

    # A failed save must not leave a pending request or block the next image.
    app.set_video_recording_dir(folder / "blocked")
    output.request_image()
    (folder / "blocked").touch()
    app.update_and_draw()
    assert output.pending is None and "blocked" in output.status
    assert output.results.latest is saved
    app.set_video_recording_dir(folder)
    assert image("retry").shape == (512, 512, 3)

    # The unedited original has the same pose with its IK handle and trail hidden.
    clean = image("edited")
    output.include_debug = True
    assert np.count_nonzero(image("helpers") != clean) > 100
    output.include_debug = False
    edit.review.view = "A Original"
    settle(app)
    np.testing.assert_array_equal(image("original"), clean)
    edit.review.view = "B Edited"
    settle(app)


def check_results(app, folder):
    output = app.output
    results = output.results
    edit = app.tools["Edit"]
    camera = camera_get(app)
    active = app.active_scene_camera_path()
    edits = edit.document.edits
    textures = len(app.textures)
    # The wide result cannot pan vertically at the zoom used below.
    app.set_video_recording_resolution(640, 360)
    output.request_image()
    app.update_and_draw()
    app.set_video_recording_resolution(512, 512)
    app.set_background_color([0.85, 0.12, 0.18, 1])
    output.request_image()
    app.update_and_draw()
    assert results.previous.frame == results.latest.frame == 45
    assert results.latest.texture is results.previous.texture is None

    def preview():
        settle(app)
        return capture(app)[596:892, 14:330]

    click(app, 155, 441)  # Render Result
    latest = preview()
    assert results.latest.texture is not None, results.latest.error
    assert results.previous.texture is None
    click(app, 102, 466)  # B
    previous = preview()
    assert np.count_nonzero(previous != latest) > 1000
    click(app, 18, 466)  # A
    np.testing.assert_array_equal(preview(), latest)
    app.send_pointer_event(x=170, y=730, buttons=0, wheel_y=2)
    zoomed = preview()
    assert np.count_nonzero(zoomed != latest) > 1000
    click(app, 102, 466)
    assert np.count_nonzero(preview() != previous) > 1000
    click(app, 18, 466)
    np.testing.assert_array_equal(preview(), zoomed)
    pointer(app, 170, 730, 1)
    pointer(app, 205, 750, 1)
    pointer(app, 205, 750, 0)
    panned = preview()
    assert np.count_nonzero(panned != zoomed) > 1000
    click(app, 102, 466)
    assert np.count_nonzero(preview() != panned) > 1000
    click(app, 18, 466)
    np.testing.assert_array_equal(preview(), panned)
    click(app, 18, 560)  # Fit
    np.testing.assert_array_equal(preview(), latest)
    app._panel_layout.select_workspace("Layout")
    settle(app)
    app._panel_layout.select_workspace("Rendering")
    np.testing.assert_array_equal(preview(), latest)
    click(app, 52, 441)  # Camera View
    assert camera_get(app) == camera and app.active_scene_camera_path() == active
    assert edit.frame == 45 and edit.document.edits is edits
    assert len(app.textures) == textures

    # A missing file must not trigger repeated decoding or affect the live view.
    edit._seek(46)
    output.request_image()
    app.update_and_draw()
    assert results.latest.frame == 46 and results.previous is None
    path = results.latest.path
    moved = path.rename(folder / "moved.png")
    click(app, 155, 441)
    settle(app)
    assert results.latest.error and results.latest.texture is None
    moved.rename(path)
    with patch.object(ke.imgui, "button", return_value=True) as retry:
        results.draw(app)
        retry.assert_called_once_with("Retry")
    settle(app)
    assert results.latest.texture is not None
    app.open_motion()._seek(46)
    output.request_image()
    app.update_and_draw()
    assert results.latest.frame == 46 and results.previous is None
    app.load_scene(folder / "empty.kscene")
    assert results.latest is results.previous is None


def main():
    # The fixed Camera View and Render Result probes use the 14 px Dracula layout.
    with isolated_preferences(font_size=14, theme=0) as folder:
        app = Editor(parse_args(["--workspace", "Rendering"]))
        try:
            app.initialize(
                width=1440,
                height=900,
                headless=True,
                up_axis=ke.UpAxis.Z,
                graphics_backend_type=ke.render.BackendType.WEBGPU,
            )
            app.setup()
            app.save_scene(folder / "empty.kscene")
            check_output(app, folder)
            check_results(app, folder)
        finally:
            app.close()
    print("PASS: output framing, camera lock, live recording and render settings")


if __name__ == "__main__":
    main()
