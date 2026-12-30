"""Check WebGPU through the regular KangEngine Python extension."""

import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import kangengine as ke
from kangengine._core import _ke


def check_frame_retry(graphics_backend_type, *, hide_ui=False):
    class RetryApp(ke.App):
        rejected_stage = ""

        def pre_render(self):
            if self.rejected_stage == "pre_render":
                raise RuntimeError("Rejected test frame")

        def render(self):
            if self.rejected_stage == "render":
                raise RuntimeError("Rejected test frame")

        def post_render(self):
            if self.rejected_stage == "post_render":
                raise RuntimeError("Rejected test frame")

    app = RetryApp()
    try:
        app.initialize(width=128, height=96, hide_ui=hide_ui, headless=True,
                       graphics_backend_type=graphics_backend_type)
        for stage in ("post_render", "render", "pre_render"):
            app.rejected_stage = stage
            try:
                app.draw_frame()
            except RuntimeError as error:
                assert str(error) == "Rejected test frame", error
            else:
                raise AssertionError("Callback failure did not propagate")
            assert not app.in_frame
            app.rejected_stage = ""
            app.draw_frame()
            app.check_error()
        print(f"PASS: {graphics_backend_type} frame retry after callback errors")
    finally:
        app.close()


def check_headless_rendering():
    app = ke.App()
    app.initialize(
        width=128,
        height=96,
        hide_ui=True,
        headless=True,
        graphics_backend_type=ke.render.BackendType.WEBGPU,
    )
    try:
        renderer = app.get_renderer()
        renderer.set_profiler_enabled(enabled=True)
        app.set_vsync(enabled=True)
        assert not app.get_vsync()
        assert app.graphics_backend_type == ke.render.BackendType.WEBGPU
        assert renderer.capabilities["screen_picking"]
        assert renderer.capabilities["selection_outline"]
        assert renderer.capabilities["skinning"]
        app.set_camera_view(position=[0, 0, 4], target=[0, 0, 0])
        material = app.create_pbr_material(base_color=[0.02, 0.8, 0.02, 1])
        material.unlit = True
        surface = app.scene.add_mesh(
            "/cube", ke.geometry.create_cube_data(1.5), material
        )
        app.draw_frame()
        green = app.read_rgb_pixels()
        center = tuple(size // 2 for size in green.shape[:2])
        assert green.dtype == np.uint8 and green.shape[2] == 3
        assert int(green[center][1]) > int(green[center][2]) + 50
        np.testing.assert_array_equal(app.read_rgb_pixels(flip_y=False), green[::-1])
        assert app.read_rgb_pixels_resized(width=31, height=23).shape == (23, 31, 3)

        material.base_color = [0.02, 0.02, 0.8, 1]
        app.draw_frame()
        blue = app.read_rgb_pixels()
        assert int(blue[center][2]) > int(blue[center][1]) + 50
        surface.remove()
        app.draw_frame()
        empty = app.read_rgb_pixels().copy()
        assert not np.array_equal(blue, empty)

        # Debug geometry and text should share the scene's MSAA pass.
        def submissions():
            return sum(s.path == "submit" for s in renderer.latest_frame_profile().samples)

        empty_submits = submissions()
        assert empty_submits > 0
        app.debug.overlay.lines("/line", [[-0.5, 0, 0]], [[0.5, 0, 0]], width=6)
        app.draw_frame()
        assert submissions() == empty_submits
        assert not np.array_equal(empty, app.read_rgb_pixels())
        app.debug.overlay.remove_all()
        app.draw_frame()
        np.testing.assert_array_equal(empty, app.read_rgb_pixels())
        # Verify font rendering independently of the debug line.
        app.debug.screen_text.set("/text", "WebGPU", ke.Vec2(12, 12))
        app.draw_frame()
        assert submissions() == empty_submits
        assert not np.array_equal(empty, app.read_rgb_pixels())
        app.debug.screen_text.remove_all()
        app.draw_frame()
        np.testing.assert_array_equal(empty, app.read_rgb_pixels())
        paths = [sample.path for sample in renderer.latest_frame_profile().samples]
        assert "render/clear" not in paths and "render/final_resolve" not in paths
        assert "device/end_frame" in paths
        assert "webgpu/process_events" in paths
        assert "webgpu/acquire_surface" not in paths and "present" not in paths
        print(
            "PASS: Python WebGPU App, scene resources, materials, capture, debug/text and removal"
        )
    finally:
        app.close()


def check_retained_textures():
    # Present before closing. A headless device has no swapchain to drain.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "paint.ppm"
        path.write_bytes(b"P6\n1 1\n255\nRGB")
        app = ke.App()
        app.initialize(width=160, height=120, hide_ui=True,
                       graphics_backend_type=ke.render.BackendType.WEBGPU)
        try:
            sync = app.load_texture(path)
            request = app.load_texture_async(path, srgb=True)
            for _ in range(200):
                app.draw_frame()
                if request.done():
                    break
            uploaded = request.result()
            assert uploaded is not sync
            app.draw_frame()
        finally:
            app.close()
        # Both wrappers outlive the display. Dropping them must be safe.
        del request, uploaded, sync
        print("PASS: WebGPU texture lifetime after window close")


def main(*, headless_only=False):
    print(f"Extension: {_ke.__file__}")
    check_frame_retry(ke.render.BackendType.WEBGPU, hide_ui=True)
    check_headless_rendering()
    if headless_only:
        return
    check_retained_textures()
    check_frame_retry(ke.render.BackendType.WEBGPU)
    check_frame_retry(ke.render.BackendType.OPENGL)

    # Reuse the ownership, deformation, and UI contracts on WebGPU.
    skin_smoke = (
        Path(__file__).resolve().parents[2] / "visual/skinned_instance_smoke.py"
    )
    runpy.run_path(str(skin_smoke))["main"](
        graphics_backend_type=ke.render.BackendType.WEBGPU
    )
    ui_smoke = Path(__file__).resolve().parents[1] / "ui_image_smoke.py"
    runpy.run_path(str(ui_smoke))["main"](
        graphics_backend_type=ke.render.BackendType.WEBGPU
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless-only", action="store_true")
    main(headless_only=parser.parse_args().headless_only)
