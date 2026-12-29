"""Check bounded asynchronous RGB capture and NumPy ownership without a window."""

import time

import numpy as np

import kangengine as ke


def wait_for_image(renderer):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = renderer.poll_image()
        if result is not None:
            return result
        time.sleep(0.001)
    raise AssertionError("Image readback did not complete")


def main():
    app = ke.App()
    try:
        app.initialize(width=73, height=51, hide_ui=True, headless=True,
                       graphics_backend_type=ke.render.BackendType.WEBGPU)
        renderer = app.get_renderer()
        assert renderer.capabilities["async_image_readback"]
        assert renderer.poll_image() is None
        try:
            renderer.request_image()
        except RuntimeError as error:
            assert "No completed scene frame" in str(error)
        else:
            raise AssertionError("Capture accepted before rendering")

        app.set_camera_view(position=[0, 0, 4], target=[0, 0, 0])
        material = app.create_pbr_material(base_color=[0.1, 0.8, 0.2, 1])
        material.unlit = True
        cube = app.scene.add_mesh("/cube", ke.geometry.create_cube_data(1), material)
        cube.prim.set_local_translation(ke.Vec3(0, 0.4, 0))
        app.draw_frame()
        expected = app.read_rgb_pixels()
        assert not np.array_equal(expected, expected[::-1])
        ids = [renderer.request_image(flip_y=flip) for flip in (True, False, True)]
        assert all(request_id is not None for request_id in ids)
        assert renderer.request_image() is None
        # A synchronous read must not consume a pending recording frame.
        np.testing.assert_array_equal(app.read_rgb_pixels(False), expected[::-1])
        camera = app.scene.define_prim("/capture", ke.scene.PrimType.CAMERA)
        camera.set_local_translation(ke.Vec3(0, 0, 4))
        camera.add_camera_component()
        views = np.empty((2, 27, 39, 4), dtype=np.uint8)
        app.render_camera_batch(["/capture", "/capture"], out=views)
        np.testing.assert_array_equal(views[0], views[1])
        assert views[0, :, :, 3].max() == 255
        assert renderer.request_image() is None
        app.resize_headless(width=39, height=27)

        # Polling alone must complete; no simulation/draw is needed.
        images = [wait_for_image(renderer) for _ in ids]
        for (request_id, pixels), expected_id, flip in zip(images, ids, (True, False, True)):
            assert request_id == expected_id
            assert pixels.dtype == np.uint8 and pixels.flags.c_contiguous
            np.testing.assert_array_equal(pixels, expected if flip else expected[::-1])
        assert renderer.poll_image() is None

        material.base_color = [0.8, 0.1, 0.2, 1]
        app.draw_frame()
        assert (app.get_width(), app.get_height()) == (39, 27)
        next_id = renderer.request_image()
        request_id, new_pixels = wait_for_image(renderer)
        assert request_id == next_id and next_id > ids[-1]
        assert new_pixels.shape == (27, 39, 3)
        assert not np.array_equal(new_pixels, expected)
        np.testing.assert_array_equal(images[0][1], expected)
        assert renderer.request_image() is not None
    finally:
        app.close()
    np.testing.assert_array_equal(images[0][1], expected)
    print("PASS: asynchronous RGB pixels, row order, capacity, reuse and lifetime")


if __name__ == "__main__":
    main()
