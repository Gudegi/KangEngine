"""Check staged texture uploads, cancellation and cache identity on the native renderer."""

from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

import kangengine as ke


def finish(app, batch):
    for frame in range(200):
        if batch.advance():
            return frame
        assert not batch.advance(), "Uploaded twice during the same frame"
        app.draw_frame()
    raise AssertionError(batch.progress())


def check_uploads(app, tasks, root):
    # Odd RGB stride, asymmetric rows and non-primary colors expose both
    # orientation mistakes and accidental sRGB conversion.
    pixels = np.zeros((7, 5, 3), dtype=np.uint8)
    pixels[:3] = (242, 92, 68)
    pixels[3:] = (30, 130, 226)
    source = root / "pattern.png"
    reference = root / "reference.png"
    Image.fromarray(pixels).save(source)
    reference.write_bytes(source.read_bytes())
    baseline = len(app.resources)

    cancelled = ke.tasks.TextureBatch(app, tasks, bytes_per_frame=20)
    cancelled.add(source, srgb=True)
    cancelled.add(source, flip=False)
    for _ in range(100):
        assert not cancelled.advance()
        if cancelled.progress() == ("uploading", 1, 2):
            break
        app.draw_frame()
    else:
        raise AssertionError("Missing partial upload")
    app.draw_frame()
    assert not cancelled.advance()
    cancelled.cancel()
    assert cancelled.progress()[0] == "cancelled"
    assert len(app.resources) == baseline

    bad = ke.tasks.TextureBatch(app, tasks)
    bad.add(root / "missing.png")
    try:
        finish(app, bad)
    except RuntimeError as exc:
        assert "missing.png" in str(exc)
    else:
        raise AssertionError("Expected a decode error")
    assert bad.progress()[0] == "failed" and len(app.resources) == baseline

    batch = ke.tasks.TextureBatch(app, tasks, bytes_per_frame=20)
    for flip in (True, False):
        for srgb in (True, False):
            batch.add(source, flip=flip, srgb=srgb)
    batch.add(source, srgb=True)
    assert finish(app, batch) >= 27
    assert batch.progress() == ("ready", 4, 4)
    assert len(app.resources) == baseline + 4
    source.unlink()

    app.set_light_intensity(0)
    app.set_light_ambient(ke.Vec3(0, 0, 0))
    app.set_camera_view((0, 0, 2), (0, 0, 0))
    material = app.create_pbr_material(
        base_color=ke.Vec4(0, 0, 0, 1), emissive_color=ke.Vec3(1, 1, 1),
        emissive_strength=1,
    )
    app.scene.add_mesh(
        "/patch", ke.geometry.create_plane_data(4, ke.UpAxis.Z), material
    )

    def render(texture):
        material.emissive_texture = texture
        app.draw_frame()
        output = root / "frame.png"
        assert app.write_pixels_png(path=str(output), flip_y=True)
        return np.asarray(Image.open(output).convert("RGB"))

    observed = {}
    for flip in (True, False):
        for srgb in (True, False):
            texture = app.load_texture(source, flip=flip, srgb=srgb)
            single = root / f"single-{flip}-{srgb}.png"
            single.write_bytes(reference.read_bytes())
            request = app.load_texture_async(single, flip=flip, srgb=srgb)
            for _ in range(200):
                app.draw_frame()
                if request.done():
                    break
            assert request.result() is app.load_texture(single, flip=flip, srgb=srgb)
            assert texture is app.load_texture(source, flip=flip, srgb=srgb)
            assert (texture.width, texture.height) == (5, 7)
            expected = render(app.load_texture(reference, flip=flip, srgb=srgb))
            observed[flip, srgb] = render(texture)
            np.testing.assert_allclose(render(request.result()), expected, atol=1)
            np.testing.assert_allclose(observed[flip, srgb], expected, atol=1)
    assert not np.array_equal(observed[True, True], observed[False, True])
    assert not np.array_equal(observed[True, True], observed[True, False])
    cached = ke.tasks.TextureBatch(app, tasks)
    cached.add(source, srgb=True)
    assert cached.advance()
    assert cached.progress() == ("ready", 0, 0)


def main(*, graphics_backend_type=ke.render.BackendType.OPENGL):
    app: ke.App = ke.App()
    app.initialize(
        width=96, height=96, hide_ui=True, headless=True,
        graphics_backend_type=graphics_backend_type,
    )
    try:
        with tempfile.TemporaryDirectory() as tmp, ke.tasks.BackgroundTasks() as tasks:
            check_uploads(app, tasks, Path(tmp))
        print("PASS staged textures, cancellation, retry, sRGB, flip and cache")
    finally:
        app.close()


if __name__ == "__main__":
    main()
