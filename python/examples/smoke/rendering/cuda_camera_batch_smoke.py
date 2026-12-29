"""Compare CUDA camera outputs with the native CPU path on both graphics backends."""

import argparse

import numpy as np
import torch

import kangengine as ke


def compare(app, count, height, width, channels, *, subsets=False, tiled=False):
    paths = ["/camera"] * count
    ids = [i % 3 for i in range(count)]
    shape = (count, height, width)
    host = dict(
        out=np.empty((*shape, channels), np.uint8),
        depth=np.empty(shape, np.float32),
        normals=np.empty((*shape, 3), np.float32),
        segmentation=np.empty(shape, np.int32),
    )
    app.render_camera_batch(paths, env_ids=ids, tiled=tiled, **host)
    if count > 2:
        assert host["depth"][0].any() and not host["depth"][2].any()
        assert not np.array_equal(host["segmentation"][0], host["segmentation"][1])

    # Shadows, color and surfaces have different atlas limits. Compare each
    # device output exactly against the corresponding CPU viewport placement.
    surfaces = host
    if tiled:
        surfaces = {k: np.empty_like(v) for k, v in host.items() if k != "out"}
        app.render_camera_batch(paths, env_ids=ids, tiled=True, **surfaces)
        np.testing.assert_array_equal(surfaces["segmentation"], host["segmentation"])
        np.testing.assert_allclose(surfaces["depth"], host["depth"], atol=1e-6)
        # Changing atlas placement can move a derivative across one octahedral
        # quantization bin. Matching layouts below must still agree precisely.
        np.testing.assert_allclose(surfaces["normals"], host["normals"], atol=5.5e-5)
        app.render_camera_batch(paths, env_ids=ids, shadows=False, tiled=True, **host)

    producer = torch.cuda.Stream()
    consumer = torch.cuda.current_stream()
    with torch.cuda.stream(producer):
        tensors = {k: torch.empty_like(torch.from_numpy(v), device="cuda")
                   for k, v in host.items()}
        # Warm every attachment before checking reuse across different output sets.
        app.render_camera_batch(paths, env_ids=ids, tiled=tiled, **tensors)
        alias = torch.from_dlpack(tensors["depth"])
        assert alias.data_ptr() == tensors["depth"].data_ptr()
        for mask in (range(1, 16) if subsets else (15,)):
            requested = {k: v for i, (k, v) in enumerate(tensors.items()) if mask & (1 << i)}
            for value in tensors.values():
                value.fill_(17)
            allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
            app.render_camera_batch(paths, env_ids=ids, shadows=False, tiled=tiled, **requested)
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
            reference = host if "out" in requested else surfaces
            for name, value in tensors.items():
                if name not in requested:
                    assert (value == 17).all()
                elif name == "normals":
                    np.testing.assert_allclose(value.cpu().numpy(), reference[name], atol=2e-6)
                else:
                    np.testing.assert_array_equal(value.cpu().numpy(), reference[name])

        # Leave graphics and CUDA work queued while transferring ownership.
        app.render_camera_batch(paths, env_ids=ids, tiled=tiled, depth=alias)
        ready = producer.record_event()
    consumer.wait_event(ready)
    snapshot = alias.clone()
    app.render_camera_batch(paths, env_ids=ids[::-1], tiled=tiled, depth=alias)
    np.testing.assert_array_equal(snapshot.cpu().numpy(), surfaces["depth"])
    expected = host["depth"][::-1]
    if tiled:
        # A different viewport offset can change floating-point interpolation.
        expected = np.empty_like(host["depth"])
        app.render_camera_batch(paths, env_ids=ids[::-1], tiled=True, depth=expected)
    np.testing.assert_array_equal(alias.cpu().numpy(), expected)
    return snapshot, surfaces["depth"]


def check_quality(app):
    paths = ["/camera"] * 65
    ids = [i % 3 for i in range(len(paths))]
    args = dict(camera_paths=paths, env_ids=ids, tiled=True, shadows=False)
    baseline = np.empty((len(paths), 64, 64, 3), np.uint8)
    host = np.empty_like(baseline)
    gpu = torch.empty(baseline.shape, device="cuda", dtype=torch.uint8)
    app.render_camera_batch(out=baseline, **args)
    for msaa, postprocess in ((False, True), (True, False), (False, False), (True, True)):
        options = dict(args, msaa=msaa, postprocess=postprocess)
        app.render_camera_batch(out=host, **options)
        app.render_camera_batch(out=gpu, **options)
        np.testing.assert_array_equal(gpu.cpu().numpy(), host)
        assert not np.array_equal(host[0], host[2])
        for i, index in enumerate(ids):
            np.testing.assert_allclose(host[i], host[index], atol=1)
        assert np.array_equal(host, baseline) == (msaa and postprocess)
    with np.testing.assert_raises(ValueError):
        app.render_camera_batch(out=np.empty((*host.shape[:-1], 4), np.uint8), postprocess=False, **args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--webgpu", action="store_true")
    types = ke.render.BackendType
    backend = types.WEBGPU if parser.parse_args().webgpu else types.OPENGL
    app = ke.App()
    try:
        app.initialize(width=97, height=71, hide_ui=True, headless=True,
                       graphics_backend_type=backend)
        assert app.get_renderer().capabilities["view_cuda"]
        camera = app.scene.define_prim("/camera", ke.scene.PrimType.CAMERA)
        camera.set_local_translation(ke.Vec3(0, 0, 4))
        camera.add_camera_component().set_perspective(45, 0.1, 100)
        mesh = ke.geometry.create_cube_data(1)
        material = app.create_pbr_material(base_color=[0.3, 0.6, 0.9, 1])
        material.unlit = True
        for i in range(2):
            view = app.scene.add_mesh(f"/cube_{i}", mesh, material)
            view.prim.set_local_translation(ke.Vec3(0, 0.25, i))
            view.prim.set_local_rotation_axis_angle(ke.Vec3(0, 1, 0), np.pi / 6)
            view.set_view_environments([i])

        snapshot, expected = compare(app, 5, 71, 97, 3, subsets=True)
        # Span a staging chunk, its short tail and a subsequent smaller frame.
        compare(app, 7, 340, 561, 4)
        compare(app, 67, 71, 97, 4, subsets=True, tiled=True)
        material.unlit = False
        # Six 2x2 atlases span two CUDA transfers, ending on a partial tile grid.
        compare(app, 23, 381, 499, 3, tiled=True)
        check_quality(app)
        material.unlit = True
        compare(app, 1, 53, 81, 3)
        depth = torch.empty((1, 53, 81), device="cuda")
        with np.testing.assert_raises(TypeError):
            app.render_camera_batch(["/camera"], depth=depth.cpu())
        with np.testing.assert_raises(TypeError):
            app.render_camera_batch(["/camera"], depth=depth, segmentation=np.empty(depth.shape, np.int32))
        with np.testing.assert_raises(TypeError):
            app.render_camera_batch(["/camera"], depth=depth.transpose(1, 2))
        with np.testing.assert_raises(TypeError):
            app.render_camera_batch(["/camera"], segmentation=depth)
        with np.testing.assert_raises(ValueError):
            app.render_camera_batch(["/camera"], depth=depth, segmentation=depth.view(torch.int32))
        with np.testing.assert_raises(ValueError):
            app.render_camera_batch(["/camera"], depth=depth.requires_grad_())
    finally:
        app.close()
    np.testing.assert_array_equal(snapshot.cpu().numpy(), expected)
    print("PASS: CUDA camera batches, stream order, DLPack, buffer reuse and ownership")


if __name__ == "__main__":
    main()
