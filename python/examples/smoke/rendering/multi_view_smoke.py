"""Check batched color, depth, normals and instance IDs against known surfaces."""

import argparse

import numpy as np

import kangengine as ke


def check_readback(app, paths):
    # A one-pixel RGB row has no fourth byte for alpha, even at the array tail.
    guarded = np.full((len(paths) + 2, 1, 1, 3), 37, np.uint8)
    app.render_camera_batch(paths, out=guarded[1:-1])
    assert (guarded[[0, -1]] == 37).all()
    np.testing.assert_array_equal(guarded[1], guarded[-2])

    # Span a full staging buffer and a short tail with odd, padded rows.
    for channels, count in ((3, 5), (4, 6)):
        images = np.empty((count, 830, 969, channels), np.uint8)
        reference = np.empty_like(images[:1])
        order = (paths * 2)[:count]
        app.render_camera_batch(order, out=images)
        for path in paths[:2]:
            app.render_camera_batch([path], out=reference)
            for i, actual in enumerate(order):
                if actual == path:
                    np.testing.assert_array_equal(images[i], reference[0])

    # Expansion to three floats per normal must preserve the final partial chunk.
    normals = np.empty((*images.shape[:3], 3), np.float32)
    app.render_camera_batch(order, normals=normals)
    assert np.any(normals[0]) and not np.array_equal(normals[0], normals[1])
    for i in range(3):
        np.testing.assert_array_equal(normals[i], normals[i + 3])


def check_surfaces(app, paths, cube, rgb):
    shape = rgb.shape[:3]
    depth = np.empty(shape, np.float32)
    normals = np.empty((*shape, 3), np.float32)
    segmentation = np.empty(shape, np.int32)
    outputs = dict(depth=depth, normals=normals, segmentation=segmentation)
    color = np.empty_like(rgb)
    app.render_camera_batch(paths, out=color, **outputs)
    np.testing.assert_array_equal(color, rgb)
    label = cube.segmentation_id()
    assert label > 0 and set(np.unique(segmentation)) == {0, label}
    hit = segmentation != 0
    assert hit[0, 24, 48] and not hit[0, 52, 48]
    assert (depth[~hit] == 0).all() and (normals[~hit] == 0).all()
    np.testing.assert_allclose(np.linalg.norm(normals[hit], axis=-1), 1, atol=1e-5)
    # A fronto-parallel plane has constant axial depth even away from center.
    np.testing.assert_allclose(depth[0, hit[0]], 3.5, atol=1e-5)
    np.testing.assert_allclose(normals[0, 24, 48], [0, 0, 1], atol=1e-4)
    assert (normals[1, :, :, 0] > 0.99).any()
    assert not np.array_equal(depth[0], depth[1])
    for image in outputs.values():
        np.testing.assert_array_equal(image[0], image[2])

    # Every subset must preserve the same values without a color target.
    for mask in range(1, 8):
        subset = {name: np.empty_like(image) for i, (name, image) in enumerate(outputs.items())
                  if mask & (1 << i)}
        app.render_camera_batch(paths, shadows=False, **subset)
        for name, value in subset.items():
            np.testing.assert_array_equal(value, outputs[name])
    with np.testing.assert_raises(ValueError):
        app.render_camera_batch(paths)
    with np.testing.assert_raises(ValueError):
        app.render_camera_batch(paths, depth=depth, normals=normals[:, :-1].copy())
    with np.testing.assert_raises(ValueError):
        app.render_camera_batch(paths, depth=depth, segmentation=depth.view(np.int32))
    with np.testing.assert_raises(TypeError):
        app.render_camera_batch(paths, depth=segmentation)
    with np.testing.assert_raises(TypeError):
        app.render_camera_batch(paths, normals=normals[:, ::-1])
    segmentation.setflags(write=False)
    with np.testing.assert_raises(ValueError):
        app.render_camera_batch(paths, segmentation=segmentation)

    # Look from behind with different clipping planes. World -Z is the
    # lower hemisphere of the normal encoding, including the exact pole.
    back = app.scene.define_prim("/back", ke.scene.PrimType.CAMERA)
    back.set_local_translation(ke.Vec3(0, 0.45, -3))
    back.set_local_rotation_axis_angle(ke.Vec3(0, 1, 0), np.pi)
    back.add_camera_component().set_perspective(55, 0.01, 500)
    app.render_camera_batch(["/back"], depth=depth[:1], normals=normals[:1])
    np.testing.assert_allclose(depth[0, 35, 48], 2.5, atol=1e-5)
    np.testing.assert_allclose(normals[0, 35, 48], [0, 0, -1], atol=1e-4)

    # A masked foreground object must reveal the same rear surface in all outputs.
    front = app.scene.add_mesh("/front", ke.geometry.create_cube_data(1),
                               app.create_pbr_material(base_color=[1, 1, 1, 1]))
    front.prim.set_local_translation(ke.Vec3(0, 0.45, 1.5))
    front.set_alpha_mode(ke.render.AlphaMode.MASK)
    front.set_base_color([1, 1, 1, 0])
    segmentation.setflags(write=True)
    app.render_camera_batch(paths, **outputs)
    assert segmentation[0, 24, 48] == label
    np.testing.assert_allclose(depth[0, 24, 48], 3.5, atol=1e-5)
    front.set_base_color([1, 1, 1, 1])
    front.prim.set_local_rotation_axis_angle(ke.Vec3(0, 1, 0), np.pi / 6)
    app.render_camera_batch(paths, **outputs)
    assert segmentation[0, 24, 48] == front.segmentation_id() != label
    np.testing.assert_allclose(normals[0, 24, 48], [0.5, 0, np.sqrt(0.75)], atol=1e-4)
    # A separate opacity map uses red even when the texture's alpha is opaque.
    cutout = app.create_texture(np.array([[[0, 255, 255, 255]]], np.uint8))
    front.set_material(app.create_pbr_material(opacity_texture=cutout))
    app.render_camera_batch(paths, **outputs)
    assert segmentation[0, 24, 48] == label
    np.testing.assert_allclose(depth[0, 24, 48], 3.5, atol=1e-5)
    front.remove()


def check_tiles(app, paths):
    # Odd dimensions, repeated cameras and a partial strip. Guard both ends
    # because the last strip has room for more rows than the caller supplied.
    app.set_bloom(True, threshold=0.15, intensity=0.6, iterations=2)
    try:
        for count, height, channels in ((67, 71, 3), (4, 120, 4), (1, 480, 4), (4, 120, 4)):
            order = [paths[i % len(paths)] for i in range(count)]
            shape = (count + 2, height, 97)
            buffers = dict(
                out=np.full((*shape, channels), 17, np.uint8),
                depth=np.full(shape, 17, np.float32),
                normals=np.full((*shape, 3), 17, np.float32),
                segmentation=np.full(shape, 17, np.int32),
            )
            views = {key: data[1:-1] for key, data in buffers.items()}
            app.render_camera_batch(order, tiled=True, **views)
            for data in buffers.values():
                assert (data[[0, -1]] == 17).all()

            for path in set(order):
                reference = {key: np.empty_like(v[:1]) for key, v in views.items()}
                app.render_camera_batch([path], **reference)
                for i, item in enumerate(order):
                    if item != path:
                        continue
                    for key, data in views.items():
                        if key in ("depth", "normals"):
                            np.testing.assert_allclose(data[i], reference[key][0], atol=1e-5)
                        else:
                            np.testing.assert_array_equal(data[i], reference[key][0])
    finally:
        app.set_bloom(False)


def check_gpu_culling(app, material):
    # Exercise both halves of the visibility mask, a second workgroup-sized
    # chunk and a short tail. Labels must still reference the original rows.
    renderer = app.get_renderer()
    assert renderer.gpu_frustum_culling is None
    batch = app.scene.add_mesh(
        "/culling", ke.geometry.create_cube_data(0.4), material,
        transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
    )
    poses = np.tile(np.eye(4, dtype=np.float32), (131, 1, 1))
    poses[:, 3, 0] = 500
    rows = [0, 31, 32, 63, 64, 130]
    poses[rows, 3, 0] = np.linspace(-1.5, 1.5, len(rows))
    poses[32, 0, 0] = -1.3
    poses[63, 1, 1] = 2.5
    batch.set_transform_buffer(poses, sync_policy=ke.render.ExternalSyncPolicy.VERSIONED, version=1)
    # A second draw exercises nonzero offsets in every compacted stream.
    other = app.scene.add_mesh(
        "/other", ke.geometry.create_cube_data(0.6), material,
        transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
    )
    extra = np.eye(4, dtype=np.float32)[None]
    extra[0, 3, 1] = 1
    other.set_transform_buffer(extra, sync_policy=ke.render.ExternalSyncPolicy.VERSIONED, version=1)
    app.get_scene_render_system().set_instance_colors(other.component, [[1, 0, 0, 1]])
    paths = ["/away", "/rig/a", "/rig/b", "/rig/a"]
    shape = (len(paths), 96, 128)

    def capture(tiled):
        images = dict(out=np.empty((*shape, 3), np.uint8), depth=np.empty(shape, np.float32),
                      normals=np.empty((*shape, 3), np.float32), segmentation=np.empty(shape, np.int32))
        app.render_camera_batch(paths, shadows=False, tiled=tiled, **images)
        return images

    for tiled in (False, True):
        renderer.gpu_frustum_culling = False
        reference = capture(tiled)
        renderer.gpu_frustum_culling = True
        images = capture(tiled)
        assert not images["segmentation"][0].any()
        expected_ids = {batch.segmentation_id(i) for i in rows}
        expected_ids.add(other.segmentation_id())
        assert set(np.unique(images["segmentation"][1])) == {0, *expected_ids}
        for key, expected in reference.items():
            np.testing.assert_array_equal(images[key], expected)

        # RGB alone has no preceding surface pass to prepare the next frustum.
        app.render_camera_batch(paths, out=images["out"], shadows=False, tiled=tiled)
        np.testing.assert_array_equal(images["out"], reference["out"])

    # The first strip has no rows for the second mesh. Its input must still
    # be available when the last camera selects both meshes.
    other.set_view_environments([1])
    labels = np.empty((65, 48, 64), np.int32)
    app.render_camera_batch(["/rig/a"] * len(labels), env_ids=[0] * 64 + [1],
                            tiled=True, segmentation=labels)
    assert other.segmentation_id() not in labels[:-1]
    assert set(np.unique(labels[-1])) == {0, *expected_ids}
    other.remove()
    batch.remove()
    if app.graphics_backend_type == ke.render.BackendType.WEBGPU:
        check_culling_capacity(app, material)
    renderer.gpu_frustum_culling = None


def check_culling_capacity(app, material):
    mesh = app.scene.add_mesh(
        "/capacity", ke.geometry.create_cube_data(1), material,
        transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
    )
    poses = np.tile(np.eye(4, dtype=np.float32), (32769, 1, 1))
    poses[1:, 3, 0] = 500
    depth = np.empty((65, 32, 32), np.float32)
    paths = ["/rig/a"] * len(depth)

    # Growing from 70 to 80 MiB must not bind 140 MiB on a 128 MiB device.
    mesh.set_transform_buffer(poses[:20480], sync_policy=ke.render.ExternalSyncPolicy.VERSIONED, version=1)
    for count in (56, 64, 1):
        app.render_camera_batch(paths[:count], depth=depth[:count], tiled=True)
        np.testing.assert_allclose(depth[:count, 16, 16], 3.5, atol=1e-5)

    # The full strip exceeds the binding limit even without growth. Its tail fits.
    mesh.set_transform_buffer(poses, sync_policy=ke.render.ExternalSyncPolicy.VERSIONED, version=2)
    for env_ids in (None, [0] * len(paths)):
        app.render_camera_batch(paths, depth=depth, env_ids=env_ids, tiled=True)
        np.testing.assert_allclose(depth[:, 16, 16], 3.5, atol=1e-5)

    # Filtering can bring the same strip back within budget.
    mesh.set_view_environments([0] + [1] * (len(poses) - 1))
    app.render_camera_batch(paths, depth=depth, env_ids=[0, 2] * 32 + [0], tiled=True)
    np.testing.assert_allclose(depth[::2, 16, 16], 3.5, atol=1e-5)
    assert not depth[1::2].any()
    mesh.remove()


def check_environments(app):
    material = app.create_pbr_material(base_color=[1, 1, 1, 1])
    material.unlit = True
    mesh = ke.geometry.create_cube_data(0.6)
    batch = app.scene.add_mesh(
        "/rows", mesh, material, transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
    )
    poses = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    poses[2, 3, 0] = 1.1
    batch.set_transform_buffer(
        poses, sync_policy=ke.render.ExternalSyncPolicy.VERSIONED, version=1,
    )
    system = app.get_scene_render_system()
    system.set_instance_colors(batch.component, [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]])
    paths = ["/rig/a"] * 4
    ids = [2, 9, 99, 2]
    out = np.empty((4, 96, 128, 3), np.uint8)
    original = np.empty_like(out[:1])
    app.render_camera_batch(paths[:1], out=original)
    app.draw_frame()
    viewport = app.read_rgb_pixels()

    # Overlapping rows and a disjoint blue row must retain their source colors.
    with np.testing.assert_raises(ValueError):
        batch.set_view_environments([0, -1, 1])
    batch.set_view_environments([9, 2, 9])
    labels = np.empty(out.shape[:3], np.int32)
    app.render_camera_batch(paths, env_ids=ids, segmentation=labels)
    a, b, c = [batch.segmentation_id(i) for i in range(3)]
    assert len({a, b, c, 0}) == 4
    with np.testing.assert_raises(IndexError):
        batch.segmentation_id(3)
    np.testing.assert_array_equal(labels[:, 48, 64], [b, a, 0, b])
    np.testing.assert_array_equal(labels[:, 48, 96], [0, c, 0, 0])
    app.render_camera_batch(paths, env_ids=ids, out=out, shadows=False)
    np.testing.assert_array_equal(out[0], out[3])
    assert out[0, 48, 64, 1] > out[0, 48, 64, 0] + 50
    assert out[1, 48, 64, 0] > out[1, 48, 64, 1] + 50
    assert out[1, 48, 96, 2] > out[1, 48, 96, 0] + 50
    np.testing.assert_array_equal(out[0, :, 84:], out[2, :, 84:])
    rgba = np.empty((*out.shape[:3], 4), np.uint8)
    app.render_camera_batch(paths, env_ids=ids, out=rgba, segmentation=labels, shadows=False)
    np.testing.assert_array_equal(labels[:, 48, 64], [b, a, 0, b])
    np.testing.assert_array_equal(rgba[0], rgba[3])
    np.testing.assert_array_equal(rgba[:, 48, 64, 3], [255, 255, 0, 255])
    np.testing.assert_array_equal(rgba[:, 48, 96, 3], [0, 255, 0, 0])
    tiled = np.empty_like(rgba)
    tiled_ids = np.empty_like(labels)
    app.render_camera_batch(paths, env_ids=ids, out=tiled, segmentation=tiled_ids,
                            shadows=False, tiled=True)
    np.testing.assert_array_equal(tiled, rgba)
    np.testing.assert_array_equal(tiled_ids, labels)
    np.testing.assert_array_equal(app.read_rgb_pixels(), viewport)
    hit = app.raycast(ke.Vec3(1.1, 0, 4), ke.Vec3(0, 0, -1))
    assert hit.hit and hit.instance_index == 2
    for invalid in ([], [-1], [2, 9]):
        with np.testing.assert_raises(ValueError):
            app.render_camera_batch(paths[:1], env_ids=invalid, out=out[:1])
    batch.set_view_environments([4])
    previous = out.copy()
    with np.testing.assert_raises_regex(ValueError, "instance transforms"):
        app.render_camera_batch(paths, env_ids=ids, out=out)
    np.testing.assert_array_equal(out, previous)
    app.draw_frame()
    np.testing.assert_array_equal(app.read_rgb_pixels(), viewport)
    app.render_camera_batch(paths[:1], out=out[:1])
    np.testing.assert_array_equal(out[:1], original)
    batch.set_view_environments([])
    app.render_camera_batch(paths[:1], env_ids=[99], out=out[:1])
    np.testing.assert_array_equal(out[:1], original)
    # Resizing an external buffer must not expose inactive rows or renumber live ones.
    batch.set_transform_buffer(poses[:1], sync_policy=ke.render.ExternalSyncPolicy.VERSIONED,
                               version=2)
    app.render_camera_batch(paths[:1], segmentation=labels[:1])
    assert batch.segmentation_id() == a
    with np.testing.assert_raises(IndexError):
        batch.segmentation_id(2)
    batch.set_transform_buffer(poses, sync_policy=ke.render.ExternalSyncPolicy.VERSIONED,
                               version=3)
    app.render_camera_batch(paths[:1], segmentation=labels[:1])
    assert labels[0, 48, 96] == batch.segmentation_id(2) == c
    batch.remove()

    # Shared rows survive both visible-row compaction and a render-policy split.
    left, shared, right = views = [
        app.scene.add_mesh(path, mesh, material) for path in ("/left", "/shared", "/right")
    ]
    for view, x in zip(views, (-1.1, 0, 1.1)):
        view.prim.set_local_translation(ke.Vec3(x, 0, 0))
    left.set_view_environments([2])
    right.set_view_environments([9])
    assert system.shares_batch(left.component, right.component)
    app.render_camera_batch(paths, env_ids=ids, segmentation=labels)
    center_id, right_id = shared.segmentation_id(), right.segmentation_id()
    np.testing.assert_array_equal(labels[:, 48, 64], [center_id] * len(ids))
    np.testing.assert_array_equal(labels[:, 48, 96], [0, right_id, 0, 0])
    with np.testing.assert_raises(ValueError):
        shared.set_view_environments([2, 9])
    app.render_camera_batch(paths, env_ids=ids, out=out)
    assert (out[:, 48, 64] > 150).all()
    np.testing.assert_array_equal(out[0, :, 64:], out[2, :, 64:])
    np.testing.assert_array_equal(out[1, :, :64], out[2, :, :64])
    assert not np.array_equal(out[0], out[2]) and not np.array_equal(out[1], out[2])
    saved = out.copy()
    left.set_visible(False)
    app.draw_frame()
    with np.testing.assert_raises_regex(RuntimeError, "capture segmentation again"):
        shared.segmentation_id()
    app.render_camera_batch(paths, env_ids=ids, segmentation=labels)
    assert shared.segmentation_id() == center_id and right.segmentation_id() == right_id
    np.testing.assert_array_equal(labels[:, 48, 96], [0, right_id, 0, 0])
    app.render_camera_batch(paths, env_ids=ids, out=out)
    np.testing.assert_array_equal(out[0], saved[2])
    np.testing.assert_array_equal(out[1], saved[1])
    left.set_visible(True)
    right.set_casts_shadow(False)
    app.render_camera_batch(paths, env_ids=ids, out=out)
    np.testing.assert_array_equal(out, saved)
    for view in views:
        view.remove()


def check_shadows(app):
    # Both casters are outside the camera frustum. Only their shadows are visible.
    app.set_light_direction([-0.825, 0, -1])
    app.set_light_intensity(3)
    material = app.create_pbr_material(base_color=[0.7, 0.7, 0.7, 1])
    receiver = app.scene.add_mesh("/receiver", ke.geometry.create_cube_data(1), material)
    receiver.prim.set_local_scale(ke.Vec3(5, 5, 0.1))
    receiver.set_casts_shadow(False)
    casters = app.scene.add_mesh(
        "/casters", ke.geometry.create_cube_data(0.45), material,
        transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
    )
    poses = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    poses[:, 3, :3] = [[1.65, 0.55, 2], [1.65, -0.55, 2]]
    system = app.get_scene_render_system()
    system.update_instances(casters.component, poses)
    casters.set_view_environments([9, 2])
    paths = ["/rig/a"] * 3
    out = np.empty((3, 96, 128, 3), np.uint8)
    app.render_camera_batch(paths, env_ids=[2, 9, 99], out=out)
    for i in range(2):
        assert (out[2].astype(int) - out[i] > 15).sum() > 30
    assert not np.array_equal(out[0], out[1])

    # Shadowless views must ignore the previous depth map and preserve the viewport.
    app.set_active_scene_camera(app.scene.get_prim_at_path(paths[0]))
    app.draw_frame()
    viewport = app.read_rgb_pixels()
    images = np.empty_like(out)
    for ids in ([2, 9, 99], None):
        app.render_camera_batch(paths, env_ids=ids, out=images, shadows=False)
        for image in images:
            np.testing.assert_array_equal(image, out[2])
    np.testing.assert_array_equal(app.read_rgb_pixels(), viewport)
    app.draw_frame()
    np.testing.assert_array_equal(app.read_rgb_pixels(), viewport)
    for tiled in (False, True):
        app.render_camera_batch(paths, env_ids=[2, 9, 99], out=images, shadows=True, tiled=tiled)
        np.testing.assert_array_equal(images, out)

    # Each filtered image must match a scene containing only that caster.
    reference = np.empty_like(out[:1])
    for i, row in enumerate((1, 0)):
        system.update_instances(casters.component, poses[row:row + 1])
        app.render_camera_batch(paths[:1], out=reference)
        np.testing.assert_array_equal(out[i], reference[0])
    # The shadow mask needs the same row offset for alpha as for transforms.
    system.update_instances(casters.component, poses)
    casters.set_alpha_mode(ke.render.AlphaMode.MASK)
    system.set_instance_colors(casters.component, [[1, 1, 1, 0], [1, 1, 1, 1]])
    for tiled in (False, True):
        app.render_camera_batch(paths, env_ids=[2, 9, 99], out=images, tiled=tiled)
        np.testing.assert_array_equal(images, out[[0, 2, 2]])
    casters.set_casts_shadow(False)
    app.render_camera_batch(paths[:1], out=reference)
    np.testing.assert_array_equal(out[2], reference[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--webgpu", action="store_true")
    types = ke.render.BackendType
    backend = types.WEBGPU if parser.parse_args().webgpu else types.OPENGL
    app = ke.App()
    try:
        app.initialize(width=97, height=71, hide_ui=True, headless=True,
                       graphics_backend_type=backend)
        renderer = app.get_renderer()
        assert renderer.capabilities["multi_view_rgb"]
        assert renderer.capabilities["multi_view_rgba"]
        assert renderer.capabilities["view_surfaces"]
        assert renderer.capabilities["view_environments"]
        assert renderer.capabilities["view_shadows"]
        assert renderer.capabilities["view_tiles"]
        material = app.create_pbr_material(base_color=[0.05, 0.8, 0.1, 1])
        material.unlit = True
        cube = app.scene.add_mesh("/cube", ke.geometry.create_cube_data(1), material)
        cube.prim.set_local_translation(ke.Vec3(0, 0.45, 0))
        rig = app.scene.define_prim("/rig", ke.scene.PrimType.XFORM)
        rig.set_local_translation(ke.Vec3(0, 0, 4))
        paths = ["/rig/a", "/rig/b", "/rig/a"]
        for path, x, fov in zip(paths[:2], (0, 1), (45, 60)):
            prim = app.scene.define_prim(path, ke.scene.PrimType.CAMERA)
            prim.set_local_translation(ke.Vec3(x, 0, 0))
            prim.add_camera_component().set_perspective(fov, 0.1, 100)

        # No initial draw or activation is required. Odd widths exercise row pitch.
        out = np.empty((len(paths), 71, 97, 3), dtype=np.uint8)
        app.render_camera_batch(paths, out=out)
        assert not app.has_active_scene_camera()
        np.testing.assert_array_equal(out[0], out[2])
        assert not np.array_equal(out[0], out[1])
        assert not np.array_equal(out[0], out[0, ::-1])

        # Share one lens across optical poses without moving the authored camera.
        poses = np.array([[0, 0, 4, 1, 0, 0, 0], [1, 0, 4, 1, 0, 0, 0]], np.float32)
        mounted = np.empty_like(out[:2])
        app.render_camera_batch([paths[0]] * 2, out=mounted, optical_poses=poses, shadows=False)
        assert not np.array_equal(mounted[0], mounted[1])
        reference = np.empty_like(mounted)
        app.render_camera_batch([paths[0]] * 2, out=reference, shadows=False)
        np.testing.assert_array_equal(mounted[0], reference[0])
        np.testing.assert_array_equal(reference[0], reference[1])
        with np.testing.assert_raises(ValueError):
            app.render_camera_batch(paths[:2], out=mounted, optical_poses=poses[:1])
        with np.testing.assert_raises(TypeError):
            app.render_camera_batch(paths[:2], out=mounted, optical_poses=poses.astype(np.float64))
        poses[1, 3:] = 0
        with np.testing.assert_raises_regex(ValueError, "unit quaternion"):
            app.render_camera_batch(paths[:2], out=mounted, optical_poses=poses)
        for i, path in enumerate(paths[:2]):
            app.set_active_scene_camera(app.scene.get_prim_at_path(path))
            app.draw_frame()
            # HiDPI windows can round odd pixel sizes to whole logical points.
            size = (app.get_render_height(), app.get_render_width())
            if i == 0 and size != out.shape[1:3]:
                out = np.empty((len(paths), *size, 3), dtype=np.uint8)
                app.render_camera_batch(paths, out=out)
            np.testing.assert_array_equal(out[i], app.read_rgb_pixels())
        check_readback(app, paths)
        check_surfaces(app, paths, cube, out)
        check_tiles(app, paths)

        # A fully culled batch must return for the next camera, even in depth mode.
        away = app.scene.define_prim("/away", ke.scene.PrimType.CAMERA)
        away.set_local_translation(ke.Vec3(100, 0, 4))
        away.add_camera_component()
        modes = ke.render.RenderViewMode
        renderer.set_view_mode(modes.DEPTH)
        other = np.empty_like(out)
        app.render_camera_batch(["/away", *paths[:2]], out=other)
        assert renderer.view_mode == modes.DEPTH
        renderer.set_view_mode(modes.RGB)
        np.testing.assert_array_equal(other[1:], out[:2])
        assert not np.array_equal(other[0], other[1])

        # A failed last camera must not overwrite even the first slice.
        saved = out.copy()
        with np.testing.assert_raises_regex(ValueError, "perspective camera"):
            app.render_camera_batch([*paths[:2], "/cube"], out=out)
        with np.testing.assert_raises(ValueError):
            app.render_camera_batch(paths, out=out[:2])
        with np.testing.assert_raises(ValueError):
            app.render_camera_batch(paths, out=np.empty((*out.shape[:3], 2), np.uint8))
        with np.testing.assert_raises(TypeError):
            app.render_camera_batch(paths, out=out[:, :, ::-1])
        with np.testing.assert_raises(TypeError):
            app.render_camera_batch(paths, out=out.astype(np.float32))
        out.setflags(write=False)
        with np.testing.assert_raises(ValueError):
            app.render_camera_batch(paths, out=out)
        out.setflags(write=True)
        np.testing.assert_array_equal(out, saved)

        # Scene changes must be visible without advancing the main camera.
        viewport = app.read_rgb_pixels()
        cube.prim.set_local_translation(ke.Vec3(-0.5, 0.45, 0))
        app.render_camera_batch(paths, out=out)
        assert not np.array_equal(out[0], saved[0])
        np.testing.assert_array_equal(out[0], out[2])
        resized = np.empty((1, 39, 55, 3), dtype=np.uint8)
        app.render_camera_batch(paths[:1], out=resized)
        assert app.active_scene_camera_path() == paths[1]
        np.testing.assert_array_equal(app.read_rgb_pixels(), viewport)
        app.draw_frame()
        np.testing.assert_array_equal(app.read_rgb_pixels(), out[1])

        # Reuse versioned simulation poses across disjoint frusta and calls.
        cube.remove()
        batch = app.scene.add_mesh(
            "/batch", ke.geometry.create_cube_data(1), material,
            transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
        )
        poses = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
        poses[0, 3, 1] = 0.45
        poses[1, 3, 0] = 100
        source = poses.copy()
        batch.set_transform_buffer(
            poses, sync_policy=ke.render.ExternalSyncPolicy.VERSIONED, version=1,
        )
        app.render_camera_batch([paths[0], "/away", paths[0]], out=out)
        np.testing.assert_array_equal(out[0], saved[0])
        np.testing.assert_array_equal(out[2], saved[0])
        assert not np.array_equal(out[1], out[0])
        app.render_camera_batch(["/away"], out=other[:1])
        np.testing.assert_array_equal(other[0], out[1])
        np.testing.assert_array_equal(poses, source)

        # Rejected maps must preserve the published version, including after a resize request.
        handle = app.get_scene_render_system()._handle(batch.component)
        for count in (0, [1, 0]):
            with np.testing.assert_raises_regex(ValueError, "unique"):
                renderer.map_renderable_cuda_transform_buffers([handle, handle], count, 0)
        if backend == types.WEBGPU:
            # Reject an empty second destination even when CUDA sharing is available.
            empty = app.scene.add_mesh(
                "/empty", ke.geometry.create_cube_data(1), material,
                transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
            )
            second = app.get_scene_render_system()._handle(empty.component)
            with np.testing.assert_raises_regex(
                (RuntimeError, ValueError), "cannot map|Invalid WebGPU CUDA transform destination"
            ):
                renderer.map_renderable_cuda_transform_buffers([handle, second], [512, 0], 0)
            empty.remove()
        app.render_camera_batch(paths[:1], out=out[:1])
        np.testing.assert_array_equal(out[0], saved[0])
        batch.remove()
        check_gpu_culling(app, material)
        renderer.gpu_frustum_culling = True
        check_environments(app)
        check_shadows(app)
        renderer.gpu_frustum_culling = None
        print("PASS", backend, "batch color, depth, normals, instance IDs and isolated shadows")
    finally:
        app.close()


if __name__ == "__main__":
    main()
