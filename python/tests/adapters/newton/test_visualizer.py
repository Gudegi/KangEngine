"""Check embedded and standalone Newton render ownership."""

import os
from unittest.mock import patch

import kangengine as ke
import newton
import numpy as np
import pytest
import torch
import warp as wp

from kangengine.adapters.newton import NewtonVisualizer, NewtonViewer
from kangengine.utils.warp import stream_from_torch


pytestmark = pytest.mark.skipif(
    os.environ.get("KANGENGINE_TEST_VIEWER") != "1", reason="Requires a display"
)


def test_embedded_release_keeps_app_and_other_geometry_alive():
    builder = newton.ModelBuilder()
    body = builder.add_body()
    builder.add_shape_box(body, hx=0.5, hy=0.5, hz=0.5)
    model = builder.finalize(device="cpu")
    app = ke.App()
    app.initialize(
        width=128,
        height=128,
        headless=True,
        renderer=os.environ.get("KANGENGINE_TEST_RENDERER", "native"),
    )
    try:
        other = app.scene.add_mesh(
            path="/other",
            mesh_data=ke.geometry.create_cube_data(0.2),
            material=app.create_standard_materials().pbr,
        )
        visualizer = NewtonVisualizer(app)
        visualizer.set_model(model)
        state = model.state()
        with patch.object(app, "draw_frame") as draw:
            visualizer.log_state(state)
            visualizer.end_frame()
            draw.assert_not_called()
        assert visualizer._instances
        app.draw_frame()
        visualizer.release()
        visualizer.release()
        assert visualizer.model is None
        assert not visualizer._instances
        assert not app.should_close()
        assert other.prim.is_visible()
        app.draw_frame()
    finally:
        app.close()


def test_standalone_viewer_owns_and_closes_app():
    viewer = NewtonViewer(
        width=128,
        height=128,
        headless=True,
        renderer=os.environ.get("KANGENGINE_TEST_RENDERER", "native"),
    )
    try:
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_sphere(body, radius=0.3)
        model = builder.finalize(device="cpu")
        viewer.set_model(model)
        assert viewer.app.get_external_force_drag_enabled()
        viewer.begin_frame(0.0)
        viewer.log_state(model.state())
        viewer.end_frame()
        assert viewer.is_running()
        viewer.show_joints = True
        viewer.log_state(model.state())
        assert viewer.app.physics_inspector.joint_frames_visible
        viewer.show_joints = False
        viewer.log_state(model.state())
        assert not viewer.app.physics_inspector.joint_frames_visible
    finally:
        viewer.close()
    viewer.close()
    assert viewer.app is None


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_inspector_colliders_com_and_state_swap(device):
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.begin_world()
    inertia = wp.mat33(1, 0, 0, 0, 1, 0, 0, 0, 1)
    root = builder.add_link(
        mass=1, com=wp.vec3(0.5, 0, 0), inertia=inertia, lock_inertia=True
    )
    child = builder.add_link(mass=3, inertia=inertia, lock_inertia=True)
    builder.add_shape_box(root, hx=0.2, hy=0.3, hz=0.4)
    builder.add_shape_capsule(child, radius=0.1, half_height=0.5)
    builder.add_articulation(
        [
            builder.add_joint_free(root),
            builder.add_joint_fixed(
                root,
                child,
                child_xform=wp.transform(wp.vec3(0, 0.25, 0), wp.quat_identity()),
            ),
        ]
    )
    builder.end_world()
    model = builder.finalize(device=device)
    app = ke.App()
    app.initialize(
        width=128,
        height=128,
        headless=True,
        up_axis=ke.UpAxis.Z,
        renderer=os.environ.get("KANGENGINE_TEST_RENDERER", "native"),
    )
    visualizer = NewtonVisualizer(app)
    try:
        visualizer.set_model(model)
        visualizer.set_world_offsets((4, 0, 0))
        inspector = app.physics_inspector
        source = inspector.source
        state = model.state()
        state.body_q.assign(
            np.array(
                [
                    [1, 0, 1, 0, 0, np.sqrt(0.5), np.sqrt(0.5)],
                    [3, 0, 1, 0, 0, 0, 1],
                ],
                np.float32,
            )
        )

        # OFF does not query inspection metadata, poses, or COM positions.
        with (
            patch.object(
                source, "_snapshot_shapes", side_effect=AssertionError("OFF metadata")
            ),
            patch.object(source, "_poses", side_effect=AssertionError("OFF poses")),
        ):
            visualizer.log_state(state)
            app.draw_frame()
        assert source._com is None
        assert source._pose_buffers == {}

        # Inspecting a single instance must not initialize the debug display.
        body = source._reference(root)
        if model.device.is_cpu:
            shape, = source.body_info(body)["shapes"]
            assert shape["type"] == "box"
            assert source.body_motion(body) is not None
        else:
            with patch.object(wp.array, "numpy", side_effect=AssertionError("Readback")):
                assert not source.body_info(body)["available"]
                assert source.body_motion(body) is None
        assert source._shapes is None

        inspector.set_static_visible(True)
        inspector.set_dynamic_visible(True)
        assert len(inspector._dynamic_bodies) == 2
        poses, valid = source.body_poses(inspector._dynamic_bodies)
        assert valid.all()
        assert bool(getattr(poses, "is_cuda", False)) == (device == "cuda:0")
        actual = poses.cpu().numpy() if isinstance(poses, torch.Tensor) else poses
        np.testing.assert_allclose(actual[:, :3], [[1, 0, 1], [3, 0, 1]])
        if model.device.is_cuda:
            with patch.object(
                wp.array, "numpy", side_effect=AssertionError("Collider readback")
            ):
                source.body_poses(inspector._dynamic_bodies)
        capsule = next(s for s in source._shapes.values() if s["type"] == "capsule")
        axis = wp.quat_rotate(wp.quat(*capsule["local_pose"][3:]), wp.vec3(1, 0, 0))
        np.testing.assert_allclose(axis, [0, 0, 1], atol=1e-6)

        inspector.set_com_visible(bodies=True, articulations=True)
        centers, robots = source.com_positions()
        np.testing.assert_allclose(centers, [[1, 0.5, 1], [3, 0, 1]], atol=1e-6)
        np.testing.assert_allclose(robots, [[2.5, 0.125, 1]], atol=1e-6)
        assert source.com_positions()[0] is centers
        inspector.set_frames_visible(bodies=True, joints=True)
        body_frames, joint_frames = source.frame_poses()
        np.testing.assert_allclose(
            body_frames[:, :3], [[1, 0, 1], [3, 0, 1]], atol=1e-6
        )
        np.testing.assert_allclose(
            joint_frames[:, :3], [[1, 0, 1], [3, 0.25, 1]], atol=1e-6
        )
        assert source.frame_poses()[0] is body_frames
        assert source.frame_poses(bodies=False, joints=True)[0].shape == (0, 7)
        app.draw_frame()

        body, shape_idx = source.pick([1, 0, 4], [0, 0, -1], 10, False, True)
        assert body.body_idx == root
        assert shape_idx in source._shapes
        assert source.pick([1, 0, 4], [0, 0, -1], 1, False, True) is None
        static, _ = source.pick([7, 0, 4], [0, 0, -1], 10, True, False)
        assert static.body_idx == -1

        # Resolve a rendered ExternalBuffer instance without a second scene raycast.
        from types import SimpleNamespace

        batch = next(b for b in visualizer._shape_instances.values() if not b.static)
        view = visualizer._instances[batch.name].view
        selection = SimpleNamespace(
            hit=True, prim=view.prim, instance_index=0, handle=0
        )
        selected, identity = source.resolve_selection(selection)
        assert selected.body_idx == root and identity["env_id"] == 0

        # Ping-pong state buffers must not leave the inspector on the old pose.
        replacement = model.state()
        replacement.body_q.assign(
            np.array([[2, 0, 1, 0, 0, 0, 1], [4, 0, 1, 0, 0, 0, 1]], np.float32)
        )
        stream = wp.Stream(model.device) if model.device.is_cuda else None
        with wp.ScopedStream(stream):
            visualizer.log_state(replacement)
        app.draw_frame()
        np.testing.assert_allclose(
            source.com_positions()[1], [[3.625, 0, 1]], atol=1e-6
        )
        inspector.set_com_visible(bodies=False, articulations=False)
        inspector.set_frames_visible(bodies=False, joints=False)
        inspector.set_dynamic_visible(False)
        inspector.set_static_visible(False)
        with patch.object(source, "_poses", side_effect=AssertionError("OFF poses")):
            visualizer.log_state(state)
            app.draw_frame()
        visualizer.set_model(model)
        assert not body.valid
        assert inspector.source is not source
        assert not inspector.dynamic_visible
        visualizer.release()
        assert inspector.source is None
    finally:
        visualizer.release()
        app.close()


@pytest.mark.parametrize("backend", [ke.render.BackendType.OPENGL, ke.render.BackendType.WEBGPU])
def test_cuda_shape_batch_updates_and_storage(backend):
    """Refresh mixed mesh counts, live appearance and world filters on a reused batch."""
    world = newton.ModelBuilder()
    body = world.add_body()
    world.add_shape_box(body, color=(0., 1., 0.))
    for x in (-1., 1.):
        world.add_shape_sphere(
            body, radius=0.25, xform=wp.transform(wp.vec3(x, 0., 0.), wp.quat_identity()),
        )
    builder = newton.ModelBuilder()
    builder.replicate(world, world_count=2)
    model = builder.finalize(device="cuda:0")
    state = model.state()
    app = ke.App()
    app.initialize(width=128, height=128, headless=True, graphics_backend_type=backend)
    visualizer = NewtonVisualizer(app, allow_cuda_readback=True)
    try:
        visualizer.set_model(model, view_environments=True)
        visualizer.set_world_offsets((0., 0., 0.))
        camera = app.scene.define_prim("/top", ke.scene.PrimType.CAMERA)
        camera.set_local_translation(ke.Vec3(0, 0, 5))
        camera.add_camera_component().set_perspective(50., 0.1, 12.)
        rgb = np.empty((2, 64, 64, 3), dtype=np.uint8)
        depth = np.empty(rgb.shape[:3], dtype=np.float32)

        def capture():
            visualizer.log_state(state)
            app.render_camera_batch(["/top", "/top"], env_ids=[0, 1], out=rgb, depth=depth, shadows=False)

        with torch.inference_mode():
            capture()
        before = rgb.copy()
        assert np.all(depth[:, 32, 32] > 0.)
        packed = visualizer._shape_batch
        output = packed.output
        assert sorted(desc.count for desc in output.descriptors) == [2, 4]
        assert (output.host is None) == (backend == ke.render.BackendType.OPENGL)
        descriptors = tuple(output.descriptors)
        pointer = output.transforms.data_ptr()
        boxes = next(batch for batch in visualizer._instances.values() if batch.count == 2)
        spheres = next(batch for batch in visualizer._instances.values() if batch.count == 4)
        sphere_colors = spheres.colors
        with patch.object(packed, "_publish_appearance", side_effect=AssertionError("unchanged appearance")):
            capture()
        np.testing.assert_array_equal(before, rgb)

        # In-place updates must be visible on the producing stream with no recreation.
        colors = model.shape_color.numpy()
        colors[0] = (1., 0., 0.)
        alpha = model.shape_opacity.numpy()
        alpha[0] = 0.5
        with wp.ScopedStream(wp.Stream(model.device)):
            model.shape_color.assign(colors)
            model.shape_opacity.assign(alpha)
            capture()
        assert boxes.view.component.alpha_mode == ke.render.AlphaMode.BLEND
        np.testing.assert_array_equal(boxes.colors[0], [1., 0., 0., 0.5])
        assert spheres.colors is sphere_colors
        assert np.any(before[0] != rgb[0])
        np.testing.assert_array_equal(before[1], rgb[1])
        alpha[0] = 1.
        model.shape_opacity.assign(alpha)
        poses = state.body_q.numpy()
        poses[1, 0] = 5.
        # KELab can submit Warp kernels on the Torch default stream (handle zero).
        default = torch.cuda.default_stream(model.device.ordinal)
        with wp.ScopedStream(stream_from_torch(default)):
            state.body_q.assign(poses)
            capture()
        assert packed._producer.cuda_stream == default.cuda_stream
        if output.host is not None:
            torch.testing.assert_close(output.host, output.transforms.cpu(), atol=0., rtol=0.)
        assert boxes.view.component.alpha_mode == ke.render.AlphaMode.OPAQUE
        assert depth[0, 32, 32] > 0 and depth[1, 32, 32] == 0
        assert visualizer._shape_batch is packed and output.transforms.data_ptr() == pointer
        assert all(a is b and b.view.version == visualizer._frame_version
                   for a, b in zip(descriptors, output.descriptors))

        visualizer.show_visual = False
        visualizer.show_collision = False
        capture()
        assert not depth.any()
        visualizer.show_visual = True
        visualizer.set_visible_worlds([0])
        capture()
        assert depth[0, 32, 32] > 0 and not depth[1].any()
        assert sorted(desc.count for desc in visualizer._shape_batch.output.descriptors) == [1, 2]
    finally:
        visualizer.release()
        app.close()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_inspector_world_offsets_and_visibility(device):
    world = newton.ModelBuilder()
    body = world.add_body(xform=wp.transform(wp.vec3(1, 2, 3), wp.quat_identity()))
    world.add_shape_sphere(body, radius=0.2)
    world.add_shape_box(-1, hx=0.2, hy=0.3, hz=0.4)
    builder = newton.ModelBuilder()
    builder.replicate(world, world_count=3)
    model = builder.finalize(device=device)
    app = ke.App()
    app.initialize(
        width=128,
        height=128,
        headless=True,
        renderer=os.environ.get("KANGENGINE_TEST_RENDERER", "native"),
    )
    visualizer = NewtonVisualizer(app)
    try:
        visualizer.set_model(model)
        visualizer.set_world_offsets((4, 0, 0))
        visualizer.log_state(model.state())
        inspector = app.physics_inspector
        source = inspector.source
        inspector.set_static_visible(True)
        inspector.set_dynamic_visible(True)
        inspector.set_com_visible(bodies=True, articulations=True)
        offsets = visualizer.world_offsets.numpy()
        expected = model.body_q.numpy()[:, :3] + offsets
        centers, _ = source.com_positions()
        np.testing.assert_allclose(centers, expected)
        statics = source.static_shapes()
        np.testing.assert_allclose([s["actor_pose"][:3] for s in statics], offsets)
        app.draw_frame()

        visualizer.set_visible_worlds([1])
        visualizer.log_state(model.state())
        assert len(inspector._dynamic_bodies) == 1
        assert inspector._dynamic_bodies[0].body_idx == 1
        assert len(source.static_shapes()) == 1
        centers, _ = source.com_positions()
        np.testing.assert_allclose(centers, model.body_q.numpy()[1:2, :3])
        app.draw_frame()
    finally:
        visualizer.release()
        app.close()
