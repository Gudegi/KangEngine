"""Check grouped GPU rigid visuals, local parts, resets, and buffer lifetime."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import kangengine as ke
from kangengine.utils.batched_rotations import quat_xyzw_to_matrix

from _visual_backend import buffer_identity, initialize_app, parse_renderer, visual_transport


def main():
    renderer = parse_renderer(__doc__)
    app = ke.App()
    world = ke.sim.KangSimWorld(num_envs=3, sim_device="cuda:0", add_ground=False)
    visualizer = None
    try:
        initialize_app(app, renderer, camera_z=7)
        mesh = ke.geometry.create_cube_data(0.4)
        collision = ke.asset.CollisionGeomDesc(
            type=ke.asset.CollisionGeomDescType.BOX, size=(0.2, 0.2, 0.2),
            position=(0, 0, 0), quat_xyzw=(0, 0, 0, 1))
        half = np.sqrt(0.5)
        first = ke.asset.RigidDesc(collision_geoms=[collision], visual_geoms=[
            ke.asset.VisualGeomDesc(mesh_data=mesh, rgba=(1, 0.2, 0.2, 1)),
            ke.asset.VisualGeomDesc(mesh_data=mesh, position=(0.4, 0, 0.6),
                                   quat_xyzw=(0, half, 0, half), scale=(0.5, 1, 1.5),
                                   rgba=(0.2, 1, 0.2, 1)),
        ])
        second = ke.asset.RigidDesc(collision_geoms=[collision], visual_geoms=[
            ke.asset.VisualGeomDesc(mesh_data=mesh, position=(0, 0, 0.2),
                                   scale=(1, 2, 0.5), rgba=(0.2, 0.2, 1, 1)),
        ])
        sources = [first, second, first]
        cloner = ke.sim.GridCloner(world, spacing=2)
        cloner.add_rigid(second, obj_id=1, initial_root_pos=(0, 0, -10))
        cloner.add_rigid(sources, obj_id=0, initial_root_pos=(0, 0, 1))
        world.init_gpu_system(cuda_device_id=0)
        world.step(substeps=0, refresh=False, apply_commands=False)
        rigids = world.get_rigid_batch(env_ids=[2, 0, 1], obj_id=0)
        creation_stream = torch.cuda.Stream()
        update_stream = torch.cuda.Stream()

        def capture():
            for _ in range(8):
                app.draw_frame()
            return app.read_rgb_pixels().astype(float)

        empty = capture()
        if app.get_renderer().capabilities["view_environments"]:
            views = np.empty((4, 120, 160, 3), np.uint8)
            normals = np.empty(views.shape, np.float32)
            labels = np.empty(views.shape[:3], np.int32)
            app.render_camera_batch(["/top"], out=views[3:])
            background = views[3].copy()
        for iteration in range(2):
            visualizer = ke.visual.sim.SimWorldVisualizer(app, world)
            with torch.cuda.stream(creation_stream), visual_transport(renderer, iteration) as buffered:
                batch = visualizer.add(rigids, path="/rigids")
            backend = batch._backend
            assert hasattr(backend, "_outputs") == buffered
            assert len(backend._groups) == 2
            before = capture()
            assert np.abs(before - empty).mean() > 0.2
            if buffered:
                pointers = [buffer_identity(output) for output in backend._outputs]

            positions = torch.tensor([[1.2, 0, 1.5], [-1, 0, 1], [0, 2, 1]], device="cuda:0")
            positions[:, 2] += iteration * 0.4
            rotations = torch.tensor([[0, 0, half, half]] * 3, dtype=torch.float32, device="cuda:0")
            world.set_root_state([2, 0, 1], 0, positions, rotations,
                                 linear_velocity=torch.zeros_like(positions),
                                 angular_velocity=torch.zeros_like(positions))
            world.apply_resets()
            with torch.cuda.stream(update_stream):
                with patch.object(torch.Tensor, "cpu", side_effect=AssertionError("CPU pose copy")), \
                     patch.object(torch.Tensor, "numpy", side_effect=AssertionError("NumPy pose copy")):
                    visualizer.sync()
                    visualizer.sync()
                    capabilities = app.get_renderer().capabilities
                    if capabilities["view_environments"]:
                        tiled = iteration == 1 and capabilities["view_tiles"]
                        app.render_camera_batch(["/top"] * 4, env_ids=[0, 1, 2, 99], out=views,
                                                normals=normals, segmentation=labels, tiled=tiled)
                        np.testing.assert_allclose(np.linalg.norm(normals, axis=-1),
                                                   labels > 0, atol=1e-5)
                        assert not labels[3].any() and all(image.any() for image in labels[:3])
                        np.testing.assert_array_equal(views[3], background)
                        # Two appearances and a permuted GPU buffer, observed from +Z.
                        for image, (x, y) in zip(views, ((-1, 0), (0, 2), (1.2, 0))):
                            rows, cols = np.where((image != background).any(axis=2))
                            assert len(rows) > 10
                            assert abs(cols.mean() - (80 + 18 * x)) < 9
                            assert abs(rows.mean() - (60 - 18 * y)) < 9
            torch.cuda.synchronize()

            if buffered:
                assert pointers == [buffer_identity(output) for output in backend._outputs]
                for (rows, visual), output in zip(backend._groups, backend._outputs):
                    matrices = output.transforms
                    if renderer != "ovrtx":
                        assert output.host.is_pinned()
                        torch.testing.assert_close(output.host, matrices.cpu(), atol=0., rtol=0.)
                    env_ids = [batch.env_ids[row] for row in rows]
                    local_source = sources[env_ids[0]]
                    root = torch.eye(4, device="cuda:0").repeat(len(rows), 1, 1)
                    root[:, :3, :3] = quat_xyzw_to_matrix(rotations[list(rows)])
                    root[:, :3, 3] = positions[list(rows)]
                    for part_idx, part in enumerate(local_source.visual_geoms):
                        local = torch.eye(4, device="cuda:0")
                        rotation = torch.tensor(part.quat_xyzw, device="cuda:0")
                        scale = torch.tensor([part.scale.x, part.scale.y, part.scale.z], device="cuda:0")
                        local[:3, :3] = quat_xyzw_to_matrix(rotation) * scale
                        local[:3, 3] = torch.tensor(
                            [part.pos.x, part.pos.y, part.pos.z], device="cuda:0")
                        torch.testing.assert_close(matrices[part_idx], (root @ local).transpose(-1, -2))
                    for handle in visual.body_handles:
                        for instance_idx, env_id in enumerate(env_ids):
                            selection = SimpleNamespace(hit=True, handle=handle, instance_index=instance_idx)
                            hit = batch.pick_body(selection)
                            assert (hit.env_id, hit.obj_id, hit.body_id) == (env_id, 0, 0)
            assert np.abs(capture() - before).mean() > 0.1
            batch.set_color(((1, 0.5, 0.2, 1), (0.2, 1, 0.5, 1), (0.5, 0.2, 1, 1)))
            colored = capture()
            batch.set_visible(False)
            assert np.abs(capture() - empty).mean() < 1
            batch.set_visible(True)
            assert np.abs(capture() - colored).mean() < 1
            for _ in range(4):
                world.step(refresh=False, apply_commands=False)
                visualizer.sync()
                app.draw_frame()
            visualizer.sync()
            visualizer.release()
            visualizer.release()
            visualizer = None
            assert app.get_scene_render_system().registration_count == 0
            assert np.abs(capture() - empty).mean() < 1
        print(f"PASS: {renderer} GPU rigid groups, local transforms, streams, reset, and recreation")
    finally:
        if visualizer is not None:
            visualizer.release()
        app.close()
        world.release()


if __name__ == "__main__":
    main()
