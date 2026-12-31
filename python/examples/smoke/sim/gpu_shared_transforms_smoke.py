"""Compare one WebGPU handoff for rigid and link poses with CPU staging."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import kangengine as ke
from kangengine._core import _ke
from kangengine.utils import to_gpu_array_view
from kangengine.visual import _transform_output

from _visual_backend import initialize_app


def check_strided_output():
    state = torch.zeros((2, 1, 13), device="cuda")
    state[:, :, 6] = 1
    rows = torch.arange(2, dtype=torch.int32, device="cuda")
    links = torch.zeros(1, dtype=torch.int32, device="cuda")
    storage = torch.full((4, 4, 4), -1.0, device="cuda")
    with np.testing.assert_raises_regex(RuntimeError, "must be contiguous"):
        _ke.articulation_link_state_to_mapped_mat4_cuda(
            to_gpu_array_view(state),
            to_gpu_array_view(rows, dtype=rows.dtype),
            to_gpu_array_view(links, dtype=links.dtype),
            [to_gpu_array_view(storage[::2])],
        )
    assert torch.all(storage == -1)


def main():
    check_strided_output()
    app = ke.App()
    world = ke.sim.KangSimWorld(num_envs=65, sim_device="cuda:0", add_ground=False)
    visualizer = None
    try:
        initialize_app(app, "webgpu", camera_z=10)
        assets = Path(ke.__file__).resolve().parent / "assets"
        cloner = ke.sim.GridCloner(world, spacing=(2.5, 3.0), columns=9)
        ball = world.load_mjcf(str(assets / "objects/ball.xml"))
        balls = cloner.add_rigid(ball, obj_id=0, initial_root_pos=(0, 1, 2))
        cloner.add_articulation(
            world.load_mjcf(str(assets / "characters/kw/kw5.xml")), obj_id=1,
            config=ke.physics.ArticulationConfig.free_base(), initial_root_pos=(0, 0, 1),
        )
        extra = cloner.add_rigid(ball, obj_id=2, initial_root_pos=(0, 1, 3))
        world.init_gpu_system(cuda_device_id=0)
        world.step(substeps=0, refresh=False, apply_commands=False)
        visualizer = ke.visual.sim.SimWorldVisualizer(app, world)
        rigid = visualizer.add(balls, path="/balls")
        robots = world.get_articulation_batch(env_ids=range(63), obj_id=1)
        links = visualizer.add(robots, path="/robots")
        with torch.cuda.stream(torch.cuda.Stream()):
            separate = visualizer.add(extra, path="/extra")

        # Each batch stages independently. Together they span full and partial rows.
        renderer = type(app.get_renderer())
        original = renderer.map_renderable_cuda_transform_buffers
        maps = []

        def track_map(self, handles, counts, device_id, stream_handle):
            maps.append(tuple(counts))
            return original(self, handles, counts, device_id, stream_handle)

        def capture():
            app.draw_frame()
            return app.read_rgb_pixels().copy()

        with patch.object(_transform_output, "_SHARED_MIN_MATRICES", 1), patch.object(
            renderer, "map_renderable_cuda_transform_buffers", track_map
        ):
            # Removing the incompatible stream must enable grouping on the next sync.
            system = world.gpu_system
            with patch.object(
                type(system), "fetch_rigid_data", wraps=system.fetch_rigid_data
            ) as fetch:
                visualizer.sync()
                fetch.assert_called_once()
            assert not maps
            separate.release()

            for step in range(12):
                world.step(refresh=False, apply_commands=False)
                rigid.sync()
                links.sync()
                expected = capture()
                if step == 0:
                    first = expected
                visualizer.sync()
                np.testing.assert_array_equal(capture(), expected)
            assert np.any(expected != first)
            assert len(maps) == 12 and all(set(counts) == {63, 65} for counts in maps)
            links.release()
            visualizer.sync()
            capture()
            assert len(maps) == 12

            # Both batches now map individually and share one fetch when grouped.
            rigid.release()
            rigid = visualizer.add(balls, path="/balls")
            other = visualizer.add(extra, path="/extra")
            maps.clear()
            with patch.object(
                type(system), "fetch_rigid_data", wraps=system.fetch_rigid_data
            ) as fetch:
                visualizer.sync()
                fetch.assert_called_once()
            assert maps == [(65, 65)]
            expected = capture()
            rigid.sync()
            other.sync()
            np.testing.assert_array_equal(capture(), expected)
            visualizer.sync()
            np.testing.assert_array_equal(capture(), expected)
    finally:
        if visualizer is not None:
            visualizer.release()
        app.close()
        world.release()
    print("PASS: grouped CUDA transforms match staged WebGPU frames")


if __name__ == "__main__":
    main()
