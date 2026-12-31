"""Analytic mesh intersections for directional terrain queries."""

import numpy as np
import pytest
import torch

from kangengine import physics, terrain


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    pytest.importorskip("warp")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return torch.device(request.param)


@pytest.fixture
def plane():
    vertices = np.array(
        [[-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0]],
        dtype=np.float32,
    )
    return terrain.TerrainMesh(vertices, [[0, 1, 2], [0, 2, 3]])


def test_diagonal_plane_hits_broadcast_and_measure_metres(plane, device):
    starts = torch.tensor([[[0.0, 0.0, 2.0]], [[1.0, -1.0, 4.0]]], device=device)
    directions = torch.tensor(
        [[[3.0, 0.0, -4.0], [0.0, 0.0, -7.0], [0.0, 3.0, -4.0]]],
        device=device,
    )

    hits, distances = plane.raycast(starts, directions)

    expected_hits = torch.tensor(
        [
            [[1.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.5, 0.0]],
            [[4.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 2.0, 0.0]],
        ],
        device=device,
    )
    expected_distances = torch.tensor([[2.5, 2.0, 2.5], [5.0, 4.0, 5.0]], device=device)
    torch.testing.assert_close(hits, expected_hits)
    torch.testing.assert_close(distances, expected_distances)


def test_distance_limit_and_misses(plane, device):
    start = torch.tensor([0.0, 0.0, 2.0], device=device)
    directions = torch.tensor(
        [[3.0, 0.0, -4.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [10.0, 0.0, -1.0]],
        device=device,
    )

    hits, distances = plane.raycast(start, directions)
    torch.testing.assert_close(hits[0], torch.tensor([1.5, 0.0, 0.0], device=device))
    torch.testing.assert_close(distances[0], torch.tensor(2.5, device=device))
    assert hits[1:].isposinf().all()
    assert distances[1:].isposinf().all()

    capped_hits, capped_distances = plane.raycast(start, directions, max_distance=2.4)
    assert capped_hits.isposinf().all()
    assert capped_distances.isposinf().all()


def test_diagonal_ray_hits_riser_before_floor(plane, device):
    wall = np.array([[1, -2, 0], [1, -2, 2], [1, 2, 2], [1, 2, 0]], np.float32)
    mesh = terrain.TerrainMesh(
        np.concatenate([plane.vertices, wall]),
        [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
    )
    start = torch.tensor([0.0, 0.0, 1.5], device=device)
    direction = torch.tensor([2.0, 0.0, -1.0], device=device)

    hit, distance = mesh.raycast(start, direction)

    torch.testing.assert_close(hit, torch.tensor([1.0, 0.0, 1.0], device=device))
    torch.testing.assert_close(distance, torch.tensor(1.25**0.5, device=device))
    torch.testing.assert_close(
        mesh.sample_height(start), torch.tensor(0.0, device=device)
    )


def test_instance_height_uses_world_xy_and_explicit_start_height(plane, device):
    world = physics.PhysicsWorld(physics.PhysicsConfig.z_up())
    instance = plane.create(world, position=(7.0, -3.0, 2.0))
    try:
        queries = torch.tensor([[[7, -3, -8], [21, -3, 6]]], dtype=torch.float32, device=device)
        heights = instance.sample_height(queries)
        torch.testing.assert_close(heights, torch.tensor([[2.0, -torch.inf]], device=device))
        assert instance.sample_height(queries, ray_start_height=1.0).isneginf().all()
    finally:
        instance.remove()


def test_instance_raycast_returns_world_coordinates(plane, device):
    world = physics.PhysicsWorld(physics.PhysicsConfig.z_up())
    instance = plane.create(world, position=(7.0, -3.0, 2.0))
    start = torch.tensor([7.0, -3.0, 6.0], device=device)
    direction = torch.tensor([3.0, 0.0, -4.0], device=device)

    try:
        hit, distance = instance.raycast(start, direction)
        torch.testing.assert_close(hit, torch.tensor([10.0, -3.0, 2.0], device=device))
        torch.testing.assert_close(distance, torch.tensor(5.0, device=device))

        hit, distance = instance.raycast(start, direction, max_distance=4.9)
        assert hit.isposinf().all()
        assert distance.isposinf()
    finally:
        instance.remove()


def test_empty_batch_preserves_shape_and_device(plane, device):
    starts = torch.empty((2, 0, 3), device=device)
    direction = torch.tensor([0.0, 0.0, -1.0], device=device)

    hits, distances = plane.raycast(starts, direction)

    assert hits.shape == (2, 0, 3)
    assert distances.shape == (2, 0)
    assert hits.device == distances.device == starts.device
    assert hits.dtype == distances.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_queries_follow_current_stream_and_share_mesh(plane):
    pytest.importorskip("warp")
    build_stream = torch.cuda.Stream()
    query_stream = torch.cuda.Stream()

    # Build the cached mesh on one stream, then use it from another.
    with torch.cuda.stream(build_stream):
        plane.raycast(
            torch.tensor([0.0, 0.0, 1.0], device="cuda"),
            torch.tensor([0.0, 0.0, -1.0], device="cuda"),
        )

    try:
        with torch.cuda.stream(query_stream):
            heights = torch.linspace(1.0, 3.0, 256, device="cuda")
            starts = torch.zeros((256, 3), device="cuda")
            starts[:, 2] = heights
            direction = torch.tensor([3.0, 0.0, -4.0], device="cuda")

            hits, distances = plane.raycast(starts, direction)
            expected_hits = torch.zeros_like(starts)
            expected_hits[:, 0] = 0.75 * heights
            torch.testing.assert_close(hits, expected_hits)
            torch.testing.assert_close(distances, 1.25 * heights)
    finally:
        build_stream.synchronize()
        query_stream.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_queries_preserve_external_capture_registration(plane):
    wp = pytest.importorskip("warp")
    from kangengine.geometry._raycast import MeshBatchRaycaster
    from kangengine.utils.warp import stream_from_torch

    torch_stream = torch.cuda.Stream()
    with torch.cuda.stream(torch_stream):
        shared = stream_from_torch(torch_stream)
        starts = torch.tensor([[0.0, 0.0, 2.0]], device="cuda")
        directions = torch.tensor([[0.0, 0.0, -1.0]], device="cuda")
        # Creating and querying the mesh must not unregister the caller's stream.
        hits, distances = plane.raycast(starts, directions)
        heights = plane.sample_height(starts)
        batch = MeshBatchRaycaster((plane,), [0], starts.device)
        batch_hits, batch_distances = batch.raycast(
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            torch.zeros_like(starts),
            torch.tensor([[0.0, 0.0, 0.0, 1.0]], device="cuda"),
            starts, directions, 10.0,
        )
        copied = torch.empty_like(distances)
        source = wp.from_torch(distances)
        target = wp.from_torch(copied)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch_stream):
            wp.capture_begin(stream=shared, external=True)
            try:
                wp.copy(target, source, stream=shared)
            finally:
                warp_graph = wp.capture_end(stream=shared)
        graph.replay()
        torch_stream.synchronize()
        torch.testing.assert_close(hits, torch.zeros_like(hits))
        torch.testing.assert_close(distances, torch.full_like(distances, 2.0))
        torch.testing.assert_close(copied, distances)
        torch.testing.assert_close(heights, torch.zeros_like(heights))
        torch.testing.assert_close(batch_hits, hits)
        torch.testing.assert_close(batch_distances, distances)
        del graph, warp_graph
