"""Batched range and optical depth contracts, independent of a viewer."""

import numpy as np
import pytest
import torch
from kangengine import asset, geometry
from kangengine.geometry import RaycastBatch, RayPattern, RayTarget
from kangengine.terrain import TerrainMesh

pytest.importorskip("warp")


@pytest.fixture(params=["cpu", "cuda"])
def poses(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    # Poses can be strided link views.
    state = torch.zeros((2, 13), device=request.param)
    state[:, 6] = 1
    return state[:, :3], state[:, 3:7]


def plane(z):
    return TerrainMesh([[-12, -12, z], [12, -12, z], [12, 12, z], [-12, 12, z]], [0, 1, 2, 0, 2, 3])


def test_firing_order_and_motion(poses):
    pos, quat = poses
    pattern = RayPattern.lidar_rings(2, [-90., -45.], azimuth=(-90., 90.), azimuth_offsets=[0., 90.])
    times = np.array([[0., .5], [.25, .75]])
    motion = geometry.RayMotion(times, pos.clone(), quat.clone())
    angle = np.pi / 8
    pos[:, 0] = 2.
    quat[:, 2], quat[:, 3] = np.sin(angle), np.cos(angle)
    scan = RaycastBatch(plane(-2), pattern, pos, quat, fields=("valid", "points_w", "directions_w"),
                        motion=motion, fov_scale=pos.new_ones(2))
    data = scan.cast(interval=(0., .5))
    assert data.valid[:, :, 0].all() and not data.valid[:, :, 1].any()
    motion.previous_position_w.copy_(pos)
    motion.previous_orientation_xyzw.copy_(quat)
    pos[:, 0] = 4.
    quat[:, 2] = quat[:, 3] = 2. ** -.5
    scan.cast(interval=(.5, 1.))
    assert data.valid.all()
    torch.testing.assert_close(data.points_w[0, 0, :, 0], pos.new_tensor([0., 2.]), atol=1e-6, rtol=0.)
    expected = pos.new_tensor([1. + 2 * np.cos(angle), 2 * np.sin(angle), -2.])
    torch.testing.assert_close(data.points_w[1, 1, 0], expected)
    with pytest.raises(ValueError):
        scan.cast()


def test_moving_target_and_fov(poses):
    pos, rot = poses
    obstacle = pos.new_tensor([[0, 0, 2], [0, 0, 2]])
    target = RayTarget(4, (dict(type="sphere", radius=.5),), lambda: (obstacle, rot))
    pattern = RayPattern.camera(3, 1, horizontal_fov=90)
    motion = geometry.RayMotion(np.array([[0., .5, .75]]), pos.clone(), rot.clone())
    batch = RaycastBatch(plane(5), pattern, pos, rot, motion=motion, targets=(target,),
                         fov_scale=pos.new_tensor([.5, 1.]), fields=("depth", "points_w", "obj_id"))
    data = batch.cast(interval=(0., .5))
    torch.testing.assert_close(data.points_w[0, 0, 0, 0], data.points_w[1, 0, 0, 0] / 2.)
    obstacle[1, 0] = 10
    batch.cast(interval=(.5, 1.))
    assert data.obj_id[:, 0, 1].tolist() == [4, -1]
    assert data.depth[:, 0, 1].tolist() == [1.5, 5.]


def test_pinhole_and_row_selection(poses):
    pos, quat = poses
    mesh = plane(2)
    batch = RaycastBatch(
        mesh, RayPattern.camera(5, 3, horizontal_fov=90), pos, quat, near=0.1, far=2.1,
        fields=("depth", "valid", "distance", "points_w", "normals_w"),
    )
    data = batch.cast()
    assert data.valid.all() and data.depth.shape == (2, 3, 5)
    torch.testing.assert_close(data.depth, torch.full_like(data.depth, 2))
    assert data.distance[0, 0, 0] > 2.1
    assert data.distance[0, 1, 2] == 2
    assert data.points_w[0, 0, 0, 1] < 0
    assert (data.normals_w[..., 2] == 1).all()

    pos[:, 2] = 1
    assert batch.cast(mask=pos.new_tensor([True, False], dtype=torch.bool)) is data
    torch.testing.assert_close(data.depth[:, 1, 2], pos.new_tensor([1, 2]))
    quat[1] = pos.new_tensor([1, 0, 0, 0])
    batch.cast()
    assert not data.valid[1].any() and data.depth[1].isposinf().all()
    assert data.points_w[1].isposinf().all() and not data.normals_w[1].any()
    assert mesh._get_query(pos.device) is batch._query.terrain


def test_near_occlusion_and_orthographic(poses):
    a, b = plane(0.02), plane(2)
    both = TerrainMesh(np.vstack([a.vertices, b.vertices]), np.vstack([a.indices, b.indices + 4]))
    pattern = RayPattern.camera(4, 3, ortho_width=2)
    occluded = RaycastBatch(both, pattern, *poses, near=0.05, fields=("depth",)).cast()
    assert occluded.depth.isposinf().all()
    assert occluded.valid is occluded.points_w is occluded.distance is None
    hits = RaycastBatch(b, pattern, *poses, fields=("depth", "distance", "points_w")).cast()
    torch.testing.assert_close(hits.depth, hits.distance)
    torch.testing.assert_close(hits.points_w[0, 1, :, 0], poses[0].new_tensor([-.75, -.25, .25, .75]))


def test_lidar_seam_and_valid_origin(poses):
    pattern = RayPattern.lidar(4, 3, azimuth=(0, 360), elevation=(-90, 90))
    np.testing.assert_allclose(pattern.directions[1], [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], atol=1e-6)
    poses[0][:, 2] = 1
    batch = RaycastBatch(plane(0), pattern, *poses, fields=("distance", "points_w", "valid"))
    hits = batch.cast()
    assert hits.valid[:, 0].all() and not hits.valid[:, 1:].any()
    torch.testing.assert_close(hits.points_w[:, 0], torch.zeros_like(hits.points_w[:, 0]), atol=1e-6, rtol=0)
    assert hits.distance[:, 1:].isposinf().all()


def test_invalid_pattern():
    with pytest.raises(ValueError, match="origins"):
        RayPattern(np.ones((2, 3, 3)), np.zeros((1, 1, 3)))
    with pytest.raises(ValueError, match="Horizontal FOV"):
        RayPattern.camera(1, 1, horizontal_fov=180)


def test_overlapping_worlds_and_exclusions(poses):
    pos, rot = poses
    link = pos.new_zeros((2, 2, 3))
    link[:, 1, 2] = pos.new_tensor([2, 5])
    box = dict(type="box", body_idx=1, shape_idx=4, half_extents=(0.5, 0.5, 0.5),
               local_pose=(0, 0, 0.25, 0, 0, 0, 1))
    robot = RayTarget(9, (box,), lambda: (link, rot[:, None].expand(-1, 2, -1)))
    obstacle = pos.new_tensor([[0, 0, 3], [0, 0, 4]])
    rigid = RayTarget(3, (dict(type="sphere", radius=0.25),), lambda: (obstacle, rot))
    fields = ("depth", "obj_id", "body_id", "shape_id", "normals_w")
    args = plane(6), RayPattern.camera(1, 1), pos, rot
    batch = RaycastBatch(*args, targets=(rigid, robot), fields=fields)
    data = batch.cast()
    assert data.obj_id.flatten().tolist() == [9, 3]
    assert data.body_id.flatten().tolist() == [1, 0]
    assert data.shape_id.flatten().tolist() == [4, 0]
    assert data.depth.flatten().tolist() == [1.75, 3.75]
    assert (data.normals_w[..., 2] == -1).all()
    filtered = RaycastBatch(*args, targets=(rigid, robot.excluding([1])), fields=fields)
    assert filtered.cast().depth.flatten().tolist() == [2.75, 3.75]
    obstacle[:, 0] = 2
    link[0, 1, 0] = 2
    batch.cast()
    assert data.depth.flatten().tolist() == [6, 4.75]
    assert data.obj_id.flatten().tolist() == [-1, 9]


@pytest.mark.parametrize("spec", [
    dict(type="capsule", radius=0.5, half_height=1.),
    dict(type="heightfield", vertices=[[-1, -1, -0.5], [1, -1, -0.5], [0, 1, -0.5]], triangles=[[0, 1, 2]]),
])
def test_dynamic_only(poses, spec):
    pos, rot = poses
    obstacle = pos.new_tensor([[0, 0, 2], [2, 0, 2]])
    target = RayTarget(4, (spec,), lambda: (obstacle, rot))
    batch = RaycastBatch(None, RayPattern.camera(1, 1), *poses, targets=(target,))
    data = batch.cast()
    assert data.distance[0].item() == 1.5 and not data.valid[1].item()
    if spec["type"] == "heightfield":
        scan = RaycastBatch(None, RayPattern.lidar(4, 3, elevation=(-90, 90)), *poses, targets=(target,))
        assert scan._query.targets.meshes[0] is batch._query.targets.meshes[0]
        torch.testing.assert_close(scan.cast().distance[0, -1, 0], data.distance[0, 0, 0])


def test_mesh_filters_share_queries_in_either_creation_order(poses, monkeypatch):
    pos, rot = poses
    link = pos.new_zeros((2, 3, 3))
    link[:, :, 2] = pos.new_tensor([1., 2., 3.])
    rotations = rot[:, None].expand(-1, 3, -1)
    face = dict(type="heightfield", vertices=[[-1, -1, 0], [1, -1, 0], [0, 1, 0]], triangles=[[0, 1, 2]])
    shapes = (dict(type="sphere", radius=0.25), dict(face, body_idx=1), dict(face, body_idx=2, shape_idx=7))
    target = RayTarget(0, shapes, lambda: (link, rotations))
    near = target.excluding([0])
    far = near.excluding([1])

    def no_terrain(*args, **kwargs):
        pytest.fail("A collider query must not allocate a terrain render mesh")

    monkeypatch.setattr(TerrainMesh, "__init__", no_terrain)
    pattern = RayPattern.camera(1, 1)

    def cast(selection):
        batch = RaycastBatch(None, pattern, pos, rot, targets=(selection,), fields=("shape_id", "depth"))
        data = batch.cast()
        return batch._query.targets.meshes, data.shape_id[0].item(), data.depth[0].item()

    far_meshes, shape_id, depth = cast(far)
    assert (shape_id, depth) == (7, 3.)
    original, _, _ = cast(target)
    near_meshes, shape_id, depth = cast(near)
    assert (shape_id, depth) == (1, 2.)
    assert near_meshes[0] is original[0] is original[1]
    assert near_meshes[1] is original[1] is far_meshes[0]


def test_mesh_scale_has_separate_bvh(poses):
    face = dict(type="triangle_mesh", vertices=[[-1, -1, 2], [1, -1, 2], [0, 1, 2]],
                triangles=[[0, 1, 2]], mesh_scale=(1., 1., 1.), mesh_scale_rotation_xyzw=(0., 0., 0., 1.))
    scaled = dict(face, mesh_scale=(1., 1., 0.5))
    target = RayTarget(0, (face, scaled), lambda: poses)
    batch = RaycastBatch(None, RayPattern.camera(1, 1), *poses, targets=(target,))
    assert batch.cast().distance[0].item() == 1.


def test_visual_mesh_ray_target(poses):
    pos, rot = poses
    visual = asset.VisualGeomDesc(mesh_data=geometry.create_cube_data(1.), position=(0., 0., 2.))
    target = RayTarget.from_visual(0, asset.RigidDesc(visual_geoms=[visual]), lambda: (pos, rot))
    batch = RaycastBatch(None, RayPattern.camera(1, 1), pos, rot, targets=(target,))
    torch.testing.assert_close(batch.cast().distance, pos.new_full((2, 1, 1), 1.5))


@pytest.mark.parametrize("ortho", [False, True])
def test_camera_tiles_match_full_scan(poses, ortho, monkeypatch):
    from kangengine.geometry import _ray_batch

    pos, rot = poses
    pattern = RayPattern.camera(35, 19, horizontal_fov=130., ortho_width=4. if ortho else None)
    scale = pos.new_tensor([1., .7])
    centers = pos.new_zeros((2, 66, 3))
    centers[..., 2] = -10.
    centers[:, 31:33, 2] = 2.
    centers[:, 63] = pos.new_tensor([.35, .1, .8])
    centers[:, 64] = pos.new_tensor([-.65, .1, 1.2])
    rotations = rot[:, None].expand(-1, 66, -1)
    shapes = [dict(type="sphere", radius=.15, body_idx=i) for i in range(66)]
    shapes[63] = dict(type="box", half_extents=(.12, .12, .1), body_idx=63)
    shapes[64] = dict(type="capsule", radius=.1, half_height=.2, axis="z", body_idx=64)
    # The local mesh origin is outside the image but its scaled vertices are visible.
    centers[:, 65] = pos.new_tensor([10., 0., 1.])
    shapes[65] = dict(type="triangle_mesh", body_idx=65, triangles=[[0, 1, 2]],
                      vertices=[[-4.9, -.7, 0.], [-3., -.7, 0.], [-3., -.3, 0.]],
                      mesh_scale=(2., 1., 1.), mesh_scale_rotation_xyzw=(0., 0., 0., 1.))
    target = RayTarget(3, tuple(shapes), lambda: (centers, rotations))
    scan = RaycastBatch(None, RayPattern.lidar(64, 8), pos, rot, targets=(target,))
    assert scan._query.targets.tiles is None
    mesh = scan._query.targets.meshes[0]
    assert mesh.local_sphere is None
    args = plane(5.), pattern, pos, rot
    options = dict(near=.05, fields=geometry.RaycastData.__slots__, targets=(target,), fov_scale=scale)
    tiled = RaycastBatch(*args, **options)
    assert tiled._query.targets.meshes[0] is mesh
    storage = tiled._query.targets.data.tiles
    assert storage.shape == (2, 3, 6)
    monkeypatch.setattr(_ray_batch, "use_tiles", lambda *_: False)
    reference = RaycastBatch(*args, **options)

    def compare(mask=None):
        data = tiled.cast(mask=mask)
        expected = reference.cast(mask=mask)
        for name in data.__slots__:
            assert torch.equal(getattr(data, name), getattr(expected, name)), name
        assert tiled._query.targets.data.tiles is storage
        return data

    data = compare()
    # Shapes 31 and 32 tie across a word boundary. The earlier one wins.
    assert data.body_id[:, 9, 17].tolist() == [31, 31]
    assert (data.body_id == 65).any()
    centers[:, 31, 2] = -1.
    scale[:] = 1.3
    compare(pos.new_tensor([True, False], dtype=torch.bool))
    assert data.body_id[:, 9, 17].tolist() == [32, 31]
    # A near occluder must still hide the more distant target and ground.
    centers[:, 32, 2] = .17
    compare()
    assert not data.valid[:, 9, 17].any()

    # Move one target onto the last pixel of a partial tile.
    pos[:, 0] = 50.
    direction = pattern.directions[-1, -1]
    edge = pattern.origins[-1, -1] if ortho else direction / direction[2]
    centers[0, 1, :2] = pos[0, :2] + 1.3 * pos.new_tensor(edge[:2])
    centers[0, 1, 2] = 1.
    compare()
    assert data.body_id[:, -1, -1].tolist() == [1, -1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_camera_tile_graph_reads_moving_targets():
    pos = torch.zeros((1, 3), device="cuda")
    rot = pos.new_tensor([[0., 0., 0., 1.]])
    center = pos.new_tensor([[10., 0., 2.]])
    shapes = tuple(dict(type="sphere", radius=.3) for _ in range(8))
    target = RayTarget(1, shapes, lambda: (center, rot))
    batch = RaycastBatch(None, RayPattern.camera(33, 17), pos, rot, targets=(target,))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        data = batch.cast()
        assert not data.valid.any()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            batch.cast()
        center[:, 0] = 0.
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert data.valid[0, 8, 16]
    assert not data.valid[0, 0, 0]


def test_invalid_mesh_rejected_before_bvh_build():
    spec = dict(type="heightfield", vertices=[[0., 0., 0.]], triangles=[[0, 1, 2]])
    target = RayTarget(0, (spec,), lambda: None)
    with pytest.raises(ValueError, match="index out of range"):
        target._mesh_query(0, torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_reads_live_poses_on_another_stream():
    pos = torch.zeros((2, 3), device="cuda")
    quat = pos.new_tensor([[0, 0, 0, 1]]).expand(2, 4)
    batch = RaycastBatch(plane(2), RayPattern.camera(3, 3), pos, quat, fields=("depth",))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        data = batch.cast()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            batch.cast()
        pos[:, 2] = 0.5
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(data.depth, torch.full_like(data.depth, 1.5))
