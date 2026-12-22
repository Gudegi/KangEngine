"""Check typed native loads and cross-format dependencies without an App."""

import struct
import threading

import numpy as np
import pytest

import kangengine as ke


@pytest.mark.parametrize("pixels", [b"corrupt", b"P5\n1 1\n255\n\xff"])
def test_invalid_heightmap_failure_and_callbacks(tmp_path, pixels):
    path = tmp_path / "terrain.pgm"
    path.write_bytes(pixels)
    with pytest.raises(RuntimeError) as sync:
        ke.asset.load_heightmap_terrain(str(path))
    events = []
    with ke.tasks.BackgroundTasks() as tasks:
        source = ke.asset.load_heightmap_terrain_async(tasks, str(path))
        child = ke.asset.load_obj_async(tasks, "never.obj", after=[source])
        source.on_error(lambda message: events.append((threading.get_ident(), message)))
        source.on_ready(events.append)
        child.on_error(events.append)
        child.on_ready(events.append)
        child.wait()
        assert source.done() and source.status() == ke.tasks.TaskStatus.FAILED
        assert child.status() == ke.tasks.TaskStatus.CANCELLED
        assert child.result() is None and child.error() is None
        assert events == [(threading.get_ident(), str(sync.value))]
        assert source.error() == str(sync.value)
        with pytest.raises(RuntimeError) as async_error:
            source.result()
        assert str(async_error.value) == source.error()
        source.on_error(events.append)
        assert events[-1] == source.error()


def test_heightmap_options_match_sync(tmp_path):
    image = tmp_path / "height.pgm"
    image.write_bytes(b"P5\n5 5\n255\n" + bytes(range(25)))
    options = dict(
        path=str(image), up_axis=ke.UpAxis.Z, horizontal_scale=0.25,
        height_scale=8.0, height_offset=3.0, sample_stride=2,
    )
    expected = ke.asset.load_heightmap_terrain(**options)
    with ke.tasks.BackgroundTasks() as tasks:
        terrain = ke.asset.load_heightmap_terrain_async(tasks, **options)
        observed = []
        terrain.on_ready(observed.append)
        terrain.on_error(observed.append)
        terrain.wait()
        assert terrain.done() and terrain.error() is None
    actual = terrain.result()
    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0].vertices, expected.vertices)
    np.testing.assert_array_equal(actual.vertices, expected.vertices)
    np.testing.assert_array_equal(actual.indices, expected.indices)


def test_mesh_and_material_results_survive_session(tmp_path):
    assert ke.tasks.BackgroundTasks is ke.asset.BackgroundTasks
    assert ke.tasks.TaskPriority is ke.asset.TaskPriority
    (tmp_path / "triangle.mtl").write_text("newmtl blue\nKd 0 0 1\nmap_Kd blue.png\n")
    path = tmp_path / "triangle.obj"
    path.write_text(
        "mtllib triangle.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl blue\nf 1 2 3\n"
    )
    expected = ke.asset.load_obj_with_materials(str(path))
    with ke.tasks.BackgroundTasks() as tasks:
        mesh = ke.asset.load_obj_async(tasks, str(path))
        obj = ke.asset.load_obj_with_materials_async(
            tasks, str(path), priority=ke.tasks.TaskPriority.INTERACTIVE, after=[mesh]
        )
        assert isinstance(mesh, ke.tasks.TaskHandle)
        assert isinstance(obj, ke.asset.ObjLoadTask)
        obj.wait()
        assert obj.status() == mesh.status() == ke.tasks.TaskStatus.SUCCEEDED

    actual = obj.result()
    np.testing.assert_array_equal(mesh.result().vertices, expected.mesh_data.vertices)
    np.testing.assert_array_equal(actual.mesh_data.indices, expected.mesh_data.indices)
    assert actual.subset_count == actual.material_count == 1
    assert actual.subsets[0].name == "blue"
    assert actual.materials[0].diffuse_texture_path == str(tmp_path / "blue.png")
    with pytest.raises(RuntimeError, match="consumed"):
        obj.result()


@pytest.mark.parametrize("binary", [True, False])
def test_stl_and_ply_options(tmp_path, binary):
    triangle = tmp_path / "triangle.stl"
    if binary:
        triangle.write_bytes(
            bytes(80) + struct.pack("<I12fH", 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0)
        )
    else:
        triangle.write_text(
            "solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\n"
            "vertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n"
        )
    points = tmp_path / "points.ply"
    points.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n"
        "property float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
        "property uchar blue\nend_header\n1 2 3 128 64 32\n"
    )
    with ke.tasks.BackgroundTasks(workers=1) as tasks:
        stl = ke.asset.load_stl_async(tasks, str(triangle))
        ply = ke.asset.load_ply_async(tasks, str(points), colors_srgb=True, after=(stl,))
        ply.wait()
        assert isinstance(ply, ke.asset.MeshLoadTask)
        assert ply.progress() == ("finalizing", 1, 1)
        actual = stl.result()
        expected = ke.asset.load_stl(str(triangle))
        np.testing.assert_array_equal(actual.vertices, expected.vertices)
        np.testing.assert_array_equal(actual.indices, expected.indices)
        expected = ke.asset.load_ply(str(points), colors_srgb=True)
        np.testing.assert_array_equal(ply.result().colors, expected.colors)


def test_failure_cancels_other_formats_and_keeps_source_error(tmp_path):
    bad = tmp_path / "bad.stl"
    bad.write_text("solid bad\nvertex invalid\n")
    with pytest.raises(RuntimeError, match="No complete STL mesh"):
        ke.asset.load_stl(str(bad))
    status = ke.tasks.TaskStatus
    with ke.tasks.BackgroundTasks() as tasks:
        failed = ke.asset.load_stl_async(tasks, str(bad))
        skipped = ke.asset.BVHLoader.load_motion_async(tasks, "missing.bvh", after=[failed])
        child = ke.asset.load_obj_with_materials_async(tasks, "missing.obj", after=[skipped])
        child.wait()
        assert failed.status() == status.FAILED
        assert skipped.status() == child.status() == status.CANCELLED
        assert skipped.result() is None and child.result() is None
        with pytest.raises(RuntimeError, match="STL"):
            failed.result()
        with ke.tasks.BackgroundTasks() as other, pytest.raises(ValueError, match="session"):
            ke.asset.load_ply_async(other, "other.ply", after=[failed])


def test_late_cancel_only_discards_delivery(tmp_path):
    path = tmp_path / "triangle.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    with ke.tasks.BackgroundTasks() as tasks:
        first = ke.asset.load_obj_async(tasks, str(path))
        first.wait()
        first.cancel()
        assert first.cancellation_requested()
        assert first.status() == ke.tasks.TaskStatus.SUCCEEDED
        assert first.result() is None
        second = ke.asset.load_obj_async(tasks, str(path), after=[first])
        second.wait()
        assert second.result() is not None


def test_failed_usd_skips_fbx_and_preserves_error(tmp_path):
    missing = str(tmp_path / "missing.usda")
    with pytest.raises(RuntimeError) as original:
        ke.asset.USDLoader.parse(missing)

    with ke.tasks.BackgroundTasks() as tasks:
        failed = ke.asset.USDLoader.parse_async(tasks, missing)
        skipped = ke.asset.FBXLoader.parse_async(tasks, "missing.fbx", after=[failed])
        skipped.wait()
        assert failed.status() == ke.tasks.TaskStatus.FAILED
        assert skipped.status() == ke.tasks.TaskStatus.CANCELLED
        assert skipped.result() is None
        with pytest.raises(RuntimeError) as error:
            failed.result()
        assert str(error.value) == str(original.value)
