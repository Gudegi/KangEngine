"""Check the shared scene import across frames in a native App."""

from pathlib import Path
import tempfile

from PIL import Image

import kangengine as ke


def drive(app, job, *, partial=False):
    for _ in range(300):
        if job.advance():
            return
        stage, count, _ = job.progress()
        if stage == "registering":
            assert not job.advance()
            assert job.progress()[1] == count
            if partial and count:
                return
        app.draw_frame()
    raise AssertionError(job.progress())


def check_import(app, tasks, directory):
    # More than a frame of subsets, sharing a texture and material.
    source = directory / "sample.OBJ"
    texture = directory / "map.png"
    Image.new("RGB", (7, 3), (20, 60, 210)).save(texture)
    (directory / "sample.mtl").write_text("".join(
        f"newmtl m{i}\nKd 1 1 1\nmap_Kd map.png\n" for i in range(16)
    ))
    source.write_text(
        "mtllib sample.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 0 1\n" +
        "".join(f"usemtl m{i}\nf 1/1 2/2 3/3\n" for i in range(16))
    )
    app.scene.define_prim("/World", ke.scene.PrimType.XFORM)
    empty = directory / "empty.kscene"
    app.save_scene(empty)
    path = "/World/model"
    get = app.scene.get_prim_at_path
    baseline = len(app.resources)
    job = ke.asset.SceneImport(app, tasks, path, source)
    job.cancel()
    assert job.advance() and job.status() == ke.tasks.TaskStatus.CANCELLED
    assert not get(path) and len(app.resources) == baseline

    failed = ke.asset.load_obj_async(tasks, str(directory / "absent.obj"))
    job = ke.asset.SceneImport(app, tasks, path, source, after=[failed])
    drive(app, job)
    assert failed.status() == ke.tasks.TaskStatus.FAILED
    assert job.status() == ke.tasks.TaskStatus.CANCELLED and not get(path)

    # Failed decoding must not create a root or leak scene registrations.
    texture.write_bytes(b"broken")
    job = ke.asset.SceneImport(app, tasks, path, source)
    try:
        drive(app, job)
    except RuntimeError as exc:
        assert "map.png" in str(exc)
    else:
        raise AssertionError("Decode error lost")
    assert job.status() == ke.tasks.TaskStatus.FAILED
    assert not get(path) and len(app.resources) == baseline
    Image.new("RGB", (7, 3), (20, 60, 210)).save(texture)

    job = ke.asset.SceneImport(app, tasks, path, source)
    drive(app, job, partial=True)
    assert get(path) is None and not get("/World").get_children()
    assert 0 < job.progress()[1] <= 12
    assert len(app.textures) == 1
    cached = app.load_texture(texture)
    assert len(app.textures) == 1
    job.cancel()
    assert get("/World") and not get(path)
    assert len(app.resources) == baseline + 1

    # Dropping an unfinished request also rolls back its own registrations.
    job = ke.asset.SceneImport(app, tasks, path, source)
    drive(app, job, partial=True)
    del job
    assert not get(path) and len(app.resources) == baseline + 1

    job = ke.asset.SceneImport(app, tasks, path, source)
    drive(app, job, partial=True)
    assert not app.scene.remove_prim(path)
    assert not app.scene.remove_prim("/World")
    try:
        app.scene.define_prim(path + "/foreign", ke.scene.PrimType.XFORM)
    except ValueError as exc:
        assert "reserved" in str(exc)
    else:
        raise AssertionError("Edit crossed an unpublished import")
    job.cancel()
    replacement = app.scene.define_prim(path, ke.scene.PrimType.XFORM)
    assert get(path) is replacement and len(app.resources) == baseline + 1
    app.scene.remove_prim(path)

    # A competing owner can take the path between submission and publication.
    job = ke.asset.SceneImport(app, tasks, path, source)
    existing = app.scene.define_prim(path, ke.scene.PrimType.XFORM)
    try:
        drive(app, job)
    except ValueError as exc:
        assert "occupied" in str(exc)
    else:
        raise AssertionError("Import replaced an existing object")
    assert get(path) is existing
    app.scene.remove_prim(path)

    # The cache must win over a changed file on retry.
    texture.write_bytes(b"cached")
    prerequisite = ke.asset.load_obj_async(tasks, str(source))
    job = ke.asset.SceneImport(
        app, tasks, path, source, priority=ke.tasks.TaskPriority.INTERACTIVE,
        after=[prerequisite],
    )
    drive(app, job)
    assert job.status() == ke.tasks.TaskStatus.SUCCEEDED
    assert job.progress() == ("ready", 16, 16)
    job.cancel()
    assert get(path).is_active() and len(get(path).get_children()) == 16
    mesh = get(path + "/mesh_0")
    assert mesh.get_mesh_component().resource_handle != ke.scene.InvalidResourceHandle
    assert mesh.get_material() is not None
    assert app.load_texture(texture) is cached
    assert len(app.resources) == baseline + 18
    app.draw_frame()
    saved = directory / "import.kscene"
    Image.new("RGB", (7, 3), (20, 60, 210)).save(texture)
    app.save_scene(saved)

    # A new scene has a different resource registry, even at identical paths.
    job = ke.asset.SceneImport(app, tasks, "/pending", source)
    drive(app, job, partial=True)
    app.load_scene(empty)
    app.draw_frame()
    try:
        job.advance()
    except RuntimeError as exc:
        assert "Scene changed" in str(exc)
    else:
        raise AssertionError("Import crossed scene replacement")
    assert get("/World") and not get("/pending")
    app.load_scene(saved)
    assert len(get(path).get_children()) == 16
    assert get(path + "/mesh_0").get_material() is not None
    app.draw_frame()


def main(*, graphics_backend_type=ke.render.BackendType.OPENGL):
    app = ke.App()
    app.initialize(
        width=96, height=96, hide_ui=True, headless=True,
        graphics_backend_type=graphics_backend_type,
    )
    try:
        with tempfile.TemporaryDirectory() as tmp, ke.tasks.BackgroundTasks() as tasks:
            check_import(app, tasks, Path(tmp))
        print("PASS scene import, rollback, retry, dependencies and texture reuse")
    finally:
        app.close()


if __name__ == "__main__":
    main()
