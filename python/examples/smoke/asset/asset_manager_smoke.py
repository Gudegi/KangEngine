"""Exercise the App-owned import queue without manually advancing jobs."""

from pathlib import Path
import tempfile
import threading
from time import monotonic

from PIL import Image

import kangengine as ke


def write_scene(directory, name):
    # Each image needs two strips. Each model needs several registration frames.
    texture = directory / f"{name}.png"
    Image.new("RGB", (2048, 2048), (131, 71, 213)).save(texture)
    (directory / f"{name}.mtl").write_text("".join(
        f"newmtl m{i}\nKd 1 1 1\nmap_Kd {texture.name}\n" for i in range(28)
    ))
    source = directory / f"{name}.obj"
    source.write_text(
        f"mtllib {name}.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 0 1\n" +
        "".join(f"usemtl m{i}\nf 1/1 2/2 3/3\n" for i in range(28))
    )
    return source


def drive(app, finished):
    deadline = monotonic() + 20
    while not finished():
        assert monotonic() < deadline, "App import stalled"
        app.draw_frame()
        uploaded, meshes = app.assets.frame_usage()
        assert 0 <= uploaded <= 8 * 1024 * 1024
        assert 0 <= meshes <= 12


def check_lifecycle(app, directory, source):
    empty = directory / "empty.kscene"
    saved = directory / "during.kscene"
    baseline = len(app.resources)
    get = app.scene.get_prim_at_path
    texture_count = len(app.textures)
    for i in range(12):
        submit = app.scene.add_obj_async if i % 2 else app.assets.load_async
        app.scene.define_prim("/Authored", ke.scene.PrimType.XFORM).set_active(False)
        job = submit("/Partial", source)
        drive(app, lambda: job.progress()[0] == "registering" and job.progress()[1])
        assert get("/Partial") is None and not app.scene.remove_prim("/Partial")
        assert all(child.get_path() != "/Partial" for child in app.scene.get_root_prim().get_children())
        assert get("/Authored") and not get("/Authored").is_active()
        app.save_scene(saved)
        assert "Partial" not in saved.read_text()
        if i % 3 == 0:
            app.load_scene(saved)
            drive(app, job.done)
            assert job.status() == ke.tasks.TaskStatus.FAILED and job.error()
        else:
            job.cancel()
            assert job.result() is None and job.error() is None
            app.load_scene(saved)
        assert not get("/Partial") and not get("/Authored").is_active()

        retry = submit("/Partial", source)
        drive(app, retry.done)
        assert retry.result() and len(get("/Partial").get_children()) == 28
        assert app.scene.remove_prim("/Partial")
        app.draw_frame()
        assert len(app.resources) == baseline + 1
        assert len(app.textures) == texture_count
        app.load_scene(empty)
        assert len(app.resources) == baseline


def check_textures(app, directory, source):
    path = directory / "standalone.png"
    path.write_bytes(source.with_suffix(".png").read_bytes())
    before = len(app.textures)
    ready, errors = [], []
    options = dict(path=path, flip=False, srgb=True)
    job = app.load_texture_async(**options)
    job.on_ready(ready.append)
    job.on_error(errors.append)
    drive(app, lambda: job.progress()[0] == "uploading")
    job.cancel()
    assert job.result() is None and not ready and not errors
    assert len(app.textures) == before

    # A model and independent textures share the per-frame budget.
    priority = ke.tasks.TaskPriority.INTERACTIVE
    retry = app.load_texture_async(**options, priority=priority)
    retry.on_ready(ready.append)
    other = app.load_texture_async(path, flip=True, srgb=True)
    model = app.assets.load_async("/DuringTexture", source)
    drive(app, lambda: all(j.done() for j in (retry, other, model)))
    assert len(ready) == 1 and ready[0] is retry.result() is app.load_texture(**options)
    assert other.result() is not ready[0] and model.result()
    assert len(app.textures) == before + 2

    missing = app.load_texture_async(directory / "missing.png")
    missing.on_error(errors.append)
    missing.on_ready(ready.append)
    drive(app, missing.done)
    assert errors == [missing.error()] and "missing.png" in errors[0]
    assert len(ready) == 1
    missing.on_error(errors.append)
    assert errors == [missing.error()] * 2
    try:
        missing.result()
    except RuntimeError as exc:
        assert str(exc) == missing.error()
    else:
        raise AssertionError("Texture failure was lost")

    app.load_scene(directory / "empty.kscene")
    try:
        retry.result()
    except RuntimeError as exc:
        assert "detached" in str(exc)
    else:
        raise AssertionError("Stale texture job survived scene replacement")
    reused = app.load_texture_async(**options)
    drive(app, reused.done)
    assert reused.result() is ready[0] and app.assets.frame_usage() == (0, 0)
    app.load_scene(directory / "empty.kscene")


def check(app, directory):
    sources = [write_scene(directory, f"sample{i}") for i in range(3)]
    get = app.scene.get_prim_at_path
    load = app.assets.load_async
    owner = threading.get_ident()
    ready = []

    def submit_next(root):
        assert threading.get_ident() == owner
        assert root is get("/Model0") and root.is_active()
        ready.append(root)
        # Submission inside a callback must not mutate the current iteration.
        load("/Nested", sources[0]).on_ready(ready.append)

    jobs = [load(f"/Model{i}", sources[i % 3]) for i in range(12)]
    jobs[0].on_ready(submit_next)
    jobs[-1].cancel()
    assert jobs[-1].done() and jobs[-1].result() is None
    try:
        load("/Model0", sources[0])
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate import destination accepted")
    urgent = load("/First", sources[1], priority=ke.tasks.TaskPriority.INTERACTIVE)
    app.update_and_draw()
    assert jobs[2].status() == ke.tasks.TaskStatus.QUEUED
    drive(app, lambda: urgent.progress()[0] == "registering" and urgent.progress()[1])
    assert get("/First") is None
    urgent.cancel()
    assert not get("/First") and urgent.result() is None
    load("/First", sources[1])
    drive(app, lambda: all(job.done() for job in jobs) and len(ready) == 2
          and get("/First") and get("/First").is_active())
    assert ready == [jobs[0].result(), get("/Nested")]
    assert len(app.textures) == 3
    assert all(len(job.result().get_children()) == 28 for job in jobs[:-1])

    # A synchronous load must not pump frames or dispatch another request.
    pending = load("/Async", sources[0], scale=0.5)
    direct = app.assets.load("/Direct", sources[0], scale=0.5)
    assert pending.status() == ke.tasks.TaskStatus.QUEUED
    drive(app, pending.done)
    assert type(direct) is type(pending.result()) is ke.scene.Prim
    assert len(direct.get_children()) == len(pending.result().get_children()) == 28

    # A bad file fails only its own job. Completed jobs support late observers.
    failed = load("/Broken", directory / "absent.obj")
    good = app.scene.add_obj_async(path="/Good", obj_path=sources[1])
    failed.on_ready(ready.append)
    errors = []
    failed.on_error(errors.append)
    drive(app, lambda: failed.done() and good.done())
    assert errors == [failed.error()] and good.error() is None
    assert failed.status() == ke.tasks.TaskStatus.FAILED and not get("/Broken")
    try:
        failed.result()
    except RuntimeError:
        pass
    else:
        raise AssertionError("Missing load failure")
    good.on_ready(ready.append)
    assert len(ready) == 3 and ready[-1] is good.result()
    assert ready[-1].root is get("/Good") and len(ready[-1].views) == 28
    app.scene.remove_prim("/Good/m0")
    try:
        good.result()
    except RuntimeError as error:
        assert "subset is detached" in str(error)
    else:
        raise AssertionError("A cached view retained a detached OBJ subset")

    # Callback exceptions must not turn a successful import into a failed job.
    def raise_from_callback(root):
        raise ValueError("observer failed")

    observed = load("/Observed", sources[1])
    observed.on_ready(raise_from_callback)
    try:
        drive(app, observed.done)
    except ValueError as error:
        assert str(error) == "observer failed"
    else:
        raise AssertionError("Lost callback exception")
    assert observed.result() is get("/Observed")
    app.draw_frame()

    # Replacing a scene invalidates queued destinations and old results.
    empty = directory / "empty.kscene"
    pending = app.add_obj_async("/Pending", sources[0])
    app.load_scene(empty)
    drive(app, pending.done)
    assert pending.status() == ke.tasks.TaskStatus.FAILED and not get("/Pending")
    try:
        good.result()
    except RuntimeError:
        pass
    else:
        raise AssertionError("Stale result from the previous scene")

    check_lifecycle(app, directory, sources[0])
    check_textures(app, directory, sources[0])
    jobs = [load(f"/Stop{i}", sources[i % 3]) for i in range(6)]
    drive(app, lambda: any(j.progress()[0] == "registering" and j.progress()[1] for j in jobs))
    jobs.append(app.load_texture_async(sources[1].with_suffix(".png"), srgb=True))
    app.close()
    assert all(j.done() and j.result() is None for j in jobs)


def main(*, graphics_backend_type=ke.render.BackendType.OPENGL):
    app = ke.App()
    app.initialize(
        width=96, height=96, hide_ui=True, headless=True,
        graphics_backend_type=graphics_backend_type,
    )
    try:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            app.save_scene(directory / "empty.kscene")
            check(app, directory)
        print("PASS automatic imports, frame budgets, callbacks, retry and close")
    finally:
        app.close()


if __name__ == "__main__":
    main()
