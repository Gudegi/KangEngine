"""Check asynchronous GPU picking and selection outlines in the WASM viewer."""

import runpy
import shutil
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import kangengine as ke
import numpy as np
from scene_input_smoke import main as run_browser


def validate(app, page, root, output, build):
    server = app._scene_stream.server
    material = app.create_pbr_material(base_color=[0.15, 0.65, 0.25, 1])
    mesh = ke.geometry.create_cube_data(0.8)
    back = app.scene.add_mesh("/back", mesh, material)
    front = app.scene.add_mesh("/front", mesh, material)
    back.set_local_translation(ke.Vec3(0, 0, -1))
    front.set_local_translation(ke.Vec3(0, 0, 1))
    app.draw_frame()
    page.call("Runtime.enable")
    page.call("Page.enable")
    page.call("Page.navigate", url=f"http://127.0.0.1:{server.port}/?stream=ws")

    def pump(expression, timeout=12):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            app.update_and_draw()
            if page.evaluate(expression):
                return
            error = page.evaluate("window.viewer?.error || window.viewer?.inputError")
            assert not error, error
            time.sleep(0.02)
        page.screenshot(output / "failure.png")
        raise TimeoutError(expression)

    def settle():
        count = page.evaluate("viewer.frames")
        pump(f"viewer.frames > {count + 3}")

    def click(x, y, *, pick=False):
        count = page.evaluate("viewer.pickCompleted || 0")
        page.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        settle()
        page.call(
            "Input.dispatchMouseEvent",
            type="mousePressed",
            x=x,
            y=y,
            button="left",
            clickCount=1,
        )
        settle()
        page.call(
            "Input.dispatchMouseEvent",
            type="mouseReleased",
            x=x,
            y=y,
            button="left",
            clickCount=1,
        )
        if pick:
            pump(f"viewer.pickCompleted > {count}")
        settle()

    pump("window.viewer?.frames > 5 && viewer.objects === 2")
    page.evaluate("Module._viewer_camera(0, 0, 5)")
    settle()
    plain = page.screenshot(output / "plain.png")
    click(400, 264, pick=True)
    assert page.evaluate("viewer.selectionVisible")
    outlined = page.screenshot(output / "read-only-pick.png")
    # Read-only picking stays local, while the shared outline changes scene pixels.
    assert app.get_selection().prim is None
    assert (
        plain.crop((310, 115, 590, 480)).tobytes()
        != outlined.crop((310, 115, 590, 480)).tobytes()
    )
    click(500, 440, pick=True)
    assert not page.evaluate("viewer.selectionVisible")
    app.enable_scene_controls()
    time.sleep(0.55)
    settle()
    click(702, 17)  # Expand Controls on the compact canvas.
    click(63, 142)
    click(702, 17)
    # Hold the App thread while the browser completes a pick behind a status request.
    page.evaluate("sceneInput.command('status')")
    count = page.evaluate("viewer.pickCompleted")
    page.call("Input.dispatchMouseEvent", type="mouseMoved", x=400, y=264)
    frame = page.evaluate("viewer.frames")
    page.wait(f"viewer.frames > {frame + 2}")
    page.call(
        "Input.dispatchMouseEvent",
        type="mousePressed",
        x=400,
        y=264,
        button="left",
        clickCount=1,
    )
    page.call(
        "Input.dispatchMouseEvent",
        type="mouseReleased",
        x=400,
        y=264,
        button="left",
        clickCount=1,
    )
    page.wait(f"viewer.pickCompleted > {count}")
    for _ in range(8):
        settle()
        if app.get_selection().prim is not None:
            break
    assert app.get_selection().prim.get_path() == "/front"
    front.prim.set_pickable(False)
    settle()
    click(400, 264, pick=True)
    assert app.get_selection().prim.get_path() == "/back"
    front.prim.set_pickable(True)
    settle()
    click(400, 264, pick=True)
    assert app.get_selection().prim.get_path() == "/front"
    front.remove()
    settle()
    assert not page.evaluate("viewer.selectionVisible"), (
        "Deleted selection retained an outline"
    )
    click(400, 264, pick=True)
    assert app.get_selection().prim.get_path() == "/back"
    back.remove()
    settle()

    # Geometry updates must pick the rendered vertices, not the source mesh BVH.
    deformable = app.scene.add_mesh("/deformed", mesh, material)
    deformable.update_geometry(np.asarray(mesh.vertices) + [3, 0, 0])
    settle()
    click(400, 264, pick=True)
    assert not page.evaluate("viewer.selectionVisible")
    deformable.update_geometry(np.asarray(mesh.vertices))
    settle()
    click(400, 264, pick=True)
    assert app.get_selection().prim.get_path() == "/deformed"
    deformable.remove()
    settle()

    cube_asset = runpy.run_path(
        str(
            Path(__file__).resolve().parents[2]
            / "python/examples/smoke/rendering/skinning_backend_smoke.py"
        )
    )["cube_asset"]
    skin = ke.visual.SkinnedSurface.create(
        app, "/skin", cube_asset(), material=material
    )
    joints = np.eye(4, dtype=np.float32)[None]
    joints[0, 0, 3] = 3
    skin.update_joint_matrices(joints)
    settle()
    click(400, 264, pick=True)
    assert not page.evaluate("viewer.selectionVisible")
    joints[0, 0, 3] = 0
    skin.update_joint_matrices(joints)
    time.sleep(0.55)
    settle()
    click(400, 264, pick=True)
    assert page.evaluate("viewer.selectionVisible")
    assert app.get_selection().prim.get_path() == skin.prims[0].get_path()
    page.screenshot(output / "skin-selected.png")
    skin.remove()
    settle()

    external = app.scene.add_mesh(
        "/instances",
        mesh,
        material,
        transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
    )
    transforms = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    transforms[1, 3, 0] = 1.4
    original_transforms = transforms.copy()
    app.get_scene_render_system().update_instances(external.component, transforms)
    time.sleep(0.55)
    settle()
    click(400, 264, pick=True)
    assert page.evaluate("viewer.selectionVisible")
    assert app.get_selection().prim.get_path() == "/instances"
    np.testing.assert_array_equal(transforms, original_transforms)
    page.screenshot(output / "external-selected.png")
    external.remove()
    settle()
    assert not page.evaluate("viewer.selectionVisible")

    # Static hosting keeps local picking without any control session or UI.
    app.scene.add_mesh("/file_cube", mesh, material)
    camera = app.scene.define_prim("/export_camera", ke.scene.PrimType.CAMERA)
    camera.add_camera_component().set_perspective(45, 0.1, 100)
    static = root / "static"
    static.mkdir()
    for name in (
        "index.html",
        "scene_input.js",
        "scene_viewer.js",
        "scene_viewer.wasm",
        "scene_viewer.data",
    ):
        shutil.copy2(build / name, static / name)
    ke.render.export_scene(
        app.get_native_scene(),
        app.resources,
        static / "scene.kscene",
        camera_path="/export_camera",
    )
    handler = partial(SimpleHTTPRequestHandler, directory=str(static))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as files:
        Thread(target=files.serve_forever, daemon=True).start()
        try:
            page.call(
                "Page.navigate",
                url=f"http://127.0.0.1:{files.server_port}/?scene=scene.kscene&ui=0",
            )
            pump("window.viewer?.frames > 5 && viewer.objects === 1")
            page.evaluate("Module._viewer_camera(0, 0, 5)")
            settle()
            click(400, 264, pick=True)
            assert page.evaluate("viewer.selectionVisible")
            page.screenshot(output / "static-selected.png")
            # Abandon a request at shutdown; callbacks must not retain the renderer.
            page.evaluate("Module._viewer_pick(400, 220)")
            page.evaluate("Module._viewer_stop()")
        finally:
            files.shutdown()
    assert not page.errors, page.errors
    return {
        "adapter": page.evaluate("viewer.adapter"),
        "checks": [
            "async GPU pick",
            "local read-only selection",
            "shared outline pass",
            "empty click clears selection",
            "nearest visible surface",
            "deleted selection",
            "deformed geometry",
            "skinned geometry",
            "ExternalBuffer owner selection",
            "non-pickable surface",
            "selection queued behind status",
            "static-file selection",
            "shutdown with queued pick",
        ],
    }


if __name__ == "__main__":
    run_browser(validate, "picking-smoke")
