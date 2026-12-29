"""Use actual ImGui fields to mutate server-owned transforms, materials and lights."""

import time

import kangengine as ke
import numpy as np
from scene_input_smoke import main as run_browser


def validate(app, page, root, output, build):
    material = app.create_pbr_material()
    cube = app.scene.add_mesh("/cube", ke.geometry.create_cube_data(1), material)
    app.enable_scene_controls()
    app.draw_frame()
    page.call("Runtime.enable")
    page.call("Page.enable")
    page.call(
        "Emulation.setDeviceMetricsOverride",
        width=1000,
        height=1000,
        deviceScaleFactor=1,
        mobile=False,
    )
    page.call(
        "Page.addScriptToEvaluateOnNewDocument",
        source="""
        const Original = WebSocket;
        window.WebSocket = class extends Original {
            constructor(...args) {
                super(...args);
                if (String(args[0]).endsWith('/control')) this.addEventListener('message',
                    event => window.reply = JSON.parse(event.data));
            }
        };
    """,
    )
    page.call(
        "Page.navigate",
        url=f"http://127.0.0.1:{app._scene_stream.server.port}/?stream=ws",
    )

    def pump(expression="true"):
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            app.update_and_draw()
            if page.evaluate(expression):
                return
            assert not page.evaluate(
                "window.viewer?.error || window.viewer?.inputError"
            )
            time.sleep(0.02)
        page.screenshot(output / "failure.png")
        raise AssertionError((expression, page.evaluate("window.reply")))

    def settle():
        frames = page.evaluate("viewer.frames")
        pump(f"viewer.frames > {frames + 3}")

    def click(x, y):
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            page.call(
                "Input.dispatchMouseEvent",
                type=kind,
                x=x,
                y=y,
                **({} if kind == "mouseMoved" else {"button": "left", "clickCount": 1}),
            )
            settle()

    def drag(x, y, dx):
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
        for step in range(1, 6):
            page.call(
                "Input.dispatchMouseEvent",
                type="mouseMoved",
                x=x + dx * step / 5,
                y=y,
                buttons=1,
            )
            settle()
        page.call(
            "Input.dispatchMouseEvent",
            type="mouseReleased",
            x=x + dx,
            y=y,
            button="left",
            clickCount=1,
        )
        settle()

    def filter_rows(text):
        click(825, 87)
        page.call(
            "Input.dispatchKeyEvent",
            type="keyDown",
            key="Control",
            code="ControlLeft",
            modifiers=2,
        )
        page.call(
            "Input.dispatchKeyEvent", type="keyDown", key="a", code="KeyA", modifiers=2
        )
        page.call(
            "Input.dispatchKeyEvent", type="keyUp", key="a", code="KeyA", modifiers=2
        )
        page.call(
            "Input.dispatchKeyEvent", type="keyUp", key="Control", code="ControlLeft"
        )
        for char in text:
            page.call(
                "Input.dispatchKeyEvent",
                type="keyDown",
                key=char,
                code="Key" + char.upper(),
                text=char,
            )
            settle()
            page.call(
                "Input.dispatchKeyEvent",
                type="keyUp",
                key=char,
                code="Key" + char.upper(),
            )

    pump("window.viewer?.frames > 4 && window.reply?.state?.mode === 1")
    click(63, 142)
    pump("reply.state?.mode === 2")
    filter_rows("cube")
    click(835, 151)
    pump("reply.state?.selected === '/cube'")
    page.screenshot(output / "selected.png")
    assert page.evaluate("reply.state.target === '/cube'")
    click(115, 17)  # Edit Transform in the Viewer menu bar
    page.screenshot(output / "translate.png")
    camera = page.camera()
    drag(500, 500, 55)
    page.screenshot(output / "translated.png")
    pump(
        "reply.ok && reply.state?.prims.some(p => p.path === '/cube' && p.world_matrix[0][3] > 0.1)"
    )
    moved = np.asarray(cube.prim.compute_world_matrix())[0, 3]
    assert moved > 0.1 and page.camera() == camera
    click(80, 17)  # Inspect
    drag(777, 598, 70)
    click(760, 737)
    # The gizmo's previous reply already satisfies the first movement threshold.
    pump(
        f"reply.ok && reply.state?.prims.some(p => p.path === '/cube' && p.local_matrix[0][3] > {moved})"
    )
    assert np.asarray(cube.prim.compute_world_matrix())[0, 3] > moved
    click(802, 770)  # Material
    page.screenshot(output / "material.png")
    click(938, 839)
    click(800, 945)
    pump(
        "reply.ok && reply.state?.prims.some(p => p.path === '/cube' && p.material[4] > 0.5)"
    )
    assert material.metallic > 0.5
    page.screenshot(output / "material-edited.png")
    # Inspecting a resource stays local, even when a new server snapshot arrives.
    filter_rows("Meshes")
    click(830, 150)
    assert page.evaluate("reply.state.prims.some(p => p.resource?.usage_count > 0)")
    page.evaluate("window.previousReply = reply; sceneInput.command('status')")
    pump("reply !== previousReply && reply.state?.selected === '/cube'")
    settle()
    page.screenshot(output / "resource.png")
    assert not page.evaluate("viewer.selectionVisible"), (
        "Server polling replaced the resource selection"
    )
    filter_rows("default_directional")
    click(831, 122)
    pump("reply.state?.selected === '/lights/default_directional'")
    page.screenshot(output / "light-selected.png")
    light = app.scene.get_prim_at_path("/lights/default_directional")
    intensity = light.get_directional_light().intensity
    drag(894, 868, 100)
    click(762, 902)
    pump(
        f"reply.ok && reply.state?.prims.some(p => p.path === '/lights/default_directional' && p.light[3] > {intensity})"
    )
    assert light.get_directional_light().intensity > intensity
    page.screenshot(output / "light-edited.png")
    page.evaluate(
        "sceneInput.command('status'); sceneInput.command('material', '/cube', true, [1,1,1,1,0.25,0.5,0,0,0])"
    )
    pump(
        "reply.ok && reply.state?.prims.some(p => p.path === '/cube' && p.material[4] === 0.25)"
    )
    assert material.metallic == 0.25
    click(32, 17)
    click(53, 56)  # The server owns the files, so Add is first.
    click(200, 56)
    pump(
        "reply.ok && reply.state?.prims.some(p => p.path === reply.state.selected && p.removable && p.camera)"
    )
    page.screenshot(output / "camera.png")
    path = app.get_selection().prim.get_path()
    page.evaluate(f"sceneInput.command('camera', '{path}', true, [55, 0.1, 400])")
    pump("reply.ok && reply.state?.prims.some(p => p.camera?.[0] === 55)")
    assert (
        app.scene.get_prim_at_path(path).get_camera_component().vertical_fov_degrees()
        == 55
    )
    page.evaluate(f"sceneInput.command('delete', '{path}')")
    pump("reply.ok && !reply.state?.prims.some(p => p.removable)")
    assert app.scene.get_prim_at_path(path) is None
    page.evaluate(
        "sceneInput.command('status'); sceneInput.command('material', '/cube', true, [1,1,1,1,0.9,0.5,0,0,0]); sceneInput.close()"
    )
    for _ in range(8):
        app.update_and_draw()
        time.sleep(0.02)
    assert material.metallic == 0.25, "Disconnected queued edit was applied"
    assert not page.errors, page.errors
    return {
        "adapter": page.evaluate("viewer.adapter"),
        "checks": [
            "ImGuizmo server drag without orbit",
            "ImGui Apply TRS",
            "ImGui Apply material",
            "ImGui Apply light",
            "ImGui Add camera, edit and delete",
            "server-owned state changed",
            "Apply queued behind status",
            "read-only resource selection",
            "disconnect drops queued Apply",
            "no browser errors",
        ],
    }


if __name__ == "__main__":
    run_browser(validate, "inspector-smoke")
