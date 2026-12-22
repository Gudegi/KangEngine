"""Exercise WASM ImGui controls through browser input and owner-thread commands."""

import json
import threading
import time

import kangengine as ke
from scene_input_smoke import main as run_browser
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect


class ControlledApp(ke.App):
    def __init__(self):
        super().__init__()
        self.ticks = 0
        self.reset_threads = []

    def fixed_update(self, dt):
        self.ticks += 1

    def reset_scene(self):
        self.reset_threads.append(threading.get_ident())
        self.ticks = 0


def validate(app, page, root, output, build):
    server = app._scene_stream.server
    try:
        with connect(
            f"ws://127.0.0.1:{server.port}/control",
            origin="https://unrelated.example",
            proxy=None,
        ):
            raise AssertionError("Cross-origin control connection accepted")
    except InvalidStatus as error:
        assert error.response.status_code == 403
    material = app.create_pbr_material()
    cube = app.scene.add_mesh("/cube", ke.geometry.create_cube_data(1), material)
    app.set_fixed_update_hz(60)
    app.draw_frame()
    page.call("Runtime.enable")
    page.call("Page.enable")
    page.call(
        "Page.addScriptToEvaluateOnNewDocument",
        source="""
        const OriginalSocket = WebSocket;
        window.WebSocket = class extends OriginalSocket {
            constructor(...args) {
                super(...args);
                if (String(args[0]).endsWith('/control')) this.addEventListener('message', event => {
                    window.panelReply = JSON.parse(event.data);
                });
            }
        };
    """,
    )
    page.call("Page.navigate", url=f"http://127.0.0.1:{server.port}/?stream=ws")

    def pump(expression="true", timeout=12):
        ready = expression if callable(expression) else lambda: page.evaluate(expression)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            app.update_and_draw()
            if ready():
                return
            error = page.evaluate("window.viewer?.error || window.viewer?.inputError")
            assert not error, error
            time.sleep(0.02)
        page.screenshot(output / "failure.png")
        details = page.evaluate(
            "({reply: panelReply, width: canvas.width, height: canvas.height, ratio: devicePixelRatio, frames: viewer.frames})"
        )
        raise TimeoutError(f"{expression}: {details}")

    def settle():
        previous = page.evaluate("viewer.frames")
        pump(f"viewer.frames > {previous + 3}")

    def click(x, y):
        # Let the browser apply the last control reply before hit testing.
        settle()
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
        settle()

    pump("window.viewer?.frames > 4 && window.panelReply?.state?.mode === 0")
    assert page.evaluate("document.querySelectorAll('button,input,select').length") == 0
    page.screenshot(output / "read-only.png")
    # Read-only is enforced on the owner thread, not only by disabled widgets.
    page.evaluate("sceneInput.command('pause')")
    pump("window.panelReply?.ok === false")
    assert not app.is_simulation_paused()
    app.enable_scene_controls(reset=app.reset_scene)
    pump("window.panelReply?.state?.mode === 1")
    page.screenshot(output / "available.png")
    # Fixed coordinates refer to ImGui widgets in the 800px test viewport.
    click(85, 154)
    pump("window.panelReply?.state?.mode === 2")
    click(357, 52)  # Pause, Step and Stop are in the main menu bar.
    pump("window.panelReply?.state?.paused === true")
    paused_ticks = app.ticks
    for _ in range(4):
        app.update_and_draw()
    assert app.ticks == paused_ticks
    click(385, 52)
    pump(lambda: app.ticks > paused_ticks)
    assert app.ticks == paused_ticks + 1, (paused_ticks, app.ticks)
    click(441, 52)  # Stop restores the initial paused state.
    pump(lambda: bool(app.reset_threads))
    assert app.ticks == 0 and app.is_simulation_paused()
    assert app.reset_threads == [threading.get_ident()]
    page.screenshot(output / "controlled.png")
    camera_before = page.camera()
    click(680, 100)
    for letter in "cube":
        page.call(
            "Input.dispatchKeyEvent",
            type="keyDown",
            key=letter,
            code="Key" + letter.upper(),
            text=letter,
        )
        settle()
        page.call(
            "Input.dispatchKeyEvent",
            type="keyUp",
            key=letter,
            code="Key" + letter.upper(),
        )
    settle()
    page.screenshot(output / "filtered.png")
    click(605, 168)
    # The control reply and the frame displaying it arrive independently.
    pump("window.panelReply?.state?.selected === '/cube' && viewer.selectionVisible")
    assert app.get_selection().prim.get_path() == "/cube"
    click(539, 168)
    pump(
        "window.panelReply?.state?.prims.some(p => p.path === '/cube' && !p.visible)"
        " && !viewer.selectionVisible"
    )
    assert not cube.prim.is_visible() and cube.prim.is_active()
    click(539, 168)
    pump(
        "window.panelReply?.state?.prims.some(p => p.path === '/cube' && p.visible)"
        " && viewer.selectionVisible"
    )
    assert page.camera() == camera_before
    page.screenshot(output / "selected.png")

    def request(client, identifier, command, **arguments):
        client.send(json.dumps({"id": identifier, "command": command, **arguments}))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            app.update_and_draw()
            try:
                return json.loads(client.recv(timeout=0.02))
            except TimeoutError:
                pass
        raise TimeoutError(command)

    with connect(f"ws://127.0.0.1:{server.port}/control", proxy=None) as other:
        assert request(other, 1, "status")["state"]["mode"] == 3
        assert not request(other, 2, "claim")["ok"]
        assert not request(other, 3, "resume")["ok"]
        assert app.is_simulation_paused()
        # Default keyboard behavior cannot issue simulation commands.
        page.call("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter")
        settle()
        page.call("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter")
        assert app.is_simulation_paused()
        app.set_simulation_hotkeys_enabled(True)
        pump("window.panelReply?.state?.hotkeys === true")
        page.call("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter")
        settle()
        page.call("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter")
        pump("window.panelReply?.state?.paused === false")
        page.evaluate("sceneInput.close()")
        for _ in range(4):
            app.update_and_draw()
            time.sleep(0.02)
        reply = request(other, 4, "claim")
        assert reply["ok"] and reply["state"]["mode"] == 2, reply
        assert request(other, 5, "pause")["ok"]
        assert not request(other, 6, "visibility", path="/.Resources", visible=False)[
            "ok"
        ]

    # A disconnected controller's queued mutation must never execute later.
    with connect(f"ws://127.0.0.1:{server.port}/control", proxy=None) as abandoned:
        assert request(abandoned, 7, "claim")["ok"]
        abandoned.send(json.dumps({"id": 8, "command": "resume"}))
        deadline = time.monotonic() + 2
        while not app._scene_stream.controls._queue and time.monotonic() < deadline:
            time.sleep(0.01)
    app.update_and_draw()
    assert app.is_simulation_paused()
    page.call("Page.reload")
    pump("window.panelReply?.state?.mode === 1")
    page.screenshot(output / "reconnected.png")
    page.call(
        "Emulation.setDeviceMetricsOverride",
        width=900,
        height=650,
        deviceScaleFactor=2,
        mobile=False,
    )
    pump(
        "devicePixelRatio === 2 && canvas.width === Math.round(canvas.getBoundingClientRect().width * 2) && viewer.frames > 5"
    )
    settle()
    page.screenshot(output / "hidpi.png")
    # The same CSS coordinates must still reach ImGui after framebuffer scaling.
    click(85, 154)
    pump("window.panelReply?.state?.mode === 2")
    assert not page.errors, page.errors
    return {
        "adapter": page.evaluate("viewer.adapter"),
        "imgui": True,
        "server_gpu": app.get_graphics_device() is not None,
        "checks": [
            "ImGui rendered without DOM widgets",
            "read-only enforcement",
            "take control",
            "pause",
            "one fixed step",
            "owner-thread reset",
            "ImGui keyboard filter",
            "selection",
            "visibility preserves active",
            "UI input does not move camera",
            "exclusive control lease",
            "opt-in hotkeys",
            "disconnect cancels queued mutations",
            "reconnect",
            "cross-origin rejection",
            "HiDPI input",
        ],
    }


if __name__ == "__main__":
    run_browser(validate, "imgui-smoke", ControlledApp)
