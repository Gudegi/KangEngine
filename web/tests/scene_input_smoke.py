"""Verify App streaming and static files through the same WASM scene decoder."""

import argparse
import base64
import json
import shutil
import struct
import subprocess
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import kangengine as ke
import numpy as np
from kangengine._core import _ke
from kangengine.render._scene_packet import (
    EXTENSION,
    HEADER,
    ScenePacketState,
    encode_packet,
)
from PIL import Image
from smoke import Page, read_json, visible_colors
from websockets.sync.client import connect


def capture(page, path):
    previous = page.evaluate("viewer.frames")
    page.wait(f"viewer.frames >= {previous + 3}")
    return page.screenshot(path).crop((0, 42, 800, 485))


def apply_packet(page, packet):
    encoded = base64.b64encode(packet).decode()
    return page.evaluate(
        "(() => { try { sceneInput.apply(Uint8Array.from(atob('"
        + encoded
        + "'), c => c.charCodeAt(0)).buffer); return ''; } "
        "catch (error) { return String(error); } })()"
    )


def validate(app, page, root, output, build):
    server = app._scene_stream.server
    mesh = ke.geometry.create_cube_data(scale=1)
    material = app.create_pbr_material(base_color=[1, 1, 1, 1])

    def add(path, preset, position):
        color = ke.ColorLibrary.get(preset)
        cube = app.scene.add_mesh(
            path, mesh, material, color=ke.Vec4(color.r, color.g, color.b, color.a)
        )
        cube.set_local_translation(ke.Vec3(*position))
        return cube

    first = add("/first", ke.ColorType.DARK_GREEN, (-0.55, 0, 0.35))
    second = add("/second", ke.ColorType.PASTEL_PINK, (0.55, 0, -0.65))
    camera = app.scene.define_prim("/export_camera", ke.scene.PrimType.CAMERA)
    camera.add_camera_component().set_perspective(45, 0.1, 100)
    app.draw_frame()
    assert app.get_graphics_device() is None, "Scene server created a graphics context"
    initial = server.snapshot
    app.draw_frame()
    assert server.snapshot is initial, "Unchanged scene produced a new snapshot"

    page.call("Runtime.enable")
    page.call("Page.enable")
    page.call(
        "Page.addScriptToEvaluateOnNewDocument",
        source="""
        window.socketCreations = 0;
        window.socketMessages = 0;
        const OriginalSocket = WebSocket;
        window.WebSocket = class extends OriginalSocket {
            constructor(...args) {
                super(...args);
                socketCreations++;
                this.addEventListener('message', () => socketMessages++);
            }
        };
    """,
    )
    url = f"http://127.0.0.1:{server.port}/?stream=ws&ui=0"
    page.call("Page.navigate", url=url)
    page.wait(f"window.viewer?.sequence === '{initial.sequence}' && viewer.frames > 4")
    before = capture(page, output / "stream-initial.png")
    assert all(value > 100 for value in visible_colors(before).values())

    # Export this exact scene, with no App or graphics resources required by the exporter.
    site = root / "static/KangEngine/demos/scene"
    site.mkdir(parents=True)
    for name in (
        "index.html",
        "scene_input.js",
        "scene_viewer.js",
        "scene_viewer.wasm",
        "scene_viewer.data",
    ):
        shutil.copy2(build / name, site / name)
    ke.render.export_scene(
        app.get_native_scene(),
        app.resources,
        site / "scene.kscene",
        camera_path="/export_camera",
    )

    first.set_local_translation(ke.Vec3(-0.9, 0.5, 0))
    second.remove()
    app.draw_frame()
    changed = server.snapshot
    delta = encode_packet(changed, initial)
    header = HEADER.unpack_from(delta)
    assert header[5:7] == (0, 0), "Transform-only delta resent resources"
    assert header[8] == 1, "Deletion missing from delta"
    page.wait(f"viewer.sequence === '{changed.sequence}' && viewer.objects === 1")
    moved = capture(page, output / "stream-moved.png")
    assert moved.tobytes() != before.tobytes()

    # A slow client acknowledges an old state after intervening changes.
    with connect(f"ws://127.0.0.1:{server.port}/ws", proxy=None) as slow:
        old = HEADER.unpack_from(slow.recv(timeout=5))
        first.remove()
        app.draw_frame()
        add("/replacement", ke.ColorType.PASTEL_PINK, (0, 0, 0))
        app.draw_frame()
        slow.send(struct.pack("<Q", old[3]))
        latest = HEADER.unpack_from(slow.recv(timeout=5))
        assert latest[4] == old[3] and latest[8] == 1, latest
        slow.send(struct.pack("<Q", latest[3]))
    page.wait(
        f"viewer.sequence === '{server.snapshot.sequence}' && viewer.objects === 1"
    )

    # Texture pixels are sent once, freed with their last object, and can be reintroduced.
    texture_path = output / "red.png"
    Image.fromarray(np.full((4, 4, 3), [250, 8, 4], dtype=np.uint8)).save(texture_path)
    textured = app.create_pbr_material(base_color=[1, 1, 1, 1])
    textured.texture_resources = {
        "base_color_texture": app.resources.register_texture_source(
            "red", str(texture_path), srgb=True
        )
    }
    textured_cube = app.scene.add_mesh("/textured", mesh, textured)
    textured_cube.set_local_translation(ke.Vec3(1.5, 0, 0))
    app.draw_frame()
    page.wait(
        f"viewer.sequence === '{server.snapshot.sequence}' && viewer.objects === 2"
    )
    textured_image = capture(page, output / "stream-textured.png")
    red_pixels = sum(r > g * 2 and r > b * 2 for r, g, b in textured_image.getdata())
    assert red_pixels > 100, red_pixels
    textured_cube.remove()
    app.draw_frame()
    page.wait(
        f"viewer.sequence === '{server.snapshot.sequence}' && viewer.objects === 1"
    )
    assert not server.snapshot.textures
    textured_cube = app.scene.add_mesh("/textured_again", mesh, textured)
    textured_cube.set_local_translation(ke.Vec3(1.5, 0, 0))
    app.draw_frame()
    page.wait(
        f"viewer.sequence === '{server.snapshot.sequence}' && viewer.objects === 2"
    )

    # Material and all five light kinds flow through the shared native render passes.
    material.base_color = [0.1, 0.1, 1, 1]
    app.draw_frame()
    page.wait(f"viewer.sequence === '{server.snapshot.sequence}'")
    recolored = capture(page, output / "stream-material.png")
    assert recolored.tobytes() != textured_image.tobytes()
    app.scene.get_prim_at_path("/lights/default_directional").set_visible(False)
    rig = app.scene.define_prim("/light_rig", ke.scene.PrimType.XFORM)
    rig.set_local_translation(ke.Vec3(0, 0, 3))
    for kind, light_type in (
        ("directional", ke.scene.DirectionalLight),
        ("point", ke.scene.PointLight),
        ("spot", ke.scene.SpotLight),
        ("rect", ke.scene.RectLight),
        ("dome", ke.scene.DomeLight),
    ):
        subject = app.scene.define_prim("/light_rig/light", ke.scene.PrimType.LIGHT)
        light = light_type()
        light.intensity = 0.3 if kind == "dome" else 20
        getattr(subject, f"set_{kind}_light")(light)
        app.draw_frame()
        page.wait(f"viewer.sequence === '{server.snapshot.sequence}'")
        lit = capture(page, output / f"light-{kind}.png")
        subject.set_visible(False)
        app.draw_frame()
        page.wait(f"viewer.sequence === '{server.snapshot.sequence}'")
        dark = capture(page, output / f"light-{kind}-hidden.png")
        assert (
            np.mean(np.asarray(lit, dtype=float) - np.asarray(dark, dtype=float)) > 0.1
        ), kind
        app.scene.remove_prim("/light_rig/light")
    app.scene.remove_prim("/light_rig")
    app.scene.get_prim_at_path("/lights/default_directional").set_visible(True)
    app.draw_frame()
    page.wait(f"viewer.sequence === '{server.snapshot.sequence}'")

    # Reconnect replaces the complete identity domain without duplicating objects.
    sockets = page.evaluate("socketCreations")
    messages = page.evaluate("socketMessages")
    with server.condition:
        clients = tuple(server.clients)
    for client in clients:
        client.close()
    page.wait(
        f"socketCreations > {sockets} && socketMessages > {messages} && viewer.objects === 2"
    )
    capture(page, output / "stream-reconnected.png")
    assert not page.evaluate("viewer.inputError")

    handler = partial(SimpleHTTPRequestHandler, directory=str(root / "static"))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as files:
        Thread(target=files.serve_forever, daemon=True).start()
        try:
            page.call(
                "Page.navigate",
                url=f"http://127.0.0.1:{files.server_port}/KangEngine/demos/scene/?scene=scene.kscene&ui=0",
            )
            page.wait(
                "window.viewer?.sequence === '1' && viewer.objects === 2 && viewer.frames > 4"
            )
            from_file = capture(page, output / "static-file.png")
            assert from_file.tobytes() == before.tobytes(), (
                "File and server rendering differ"
            )
            assert page.evaluate("socketCreations") == 0, (
                "Static file opened a WebSocket"
            )

            # Adjacent identities above JS's integer precision must remain distinct.
            frame = _ke._RenderSceneDataCollector().collect(
                app.get_native_scene(), app.resources, "/export_camera"
            )
            high = 2**53 + 101
            for i, item in enumerate(frame["objects"]):
                item["id"] = high + i
                item["mesh_id"] += high
                item["material_id"] += high
                for texture in item["textures"].values():
                    texture["id"] += high
            state = ScenePacketState()
            full = state.update(frame)
            assert not apply_packet(page, encode_packet(full))
            assert page.evaluate("viewer.objects") == 2
            # Existing static files have the same records without the v2 extension.
            legacy = bytearray(encode_packet(full))
            struct.pack_into("<I", legacy, 4, 1)
            del legacy[HEADER.size : HEADER.size + EXTENSION.size]
            assert not apply_packet(page, legacy)
            assert page.evaluate("viewer.objects") == 2
            accepted = capture(page, output / "accepted-high-ids.png")
            malformed = encode_packet(full)[:-4]
            assert apply_packet(page, malformed), "Truncated input was accepted"
            assert page.evaluate("viewer.objects") == 2
            rect = {"type": "rect", "world": np.eye(4), "light": ke.scene.RectLight()}
            excess_lights = ScenePacketState().update({**frame, "lights": [rect] * 17})
            assert "16 visible RectLights" in apply_packet(
                page, encode_packet(excess_lights)
            )
            assert page.evaluate("viewer.objects") == 2
            page.evaluate("viewer.inputError = ''")
            retained = capture(page, output / "rejected-input-retained.png")
            assert retained.tobytes() == accepted.tobytes(), (
                "Rejected input changed the rendered scene"
            )
            # A subsequent valid delta must still use the previously accepted resources.
            update = {
                "incremental": True,
                "objects": [],
                "removed_objects": [high],
                "lights": None,
            }
            reduced = state.update(update)
            assert not apply_packet(page, encode_packet(reduced, full))
            assert page.evaluate("viewer.objects") == 1
            assert not apply_packet(
                page,
                encode_packet(
                    state.update({**update, "removed_objects": [high + 1]}), reduced
                ),
            )
            assert page.evaluate("viewer.objects") == 0
        finally:
            files.shutdown()
    assert not page.errors, page.errors
    return {
        "adapter": page.evaluate("viewer.adapter"),
        "graphics_context": False,
        "checks": [
            "App stream",
            "unchanged state",
            "delta resource reuse",
            "object deletion",
            "slow-client deletion",
            "texture upload/release/reuse",
            "material update",
            "five light kinds",
            "reconnect",
            "static subpath",
            "file/stream pixel parity",
            "version 1 file compatibility",
            "uint64 IDs",
            "malformed packet rejection",
        ],
    }


def main(validate_scene=validate, output_name="scene-smoke", app_factory=ke.App):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build/web/viewer"))
    parser.add_argument(
        "--chrome",
        default=shutil.which("google-chrome")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    )
    args = parser.parse_args()
    build = args.build.resolve()
    output = build / output_name
    output.mkdir(exist_ok=True)
    app = app_factory()
    try:
        app.initialize(viewer="scene", web_host="127.0.0.1", web_port=0, web_root=build)
        with TemporaryDirectory(prefix="kang-scene-test-") as temporary:
            root = Path(temporary)
            profile = root / "chrome"
            command = [
                args.chrome,
                f"--user-data-dir={profile}",
                "--remote-debugging-port=0",
                "--headless=new",
                "--no-first-run",
                "--disable-software-rasterizer",
                "--window-size=800,600",
                "about:blank",
            ]
            with (
                (output / "chrome.log").open("wb") as log,
                subprocess.Popen(command, stderr=log) as chrome,
            ):
                try:
                    port_file = profile / "DevToolsActivePort"
                    deadline = time.monotonic() + 15
                    while not port_file.exists():
                        if time.monotonic() > deadline or chrome.poll() is not None:
                            raise RuntimeError("Chrome did not start")
                        time.sleep(0.1)
                    port = int(port_file.read_text().splitlines()[0])
                    target = next(
                        item
                        for item in read_json(port, "json/list")
                        if item["type"] == "page"
                    )
                    with connect(target["webSocketDebuggerUrl"], proxy=None) as socket:
                        page = Page(socket)
                        report = validate_scene(app, page, root, output, build)
                        report["browser"] = read_json(port, "json/version")["Browser"]
                        # Let Chrome finish profile writes before removing its directory.
                        page.call("Browser.close")
                        chrome.wait(timeout=10)
                    (output / "result.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
                    print(json.dumps(report, indent=2))
                finally:
                    if chrome.poll() is None:
                        chrome.terminate()
                        chrome.wait(timeout=10)
    finally:
        app.close()


if __name__ == "__main__":
    main()
