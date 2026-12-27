"""Exercise a packaged motion demo without any App or WebSocket connection."""

import base64
import struct
import time

from smoke import run_site


def validate(page, output, site, root):
    clip = site / "demos/scene/demo.kclip"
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
        window.socketCreations = 0;
        window.WebSocket = class { constructor() { socketCreations++; throw Error('Offline demo opened a socket'); } };
    """,
    )

    def settle():
        frame = page.evaluate("viewer.frames")
        page.wait(f"viewer.frames > {frame + 3}")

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

    def shot(name):
        settle()
        return (
            page.screenshot(output / (name + ".png"))
            .crop((310, 135, 710, 960))
            .tobytes()
        )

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

    url = root + "demos/scene/"
    page.call("Page.navigate", url=url)
    page.wait("window.viewer?.clip?.count === 240 && viewer.frames > 4")
    assert page.evaluate("socketCreations") == 0
    assert not page.evaluate("viewer.clip.playing")
    initial = shot("initial")
    # Seek across a full keyframe and then backwards through the same decoder.
    for frame in (60, 150, 239):
        page.evaluate(f"Module._viewer_playback(2, {frame})")
        page.wait(f"viewer.clip.frame === {frame}")
        assert shot(f"frame-{frame}") != initial
    page.evaluate("Module._viewer_playback(2, 0)")
    page.wait("viewer.clip.frame === 0")
    assert shot("rewound") == initial
    page.evaluate("canvas.focus()")
    for playing in (True, False):
        for event in ("keyDown", "keyUp"):
            page.call("Input.dispatchKeyEvent", type=event, code="Space", key=" ")
            settle()
        assert page.evaluate("viewer.clip.playing") == playing
    # Actual ImGui input, not DOM replacement controls.
    click(32, 124)
    page.wait("viewer.clip.playing && viewer.clip.frame > 1")
    click(32, 124)
    page.wait("!viewer.clip.playing")
    paused = page.evaluate("viewer.clip.frame")
    settle()
    assert page.evaluate("viewer.clip.frame") == paused
    click(80, 124)
    page.wait(f"viewer.clip.frame === {min(paused + 1, 239)}")
    click(130, 124)
    page.wait("viewer.clip.frame === 0")
    click(174, 121)  # Loop
    page.evaluate("Module._viewer_playback(2, 239); Module._viewer_playback(1, 0)")
    settle()
    page.wait("viewer.clip.frame === 239 && !viewer.clip.playing")
    click(174, 121)  # Loop
    page.evaluate("Module._viewer_playback(1, 0)")
    page.wait("viewer.clip.frame < 60 && viewer.clip.playing")
    page.evaluate("Module._viewer_playback(0, 0)")
    click(135, 158)
    page.wait(
        "viewer.clip.frame > 80 && viewer.clip.frame < 160 && !viewer.clip.playing"
    )
    page.screenshot(output / "scrubbed.png")
    page.evaluate("Module._viewer_playback(1, 0)")
    page.wait("viewer.clip.playing")
    page.evaluate('canvas.style.display = "none"')
    time.sleep(0.3)
    page.evaluate('canvas.style.display = "block"')
    settle()
    assert not page.evaluate("viewer.clip.playing")
    page.evaluate("Module._viewer_playback(2, 0)")
    page.wait("viewer.clip.frame === 0")
    click(835, 123)
    page.screenshot(output / "selected.png")
    selected = shot("selected-baseline")
    click(813, 923)  # Material
    page.screenshot(output / "material.png")
    click(913, 982)
    click(813, 913)
    edited = shot("material-edited")
    assert edited != selected, "Local material did not change rendered pixels"
    page.evaluate("Module._viewer_playback(2, 150); Module._viewer_playback(2, 0)")
    settle()
    assert page.evaluate("viewer.selectionVisible"), (
        "Clip keyframes discarded selection"
    )
    click(835, 123)
    assert shot("material-after-seek") == edited, (
        "Seeking discarded local material edits"
    )
    click(784, 946)
    assert shot("material-reset") == selected
    drag(776, 597, 70)
    click(756, 736)
    assert shot("transform-edited") != selected
    click(784, 946)
    assert shot("transform-reset") == selected
    # Reveal the shared Renderer Debug light controls.
    click(760, 454)
    click(797, 497)
    page.screenshot(output / "debug-sections.png")
    click(790, 535)
    click(792, 575)
    click(789, 640)
    page.screenshot(output / "light-controls.png")
    drag(877, 724, 100)
    assert shot("light-edited") != selected, (
        "Local light did not change rendered pixels"
    )
    page.screenshot(output / "lighting-panel.png")
    page.call("Page.reload")
    page.wait("window.viewer?.clip?.frame === 0 && viewer.frames > 4")
    assert page.evaluate("socketCreations") == 0
    retained = shot("before-invalid")
    adapter = page.evaluate("viewer.adapter")
    data = clip.read_bytes()

    # Reject unknown flags in a later packet before committing frame zero.
    clip_header = struct.calcsize("<4sIfI")
    first_size = struct.unpack_from("<I", data, clip_header)[0]
    second_packet = clip_header + first_size + 2 * struct.calcsize("<I")
    bad_flags = bytearray(data)
    bad_flags[second_packet + struct.calcsize("<4sI")] |= 0x80
    for invalid in (b"NOPE" + data[4:], data[:-1], bad_flags):
        encoded = base64.b64encode(invalid).decode()
        accepted = page.evaluate(
            "(() => { const bytes = Uint8Array.from(atob('"
            + encoded
            + "'), c => c.charCodeAt(0)); const ptr = Module._malloc(bytes.length); "
            "try { Module.HEAPU8.set(bytes, ptr); return Module._viewer_load_clip(ptr, bytes.length); } "
            "finally { Module._free(ptr); } })()"
        )
        assert not accepted and page.evaluate("viewer.inputError")
        page.evaluate('viewer.inputError = ""')
        assert shot("invalid-retained") == retained
    # Replace a playing packaged clip without keeping stale batches or controls.
    model = site.parent / "local.obj"
    model.write_text("v -1 -1 0\nv 1 -1 0\nv 0 1 0\nf 1 2 3\n")
    page.evaluate("Module._viewer_playback(1, 0)")
    page.wait("viewer.clip.playing")
    for event in ("dragEnter", "dragOver", "drop"):
        page.call(
            "Input.dispatchDragEvent",
            type=event,
            x=600,
            y=490,
            data={"items": [], "files": [str(model)], "dragOperationsMask": 1},
        )
    page.wait("viewer.asset === 'local.obj' && !viewer.clip")
    assert shot("direct-import") != retained
    assert page.evaluate(
        "viewer.batches === 0 && viewer.objects === 1 && socketCreations === 0"
    )
    page.call("Page.navigate", url=url + "?editor=1")
    page.wait("window.viewer?.objects === 2 && viewer.frames > 4")
    assert page.evaluate("!viewer.clip && socketCreations === 0")
    # The documentation iframe must not allocate a GPU until explicitly started.
    page.call(
        "Page.navigate",
        url=root + "guide/scene_rendering/BROWSER_SCENE.html",
    )
    page.wait('!!document.getElementById("kang-scene-demo")')
    assert (
        page.evaluate('document.getElementById("kang-scene-demo").getAttribute("src")')
        is None
    )
    page.evaluate(
        "document.querySelector('button[onclick*=\"kang-scene-demo\"]').scrollIntoView({block: 'center', behavior: 'instant'})"
    )
    time.sleep(0.3)
    position = page.evaluate(
        "(() => { const button = document.querySelector('button[onclick*=\"kang-scene-demo\"]'); "
        "const r = button.getBoundingClientRect(); "
        "return {x: r.x + r.width / 2, y: r.y + r.height / 2}; })()"
    )
    page.screenshot(output / "documentation-button.png")
    for kind in ("mousePressed", "mouseReleased"):
        page.call(
            "Input.dispatchMouseEvent",
            type=kind,
            **position,
            button="left",
            clickCount=1,
        )
    try:
        page.wait(
            'document.getElementById("kang-scene-demo").contentWindow.viewer?.clip?.count === 240'
        )
    except Exception:
        page.screenshot(output / "documentation-failure.png")
        raise
    assert (
        page.evaluate(
            'document.getElementById("kang-scene-demo").contentWindow.socketCreations'
        )
        == 0
    )
    page.evaluate(
        'document.getElementById("kang-scene-demo").scrollIntoView({block: "center", behavior: "instant"})'
    )
    time.sleep(0.2)
    page.screenshot(output / "documentation-demo.png")
    assert not page.errors, page.errors
    return {
        "adapter": adapter,
        "checks": [
            "packaged subpath",
            "zero WebSockets",
            "dynamic pose pixels",
            "keyframe forward/backward seek",
            "ImGui play/pause/step/reset/scrub",
            "offscreen pause",
            "local material persists through seek/reset",
            "local transform edit/reset",
            "local light edit",
            "reload",
            "loop/end",
            "invalid clip retains scene",
            "direct import replaces playback",
            "standalone editor",
            "documentation click-to-start iframe",
        ],
    }


if __name__ == "__main__":
    run_site(validate, "playback-smoke")
