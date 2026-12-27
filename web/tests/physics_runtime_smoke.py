"""Verify local CPU PhysX through real WebGPU frames and ImGui input."""

import os
import time
from pathlib import Path

import numpy as np
from smoke import main


def validate(page, output, url):
    page.call("Runtime.enable")
    page.call("Page.enable")
    page.call(
        "Emulation.setDeviceMetricsOverride",
        width=1280,
        height=790,
        deviceScaleFactor=1,
        mobile=False,
    )
    page.call(
        "Page.addScriptToEvaluateOnNewDocument",
        source="""
        window.WebSocket = class { constructor() { throw Error('Unexpected socket'); } };
        window.faults = [];
        const report = console.error;
        console.error = (...args) => { faults.push(args.join(' ')); report(...args); };
    """,
    )
    page.call("Page.navigate", url=url + "?physics=1")
    page.wait("window.viewer?.physics?.steps > 65", timeout=12)

    def settle():
        page.wait(f"viewer.frames > {page.evaluate('viewer.frames') + 2}", timeout=6)

    def click(x, y):
        for event in ("mouseMoved", "mousePressed", "mouseReleased"):
            page.call(
                "Input.dispatchMouseEvent",
                type=event,
                x=x,
                y=y,
                **(
                    {} if event == "mouseMoved" else {"button": "left", "clickCount": 1}
                ),
            )
            settle()

    def shot(name):
        return np.asarray(page.screenshot(output / (name + ".png")))[
            100:740, 315:955, :3
        ]

    settled = shot("settled")
    assert abs(page.evaluate("viewer.physics.y") - 0.26) < 0.03

    # Force mode reserves Shift + left drag for pulling. A plain click still selects.
    camera = page.camera()
    page.layout("Editor")
    click(1182, 17)  # Fold Controls for a wide viewport.
    # The demo's bodies are owned by PhysX, not by an editable scene.
    # Ignore the open popup at the left edge of the viewport.
    plain = shot("editor")[:, 90:]
    def open_physics_inspector():
        click(40, 275)  # View
        click(92, 294)  # Physics Inspector

    open_physics_inspector()
    click(232, 335)  # Dynamic Colliders
    outlines = shot("editor-colliders")[:, 90:]
    green = (outlines[..., 0] < 120) & (outlines[..., 1] > 200)
    assert np.count_nonzero(green & (plain[..., 1] < 180)) > 200
    click(232, 335)
    click(232, 403)  # Dynamic Colliders (Simple)
    simple = shot("editor-simple")[:, 90:]
    assert np.count_nonzero(simple != plain) > 200
    assert np.count_nonzero(simple != outlines) > 200
    click(232, 403)
    click(232, 444)  # Contacts
    click(850, 665)
    click(668, 17)  # Reset while running so the inspector observes the landing.
    page.wait("viewer.physics.steps > 145 && viewer.physics.contacts === 0", timeout=8)
    sleeping = shot("editor-sleeping")[:, 90:]
    blue = (sleeping[..., 2] > 190) & (sleeping[..., 0] < 100)
    assert np.count_nonzero(blue & (plain[..., 0] > 110)) > 100
    open_physics_inspector()
    click(232, 444)
    click(850, 665)
    click(43, 231)
    assert page.evaluate("Module._viewer_force_mode() && !viewer.pickCompleted")
    click(472, 482)
    page.wait("viewer.selectionVisible")
    assert not page.evaluate("viewer.physics.dragging")
    page.call(
        "Input.dispatchMouseEvent",
        type="mousePressed",
        x=472,
        y=482,
        button="left",
        buttons=1,
        clickCount=1,
        modifiers=8,
    )
    page.wait("viewer.physics.dragging && viewer.selectionVisible", timeout=4)
    page.call(
        "Input.dispatchMouseEvent",
        type="mouseReleased",
        x=472,
        y=482,
        button="left",
        clickCount=1,
    )
    page.wait("!viewer.physics.dragging")
    click(44, 163)
    assert not page.evaluate("Module._viewer_force_mode()")
    page.layout("Viewer")

    # Shift + drag a picked surface while keeping the orbit camera still.
    page.call("Input.dispatchMouseEvent", type="mouseMoved", x=630, y=490)
    settle()
    page.call(
        "Input.dispatchMouseEvent",
        type="mousePressed",
        x=630,
        y=490,
        button="left",
        buttons=1,
        clickCount=1,
        modifiers=8,
    )
    page.wait("viewer.physics.dragging && viewer.selectionVisible", timeout=4)
    for y in range(470, 215, -20):
        page.call(
            "Input.dispatchMouseEvent",
            type="mouseMoved",
            x=630,
            y=y,
            buttons=1,
            modifiers=8,
        )
        settle()
    assert page.camera() == camera
    assert np.count_nonzero(shot("pulled") != settled) > 9000
    page.call(
        "Input.dispatchMouseEvent",
        type="mouseReleased",
        x=630,
        y=215,
        button="left",
        clickCount=1,
    )
    page.wait("!viewer.physics.dragging")
    play, step, reset, stop = 588, 628, 668, 708
    click(play, 17)
    assert page.evaluate("viewer.physics.paused")
    paused = page.evaluate("viewer.physics.steps")
    settle()
    assert page.evaluate("viewer.physics.steps") == paused
    click(step, 17)
    assert page.evaluate("viewer.physics.steps") == paused + 1
    for code, symbol in (("Space", " "), ("Enter", "Enter"), ("Space", " ")):
        for event in ("keyDown", "keyUp"):
            page.call("Input.dispatchKeyEvent", type=event, code=code, key=symbol)
            settle()
        if code == "Enter":
            assert not page.evaluate("viewer.physics.paused")
        else:
            assert page.evaluate("viewer.physics.paused")
            assert page.evaluate("viewer.physics.steps") >= paused + 2
    click(reset, 17)
    assert page.evaluate("viewer.physics.steps === 0 && viewer.physics.paused")
    assert np.count_nonzero(shot("reset") != settled) > 2000
    click(1040, 150)
    page.wait("viewer.selectionVisible", timeout=4)
    page.call(
        "Emulation.setDeviceMetricsOverride",
        width=1280,
        height=1100,
        deviceScaleFactor=1,
        mobile=False,
    )
    settle()

    # Only the edited box touches the floor. Moving it away while paused
    # must invalidate the last step's contacts without advancing the clock.
    shot("box-inspector")
    page.gesture(1150, 620, dx=-180)
    click(1018, 905)
    assert page.evaluate("viewer.physics.steps === 0 && viewer.physics.y < 0.26")
    click(step, 17)
    assert page.evaluate("viewer.physics.steps === 1 && viewer.physics.contacts > 0")
    for _ in range(3):
        page.gesture(1150, 620, dx=80)
    click(1018, 905)
    assert page.evaluate("viewer.physics.steps === 1 && viewer.physics.contacts === 0")
    assert page.evaluate("viewer.physics.y > 2.3")
    page.call(
        "Emulation.setDeviceMetricsOverride",
        width=1280,
        height=790,
        deviceScaleFactor=1,
        mobile=False,
    )
    settle()
    click(136, 252)  # +Y impulse
    click(44, 198)  # Add box
    assert page.evaluate("viewer.physics.boxes === 10 && viewer.physics.steps === 1")
    click(step, 17)
    assert page.evaluate("viewer.physics.boxes === 11 && viewer.physics.y > 2")
    click(264, 164)
    click(play, 17)
    page.wait(
        "viewer.physics.steps > 35 && viewer.physics.gravity > 0 && viewer.physics.y > 3",
        timeout=5,
    )
    click(stop, 17)
    assert page.evaluate("viewer.physics.boxes === 10 && viewer.physics.actors === 10")
    resources = page.evaluate("viewer.physics.resources")
    assert resources > 0
    for _ in range(3):
        click(121, 203)
        click(step, 17)
        assert page.evaluate(
            "viewer.physics.boxes === 100 && viewer.physics.actors === 100"
        )
        click(stop, 17)
        assert page.evaluate("viewer.physics.actors === 10 && viewer.objects === 11")
        assert page.evaluate("viewer.physics.resources") == resources
    click(110, 203)
    click(play, 17)
    page.wait("viewer.physics.steps > 90 && viewer.physics.boxes === 100")
    shot("hundred")
    start = time.monotonic()
    duration = float(os.environ.get("KANGENGINE_PHYSX_SMOKE_SECONDS", "3"))
    initial = page.evaluate(
        "[viewer.frames, viewer.physics.steps, Module.HEAPU8.length]"
    )
    peak = initial[2]
    while time.monotonic() - start < duration:
        time.sleep(min(1, duration))
        assert page.evaluate(
            "viewer.physics.actors === 100 && viewer.objects === 101 && !viewer.error"
        )
        assert page.evaluate("viewer.physics.resources") == resources
        peak = max(peak, page.evaluate("Module.HEAPU8.length"))
    elapsed = time.monotonic() - start
    end = page.evaluate("[viewer.frames, viewer.physics.steps, Module.HEAPU8.length]")
    stats = {
        "seconds": elapsed,
        "fps": (end[0] - initial[0]) / elapsed,
        "steps_per_second": (end[1] - initial[1]) / elapsed,
        "heap": [initial[2], end[2]],
        "peak_heap": peak,
        "scene_resources": resources,
    }
    print(stats, flush=True)
    assert stats["steps_per_second"] > 0
    page.evaluate('canvas.style.display = "none"')
    time.sleep(0.3)
    page.evaluate('canvas.style.display = "block"')
    settle()
    assert page.evaluate("viewer.physics.paused")

    def drop(*files, expect_error=False):
        data = {
            "items": [],
            "files": [str(f.resolve()) for f in files],
            "dragOperationsMask": 1,
        }
        for event in ("dragEnter", "dragOver", "drop"):
            page.call("Input.dispatchDragEvent", type=event, x=600, y=490, data=data)
        if expect_error:
            page.wait(
                "viewer.inputError?.includes('MJCF or URDF')",
                allow_failure=True,
                timeout=5,
            )
            return
        page.wait(f"viewer.asset === '{files[0].name}'", timeout=12, allow_failure=True)
        settle()

    cart = Path("assets/characters/cartpole")
    drop(cart / "box.obj", expect_error=True)
    assert page.evaluate("viewer.physics.actors === 100 && viewer.objects === 101")
    drop(cart / "cartpole.urdf", cart / "box.obj")
    cart_rest = shot("cartpole")
    assert page.evaluate("viewer.physics.dofs === 2 && viewer.physics.paused")
    click(245, 305)
    click(84, 339)  # Apply joint pose without advancing simulation time.
    assert page.evaluate("viewer.physics.paused && viewer.physics.steps === 0")
    assert np.count_nonzero(shot("joint-pose") != cart_rest) > 1000
    click(play, 17)
    page.wait("viewer.physics.steps >= 75")
    assert np.count_nonzero(shot("cartpole-running") != cart_rest) > 1000
    # Preserve the relative mesh directory during a real folder import.
    page.evaluate(
        "HTMLInputElement.prototype.click = function() { window.picker = this; }; sceneInput.chooseFiles(true)"
    )
    picker = page.call("Runtime.evaluate", expression="picker")["result"]["objectId"]
    page.call(
        "DOM.setFileInputFiles",
        objectId=picker,
        files=[str(Path("assets/characters/g1").resolve())],
    )
    settle()
    shot("models")
    click(535, 358)
    page.wait("viewer.asset === 'g1/g1_29dof.xml'", timeout=10)
    settle()
    assert page.evaluate("viewer.physics.dofs === 29 && viewer.physics.paused")
    g1 = shot("g1")
    click(1242, 122)  # Publish the changed lighting even while paused.
    assert np.count_nonzero(shot("sun-hidden") != g1) > 1000
    click(1242, 122)
    assert np.array_equal(shot("sun-restored"), g1)
    # The live robot exposes the body hierarchy as well as its visual meshes.
    click(982, 207)  # robot
    click(1040, 235)  # pelvis
    pelvis = shot("pelvis")
    click(1242, 235)
    hidden = shot("pelvis-hidden")
    assert np.count_nonzero(hidden != pelvis) > 1000
    click(1242, 235)
    assert np.array_equal(shot("pelvis-restored"), pelvis)

    # The Controls dock must not grow into the viewport on a
    # round trip between normal and Retina displays.
    for scale in (2, 1):
        page.call(
            "Emulation.setDeviceMetricsOverride",
            width=1280,
            height=790,
            deviceScaleFactor=scale,
            mobile=False,
        )
        page.wait(f"canvas.width === {1280 * scale}")
        settle()
    np.testing.assert_array_equal(shot("controls-restored")[:220, :180], pelvis[:220, :180])
    click(243, 305)
    click(play, 17)
    page.wait("viewer.physics.steps >= 60", timeout=6)
    assert np.count_nonzero(shot("g1-moving") != g1) > 1000
    click(252, 198)
    assert page.evaluate(
        "viewer.physics.steps === 0 && viewer.physics.paused && !viewer.physics.fixedBase"
    )
    root_y = page.evaluate("viewer.physics.y")
    click(play, 17)
    page.wait("viewer.physics.steps >= 120", timeout=6)
    shot("g1-free")
    assert abs(page.evaluate("viewer.physics.y") - root_y) > 0.01
    click(stop, 17)
    page.evaluate("viewer.setOrbit(0.46, 0.16, 5.15)")
    settle()

    def rows(name):
        return np.asarray(page.screenshot(output / (name + ".png")))[108:310, 966:]

    before = rows("unfiltered")
    click(1050, 88)
    page.type_text("ankle")
    filtered = rows("ankle")
    assert not np.array_equal(before, filtered)
    click(646, 260)  # Picking a different link must preserve the search.
    page.wait("viewer.selectionVisible")
    np.testing.assert_array_equal(rows("filtered-pick"), filtered)

    def left_dock(width):
        page.call(
            "Emulation.setDeviceMetricsOverride",
            width=width, height=540, deviceScaleFactor=1, mobile=False,
        )
        page.wait(f"canvas.width === {width}")
        settle()
        return np.asarray(page.screenshot(output / f"dock-{width}.png"))[75:145, :175]

    # A narrow canvas folds Controls. Opening the dock still works, and
    # shrinking again must leave space for the viewport.
    folded = left_dock(800)
    click(702, 17)
    expanded = left_dock(800)
    assert np.count_nonzero(folded != expanded) > 1000
    np.testing.assert_array_equal(left_dock(620), folded)
    np.testing.assert_array_equal(left_dock(1280), expanded)
    print(
        page.evaluate("viewer.physics"), page.evaluate("faults.slice(0,3)"), flush=True
    )
    assert not page.errors, page.errors
    assert not page.evaluate("faults.length")
    adapter = page.evaluate("viewer.adapter")
    page.call("Page.navigate", url=url + "?physics=1&stream=ws")
    page.wait(
        "window.viewer?.inputError?.includes('Choose either local physics')",
        allow_failure=True,
    )
    assert page.evaluate("!viewer.physics && !faults.length")
    return {
        "adapter": adapter,
        "hundred_boxes": stats,
        "checks": [
            "gravity",
            "pause",
            "step",
            "reset",
            "editor force tool",
            "shift drag",
            "impulse",
            "100 boxes",
            "hidden pause",
            "import recovery",
            "URDF",
            "MJCF",
            "PD",
            "paused body edit",
            "paused joint pose",
            "robot hierarchy and inherited visibility",
            "free base",
            "stream exclusion",
        ],
    }


if __name__ == "__main__":
    main(validate, "physics-runtime-smoke")
