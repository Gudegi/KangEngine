"""Exercise desktop viewport controls through Chrome's actual input events."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from smoke import main, wait_file


def validate(page, output, url):
    page.call("Runtime.enable")
    page.call("Page.enable")

    def key(code, symbol, modifiers=0, down=None):
        for pressed in (True, False) if down is None else (down,):
            page.call(
                "Input.dispatchKeyEvent",
                type="keyDown" if pressed else "keyUp",
                key=symbol,
                code=code,
                modifiers=modifiers,
            )
            page.settle()

    def drag(button, distance, *, x=400, y=430, dy=0, wheel=False):
        mask = 1 if button == "left" else 2
        for kind, t in (
            ("mouseMoved", 0),
            ("mousePressed", 0),
            ("mouseMoved", 0.5),
            ("mouseMoved", 1),
            ("mouseReleased", 1),
        ):
            held = kind == "mousePressed" or (kind == "mouseMoved" and t > 0)
            page.call(
                "Input.dispatchMouseEvent",
                type=kind,
                x=x + t * distance,
                y=y + t * dy,
                button=button,
                clickCount=1,
                buttons=mask if held else 0,
            )
            page.settle()
            if wheel and t == 0.5:
                page.call(
                    "Input.dispatchMouseEvent",
                    type="mouseWheel",
                    x=x + t * distance,
                    y=y + t * dy,
                    deltaX=0,
                    deltaY=100,
                    buttons=mask,
                )
                page.settle()

    def reset():
        page.evaluate("viewer.setOrbit(0, 0, 6)")
        page.settle()

    def resize(scale):
        page.call(
            "Emulation.setDeviceMetricsOverride",
            width=1280,
            height=790,
            deviceScaleFactor=scale,
            mobile=False,
        )

    for scale in (2, 1):
        resize(scale)
        page.call("Page.navigate", url=url + "?editor=1")
        page.wait("window.viewer?.frames > 5")
        reset()
        drag("left", 100)
        angle = 0.8  # 100 logical pixels at 0.008 radians per pixel.
        np.testing.assert_allclose(
            page.camera(),
            [-6 * math.sin(angle), 0, 6 * math.cos(angle), 0, 0, 0],
            atol=1e-5,
        )
        reset()
        drag("left", 0, dy=100)
        np.testing.assert_allclose(
            page.camera(),
            [0, 6 * math.sin(angle), 6 * math.cos(angle), 0, 0, 0],
            atol=1e-5,
        )
        reset()
        drag("right", 100)
        np.testing.assert_allclose(
            page.camera(),
            [0, 0, 6, 6 * math.sin(angle), 0, 6 - 6 * math.cos(angle)],
            atol=1e-5,
        )
        reset()
        position = page.camera()[:3]
        drag("right", 0, dy=100)
        expected = np.subtract(position, [0, 6 * math.sin(angle), 6 * math.cos(angle)])
        np.testing.assert_allclose(page.camera(), [*position, *expected], atol=1e-5)
        assert not page.evaluate("viewer.pickCompleted")
        target = page.camera()[3:]
        reset()
        # CDP delivers wheel deltas in device pixels, DOM WheelEvent uses CSS pixels.
        page.evaluate("canvas.onwheel = event => { window.wheelY = event.deltaY; }")
        page.call(
            "Input.dispatchMouseEvent",
            type="mouseWheel",
            x=400,
            y=430,
            deltaX=0,
            deltaY=-100 * scale,
        )
        page.settle()
        assert page.evaluate("wheelY") == -100
        np.testing.assert_allclose(
            page.camera(), [*np.add(target, [0, 0, 5.4]), *target], atol=1e-5
        )

    initial_y = page.camera()[1]
    key("KeyW", "w", down=True)
    moved = page.camera()
    assert moved[1] > initial_y and abs(moved[4] - moved[1]) < 1e-5, moved
    page.evaluate("canvas.blur()")
    page.settle()
    stopped = page.camera()
    page.settle()
    assert page.camera() == stopped
    page.evaluate("canvas.focus()")
    key("KeyW", "w", down=False)
    page.call("Page.reload")
    page.wait("window.viewer?.frames > 5")
    reset()
    page.evaluate("""let angle = 0;
    viewer.setCameraInputCallback((action, x, y) => {
        if (action !== "orbit") return false;
        angle += x * 0.01;
        viewer.setOrbit(angle, y * 0.01, 6);
        return true;
    })""")
    page.gesture(400, 430, 100)
    np.testing.assert_allclose(
        page.camera(), [6 * math.sin(1), 0, 6 * math.cos(1), 0, 0, 0], atol=1e-5
    )
    page.evaluate("viewer.setCameraInputCallback(null)")
    reset()
    drag("left", 100)
    assert page.camera()[0] < 0
    reset()
    page.gesture(1178, 52)
    page.gesture(1030, 365)  # Renderer Debug
    camera = page.camera()
    # The slider owns the gesture even while crossing into the scene.
    drag("left", -400, x=1050, y=611, wheel=True)
    assert page.camera() == camera
    drag("left", -115, x=1030, y=587, dy=-354)  # Release over +X
    page.settle()
    assert page.camera() == camera and not page.evaluate("viewer.pickCompleted")
    page.gesture(370, 420)
    page.wait("viewer.selectionVisible", timeout=3)
    key("Escape", "Escape")
    assert not page.evaluate("viewer.selectionVisible")
    picks = page.evaluate("viewer.pickCompleted")
    page.gesture(915, 233)  # Positive X on the view gizmo
    for _ in range(5):
        page.settle()
        if page.camera()[0] > 5.99:
            break
    assert page.camera()[0] > 5.99 and page.evaluate("viewer.pickCompleted") == picks
    reset()
    page.gesture(1060, 101)  # Scene filter
    camera = page.camera()
    key("KeyW", "w")
    key("KeyH", "h")
    assert page.camera() == camera
    key("Escape", "Escape")
    before = page.screenshot(output / "editor.png")
    key("KeyH", "h")
    hidden = page.screenshot(output / "hidden.png")
    assert (
        hidden.crop((985, 85, 1200, 320)).tobytes()
        != before.crop((985, 85, 1200, 320)).tobytes()
    )
    key("KeyH", "h")
    key("Slash", "?", 8)
    help_image = page.screenshot(output / "help.png")
    assert (
        help_image.crop((50, 100, 420, 360)).tobytes()
        != before.crop((50, 100, 420, 360)).tobytes()
    )
    key("Escape", "Escape")
    with TemporaryDirectory(dir=output) as tmp:
        page.call("Browser.setDownloadBehavior", behavior="allow", downloadPath=tmp)
        key("KeyT", "t")
        with Image.open(wait_file(Path(tmp) / "viewport.png")) as capture:
            assert capture.size == (1280, 720)
            assert np.asarray(capture).std() > 1

    # Cover the axis widget with the floating panel's Background Color field.
    page.gesture(1030, 365)
    drag("left", -146, x=1034, y=367, dy=-258)
    before_color = page.screenshot(output / "floating.png").getpixel((275, 305))
    camera = page.camera()
    page.gesture(896, 234, 59)
    after_color = page.screenshot(output / "color-edit.png").getpixel((275, 305))
    assert before_color != after_color, "Background Color did not change"
    assert page.camera() == camera, "The covered view gizmo rotated the camera"
    assert not page.errors, page.errors
    return {
        "adapter": page.evaluate("viewer.adapter"),
        "checks": [
            "DPR 1 and 2",
            "orbit",
            "look around",
            "zoom",
            "WASD",
            "blur",
            "camera override",
            "panel drag",
            "covered axis gizmo",
            "cancel selection",
            "axis gizmo",
            "text capture",
            "hide UI",
            "shortcut help",
            "viewport PNG",
        ],
    }


if __name__ == "__main__":
    main(validate, "viewport-input-smoke")
