"""Exercise the standalone scene graph through ImGui and the WebGPU viewport."""

from smoke import main


def validate(page, output, url):
    page.call("Runtime.enable")
    page.call("Page.enable")
    page.call(
        "Emulation.setDeviceMetricsOverride",
        width=1000,
        height=1100,
        deviceScaleFactor=1,
        mobile=False,
    )
    page.call(
        "Page.addScriptToEvaluateOnNewDocument",
        source="""
        window.socketCount = 0;
        window.WebSocket = class { constructor() { socketCount++; throw Error("Unexpected WebSocket"); } };
    """,
    )
    page.call("Page.navigate", url=url + "?editor=1")
    page.wait("window.viewer?.objects === 2 && viewer.frames > 6")

    gesture = page.gesture

    def shot(name):
        page.settle()
        return (
            page.screenshot(output / (name + ".png"))
            .crop((250, 330, 700, 720))
            .tobytes()
        )

    def add(y):
        gesture(64, 52)
        gesture(80, y)

    original = shot("initial")
    add(75)  # Group
    gesture(754, 762, dx=50)
    gesture(765, 834)  # Apply TRS
    add(113)  # Sphere
    sphere = shot("sphere")
    assert sphere != original and page.evaluate(
        "viewer.objects === 3 && viewer.selectionVisible"
    )
    gesture(899, 858)  # Parent
    gesture(797, 907)  # /Group_1
    assert shot("reparented") == sphere, (
        "Moving under a translated group changed the world pose"
    )
    gesture(737, 239)
    assert shot("hidden") == original and not page.evaluate("viewer.selectionVisible")
    gesture(737, 239)
    assert shot("restored") == sphere
    gesture(795, 239)  # Select the group
    grouped = shot("group")
    gesture(775, 907)  # Reset properties, keeping the new hierarchy
    reset = shot("reset")
    assert reset != grouped and page.evaluate("viewer.objects === 3")
    gesture(758, 882)
    gesture(430, 585)  # Cancel deletion
    assert shot("cancel") == reset and page.evaluate("viewer.objects === 3")
    # Right-clicking a branch offers the same confirmation as Inspector.
    for event in ("mouseMoved", "mousePressed", "mouseReleased"):
        page.call(
            "Input.dispatchMouseEvent",
            type=event,
            x=795,
            y=239,
            **({} if event == "mouseMoved" else {"button": "right", "clickCount": 1}),
        )
        page.settle()
    gesture(832, 251)  # Delete subtree
    gesture(490, 585)
    assert shot("deleted") == original and page.evaluate(
        "viewer.objects === 2 && !viewer.selectionVisible"
    )

    # Search reaches a mesh below the collapsed, read-only resource folders.
    gesture(813, 100)
    for char in "Meshes":
        page.call(
            "Input.dispatchKeyEvent",
            type="keyDown",
            key=char,
            code="Key" + char.upper(),
            text=char,
        )
        page.call(
            "Input.dispatchKeyEvent", type="keyUp", key=char, code="Key" + char.upper()
        )
    page.settle()
    gesture(805, 168)  # First mesh below the folder
    assert not page.evaluate("viewer.selectionVisible")
    gesture(737, 168)
    assert shot("resources") == original and page.evaluate("viewer.objects === 2")

    gesture(23, 52)
    gesture(55, 119)  # File -> New scene
    gesture(465, 576)
    assert page.evaluate("viewer.objects === 0 && !viewer.clip")
    add(95)  # Cube
    assert page.evaluate("viewer.objects === 1 && viewer.selectionVisible")
    add(171)  # Camera
    before_light = shot("camera")
    assert not page.evaluate("viewer.selectionVisible")
    fov = (785, 875, 852, 890)
    initial = page.screenshot(output / "initial-fov.png").crop(fov)
    gesture(780, 882, dx=70)
    gesture(767, 954)  # Apply camera
    gesture(795, 144)  # Switch to the sun and back to reload the camera
    gesture(795, 215)
    assert (
        page.screenshot(output / "changed-fov.png").crop(fov).tobytes()
        != initial.tobytes()
    )
    gesture(766, 1026)  # Reset local edits
    assert (
        page.screenshot(output / "reset-fov.png").crop(fov).tobytes()
        == initial.tobytes()
    )
    add(189)  # Light -> Point
    gesture(167, 207)
    lit = shot("point")
    assert lit != before_light
    gesture(788, 882, dx=80)
    gesture(765, 905)  # Apply light
    assert shot("intensity") != lit
    gesture(500, 550)
    page.wait("viewer.pickCompleted === 1 && viewer.selectionVisible", timeout=5)
    assert (
        page.evaluate("!socketCount && !viewer.error && !viewer.inputError")
        and not page.errors
    ), page.errors
    return {
        "adapter": page.evaluate("viewer.adapter"),
        "checks": [
            "translated parent",
            "inherited visibility",
            "property reset",
            "context deletion",
            "read-only resource search",
            "new scene",
            "cube picking",
            "camera",
            "point light",
            "zero WebSockets",
        ],
    }


if __name__ == "__main__":
    main(validate, "editor-smoke")
