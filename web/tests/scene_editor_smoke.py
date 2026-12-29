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
        page.menu("Add", y)

    original = shot("initial")
    add(75)  # Group
    gesture(775, 638, dx=50)
    gesture(765, 780)  # Apply TRS
    add(113)  # Sphere
    sphere = shot("sphere")
    assert sphere != original and page.evaluate(
        "viewer.objects === 3 && viewer.selectionVisible"
    )
    # Move the mesh with the tree, then return it to the root from Inspector.
    gesture(804, 262, dy=-28)
    assert shot("dragged") == sphere
    gesture(971, 235)
    assert shot("drag-hidden") == original
    gesture(971, 235)
    gesture(899, 987)
    gesture(857, 1020)  # Root
    gesture(899, 987)  # Parent
    gesture(870, 1041)  # /Group_1
    assert shot("reparented") == sphere, (
        "Moving under a translated group changed the world pose"
    )
    gesture(971, 235)
    assert shot("hidden") == original and not page.evaluate("viewer.selectionVisible")
    gesture(971, 235)
    assert shot("restored") == sphere
    gesture(795, 239)  # Select the group
    grouped = shot("group")
    gesture(775, 1055)  # Reset properties, keeping the new hierarchy
    reset = shot("reset")
    assert reset != grouped and page.evaluate("viewer.objects === 3")
    gesture(758, 1023)
    gesture(430, 582)  # Cancel deletion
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
    gesture(832, 256)  # Delete subtree
    gesture(490, 585)
    assert shot("deleted") == original and page.evaluate(
        "viewer.objects === 2 && !viewer.selectionVisible"
    )

    # Search reaches a mesh below the collapsed, read-only resource folders.
    gesture(813, 88)
    page.type_text("Meshes")
    gesture(805, 151)  # First mesh below the folder
    assert not page.evaluate("viewer.selectionVisible")
    gesture(971, 151)
    assert shot("resources") == original and page.evaluate("viewer.objects === 2")

    page.menu("File", 96)  # New scene
    gesture(465, 576)
    assert page.evaluate("viewer.objects === 0 && !viewer.clip")
    add(95)  # Cube
    assert page.evaluate("viewer.objects === 1 && viewer.selectionVisible")
    add(181)  # Camera
    before_light = shot("camera")
    assert not page.evaluate("viewer.selectionVisible")
    fov = (850, 830, 950, 861)
    initial = page.screenshot(output / "initial-fov.png").crop(fov)
    gesture(870, 849, dx=70)
    gesture(767, 950)  # Apply camera
    gesture(795, 122)  # Switch to the sun and back to reload the camera
    gesture(795, 207)
    assert (
        page.screenshot(output / "changed-fov.png").crop(fov).tobytes()
        != initial.tobytes()
    )
    page.scroll(842, 870, 800)
    gesture(775, 1075)  # Reset local edits
    page.scroll(842, 870, -800)
    assert (
        page.screenshot(output / "reset-fov.png").crop(fov).tobytes()
        == initial.tobytes()
    )
    add(201)  # Light -> Point
    gesture(299, 224)
    lit = shot("point")
    assert lit != before_light
    gesture(875, 884, dx=80)
    gesture(765, 917)  # Apply light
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
            "drag and drop",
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
