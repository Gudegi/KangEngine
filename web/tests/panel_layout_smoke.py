"""Check shared layout switches and picking inside the docked viewport."""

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
    page.call("Page.navigate", url=url)
    page.wait("window.viewer?.frames > 6")
    page.evaluate("Module._viewer_camera(0, 0, 5)")

    def click(x, y):
        for event in ("mouseMoved", "mousePressed", "mouseReleased"):
            page.call(
                "Input.dispatchMouseEvent",
                type=event,
                x=x,
                y=y,
                button="left",
                clickCount=1,
            )
            frame = page.evaluate("viewer.frames")
            page.wait(f"viewer.frames > {frame + 2}")

    click(1103, 71)  # Performance tab
    click(991, 136)  # Enable profiling
    page.screenshot(output / "performance.png")
    assert page.evaluate("!viewer.pickCompleted")

    # The left cube covers this point only in the docked Editor viewport.
    click(1178, 52)
    click(370, 420)
    page.wait("viewer.selectionVisible && viewer.pickCompleted === 1", timeout=4)
    region = (330, 350, 472, 492)
    selected = page.screenshot(output / "editor.png")
    click(37, 215)  # Edit Transform
    editing = page.screenshot(output / "gizmo.png").crop(region)
    assert editing.tobytes() != selected.crop(region).tobytes(), (
        "Edit tool did not show the gizmo"
    )
    click(37, 183)  # Inspect
    assert (
        page.screenshot(output / "inspect.png").crop(region).tobytes()
        == selected.crop(region).tobytes()
    )

    # A visible handle can still miss input if its draw list belongs to another window.
    camera = page.camera()
    click(37, 215)
    page.gesture(445, 422, -65)  # Drag the X handle to the left.
    click(37, 183)
    moved = page.screenshot(output / "translated.png")
    assert page.camera() == camera, "Dragging the Editor handle moved the camera"
    background = selected.getpixel((280, 420))
    assert (
        moved.getpixel((280, 420)) != background
        and moved.getpixel((450, 420)) == background
    )

    # Scale always uses object axes. Returning to Edit restores the chosen space.
    click(37, 215)
    space_icon = (116, 206, 134, 224)
    world = page.screenshot(output / "world.png").crop(space_icon).tobytes()
    click(125, 215)
    click(37, 215)
    local = page.screenshot(output / "local.png").crop(space_icon).tobytes()
    assert local != world
    click(89, 215)
    page.gesture(344, 422, -35)
    click(37, 215)
    restored = page.screenshot(output / "scaled.png")
    assert restored.crop(space_icon).tobytes() == local
    assert (
        restored.getpixel((280, 370)) == background
        and moved.getpixel((280, 370)) != background
    )
    assert page.camera() == camera
    click(240, 125)  # Letterbox above the image
    assert page.evaluate("viewer.selectionVisible && viewer.pickCompleted === 1")

    click(1204, 52)  # Overlay
    page.screenshot(output / "overlay.png")
    click(1150, 52)  # Viewer
    click(243, 52)  # Inspect in the menu bar
    click(240, 420)  # Empty space to the left of the translated cube
    page.wait("!viewer.selectionVisible && viewer.pickCompleted === 2", timeout=4)
    page.screenshot(output / "viewer.png")

    # The left edge of the sidebar must stay at the same CSS coordinate
    # when moving between displays. A narrowed dock would pick the scene.
    for scale in (2, 1):
        page.call(
            "Emulation.setDeviceMetricsOverride",
            width=1280,
            height=790,
            deviceScaleFactor=scale,
            mobile=False,
        )
        frame = page.evaluate("viewer.frames")
        page.wait(f"canvas.width === {1280 * scale} && viewer.frames > {frame + 4}")
        click(1030, 300)
        assert page.evaluate("viewer.pickCompleted === 2")
        page.screenshot(output / f"sidebar-{scale}x.png")

    def sidebar_width(width):
        page.call(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=790,
            deviceScaleFactor=1,
            mobile=False,
        )
        frame = page.evaluate("viewer.frames")
        page.wait(f"canvas.width === {width} && viewer.frames > {frame + 4}")
        image = page.screenshot(output / f"resize-{width}.png")
        return width - next(
            x for x in range(width // 2, width) if max(image.getpixel((x, 334))) < 65
        )

    for width, expected in ((960, 280), (1600, 384), (2560, 480), (1280, 307)):
        assert abs(sidebar_width(width) - expected) <= 2
    # A manually widened split should survive a trip through the upper clamp.
    for kind, x in (
        ("mouseMoved", 972),
        ("mousePressed", 972),
        ("mouseMoved", 910),
        ("mouseReleased", 910),
    ):
        page.call(
            "Input.dispatchMouseEvent",
            type=kind,
            x=x,
            y=270,
            button="left",
            buttons=int(kind == "mousePressed" or (kind == "mouseMoved" and x == 910)),
            clickCount=1,
        )
        page.wait(f"viewer.frames > {page.evaluate('viewer.frames') + 3}")
    adjusted = sidebar_width(1280)
    assert adjusted > 350, adjusted
    assert abs(sidebar_width(2560) - 480) <= 2
    assert abs(sidebar_width(1280) - adjusted) <= 2
    assert not page.errors, page.errors
    return {
        "adapter": page.evaluate("viewer.adapter"),
        "picks": page.evaluate("viewer.pickCompleted"),
    }


if __name__ == "__main__":
    main(validate, "panel-layout-smoke")
