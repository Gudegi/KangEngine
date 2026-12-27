"""Verify camera readback, keyframe interpolation and editable file round trips."""

import time
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from smoke import main, visible_colors, wait_file


def validate(page, output, url):
    page.call("Runtime.enable")
    page.call("Page.enable")
    click = page.gesture

    def navigate(width, height):
        page.call(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=height,
            deviceScaleFactor=1,
            mobile=False,
        )
        page.call("Page.navigate", url=url + "?editor=1")
        page.wait("window.viewer?.objects === 2 && viewer.frames > 6")

    def drop(path):
        data = {"items": [], "files": [str(path)], "dragOperationsMask": 1}
        for event in ("dragEnter", "dragOver", "drop"):
            page.call("Input.dispatchDragEvent", type=event, x=480, y=490, data=data)

    def key(code):
        for event in ("keyDown", "keyUp"):
            page.call("Input.dispatchKeyEvent", type=event, code=code, key=code)
            page.settle()

    def shot(name):
        page.settle()
        return (
            page.screenshot(output / (name + ".png"))
            .crop((200, 350, 709, 790))
            .tobytes()
        )

    with TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        page.call(
            "Browser.setDownloadBehavior", behavior="allow", downloadPath=str(folder)
        )
        navigate(1280, 920)
        page.layout("Editor")
        page.menu("View", 142)  # Camera View
        before = page.screenshot(output / "preview.png")
        preview = (200, 690, 790, 872)
        assert min(visible_colors(before.crop(preview)).values()) > 500
        page.evaluate("Module._viewer_camera(1.1, 0.3, 6)")
        page.settle()
        after = page.screenshot(output / "orbit.png")
        assert after.crop(preview).tobytes() == before.crop(preview).tobytes()
        assert (
            after.crop((215, 200, 760, 490)).tobytes()
            != before.crop((215, 200, 760, 490)).tobytes()
        )
        click(662, 679)
        with Image.open(wait_file(folder / "camera.png")) as capture:
            assert capture.size == (1920, 1080)
            assert (
                min(visible_colors(capture.convert("RGB").resize((480, 270))).values())
                > 500
            )

        navigate(1000, 1100)
        click(793, 179)  # First cube
        page.menu("Timeline")  # Timeline
        click(48, 211)  # Key at frame 0
        start = shot("start")
        click(401, 244)  # Last frame
        click(777, 639, dx=90)
        click(753, 780)
        click(48, 211)
        end = shot("end")
        assert end != start
        click(258, 244)
        middle = shot("middle")
        assert middle != start and middle != end
        # The ruler must follow selection even for tracks of equal length.
        def markers(name):
            page.settle()
            return page.screenshot(output / f"{name}.png").crop((105, 275, 410, 302)).tobytes()

        original = markers("first-track")
        click(793, 206)
        click(48, 211)
        click(330, 244)
        click(48, 211)
        click(258, 244)
        assert markers("second-track") != original
        click(793, 179)
        assert markers("first-again") == original
        page.menu("File", 116)  # Save scene
        archive = wait_file(folder / "scene.kscene")
        bad = folder / "bad.kscene"
        assert archive.read_bytes().startswith(b"version: 1\n")
        bad.write_bytes(archive.read_bytes()[:40])
        drop(bad)
        page.wait("viewer.inputError", allow_failure=True, timeout=5)
        page.evaluate("viewer.inputError = ''")
        assert shot("rejected") == middle

        # A fresh WASM instance must reconstruct meshes, shared materials and keys.
        navigate(1000, 1100)
        drop(archive)
        page.wait("viewer.asset === 'scene.kscene'", timeout=5)
        click(793, 179)
        page.menu("Timeline")
        assert shot("reopened") == middle
        click(140, 111)
        assert shot("rewound") == start
        click(401, 244)
        assert shot("last") == end
        key("Home")
        assert shot("home") == start
        key("ArrowRight")
        stepped = shot("stepped")
        assert stepped != start
        key("ArrowLeft")
        assert shot("left") == start
        click(86, 111)
        assert shot("button") == stepped
        key("End")
        assert shot("end-key") == end
        click(122, 210)  # Remove the last key and re-evaluate the track.
        assert shot("removed") == start
        drop(archive)
        page.settle()
        click(140, 111)
        click(40, 111)
        time.sleep(0.3)
        click(40, 111)
        assert shot("played") != start
        # Animated transforms can change between the pick request and GPU readback.
        click(40, 111)
        click(480, 850)
        page.wait("viewer.pickCompleted === 1 && !viewer.selectionVisible", timeout=3)
        click(600, 530)
        page.wait("viewer.pickCompleted === 2 && viewer.selectionVisible", timeout=3)
        click(40, 111)
        assert not page.errors and not page.evaluate("viewer.error"), page.errors
    return {
        "adapter": page.evaluate("viewer.adapter"),
        "checks": [
            "independent preview",
            "FHD PNG",
            "local keys",
            "switch equal-sized tracks",
            "interpolation",
            "playback",
            "ruler and keyboard navigation",
            "remove key",
            "failed load retains state",
            "fresh instance round trip",
            "picking during playback",
        ],
    }


if __name__ == "__main__":
    main(validate, "authoring-smoke")
