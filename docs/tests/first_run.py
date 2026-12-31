"""Exercise the getting-started scripts with the active interpreter and a real window."""

import runpy
import sys
import tempfile
from contextlib import chdir
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import imageio.v3 as iio
import kangengine as ke
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
START = ROOT / "docs/getting_started"


def section(file, heading):
    source = file.read_text().split(heading, 1)[1].split("```python\n", 1)[1]
    return source.split("```", 1)[0]


def cocoa_key(app, code, text):
    """Put a key pair on this process's own Cocoa queue for GLFW to consume."""
    import AppKit

    application = AppKit.NSApplication.sharedApplication()
    window = next(
        window
        for window in application.windows()
        if window.isVisible() and window.canBecomeKeyWindow()
    )
    for event_type in (AppKit.NSEventTypeKeyDown, AppKit.NSEventTypeKeyUp):
        event = AppKit.NSEvent.keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode_(
            event_type,
            (0, 0),
            0,
            0.0,
            window.windowNumber(),
            None,
            text,
            text,
            False,
            code,
        )
        application.postEvent_atStart_(event, False)
        app.process_events()
        app.pre_update()


def window(app):
    try:
        app.setup()
        app.process_events()
        app.draw_frame()
        pixels = app.read_rgb_pixels()
        red, green, blue = pixels.astype(float).transpose(2, 0, 1)
        count = np.count_nonzero((red > green * 1.2) & (green > blue * 1.1))
        if not count:
            raise AssertionError("Expected a warm-colored object in the camera image")
        print(type(app).__name__, pixels.shape, count, "warm pixels")
        if hasattr(app, "ball"):

            def height():
                return app.ball.get_root_pose()[0].reshape(-1, 3)[0, 2].item()

            if "--cocoa" in sys.argv:
                app.set_simulation_paused(True)
                cocoa_key(app, 36, "\r")
                assert not app.is_simulation_paused()
                cocoa_key(app, 36, "\r")
                assert app.is_simulation_paused()
                cocoa_key(app, 49, " ")
                assert app.consume_simulation_step()
            start = height()
            app.fixed_update(1 / 60)
            assert height() < start
            for _ in range(180):
                app.fixed_update(1 / 60)
            floor = height()
            np.testing.assert_allclose(floor, 0.12, atol=0.01)
            if "--cocoa" in sys.argv:
                cocoa_key(app, 15, "r")
                print("Cocoa window events: Enter, Space, R")
            else:
                with patch.object(
                    ke.App, "was_key_pressed", lambda app, key: key == ke.keys.R
                ):
                    app.pre_update()
                print("Callback check only, window key events skipped")
            np.testing.assert_allclose(height(), 1.8, atol=1e-5)
            print("Ball center in meters", start, floor, height())
        else:
            owner = app.scene.get_prim_at_path("/box")
            assert owner is not None
    finally:
        app.cleanup()
        app.close()


def main():
    if sys.platform == "darwin":
        # GLFW can have no primary monitor after macOS puts the display to sleep.
        import ctypes

        cg = ctypes.CDLL(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        if not cg.CGDisplayIsActive(cg.CGMainDisplayID()):
            raise SystemExit(
                "Activate the display before running the macOS window examples"
            )
    module = Path(ke.__file__).resolve()
    if "--wheel" in sys.argv:
        expected = sys.argv[sys.argv.index("--wheel") + 1]
        assert not module.is_relative_to(ROOT) and version("kangengine") == expected
        assert ke.scene.has_usd_support()
        print("Wheel", version("kangengine"), module)
    else:
        assert module.is_relative_to(ROOT)
        print("Source", module)
    hello = section(START / "HELLO_APP.md", "# Hello App")
    assert hello == section(ROOT / "README.md", "## Quick Start")
    hierarchy = ROOT / "python/examples/web/gallery/hierarchy.py"
    with tempfile.TemporaryDirectory() as directory, chdir(directory):
        runpy.run_path(str(hierarchy), run_name="__main__")
        pixels = iio.imread("hierarchy.png")
        assert pixels.shape == (640, 960, 3) and pixels.std() > 5
        print("Parent and child positions and PNG", pixels.shape)
    with patch.object(ke.App, "start", window):
        for name, code in (
            ("HELLO_APP", hello),
            (
                "FIRST_SIMULATION",
                section(START / "FIRST_SIMULATION.md", "## Drop a ball"),
            ),
        ):
            exec(compile(code, str(START / f"{name}.md"), "exec"), {})


if __name__ == "__main__":
    main()
