"""Check windowless panel capture, pointer controls, and resize ownership."""

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np
import kangengine as ke
from kangengine.sim.run_mode import SimulationRunConfig, SimulationRunMode

SHORTCUT_MODIFIER = ke.keys.LEFT_SUPER if sys.platform == "darwin" else ke.keys.LEFT_CONTROL


@contextmanager
def isolated_preferences(*, font_size=None, theme=None):
    """Share temporary settings across restarts without loading personal add-ons."""
    with (
        TemporaryDirectory() as folder,
        patch.dict(os.environ, XDG_CONFIG_HOME=folder, APPDATA=folder),
    ):
        # Match resolved asset paths even when macOS uses /var for /private/var.
        folder = Path(folder).resolve()
        settings = {"font_size": font_size, "theme": theme}
        saved = "".join(f"{key}: {value}\n" for key, value in settings.items() if value is not None)
        if saved:
            path = preferences_path(folder)
            path.parent.mkdir(exist_ok=True)
            path.write_text(saved)
        yield folder


def preferences_path(folder):
    return folder / ("KangEngine" if os.name == "nt" else "kangengine") / "preferences.yaml"


class ProbeApp(ke.App):
    def setup(self):
        self.checked = False
        self.value = 0.0
        self.text = ""
        self.set_ui_layout_mode(mode=ke.UILayoutMode.OVERLAY)

    def pre_render(self):
        ke.imgui.set_next_window_pos(40, 60)
        ke.imgui.set_next_window_size(260, 200)
        if ke.imgui.begin("Remote controls"):
            self.check_position = ke.imgui.cursor_screen_pos()
            _, self.checked = ke.imgui.checkbox("Enabled", self.checked)
            self.slider_position = ke.imgui.cursor_screen_pos()
            _, self.value = ke.imgui.slider_float("Value", self.value, 0, 1)
            self.text_position = ke.imgui.cursor_screen_pos()
            _, self.text = ke.imgui.input_text("Text", self.text)
        ke.imgui.end()


def capture(app):
    request_id = app.request_ui_image()
    assert request_id is not None
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = app.poll_ui_image()
        if result is not None:
            assert result[0] == request_id
            return result[1]
        time.sleep(0.001)
    raise AssertionError("UI capture timed out")


def pointer(app, x, y, buttons):
    app.send_pointer_event(x=x, y=y, buttons=buttons)
    app.process_events()
    app.draw_frame()


def click(app, x, y):
    for buttons in (0, 1, 0, 0):
        pointer(app, x, y, buttons)


def widget_position(app, label, method="button"):
    draw = getattr(ke.imgui, method)
    positions = []

    def locate(text, *args, **kwargs):
        if text == label:
            positions.append(ke.imgui.cursor_screen_pos())
        return draw(text, *args, **kwargs)

    with patch.object(ke.imgui, method, locate):
        app.update_and_draw()
    assert len(positions) == 1, (label, positions)
    return positions[0]


def click_button(app, label, *, colored=False):
    x, y = widget_position(app, label, "_editor_button" if colored else "button")
    click(app, x + 8, y + 7)


def press(app, code):
    app.send_key_event(key=code, down=True)
    app.update_and_draw()
    app.update_and_draw()  # A held key must not trigger a second action.
    app.send_key_event(key=code, down=False)
    app.update_and_draw()


def main():
    app = ProbeApp()
    try:
        app.initialize(width=640, height=480, viewer="web")
        assert app.run_config.mode.value == "paced"
    finally:
        app.close()

    # Drive the same windowless UI directly. The web session waits for a
    # client in process_events() and owns the capture queue once connected.
    app = ProbeApp()
    retained = None
    try:
        app.initialize(
            width=640,
            height=480,
            headless=True,
            graphics_backend_type=ke.render.BackendType.WEBGPU,
        )
        app.configure_run(SimulationRunConfig(mode=SimulationRunMode.PACED))
        app.setup()
        for _ in range(3):
            app.draw_frame()
        initial = capture(app)
        assert initial.shape == (480, 640, 3)
        assert initial.dtype == np.uint8 and initial.std() > 1
        assert not np.array_equal(initial, app.read_rgb_pixels()), "Capture omitted the panels"

        # Panel input must not move the viewport camera.
        camera = np.array(app.get_camera().get_camera_pos())
        x, y = app.check_position
        pointer(app, x + 6, y + 6, 0)
        pointer(app, x + 6, y + 6, 1)
        pointer(app, x + 6, y + 6, 0)
        assert app.checked, "Remote checkbox did not toggle"
        x, y = app.slider_position
        pointer(app, x + 10, y + 6, 0)
        pointer(app, x + 10, y + 6, 1)
        pointer(app, x + 110, y + 6, 1)
        pointer(app, x + 110, y + 6, 0)
        assert app.value > 0.3, "Remote slider did not drag"
        app.send_pointer_event(x=x + 80, y=y + 6, buttons=0, wheel_y=1)
        app.draw_frame()
        np.testing.assert_array_equal(camera, np.array(app.get_camera().get_camera_pos()))

        # The same pointer route still drives the scene outside panels.
        pointer(app, 420, 320, 0)
        actions = []

        def consume_orbit(action, x, y):
            actions.append((action, x, y))
            return action == "orbit"

        app.set_camera_input_callback(consume_orbit)
        pointer(app, 420, 320, 1)
        pointer(app, 450, 340, 1)
        pointer(app, 450, 340, 0)
        np.testing.assert_array_equal(
            camera, np.array(app.get_camera().get_camera_pos())
        )
        assert actions == [("orbit", 30, 20)], actions
        app.send_pointer_event(x=420, y=320, buttons=0, wheel_y=1)
        # ImGui may defer queued motion/wheel until the preceding release is consumed.
        for _ in range(3):
            app.draw_frame()
        assert not np.array_equal(camera, np.array(app.get_camera().get_camera_pos()))
        assert actions[-1] == ("zoom", 0, 1)
        app.set_camera_input_callback(None)
        pointer(app, 420, 320, 1)
        pointer(app, 460, 340, 1)
        app.reset_remote_input()
        app.draw_frame()
        camera = np.array(app.get_camera().get_camera_pos())
        pointer(app, 480, 350, 0)
        np.testing.assert_array_equal(camera, np.array(app.get_camera().get_camera_pos()))

        # Text editing consumes app hotkeys and supports modifier/navigation keys.
        x, y = app.text_position
        for buttons in (0, 1, 0):
            pointer(app, x + 20, y + 6, buttons)
        for char in "htw42":
            key = ord(char.upper())
            app.send_key_event(key=key, down=True)
            app.send_text_input(text=char)
            app.draw_frame()
            app.send_key_event(key=key, down=False)
            app.draw_frame()
        assert app.text == "htw42", app.text
        np.testing.assert_array_equal(camera, np.array(app.get_camera().get_camera_pos()))
        app.send_key_event(key=SHORTCUT_MODIFIER, down=True)
        app.send_key_event(key=ke.keys.A, down=True)
        app.draw_frame()
        app.send_key_event(key=ke.keys.A, down=False)
        app.send_key_event(key=SHORTCUT_MODIFIER, down=False)
        app.draw_frame()
        app.send_text_input(text="7")
        app.draw_frame()
        assert app.text == "7", app.text
        app.send_key_event(key=ke.keys.BACKSPACE, down=True)
        app.draw_frame()
        app.send_key_event(key=ke.keys.BACKSPACE, down=False)
        app.draw_frame()
        assert app.text == "", app.text

        for buttons in (0, 1, 0):
            pointer(app, 420, 320, buttons)
        app.send_key_event(key=ke.keys.W, down=True)
        for _ in range(3):
            time.sleep(0.01)
            app.update_and_draw()
        assert app.is_key_pressed(ke.keys.W)
        assert not np.array_equal(camera, np.array(app.get_camera().get_camera_pos()))
        app.reset_remote_input()
        app.update_and_draw()
        assert not app.is_key_pressed(ke.keys.W)
        stopped = np.array(app.get_camera().get_camera_pos())
        time.sleep(0.01)
        app.update_and_draw()
        np.testing.assert_array_equal(stopped, np.array(app.get_camera().get_camera_pos()))

        retained = capture(app)
        copy = retained.copy()
        request_id = app.request_ui_image()
        app.resize_headless(width=800, height=600)
        try:
            app.request_ui_image()
        except RuntimeError as error:
            assert "Draw a UI frame" in str(error)
        else:
            raise AssertionError("Captured an uninitialized UI target after resize")
        app.draw_frame()
        deadline = time.monotonic() + 5
        while (result := app.poll_ui_image()) is None:
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert result[0] == request_id and result[1].shape == (480, 640, 3)
        assert capture(app).shape == (600, 800, 3)
        app.reset_remote_input()
    finally:
        app.close()
    np.testing.assert_array_equal(retained, copy)
    print("PASS: remote UI capture, pointer, keyboard/text, release, resize, and image lifetime")


if __name__ == "__main__":
    main()
