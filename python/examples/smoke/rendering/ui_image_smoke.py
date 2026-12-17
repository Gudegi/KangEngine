"""Exercise Python ImGui images through the shared RHI texture registry."""

import numpy as np

import kangengine as ke
from kangengine._core import _ke


class ImageApp(ke.App):
    def __init__(self):
        super().__init__()
        self.texture = None
        self.rounding = 0.0
        self.image_draws = 0

    def render(self):
        _ke.imgui.set_next_window_pos(0, 0)
        _ke.imgui.set_next_window_size(120, 90)
        visible = _ke.imgui.begin("RHI image smoke", _ke.imgui.WindowFlags_NoTitleBar)
        try:
            if visible:
                _ke.imgui.image(self.texture, 32, 24, rounding=self.rounding)
                self.image_draws += 1
        finally:
            _ke.imgui.end()


def check_hidden_ui(graphics_backend_type):
    class HiddenApp(ke.App):
        frames = 0

        def render(self):
            # Examples can submit widgets unconditionally inside render().
            ke.imgui.set_next_window_size(120, 90)
            visible = ke.imgui.begin("Hidden panel")
            try:
                assert not visible
                ke.imgui.text("Hidden")
                assert ke.imgui.checkbox("Enabled", True) == (False, True)
                assert ke.imgui.slider_float("Scale", 0.5, 0, 1) == (False, 0.5)
                assert ke.imgui.input_text("Name", "상자") == (False, "상자")
            finally:
                ke.imgui.end()
            self.frames += 1

    app = HiddenApp()
    try:
        app.initialize(
            width=128, height=96, hide_ui=True, headless=True,
            graphics_backend_type=graphics_backend_type,
        )
        app.update_and_draw()
        app.draw_frame()
        assert app.frames == 2
        app.check_error()
    finally:
        app.close()
    print("PASS: hidden UI preserves widget values and render callbacks")


def main(*, graphics_backend_type=ke.render.BackendType.OPENGL):
    check_hidden_ui(graphics_backend_type)
    app = ImageApp()
    app.initialize(
        width=128, height=96, hide_ui=False, headless=True,
        graphics_backend_type=graphics_backend_type,
    )
    try:
        for rounding in (0.0, 6.0):
            pixels = np.full((8, 8, 4), [20, 230, 80, 255], dtype=np.uint8)
            app.texture = app.create_texture(pixels, flip=False)
            app.rounding = rounding
            for _ in range(3):
                app.draw_frame()
                app.check_error()
        assert app.image_draws == 6, app.image_draws
        print("PASS: Python plain/rounded UI images and per-frame registration")
    finally:
        app.close()


if __name__ == "__main__":
    main()
