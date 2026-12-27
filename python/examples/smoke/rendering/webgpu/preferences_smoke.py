"""Exercise native preferences without reading or writing the user's settings."""

from contextlib import contextmanager

import kangengine as ke
from remote_ui_smoke import SHORTCUT_MODIFIER, click, isolated_preferences, preferences_path, press


class PreferenceApp(ke.App):
    def pre_render(self):
        self.ke_theme = ke.imgui._editor_brand()


@contextmanager
def session(*, override=False, hidden=False, width=1000, height=850):
    app = PreferenceApp()
    try:
        if override:
            app.set_camera_move_speed(15)
            app.set_render_hz(0)
        app.initialize(
            width=width,
            height=height,
            headless=True,
            hide_ui=hidden,
            graphics_backend_type=ke.render.BackendType.WEBGPU,
        )
        for _ in range(4):
            app.update_and_draw()
        yield app
    finally:
        app.close()


def preferences(app):
    app.send_key_event(key=SHORTCUT_MODIFIER, down=True)
    press(app, ke.keys.COMMA)
    app.send_key_event(key=SHORTCUT_MODIFIER, down=False)
    app.update_and_draw()


def main():
    with isolated_preferences() as folder:
        path = preferences_path(folder)
        with session() as app:
            assert app.ke_theme and not path.exists()
            # Click near the upper left of the compact View button in both layouts.
            for mode in (ke.UILayoutMode.VIEWER, ke.UILayoutMode.OVERLAY):
                app.set_ui_layout_mode(mode)
                for _ in range(4):
                    app.draw_frame()
                click(app, 14, 50)
                click(app, 84, 90)  # Viewport Channels
                click(app, 198, 130)  # Normals
                renderer = app.get_renderer()
                assert renderer.view_mode == ke.render.RenderViewMode.NORMALS, mode
                renderer.set_view_mode(ke.render.RenderViewMode.RGB)
        path.parent.mkdir(exist_ok=True)
        for saved in ("font_size: 16\n", "theme: 99\n"):
            path.write_text(saved)
            with session() as app:
                assert app.ke_theme and path.read_text() == saved

    # Keep the original click positions on a saved Dracula layout until reset.
    with isolated_preferences(theme=0) as folder:
        path = preferences_path(folder)
        with session() as app:
            assert not app.ke_theme
            app.set_camera_move_speed(91)
            preferences(app)
            press(app, ke.keys.ESCAPE)
            preferences(app)
            click(app, 598, 439)  # Tooltips
            click(app, 240, 327)  # Navigation
            click(app, 598, 463)  # Invert mouse Y
            click(app, 240, 359)  # Display
            app.set_render_hz(75)
            for index, limit in enumerate((30, 60, 90, 120, 144, 0)):
                before = app.get_render_hz()
                click(app, 694, 342)  # FPS limit
                assert app.get_render_hz() == before
                click(app, 610, 369 + 23 * index)
                assert app.get_render_hz() == limit
            click(app, 694, 342)
            click(app, 610, 392)  # Persist 60 FPS across sessions.
            click(app, 598, 438)  # Show FPS
            click(app, 240, 391)  # Viewport
            click(app, 598, 462)  # View axes
            saved = path.read_text()
            for key in (
                "tooltips: false",
                "invert_y: true",
                "show_fps: false",
                "show_axes: false",
            ):
                assert key in saved, saved
            assert "move_speed" not in saved

        path.write_text(saved + "move_speed: 22\neditor_addons: [training]\neditor_addon_folders: [demo]\n")
        with session(hidden=True) as app:
            assert app.get_render_hz() == 0 and app.get_camera_move_speed() == 15
        with session(override=True) as app:
            assert app.get_render_hz() == 0 and app.get_camera_move_speed() == 15
        with session() as app:
            assert app.get_render_hz() == 60 and app.get_camera_move_speed() == 22
            preferences(app)
            click(app, 252, 608)
            click(app, 407, 453)  # Cancel
            assert not app.ke_theme and app.get_render_hz() == 60
            click(app, 252, 608)
            click(app, 495, 453)  # Restore Defaults
            assert app.ke_theme
            assert app.get_render_hz() == 0 and app.get_camera_move_speed() == 15
            assert app._editor_addons == ["training"]
            assert app._save_editor_addons([])
            assert app._editor_addon_folders == ["demo"]
            assert app._save_editor_addons([], [])
            assert path.read_text().strip() == "{}"
            click(app, 694, 405)  # Adjust the font size on the restored KE layout.
            assert "font_size" in path.read_text()
            assert app.ke_theme
        path.write_text("ui_scale: [")
        with session() as app:
            assert app.ke_theme and app.get_camera_move_speed() == 15
            assert path.read_text() == "ui_scale: ["
    print("PASS: preferences, session overrides, persistence and restore")


if __name__ == "__main__":
    main()
