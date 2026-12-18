"""Exercise physics controls across successive windowless WebGPU sessions."""

from pathlib import Path
import sys

import kangengine as ke
import numpy as np
from remote_ui_smoke import capture, pointer

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from sim_world_minimal import MinimalSimWorldApp
from sim_world_multi_env import MultiEnvSimWorldApp
from simulation.scene_runtime import PhysicsSceneViewer, SceneRuntimeApp


def click(app, x, y):
    for buttons in (0, 1, 0, 0):
        pointer(app, x, y, buttons)


def check(app):
    try:
        # Fixed dimensions keep the toolbar and unscaled popup hit targets stable.
        app.initialize(
            width=1000,
            height=850,
            up_axis=ke.UpAxis.Z,
            headless=True,
            graphics_backend_type=ke.render.BackendType.WEBGPU,
        )
        app.setup()
        for _ in range(6):
            app.draw_frame()
        if isinstance(app, MinimalSimWorldApp):
            inspector = app.physics_inspector
            app.set_camera_view(position=[0, -4, 1.8], target=[0, 0, 1.8])
            click(app, 359, 445)
            for _ in range(4):
                app.draw_frame()
            assert app.get_selection().hit
            assert inspector._inspected_body is None
            assert app.scene.get_prim_at_path(inspector._selection_path) is None
            assert not inspector.static_visible and not inspector.dynamic_visible
            app.clear_selection()
            click(app, 30, 284)
            click(app, 88, 296)
            for y in (302, 326, 350, 374):
                click(app, 230, y)
            assert inspector.static_visible and inspector.dynamic_visible
            click(app, 230, 302)
            click(app, 230, 326)
            assert inspector.static_visible and inspector.dynamic_visible
            click(app, 230, 350)
            click(app, 230, 374)
            assert not inspector.static_visible and not inspector.dynamic_visible
            click(app, 230, 402)  # Contacts
            click(app, 675, 730)
            assert inspector.contacts_visible
            for _ in range(90):
                app.fixed_update(1 / 60)
                app.draw_frame()
            display = inspector._contact_display
            assert display.count == 0 and display.sleeping_count == 1
            assert display.batches["sleeping"]["active"]
            assert not display.batches["stick"]["active"]
            version = display.version
            app.fixed_update(1 / 60)
            app.draw_frame()
            assert display.version == version
            inspector.refresh()
            app.draw_frame()
            assert display.sleeping_count == 1
            app._reset()
            app.draw_frame()
            assert display.sleeping_count == 0
            assert not display.batches["sleeping"]["active"]
        if isinstance(app, PhysicsSceneViewer):
            click(app, 30, 284)  # View
            click(app, 88, 296)  # Physics Inspector
            # Compare the ball away from the popup and the selection highlight.
            def ball_pixels():
                return capture(app)[248:328, 378:433, :3]

            plain = ball_pixels()
            click(app, 230, 325)  # Dynamic Colliders
            mesh = ball_pixels()
            click(app, 230, 325)
            click(app, 230, 374)  # Dynamic Colliders (Simple)
            simple = ball_pixels()
            assert np.count_nonzero(mesh != plain) > np.count_nonzero(simple != plain) > 0
            click(app, 230, 530)  # Pick Colliders
            click(app, 230, 430)  # Body COM
            click(app, 230, 402)  # Contacts expands the menu
            click(app, 675, 730)
            click(app, 350, 430)
            assert app.get_selection().prim.get_path() == "/Block_2"
            if isinstance(app, SceneRuntimeApp):
                assert app.runtime._inspection_motion(app.get_selection().prim) is not None
                for _ in range(90):
                    app.fixed_update(1 / 240)
                app.draw_frame()
                rows = app.runtime._inspection_contacts(True)[0]
                assert len(rows) and np.isfinite(rows).all()
                for down in (True, False):
                    app.send_key_event(key=ke.keys.R, down=down)
                    app.process_events()
                    app.update_and_draw()
                assert app.is_simulation_paused()
                assert not len(app.runtime._inspection_contacts(True)[0])
            else:
                play, step, reset, stop = 457, 485, 514, 541
                ball = app.scene.get_prim_at_path("/Ball")
                click(app, play, 10)
                click(app, play, 10)
                click(app, step, 10)
                app.update_and_draw()
                assert ball.get_world_translation().z < 2.59999
                click(app, reset, 10)
                assert abs(ball.get_world_translation().z - 2.6) < 1e-5
                click(app, stop, 10)
                return

        play, step = 485, 514
        app.set_simulation_paused(True)
        click(app, play, 10)
        assert not app.is_simulation_paused()
        click(app, play, 10)
        assert app.is_simulation_paused()
        click(app, step, 10)
        assert app.consume_simulation_step()
        assert not app.consume_simulation_step()
    finally:
        app.close()


if __name__ == "__main__":
    check(MinimalSimWorldApp())
    check(MultiEnvSimWorldApp(8, 1.0))
    check(PhysicsSceneViewer())
    for backend in ("physx", "newton"):
        check(SceneRuntimeApp(backend))
    print("physics_ui_smoke: PASS")
