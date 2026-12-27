"""Exercise physics controls across successive windowless WebGPU sessions."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import kangengine as ke
import numpy as np
from remote_ui_smoke import capture, click, isolated_preferences, pointer, press

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from sim_world_minimal import MinimalSimWorldApp
from sim_world_multi_env import MultiEnvSimWorldApp
from simulation.scene_editor_ball_drop import BallDrop
from urdf_dof_control import UrdfDofControlApp, default_urdf_path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
from kangengine_editor.scene.scene_editor import SceneEditor


def grab(app, x, y):
    # Resolve the asynchronous pick before the ball starts to fall.
    app.send_key_event(key=ke.keys.LEFT_SHIFT, down=True)
    pointer(app, x, y, 0)
    for _ in range(6):
        pointer(app, x, y, 1)


def release(app, x, y):
    pointer(app, x, y, 0)
    app.send_key_event(key=ke.keys.LEFT_SHIFT, down=False)


def pull_ball(app, ball, x, y):
    grab(app, x, y)
    assert app.get_selection().prim.get_path() == "/Ball"
    pointer(app, x + 140, y, 1)
    deadline = time.monotonic() + 2
    while ball.get_world_translation().x < 0.42 and time.monotonic() < deadline:
        app.update_and_draw()
    release(app, x + 140, y)
    assert ball.get_world_translation().x >= 0.42


def layouts(app):
    for mode in (ke.UILayoutMode.VIEWER, ke.UILayoutMode.EDITOR):
        app.set_ui_layout_mode(mode)
        for _ in range(4):
            pointer(app, 545, 289, 0)
        click(app, 545, 289)
        yield mode


def check_articulation_inspector():
    app = UrdfDofControlApp(default_urdf_path())
    app.fixed_base = True
    try:
        app.initialize(
            width=1000, height=850, up_axis=ke.UpAxis.Z, headless=True,
            graphics_backend_type=ke.render.BackendType.WEBGPU,
        )
        app.setup()
        app.set_simulation_paused(True)
        app.set_ui_layout_mode(ke.UILayoutMode.VIEWER)
        inspector = app.physics_inspector

        def inspect(prim):
            app.select_prim(prim)
            for _ in range(4):
                app.draw_frame()
            assert app.get_selection().prim is prim
            info = inspector._selected_info
            assert info is not None and info["kind"] == "articulation", prim.get_path()
            assert inspector._inspection_details()[1] is not None
            return info["body_id"]

        # Select before the first render, then select the link directly in Scene Graph.
        mesh = app.scene.get_prim_at_path("/g1/pelvis/visual_0")
        assert inspect(mesh) == 0
        first = app.get_selection()
        assert first.instance_index >= 0
        initial_instance = first.handle, first.instance_index
        app.clear_selection()
        assert inspect(mesh) == 0
        assert (app.get_selection().handle, app.get_selection().instance_index) == initial_instance

        # The app owns Active and Manipulation. Only Visible is editable here.
        def state_rows():
            return capture(app)[696:797, 732:979]

        initial = state_rows()
        click(app, 958, 710)
        click(app, 964, 778)
        pointer(app, 520, 420, 0)
        assert mesh.is_active() and mesh.get_manipulation_policy() == ke.scene.ManipulationPolicy.INHERIT
        np.testing.assert_array_equal(state_rows(), initial)
        click(app, 958, 744)
        assert not mesh.is_visible() and mesh.is_active()
        click(app, 958, 744)
        assert mesh.is_visible() and mesh.is_active()

        # Read-only rows must still reflect changes made by the app.
        pointer(app, 520, 420, 0)
        mesh.set_active(False)
        mesh.set_manipulation_policy(ke.scene.ManipulationPolicy.SELF)
        app.draw_frame()
        updated = state_rows()
        assert np.any(updated[:30] != initial[:30])
        np.testing.assert_array_equal(updated[34:63], initial[34:63])
        assert np.any(updated[68:] != initial[68:])
        mesh.set_active(True)
        mesh.set_manipulation_policy(ke.scene.ManipulationPolicy.INHERIT)
        assert inspect(mesh.get_parent()) == 0

        # Fixed frames share a physical link, shifting subsequent source indices.
        links = app.articulation_visual_view.body_prims
        ankle = next(link for link in links if link.get_name() == "left_ankle_roll_link")
        assert inspect(ankle.get_child("left_foot_link")) == links.index(ankle)
        hip = next(link for link in links if link.get_name() == "right_hip_pitch_link")
        assert inspect(hip) == inspect(hip.get_child("visual_0")) == links.index(hip)

        app.select_prim(app.scene.get_prim_at_path("/g1"))
        app.draw_frame()
        assert inspector._selected_info is None

        # Reusing a visual path must not transfer the deleted mesh's physics binding.
        path = mesh.get_path()
        assert app.scene.remove_prim(path)
        cube = app.scene.add_mesh(
            path, ke.geometry.create_cube_data(0.2), app.standard_materials.common
        ).prim
        app.select_prim(cube)
        assert inspector._inspection_details() == (None, None)
        app.draw_frame()
        assert app.get_selection().instance_index >= 0
        assert inspector.source.resolve_selection(app.get_selection()) == (None, {})
        assert inspector._inspection_details() == (None, None)
    finally:
        app.close()
        # Both the link owner and the visual bridge retain PhysX across GPU sessions.
        app.robot = app.visual = None


def check_runtime_scene(path):
    app = ke.App()
    try:
        app.initialize(
            width=1000, height=850, up_axis=ke.UpAxis.Z, headless=True,
            graphics_backend_type=ke.render.BackendType.WEBGPU,
        )
        app.load_scene(path)
        body = app.scene.get_prim_at_path("/Ball").get_rigid_body_component()
        for mode in layouts(app):
            press(app, ke.keys.SPACE)
            assert not body.registered, mode
        app.save_scene(path.with_name("runtime.kscene"))

        # Motion owns Space even when the app has enabled simulation controls.
        app.set_simulation_hotkeys_enabled(True)
        panel = ke.MotionSequencerPanel()
        panel.set_motion("test", 30, 30.0)
        app.playback_controller.add_target(panel)
        for mode in layouts(app):
            press(app, ke.keys.SPACE)
            assert not panel.is_playing() and app.is_simulation_paused(), mode
            press(app, ke.keys.ENTER)
            assert app.is_simulation_paused() and not app.consume_simulation_step()
            press(app, ke.keys.SPACE)
            assert panel.is_playing() and not app.is_simulation_paused(), mode
            assert not body.registered
        app.playback_controller.remove_target(panel)
        press(app, ke.keys.SPACE)
        assert app.is_simulation_paused() and panel.is_playing()
        assert not body.registered
    finally:
        app.close()


def check_preview(app, path):
    play, step, reset, stop = 448, 488, 528, 568
    ball = app.scene.get_prim_at_path("/Ball")
    body = ball.get_rigid_body_component()
    assert not body.registered
    click(app, step, 18)
    app.update_and_draw()
    assert body.registered
    click(app, 970, 296)  # Scene visibility is locked even while paused.
    assert ball.is_visible()
    height = ball.get_world_translation().z
    assert 2.5997 < height < 2.59999, (app.backend, height)
    app.update_and_draw()
    assert ball.get_world_translation().z == height
    click(app, reset, 18)
    assert abs(ball.get_world_translation().z - 2.6) < 1e-5

    click(app, play, 18)
    app.set_interaction_mode(ke.InteractionMode.FORCE)
    pull_ball(app, ball, 405, 289)

    click(app, play, 18)
    assert ball.get_world_translation().z < height
    pointer(app, 545, 289, 0)
    press(app, ke.keys.R)
    assert abs(ball.get_world_translation().z - 2.6) < 1e-5
    click(app, step, 18)
    app.update_and_draw()
    click(app, stop, 18)
    assert not body.registered
    assert abs(ball.get_world_translation().z - 2.6) < 1e-5
    click(app, 970, 296)
    assert not ball.is_visible()
    click(app, 970, 296)
    assert ball.is_visible()

    app.save_scene(path)
    click(app, step, 18)
    with np.testing.assert_raises_regex(RuntimeError, "before saving"):
        app.save_scene(path)
    with np.testing.assert_raises_regex(RuntimeError, "Stop scene physics"):
        app.set_physics_preview_backend("physx")
    app.load_scene(path)
    assert not body.registered
    body = app.scene.get_prim_at_path("/Ball").get_rigid_body_component()
    assert not body.registered
    for mode in layouts(app):
        press(app, ke.keys.SPACE)
        assert body.registered, mode
        click(app, stop, 18)
        assert not body.registered, mode


def check_newton_drag(app):
    # Only the navigation camera sees this block between it and the ball.
    ball = app.scene.get_prim_at_path("/Ball")
    body = ball.get_rigid_body_component()
    block = app.scene.get_prim_at_path("/Block_2")
    block.set_local_translation(ke.Vec3(1.7, -3, 3.05))
    camera = app.scene.define_prim("/Cam", ke.scene.PrimType.CAMERA)
    camera.set_local_translation(ke.Vec3(0.4, 0, 7))
    camera.add_camera_component().set_perspective(45, 0.1, 100)

    # Each failed pointer callback must release the preview and allow retry.
    app.set_interaction_mode(ke.InteractionMode.FORCE)
    for method in ("load_picking", "ForceDrag.update", "ForceDrag.end"):
        click(app, 448, 18)
        assert body.registered
        with patch(
            f"kangengine.adapters.newton.force_drag.{method}",
            side_effect=RuntimeError(method),
        ) as callback:
            grab(app, 405, 289)
            release(app, 405, 289)
            callback.assert_called_once()
        assert not body.registered
        assert abs(ball.get_world_translation().z - 2.6) < 1e-5

    click(app, 448, 18)
    assert body.registered
    app.set_active_scene_camera(camera)
    app.set_ui_layout_mode(ke.UILayoutMode.OVERLAY)
    for _ in range(4):
        app.draw_frame()
    pull_ball(app, ball, 500, 425)
    assert abs(block.get_world_translation().x - 1.7) < 1e-5


def check(app, path=None):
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
            click(app, 30, 297)  # View
            click(app, 88, 316)  # Physics Inspector
            static, dynamic, simple_static, simple_dynamic = 323, 357, 391, 425
            for y in (static, dynamic, simple_static, simple_dynamic):
                click(app, 230, y)
            assert inspector.static_visible and inspector.dynamic_visible
            click(app, 230, static)
            click(app, 230, dynamic)
            assert inspector.static_visible and inspector.dynamic_visible
            click(app, 230, simple_static)
            click(app, 230, simple_dynamic)
            assert not inspector.static_visible and not inspector.dynamic_visible
            click(app, 230, 465)  # Contacts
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
        if isinstance(app, SceneEditor):
            if isinstance(app, BallDrop) and app.backend == "newton":
                check_newton_drag(app)
                return
            if path is None:
                assert app.scene.get_prim_at_path("/Ball") is None
                assert app.scene.get_prim_at_path("/Floor") is None
                return
            click(app, 30, 200)  # View
            click(app, 88, 219)  # Physics Inspector
            # Compare the ball away from the popup and the selection highlight.
            def ball_pixels():
                return capture(app)[266:342, 386:437, :3]

            plain = ball_pixels()
            click(app, 230, 260)  # Dynamic Colliders
            mesh = ball_pixels()
            click(app, 230, 260)
            click(app, 230, 328)  # Simple Dynamic Colliders
            simple = ball_pixels()
            assert np.count_nonzero(mesh != plain) > np.count_nonzero(simple != plain) > 0
            click(app, 230, 550)  # Pick Colliders
            click(app, 230, 408)  # Body COM
            click(app, 230, 368)  # Contacts expands the menu
            click(app, 675, 730)
            click(app, 350, 430)
            assert app.get_selection().prim.get_path() == "/Block_2"
            check_preview(app, path)
            return

        play, step = 484, 524
        app.set_simulation_paused(True)
        click(app, play, 18)
        assert not app.is_simulation_paused()
        click(app, play, 18)
        assert app.is_simulation_paused()
        click(app, step, 18)
        assert app.consume_simulation_step()
        assert not app.consume_simulation_step()

        for mode in layouts(app):
            press(app, ke.keys.ENTER)
            assert not app.is_simulation_paused(), mode
            press(app, ke.keys.SPACE)
            assert app.is_simulation_paused(), mode
            # Live physics has no recording to scrub or rewind.
            paused_time = app.world.sim_time
            for key in (ke.keys.LEFT, ke.keys.RIGHT, ke.keys.HOME, ke.keys.END):
                press(app, key)
                assert app.is_simulation_paused() and app.world.sim_time == paused_time
            with patch.object(app, "_reset", wraps=app._reset) as reset:
                press(app, ke.keys.R)
                reset.assert_called_once_with()
    finally:
        app.close()


def main():
    check_articulation_inspector()
    check(MinimalSimWorldApp())
    check(MultiEnvSimWorldApp(8, 1.0))
    check(SceneEditor())
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "preview.kscene"
        check(BallDrop(), path)
        check_runtime_scene(path)
        check(SceneEditor(path, backend="newton"), path)
    check(BallDrop(backend="newton"))
    print("physics_ui_smoke: PASS")


if __name__ == "__main__":
    with isolated_preferences():
        main()
