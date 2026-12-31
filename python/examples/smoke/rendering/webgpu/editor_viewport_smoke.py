"""Check viewport framing, light ownership and persistence in the integrated editor."""

import numpy as np

import kangengine as ke
from kangengine.app.mcp.control import camera_get

from editor_workspace_smoke import draw_frames, finish_project, run_session
from remote_ui_smoke import click, click_button, isolated_preferences, pointer, press, widget_position
from kangengine_editor.project_io import read_project


def switch(app, name):
    # KE workspace tabs at 1280 x 800 with the default font size.
    click(app, {"Layout": 442, "Animation": 530}[name], 30)
    draw_frames(app, 3)
    assert app._panel_layout.workspace == name


def scene_text(axis, scale):
    return f"""version: 1
upAxis: {axis}
metersPerUnit: {1 / scale}
resources:
  meshes:
    Box: {{type: Cube, size: {scale}}}
  materials:
    Paint: {{type: PBR}}
scene:
  Group:
    type: Xform
    transform: {{translate: [{2 * scale}, 0, 0], order: [translate]}}
    children:
      Left: {{type: Mesh, mesh: Box, material: Paint}}
      Right:
        type: Mesh
        mesh: Box
        material: Paint
        transform: {{translate: [{2 * scale}, 0, 0], order: [translate]}}
      Hidden:
        type: Mesh
        visible: false
        mesh: Box
        material: Paint
        transform: {{translate: [10000, 0, 0], order: [translate]}}
      Shot:
        type: Camera
        verticalFovDegrees: 32
        nearPlane: 0.1
        farPlane: 1000
        transform: {{translate: [0, 1, 3], order: [translate]}}
"""


def projection(app):
    camera = app.get_camera()
    return camera.get_fov(), camera.get_near_plane(), camera.get_far_plane()


def check_lighting(app):
    """Compare rendered pixels so a stale or doubled light fails the check."""
    stage = app.viewport_stage

    def pixels(mode=None):
        if mode:
            stage.set_lighting(app, mode)
        app.update_and_draw()
        return app.read_rgb_pixels()

    assert stage.mode == "Auto"
    auto = pixels()
    dark = pixels("Scene")
    assert np.abs(auto.astype(float) - dark).mean() > 1
    np.testing.assert_array_equal(pixels("Environment"), auto)
    pixels("Studio")
    assert len(app.get_renderer().point_lights()) == 2
    np.testing.assert_array_equal(pixels("Auto"), auto)
    assert not app.get_renderer().point_lights()

    assert not app.project.dirty
    sun = app.scene.define_prim("/Sun", ke.scene.PrimType.LIGHT)
    light = ke.scene.DirectionalLight()
    sun.set_directional_light(light)
    authored = pixels()
    assert app.project.dirty
    assert not np.array_equal(authored, auto)
    np.testing.assert_array_equal(pixels("Scene"), authored)
    pixels("Auto")
    sun.set_visible(False)
    np.testing.assert_array_equal(pixels(), dark)
    np.testing.assert_array_equal(pixels("Environment"), auto)
    assert (
        not sun.is_visible()
        and sun.get_directional_light().intensity == light.intensity
    )
    sun.set_visible(True)
    sun.set_active(False)
    np.testing.assert_array_equal(pixels("Auto"), dark)
    sun.set_active(True)
    light.intensity = 0
    light.ambient = ke.Vec3(0, 0, 0)
    sun.set_directional_light(light)
    np.testing.assert_array_equal(pixels(), dark)
    revision = app.project.revision
    app.remove_prim("/Sun")
    np.testing.assert_array_equal(pixels(), auto)
    assert app.project.revision == revision + 1


def check_navigation(app, scale):
    camera = app.get_camera()
    before = camera_get(app)
    fov = camera.get_fov()
    speed = app.get_camera_move_speed()
    direction = np.asarray(camera.get_camera_look_dir())
    up = np.asarray(camera.get_camera_up_dir())
    right = np.asarray(camera.get_camera_right_dir())

    def pan(x, y):
        for buttons, dx, dy in ((0, 0, 0), (4, 0, 0), (4, 40, 20), (0, 40, 20)):
            pointer(app, x + dx, y + dy, buttons)

    pan(1100, 200)
    assert camera_get(app) == before

    def move(distance):
        start = -direction * distance
        app.set_camera_view(start, [0, 0, 0])
        pan(640, 400)
        delta = np.asarray(camera.get_target_pos())
        assert np.dot(delta, right) < 0 < np.dot(delta, up)
        np.testing.assert_allclose(camera.get_camera_pos(), start + delta, rtol=1e-5)
        np.testing.assert_allclose(camera.get_camera_look_dir(), direction, atol=1e-6)
        return delta

    near = move(0.2 * scale)
    np.testing.assert_allclose(move(20 * scale), near * 100, rtol=1e-5)
    camera.set_fov(60)
    ratio = np.tan(np.radians(30)) / np.tan(np.radians(fov * 0.5))
    np.testing.assert_allclose(move(0.2 * scale), near * ratio, rtol=1e-5)
    camera.set_fov(fov)

    # Reuse one event interval across draws so timing jitter cannot affect the ratios.
    def keyboard(distance):
        app.set_camera_view(-direction * distance, [0, 0, 0])
        app.send_key_event(key=ke.keys.D, down=True)
        app.draw_frame()
        app.send_key_event(key=ke.keys.D, down=False)
        app.draw_frame()
        return np.asarray(camera.get_target_pos())

    step = keyboard(0.2 * scale)
    assert np.dot(step, right) > 0
    np.testing.assert_allclose(keyboard(20 * scale), step * 100, rtol=1e-5)
    app.set_camera_move_speed(15)  # 1.00x
    np.testing.assert_allclose(step, keyboard(0.2 * scale) * 1.5, rtol=1e-5)
    app.set_camera_move_speed(speed * 2)
    np.testing.assert_allclose(keyboard(0.2 * scale), step * 2, rtol=1e-5)
    app.set_camera_move_speed(0)
    np.testing.assert_array_equal(keyboard(scale), [0, 0, 0])
    np.testing.assert_allclose(move(0.2 * scale), near, rtol=1e-5)
    app.set_camera_move_speed(speed)
    app.set_camera_view(before["position"], before["target"])


def check_document(app, directory, axis, scale):
    history = app.scene_edits.doc.history
    stage = app.viewport_stage
    assert app.up_axis == getattr(ke.UpAxis, axis)
    assert camera_get(app)["target"] == [3 * scale, 0, 0]
    default_speed = app.get_camera_move_speed()
    assert default_speed == 22.5
    near, far = np.asarray(projection(app)[1:]) / scale
    assert 0 < near < 0.1 and far > 5
    for _ in range(4):
        app.update_and_draw()
    check_navigation(app, scale)
    check_lighting(app)
    revision = history.revision

    # A tool can own geometry and lights without changing the authored bounds.
    root = app._motion_preview_root()
    app.scene.add_mesh(
        f"{root}/Tool", ke.geometry.create_cube_data(10000), app.create_pbr_material()
    )
    app.scene.define_prim(f"{root}/Key", ke.scene.PrimType.LIGHT).set_point_light(
        ke.scene.PointLight()
    )
    app.update_and_draw()
    assert not app.get_renderer().point_lights()
    app.select_prim(app.scene.get_prim_at_path("/Group/Left"))

    # Switch tools without leaking clicks through to the scene below them.
    for y, mode in ((96, ke.InteractionMode.EDIT), (130, ke.InteractionMode.FORCE),
                    (62, ke.InteractionMode.INSPECT)):
        click(app, 52, y)
        assert app.get_interaction_mode() == mode
    click(app, 52, 174)
    widget_position(app, "Lighting", "_combo")
    widget_position(app, "Camera", "_combo")
    x, y = widget_position(app, "Focus on Selected", "_menu_item")
    click(app, x + 12, y + 8)
    assert camera_get(app)["target"] == [2 * scale, 0, 0]
    stage.frame(app)
    assert camera_get(app)["target"] == [3 * scale, 0, 0]

    # F uses the same bounds as the menu, retaining the user's viewing direction and speed.
    app.set_camera_move_speed(7.5)
    app.set_camera_view([4 * scale, 2 * scale, 3 * scale], [0, 0, 0])
    direction = app.get_camera().get_camera_look_dir()
    press(app, ke.keys.F)
    assert camera_get(app)["target"] == [2 * scale, 0, 0]
    np.testing.assert_allclose(app.get_camera().get_camera_look_dir(), direction, atol=1e-6)
    assert app.get_camera_move_speed() == 7.5
    app.select_prim(app.scene.get_prim_at_path("/Group"))
    press(app, ke.keys.F)
    assert camera_get(app)["target"] == [3 * scale, 0, 0]
    app.clear_selection()
    before = camera_get(app)
    press(app, ke.keys.F)
    assert camera_get(app) == before

    assert app._viewport_cameras() == ["/Group/Shot"]
    app.select_prim(app.scene.get_prim_at_path("/Group/Shot"))
    press(app, ke.keys.F)
    assert camera_get(app)["target"] == [2 * scale, 1, 3]
    app.clear_selection()
    app._view_scene_camera("/Group/Shot")
    assert camera_get(app)["position"] == [2 * scale, 1, 3]
    np.testing.assert_allclose(projection(app), [32, 0.1, 1000])
    app.set_camera_view([5, 3, 7], [1, 2, 3])
    view = camera_get(app)
    stage.set_lighting(app, "Studio")
    switch(app, "Animation")
    switch(app, "Layout")
    assert camera_get(app) == view and len(app.get_renderer().point_lights()) == 2
    # Navigation, previews and workspace switches leave the authored revision intact.
    assert history.revision == revision and history.dirty and not history.past

    text = app._capture_scene(str(directory))
    path = directory / "scene.kproj"
    app.save_project(path)
    finish_project(app)
    with path.open("rb") as stream:
        assert read_project(stream).scene == text
    exported = directory / "export.kscene"
    app._export_scene(str(exported))
    assert exported.read_text() == text
    assert not history.dirty
    assert "type: Light" not in text and "MotionPreview" not in text
    if ke.scene.has_usd_support():
        usd = directory / "export.usda"
        app._export_scene(str(usd))
        assert "Light" not in usd.read_text() and "MotionPreview" not in usd.read_text()

    stage.set_lighting(app, "Auto")
    app._install_project(app._prepare_project(path))
    assert camera_get(app) == view and stage.mode == "Auto"
    assert app.get_camera_move_speed() == 7.5
    app.set_camera_move_speed(default_speed)
    np.testing.assert_allclose(projection(app), [32, 0.1, 1000])
    app._view_scene_camera("/Group/Shot")
    assert camera_get(app)["position"] == [2 * scale, 1, 3]


def check_viewport(app, directory):
    check_document(app, directory, "Y", 100)
    scene = directory / "next.kscene"
    scene.write_text(scene_text("Z", 1))
    app.load_scene(scene)
    check_document(app, directory, "Z", 1)
    scene.write_text("version: 1\nupAxis: Z\nmetersPerUnit: 1\nscene: {}\n")
    app.load_scene(scene)
    assert app._scene_bounds() is None and not app._viewport_cameras()
    assert app.scene.get_prim_at_path("/lights/default_directional") is None
    app.update_and_draw()
    assert not app.get_renderer().point_lights()

    # The default editor backdrop fades to the edges. Custom clears stay uniform.
    pixels = app.read_rgb_pixels()
    h, w = pixels.shape[:2]
    assert pixels[h // 2, w // 2].mean() > pixels[0, 0].mean()
    app.set_background_color(ke.Vec4(0.1, 0.02, 0.02, 1.0))
    app.update_and_draw()
    pixels = app.read_rgb_pixels()
    np.testing.assert_array_equal(pixels[h // 2, w // 2], pixels[0, 0])
    assert pixels[0, 0, 0] > pixels[0, 0, 1]
    app._set_editor_background()

    # Pick a joint instance, then move the playhead before framing it.
    switch(app, "Animation")
    click_button(app, "Preview walk", colored=True)
    click_button(app, "Skeleton##display", colored=True)
    clip = app.selected_clip
    center = app._clip_world_points(clip)[5]
    app.set_camera_view(position=center + [0.2, -0.6, 0.1], target=center)
    draw_frames(app, 4)
    click(app, 624, 318)
    draw_frames(app, 4)
    pick = app.get_selection()
    assert pick.handle == clip.overlay.joint_handle() and pick.instance_index == 5
    app.sequencer.set_current_frame(26)
    press(app, ke.keys.F)
    foot = clip.points(clip.displayed.frame(26))[5] + clip.translation
    assert not np.allclose(foot, center)
    np.testing.assert_allclose(camera_get(app)["target"], foot, atol=1e-5)


if __name__ == "__main__":
    with isolated_preferences() as directory:
        scene = directory / "start.kscene"
        scene.write_text(scene_text("Y", 100))
        run_session(
            [str(scene), "--workspace", "Layout"],
            check_viewport,
            directory,
            width=1280,
            height=800,
        )
    print("PASS: editor viewport, light ownership and scene exports")
