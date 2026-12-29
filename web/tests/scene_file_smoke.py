"""Edit a native App scene in Chrome and reopen it in a fresh App."""

from pathlib import Path
from tempfile import TemporaryDirectory

import kangengine as ke
import numpy as np
from PIL import Image
from smoke import main, wait_file


def write_scene(folder):
    app = ke.App()
    try:
        app.initialize(width=256, height=192, hide_ui=True, headless=True)
        app.set_camera_view(position=[0, 0, 5], target=[0, 0, 0])
        image = folder / "white.png"
        Image.new("RGB", (2, 2), "white").save(image)
        texture = app.load_texture(image, srgb=True)
        material = app.create_pbr_material(base_color_texture=texture)
        mesh = ke.scene.Prim.create_rectangle_data(1, 1, 1)
        for name, x in (("left", -1), ("right", 1)):
            view = app.scene.add_mesh(f"/{name}", mesh, material)
            view.prim.set_local_translation(ke.Vec3(x, 0, 0))
        shape = ke.asset.CollisionGeomDesc(
            type=ke.asset.CollisionGeomDescType.BOX, size=(0.5, 0.25, 0.125),
            position=(0, 0, 0), quat_xyzw=(0, 0, 0, 1),
        )
        app.scene.get_prim_at_path("/right").set_rigid_body(
            ke.asset.RigidDesc(collision_geoms=[shape]), dynamic=True,
        )
        app.scene.define_prim("/group", ke.scene.PrimType.XFORM)
        app.scene.get_root_prim().set_local_translation(ke.Vec3(0, 0.25, 0))
        camera = app.scene.define_prim("/shot", ke.scene.PrimType.CAMERA)
        camera.set_local_translation(ke.Vec3(2, 3, 4))
        camera.add_camera_component().set_perspective(57, 0.125, 250)
        sun = ke.scene.DirectionalLight()
        sun.intensity = 0.625
        app.scene.define_prim("/sun", ke.scene.PrimType.LIGHT).set_directional_light(sun)
        path = folder / "native.kscene"
        app.save_scene(path)
        assert "source: white.png" in path.read_text()
        return path, image
    finally:
        app.close()


def read_scene(path):
    app = ke.App()
    try:
        app.initialize(width=256, height=192, hide_ui=True, headless=True)
        app.load_scene(path)
        left = app.scene.get_prim_at_path("/group/left")
        right = app.scene.get_prim_at_path("/right")
        camera = app.scene.get_prim_at_path("/shot").get_camera_component()
        assert camera.position().z == 4 and camera.vertical_fov_degrees() == 57
        assert camera.near_plane() == 0.125 and camera.far_plane() == 250
        light = app.scene.get_prim_at_path("/sun").get_light_component()
        assert light.directional_light().intensity == 0.625
        assert right.get_world_translation().y == 0.25
        assert right.is_dynamic_rigid_body() and left.get_rigid_body() is None
        assert right.get_rigid_body().collision_geoms[0].size == [0.5, 0.25, 0.125]
        assert left.get_material() is right.get_material()
        assert left.get_mesh_data() is right.get_mesh_data()
        assert left.get_local_translation().x != -1
        material = left.get_material()
        assert material.base_color.x < 1, material.base_color.x
        assert material.metallic > 0, material.metallic
        app.update_and_draw()
        saved = path.with_name("reopened.kscene")
        app.save_scene(saved)
        text = saved.read_text()
        assert "tracks:" in text and "/group/left:" in text and "pixels:" in text
    finally:
        app.close()


def check_group_gizmo(page, folder, drop, save):
    path = folder / "group.kscene"
    app = ke.App()
    try:
        app.initialize(width=256, height=192, hide_ui=True, headless=True)
        app.set_camera_view(position=[0, 0, 5], target=[0, 0, 0])
        group = app.scene.define_prim("/group", ke.scene.PrimType.XFORM)
        group.set_manipulation_policy(ke.scene.ManipulationPolicy.ROOT)
        material = app.create_pbr_material()
        mesh = ke.geometry.create_cube_data(0.7)
        first = app.scene.add_mesh("/group/first", mesh, material).prim
        second = app.scene.add_mesh("/group/second", mesh, material).prim
        second.set_local_translation(ke.Vec3(1.25, 0, 0))
        assert first.resolve_manipulation_target() == group
        app.save_scene(path)
    finally:
        app.close()

    page.call(
        "Emulation.setDeviceMetricsOverride",
        width=1280, height=790, deviceScaleFactor=1, mobile=False,
    )
    drop(path)
    page.wait("viewer.asset === 'group.kscene'")
    page.evaluate("Module._viewer_camera(0, 0, 5)")
    page.settle()
    page.gesture(640, 395)
    page.wait("viewer.selectionVisible")
    page.gesture(115, 17)  # Translate the group via its first member.
    page.gesture(690, 395, dx=65)
    edited = save().rename(folder / "moved.kscene")

    app = ke.App()
    try:
        app.initialize(width=256, height=192, hide_ui=True, headless=True)
        app.load_scene(edited)
        group = app.scene.get_prim_at_path("/group")
        offset = group.get_world_translation().x
        assert offset > 0.5
        for name, x in (("first", 0), ("second", 1.25)):
            child = app.scene.get_prim_at_path(f"/group/{name}")
            assert child.resolve_manipulation_target() == group
            assert child.get_local_translation().x == x
            np.testing.assert_allclose(child.get_world_translation().x, offset + x, atol=1e-5)
    finally:
        app.close()


def add_robot(path):
    app = ke.App()
    try:
        app.initialize(width=256, height=192, hide_ui=True, headless=True, up_axis=ke.UpAxis.Z)
        app.load_scene(path)
        builder = ke.physics.ArticulationBuilder()
        fixed = app.scene.define_prim("/Fixed", ke.scene.PrimType.XFORM)
        fixed.set_local_translation(ke.Vec3(-1, 0, 0))
        fixed.set_rigid_body(
            app.scene.get_prim_at_path("/right").get_rigid_body(), dynamic=False,
        )
        shape = builder.SphereShape(0.1)
        builder.add_link("base", inertia_diagonal=(1, 1, 1), shapes=[shape])
        builder.add_link("arm", parent="base", position=(0, 0, 1),
                         joint=builder.RevoluteJoint(limits=(-0.5, 1)),
                         inertia_diagonal=(1, 1, 1), shapes=[shape])
        root = app.scene.define_prim("/Robot", ke.scene.PrimType.XFORM)
        root.create_articulation(builder.build())
        root.get_articulation_component().set_initial_dof_state([0.125], [-0.25])
        app.save_scene(path)
    finally:
        app.close()


def check_preview(page, output):
    # The right mesh is dynamic. Measure its pixels inside the viewport,
    # independent of the toolbar and the changing performance display.
    page.layout("Editor")
    page.settle()

    def right_mesh(name):
        image = np.asarray(page.screenshot(output / f"{name}.png"))
        return image[460:900, 390:445, :3].copy()

    def key(code):
        for event in ("keyDown", "keyUp"):
            page.call(
                "Input.dispatchKeyEvent", type=event, code=code,
                key=" " if code == "Space" else code,
            )
            page.settle()

    original = right_mesh("before")
    page.gesture(448, 17)  # Play Physics
    page.settle()
    key("Space")
    paused = right_mesh("paused")
    assert np.count_nonzero(paused != original) > 500
    page.gesture(970, 151)  # /right visibility is locked until Stop.
    page.settle()
    np.testing.assert_array_equal(right_mesh("held"), paused)
    key("Space")
    stepped = right_mesh("stepped")
    assert np.any(stepped != paused)
    page.settle()
    np.testing.assert_array_equal(right_mesh("held-step"), stepped)
    key("Enter")
    key("Enter")
    assert np.any(right_mesh("resumed") != stepped)
    page.gesture(528, 17)  # Reset
    np.testing.assert_array_equal(right_mesh("reset"), original)
    page.gesture(568, 17)  # Stop
    np.testing.assert_array_equal(right_mesh("stopped"), original)
    page.gesture(970, 151)
    assert np.any(right_mesh("hidden-after-stop") != original)
    page.gesture(970, 151)
    np.testing.assert_array_equal(right_mesh("visible-after-stop"), original)
    page.menu("Timeline")  # Close the timeline to give physics the shortcuts.
    key("Enter")
    key("Space")
    assert np.any(right_mesh("started") != original)
    key("Enter")
    key("KeyR")
    np.testing.assert_array_equal(right_mesh("reset-key"), original)
    page.settle()
    np.testing.assert_array_equal(right_mesh("held-reset"), original)
    key("Enter")
    page.settle()
    assert np.any(right_mesh("restarted") != original)
    page.gesture(568, 17)
    np.testing.assert_array_equal(right_mesh("restored"), original)

    # No selection is required. Each switch should affect only its own group.
    def open_inspector():
        page.gesture(40, 336)
        page.gesture(92, 353)

    def outlines(name):
        # Close the popup so it cannot hide the static collider.
        page.gesture(650, 710)
        image = np.asarray(page.screenshot(output / f"{name}.png"))
        open_inspector()
        left = image[530:620, 290:365, :3]
        right = image[530:620, 386:460, :3]
        pink = (left[..., 0] > 220) & (left[..., 1] < 140)
        green = (right[..., 0] < 120) & (right[..., 1] > 200)
        return bool(pink.any()), bool(green.any())

    open_inspector()
    page.screenshot(output / "collider-controls.png")
    assert outlines("collider-menu") == (False, False)
    page.gesture(223, 362)
    assert outlines("static") == (True, False)
    page.gesture(223, 396)
    assert outlines("both") == (True, True)
    page.gesture(223, 362)
    assert outlines("dynamic") == (False, True)
    page.gesture(223, 396)
    page.gesture(223, 430)
    assert outlines("simple-static") == (True, False)
    page.gesture(223, 464)
    assert outlines("simple-both") == (True, True)
    page.gesture(223, 430)
    assert outlines("simple-dynamic") == (False, True)
    # Enter must not start physics while a menu owns the keyboard.
    visible = right_mesh("menu-open")
    key("Enter")
    np.testing.assert_array_equal(right_mesh("menu-key"), visible)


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
    page.call("Page.navigate", url=url + "?editor=1")
    page.wait("window.viewer?.objects === 2 && viewer.frames > 6")

    def drop(*paths):
        data = {"items": [], "files": list(map(str, paths)), "dragOperationsMask": 1}
        for event in ("dragEnter", "dragOver", "drop"):
            page.call("Input.dispatchDragEvent", type=event, x=480, y=490, data=data)

    def save():
        page.menu("File", 116)
        return wait_file(folder / "scene.kscene")

    with TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        page.call("Browser.setDownloadBehavior", behavior="allow", downloadPath=tmp)
        path, image = write_scene(folder)
        drop(path)
        page.wait("viewer.inputError", allow_failure=True)
        assert page.evaluate("viewer.objects === 2")
        page.evaluate("viewer.inputError = ''")
        drop(path, image)
        page.wait("viewer.asset === 'native.kscene'")
        page.settle()
        page.gesture(795, 151)
        page.screenshot(output / "before-parent.png")
        page.gesture(899, 987)  # Parent
        page.screenshot(output / "parent.png")
        page.gesture(857, 1061)  # /group
        page.gesture(775, 639, dx=60)
        page.gesture(753, 779)
        page.gesture(775, 1058)  # Material
        page.scroll(841, 947, 800)
        page.screenshot(output / "material.png")
        page.gesture(845, 883, dx=-37)  # Stay inside the red channel field.
        page.gesture(906, 917)  # Metallic
        page.screenshot(output / "selected.png")
        page.menu("Timeline")
        page.gesture(48, 211)
        edited = save().rename(folder / "edited.kscene")
        read_scene(edited)

        z_up = folder / "z-up.kscene"
        z_up.write_text(edited.read_text().replace("upAxis: Y", "upAxis: Z"))
        add_robot(z_up)
        drop(z_up)
        page.wait("viewer.asset === 'z-up.kscene'")
        view = page.evaluate("viewer.setOrbit(0, 0, 5); viewer.getCamera()")
        offset = np.subtract(view["position"], view["target"])
        assert offset[1] < 0 and abs(offset[2]) < 1e-5
        text = save().rename(folder / "robot.kscene").read_text()
        assert "parent: base" in text and "child: arm" in text and "lowerLimit: -0.5" in text

        assert "position: 0.125" in text and "velocity: -0.25" in text
        checks = ["native -> web -> native", "Z-up orbit", "articulation export"]
        if page.evaluate("typeof Module._viewer_physics_start === 'function'"):
            check_preview(page, output)
            checks.append("scene physics preview")
        page.call("Page.navigate", url=url + "?editor=1")
        page.wait("window.viewer?.objects === 2 && viewer.frames > 6")
        check_group_gizmo(page, folder, drop, save)
        checks.append("native group gizmo")
        assert not page.errors, page.errors
    return {"checks": checks}


if __name__ == "__main__":
    main(validate, "scene-file-smoke")
