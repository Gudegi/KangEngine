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


def add_robot(path):
    app = ke.App()
    try:
        app.initialize(width=256, height=192, hide_ui=True, headless=True, up_axis=ke.UpAxis.Z)
        app.load_scene(path)
        builder = ke.physics.ArticulationBuilder()
        shape = builder.SphereShape(0.1)
        builder.add_link("base", inertia_diagonal=(1, 1, 1), shapes=[shape])
        builder.add_link("arm", parent="base", position=(0, 0, 1),
                         joint=builder.RevoluteJoint(limits=(-0.5, 1)),
                         inertia_diagonal=(1, 1, 1), shapes=[shape])
        root = app.scene.define_prim("/Robot", ke.scene.PrimType.XFORM)
        root.create_articulation(builder.build())
        app.save_scene(path)
    finally:
        app.close()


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
        page.gesture(23, 52)
        page.gesture(72, 131)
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
        page.gesture(795, 168)
        page.gesture(899, 858)  # Parent
        page.gesture(797, 921)  # /group
        page.gesture(754, 763, dx=60)
        page.gesture(753, 836)
        page.gesture(767, 932, dx=-34)  # Stay inside the red channel field.
        page.gesture(810, 953)  # Metallic
        page.screenshot(output / "selected.png")
        page.gesture(156, 52)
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
        text = save().read_text()
        assert "parent: base" in text and "child: arm" in text and "lowerLimit: -0.5" in text

        assert not page.errors, page.errors
    return {"checks": ["native -> web -> native", "Z-up orbit", "articulation export"]}


if __name__ == "__main__":
    main(validate, "scene-file-smoke")
