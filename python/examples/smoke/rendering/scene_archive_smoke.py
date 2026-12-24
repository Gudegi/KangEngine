"""Round-trip shared meshes and textures through fresh native App sessions."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

import kangengine as ke


def make_scene(app, path):
    app.set_camera_view(position=[3, 3, 5], target=[0, 0, 0])
    mesh = ke.scene.Prim.create_rectangle_data(1, 1, 1)
    pixels = np.full((4, 4, 4), [255, 128, 80, 255], dtype=np.uint8)
    texture = app.create_texture(pixels, srgb=True)
    material = app.create_pbr_material(base_color_texture=texture)
    for name, x in (("A", -1), ("B", 1)):
        view = app.scene.add_mesh(f"/World/{name}", mesh, material)
        view.prim.set_local_translation(ke.Vec3(x, 0, 0))
    text = app._capture_scene(str(path.parent))
    assert not app._scene_path and not path.exists()
    app.save_scene(path)
    assert path.read_text() == text and Path(app._scene_path) == path


def capture(app, path):
    app.update_and_draw()
    assert app.write_pixels_png(path=str(path), flip_y=True)
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def check_scene(app, path, before):
    original = path.read_text()
    assert original.count("pixels:") == 1
    app.load_scene(path)
    a = app.scene.get_prim_at_path("/World/A")
    b = app.scene.get_prim_at_path("/World/B")
    assert a.get_material() is b.get_material()
    assert a.get_mesh_data() is b.get_mesh_data()
    assert app.get_scene_render_system().registration_count == 2
    assert np.array_equal(capture(app, path.with_suffix(".png")), before)

    app.select_prim(a)
    invalid = path.with_name("invalid.kscene")
    for text in (
        original[:30],
        original.replace("version: 1", "version: 2"),
        original + "version: 1\n",
        original.replace("mesh: A", "mesh: missing"),
        "KSCN",
    ):
        invalid.write_text(text)
        try:
            app.load_scene(invalid)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("Invalid scene was accepted")
        assert app.has_selection() and app.scene.get_prim_at_path("/World/A") is a

    material = a.get_material()
    texture = material.base_color_texture
    material.base_color = ke.Vec4(0, 1, 0, 1)
    app.scene.get_prim_at_path("/World").set_local_translation(ke.Vec3(0, 1, 0))
    edited = path.with_name("edited.kscene")
    app.save_scene(edited)
    app.load_scene(edited)
    assert not app.has_selection()
    assert a.get_path() == "/World/A" and a.get_material() is material
    assert texture.width == 4 and texture.height == 4
    assert not app.get_scene_render_system().is_registered(a.get_render_component())
    restored = app.scene.get_prim_at_path("/World/A")
    assert restored is not a and restored.get_world_translation().y == 1
    assert restored.get_material().base_color.x == 0
    assert not np.array_equal(capture(app, edited.with_suffix(".png")), before)

    invalid_light = app.scene.define_prim("/Missing", ke.scene.PrimType.LIGHT)
    dome = ke.scene.DomeLight()
    dome.texture_path = str(path.with_suffix(".hdr"))
    invalid_light.set_dome_light(dome)
    try:
        app.save_scene(path)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing light texture silently saved")
    assert path.read_text() == original and Path(app._scene_path) == edited


def check_resource_reuse(app, path):
    app.load_scene(path)
    prim = app.scene.get_prim_at_path("/World/A")
    mesh = prim.get_mesh_data()
    material = prim.get_material()
    count = len(app.resources)

    app.scene.add_mesh("/Shared", mesh, material)
    assert len(app.resources) == count
    other = app.create_pbr_material(base_color_texture=material.base_color_texture)
    app.scene.add_mesh("/SharedTexture", mesh, other)
    assert len(app.resources) == count + 1

    edited = path.with_name("shared_texture.kscene")
    app.save_scene(edited)
    assert edited.read_text().count("pixels:") == 1
    app.load_scene(edited)
    restored = app.scene.get_prim_at_path("/World/A").get_material()
    assert app.scene.get_prim_at_path("/Shared").get_material() is restored
    second = app.scene.get_prim_at_path("/SharedTexture").get_material()
    assert second is not restored
    assert second.base_color_texture is restored.base_color_texture


def check_materials(app, path):
    app.load_scene(path)
    box = app.scene.get_prim_at_path("/World/A")
    texture = box.get_material().base_color_texture
    phong = app.create_phong_material(diffuse_map=texture, shininess=18)
    color = app.create_color_material(style=ke.material.ColorStyle.TEXTURED)
    color.base_color_texture = texture
    for name, material in (("Phong", phong), ("Color", color)):
        app.scene.add_mesh("/" + name, box.get_mesh_data(), material)

    edited = path.with_name("materials.kscene")
    app.save_scene(edited)
    assert edited.read_text().count("pixels:") == 1
    app.load_scene(edited)
    find = app.scene.get_prim_at_path
    restored = find("/Phong").get_material()
    assert restored.shininess == 18
    assert restored.diffuse_map is find("/Color").get_material().base_color_texture
    assert restored.diffuse_map is find("/World/A").get_material().base_color_texture


def check_texture_edits(app, path):
    app.load_scene(path)
    material = app.scene.get_prim_at_path("/World/A").get_material()
    original = material.base_color_texture
    assert original.width == 4

    edited = path.with_name("texture.kscene")
    pixels = np.full((2, 8, 4), 255, dtype=np.uint8)
    material.base_color_texture = app.create_texture(pixels)
    app.save_scene(edited)
    app.load_scene(edited)
    restored = app.scene.get_prim_at_path("/World/A").get_material()
    assert restored.base_color_texture.width == 8
    assert original.width == 4

    restored.set_base_color_texture(None)
    app.save_scene(edited)
    assert "baseColorTexture" not in edited.read_text()
    app.load_scene(edited)
    cleared = app.scene.get_prim_at_path("/World/A").get_material()
    assert cleared.base_color_texture is None
    assert original.width == 4


def check_initial_frame(app, path):
    path.write_text("""version: 1
upAxis: Y
metersPerUnit: 1
scene:
  Moving: {type: Xform}
timeline:
  frame: 30
  endFrame: 60
  loop: true
  speed: 1
  tracks:
    /Moving:
      0: {translate: [1, 0, 0], rotateQuaternion: [0, 0, 0, 1], scale: [1, 1, 1]}
      60: {translate: [3, 0, 0], rotateQuaternion: [0, 0, 0, 1], scale: [1, 1, 1]}
""")
    app.load_scene(path)
    assert app.scene_frame == 30
    moving = app.scene.get_prim_at_path("/Moving")
    np.testing.assert_allclose(np.asarray(moving.compute_world_matrix())[:3, 3], [2, 0, 0])


def main():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "shared.kscene"
        app = ke.App()
        try:
            app.initialize(width=256, height=192, hide_ui=True, headless=True)
            make_scene(app, path)
            before = capture(app, path.with_suffix(".png"))
        finally:
            app.close()

        app = ke.App()
        try:
            app.initialize(width=256, height=192, hide_ui=True, headless=True)
            check_scene(app, path, before)
            check_resource_reuse(app, path)
            check_materials(app, path)
            check_texture_edits(app, path)
            check_initial_frame(app, path.with_name("animated.kscene"))
        finally:
            app.close()
    print("PASS: native scene files")


if __name__ == "__main__":
    main()
