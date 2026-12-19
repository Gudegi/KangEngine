"""Round-trip editable USD scenes with shared geometry, lights and textures."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import kangengine as ke


def make_scene(app: ke.App, path: Path):
    app.set_camera_view(position=[3, 3, 5], target=[0, 0, 0])
    mesh = ke.geometry.create_cube_data(1)
    pixels = np.full((8, 8, 3), [255, 80, 40], dtype=np.uint8)
    pixels[:4, :, 1] = 200
    material = app.create_pbr_material(
        base_color_texture=app.create_texture(pixels, srgb=True, flip=False),
        metallic=0.3,
        roughness=0.7,
    )
    group = app.scene.define_prim("/Group", ke.scene.PrimType.XFORM)
    group.set_manipulation_policy(ke.scene.ManipulationPolicy.ROOT)
    group.set_attribute_string("source:usd:primPath", "/Original")
    group.set_local_scale(ke.Vec3(-1, 2, 1))
    group.set_local_quat_wxyz((0.8, 0, 0.6, 0))
    app.scene.define_prim("/Group/Empty", ke.scene.PrimType.XFORM)
    for name, x in (("Box", 1), ("Box A", -1), ("Box_A", 2), ("상자", 0)):
        view = app.scene.add_mesh(f"/Group/{name}", mesh, material)
        view.prim.set_local_translation(ke.Vec3(x, 0, 0))
        view.prim.set_visible(name == "Box")
        if name == "Box A":
            view.prim.set_pickable(False)
    group.set_active(False)

    camera = app.scene.define_prim("/Camera", ke.scene.PrimType.CAMERA)
    camera.add_camera_component().set_perspective(53, 0.125, 200)
    for name in ("Point", "Spot", "Rect", "Dome"):
        light = getattr(ke.scene, name + "Light")()
        light.intensity = 0.75
        if name == "Spot":
            light.direction = ke.Vec3(0, -1, 0)
        prim = app.scene.define_prim("/" + name, ke.scene.PrimType.LIGHT)
        getattr(prim, f"set_{name.lower()}_light")(light)
        prim.set_local_translation(ke.Vec3(1, 3, 2))
    app.save_scene(path)


def check_scene(app: ke.App):
    find = app.scene.get_prim_at_path
    group = find("/Group")
    assert not group.is_active() and group.is_visible() and find("/Group/Empty")
    assert group.get_attribute_string("source:usd:primPath") == "/Original"
    box = find("/Group/Box")
    assert box.is_visible() and not box.is_active_in_hierarchy()
    group.set_active(True)
    assert box.is_active_in_hierarchy()
    assert box.resolve_manipulation_target() is group
    for name in ("Box A", "Box_A", "상자"):
        other = find("/Group/" + name)
        assert not other.is_visible() and other.is_active()
        assert other.get_mesh_data() is box.get_mesh_data()
        assert other.get_material() is box.get_material()

    material = box.get_material()
    assert material.base_color_texture.width == 8
    np.testing.assert_allclose([material.metallic, material.roughness], [0.3, 0.7])
    camera = find("/Camera").get_camera_component()
    np.testing.assert_allclose(camera.vertical_fov_degrees(), 53, atol=1e-4)
    for name in ("Point", "Spot", "Rect", "Dome"):
        prim = find("/" + name)
        light = getattr(prim, f"get_{name.lower()}_light")()
        assert light.intensity == 0.75
        if name == "Spot":
            np.testing.assert_allclose(light.direction, [0, -1, 0], atol=1e-5)
        np.testing.assert_allclose(prim.get_local_translation(), [1, 3, 2])
    app.draw_frame()
    result = np.array(box.compute_world_matrix()), app.read_rgb_pixels().copy()
    group.set_active(False)
    return result


def check_pbr_maps(app: ke.App, directory: Path):
    mesh = ke.geometry.create_cube_data(1)
    pixels = np.full((8, 8, 3), [180, 90, 40], dtype=np.uint8)
    pixels[:4, :, 0] = 15
    color = app.create_texture(pixels, srgb=True, flip=False)
    packed = app.create_texture(pixels, srgb=False, flip=True)
    normal = app.create_texture(np.full((4, 4, 3), [128, 128, 255], dtype=np.uint8), srgb=False)
    material = app.create_pbr_material(
        base_color_texture=color, normal_texture=normal, metallic_roughness_texture=packed,
        emissive_texture=color, emissive_color=ke.Vec3(0.4, 0.2, 0.1), emissive_strength=0.5,
        metallic=0.3, roughness=0.7, opacity_texture=packed,
    )
    masked = app.scene.add_mesh("/Masked", mesh, material)
    masked.set_alpha_mode(ke.render.AlphaMode.MASK, cutoff=0.35)
    separate = app.create_pbr_material(
        metallic_texture=packed, roughness_texture=packed, ao_texture=packed, opacity_texture=packed,
    )
    app.scene.add_mesh("/Separate", mesh, separate).prim.set_local_translation(ke.Vec3(-2, 0, 0))
    blend = app.create_pbr_material(base_color_texture=color, orm_texture=packed)
    view = app.scene.add_mesh("/Blend", mesh, blend)
    view.prim.set_local_translation(ke.Vec3(2, 0, 0))
    view.set_alpha_mode(ke.render.AlphaMode.BLEND)
    app.set_camera_view(position=[0, 1, 6], target=[0, 0, 0])
    app.draw_frame()
    before = app.read_rgb_pixels().copy()
    previous = None
    for ext in ("kscene", "usda", "usdc", "kscene"):
        path = directory / f"maps.{ext}"
        app.save_scene(path)
        app.load_scene(path)
        if previous is not None:
            assert previous.normal_texture is None and previous.opacity_texture is None
            assert packed.width == 8
        find = app.scene.get_prim_at_path
        masked = find("/Masked")
        render = masked.get_render_component()
        assert render.alpha_mode == ke.render.AlphaMode.MASK
        np.testing.assert_allclose(render.alpha_cutoff, 0.35)
        material = masked.get_material()
        previous = material
        assert material.base_color_texture is material.emissive_texture
        assert material.normal_texture.width == 4
        packed = material.metallic_roughness_texture
        assert packed is not None and packed is not material.base_color_texture
        assert material.opacity_texture is packed
        np.testing.assert_allclose([material.metallic, material.roughness], [0.3, 0.7])
        np.testing.assert_allclose(material.emissive_color, [0.4, 0.2, 0.1])
        assert material.emissive_strength == 0.5
        separate = find("/Separate").get_material()
        assert separate.metallic_texture is separate.roughness_texture is packed
        assert separate.ao_texture is separate.opacity_texture is packed
        assert find("/Separate").get_render_component().alpha_mode == ke.render.AlphaMode.OPAQUE
        assert find("/Blend").get_material().orm_texture is packed
        assert find("/Blend").get_render_component().alpha_mode == ke.render.AlphaMode.BLEND
        app.draw_frame()
        np.testing.assert_allclose(app.read_rgb_pixels(), before, atol=1)

    material.normal_texture = None
    material.emissive_texture = app.create_texture(np.ones((2, 2, 3), dtype=np.uint8))
    edited = directory / "edited.usda"
    app.save_scene(edited)
    app.load_scene(edited)
    restored = app.scene.get_prim_at_path("/Masked").get_material()
    assert restored.normal_texture is None and restored.emissive_texture.width == 2


def check_materials(app: ke.App, directory: Path):
    mesh = ke.geometry.create_cube_data(0.7)
    pixels = np.full((4, 4, 4), [255, 96, 64, 255], dtype=np.uint8)
    tint = app.create_texture(pixels, srgb=True, flip=False)
    mask = app.create_texture(pixels, srgb=False)
    phong = app.create_phong_material(
        ambient=ke.Vec3(0.1, 0.2, 0.3), diffuse=ke.Vec3(0.8, 0.5, 0.3),
        specular=ke.Vec3(0.4, 0.6, 0.1), shininess=48,
        diffuse_map=tint, specular_map=tint, normal_map=mask, alpha_map=mask,
    )
    view = app.scene.add_mesh("/Phong", mesh, phong)
    view.set_alpha_mode(ke.render.AlphaMode.MASK, cutoff=0.3)
    unlit = phong.clone()
    unlit.unlit = True
    view = app.scene.add_mesh("/UnlitPhong", mesh, unlit)
    view.prim.set_local_translation(ke.Vec3(1, 0, 0))
    styles = ke.material.ColorStyle
    cases = {
        "Plain": styles.UNTEXTURED, "Textured": styles.TEXTURED,
        "Ground": styles.CHECKERBOARD, "Debug": styles.DEBUG_CHECKER,
        "Unlit": styles.UNLIT,
    }
    for i, (name, style) in enumerate(cases.items()):
        color = app.create_color_material(style=style)
        if name in ("Plain", "Textured", "Unlit"):
            color.base_color_texture = tint
        if name == "Textured":
            color.normal_texture = mask
        view = app.scene.add_mesh("/" + name, mesh, color, color=ke.Vec4(0.3, 0.7, 0.9, 1))
        view.prim.set_local_translation(ke.Vec3((i - 2) * 1.1, 1, 0))
    app.set_camera_view(position=[0, 1, 6], target=[0, 0, 0])
    app.draw_frame()
    before = app.read_rgb_pixels().copy()

    for ext in ("kscene", "usda", "usd", "usdc", "kscene"):
        path = directory / f"materials.{ext}"
        app.save_scene(path)
        app.load_scene(path)
        find = app.scene.get_prim_at_path
        restored = find("/Phong").get_material()
        assert isinstance(restored, ke.material.NativePhongMaterial)
        np.testing.assert_allclose(restored.ambient, [0.1, 0.2, 0.3])
        np.testing.assert_allclose(restored.diffuse, [0.8, 0.5, 0.3])
        np.testing.assert_allclose(restored.specular, [0.4, 0.6, 0.1])
        assert restored.shininess == 48
        assert restored.diffuse_map is restored.specular_map
        assert restored.normal_map is restored.alpha_map
        assert restored.alpha_map is not restored.diffuse_map
        unlit = find("/UnlitPhong").get_material()
        assert unlit.unlit and unlit.alpha_map is restored.alpha_map
        np.testing.assert_allclose(unlit.specular, restored.specular)
        assert unlit.specular_map is unlit.diffuse_map is restored.diffuse_map
        for name, style in cases.items():
            prim = find("/" + name)
            assert prim.get_mesh_data() is find("/Phong").get_mesh_data()
            color = prim.get_material()
            assert color.style == style and color.unlit == (name == "Unlit")
            if name in ("Plain", "Textured", "Unlit"):
                assert color.base_color_texture is restored.diffuse_map
            if name == "Textured":
                assert color.normal_texture is restored.normal_map
        app.draw_frame()
        np.testing.assert_allclose(app.read_rgb_pixels(), before, atol=1)


def check_light_textures(app: ke.App, directory: Path):
    # A light-only scene must publish its textures even without a material.
    path = directory / "lights.kscene"
    path.write_text("version: 1\nupAxis: Y\nmetersPerUnit: 1\nscene: {}\n")
    app.load_scene(path)
    image = directory / "sky.hdr"
    image.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x80\x80\x80\x81")
    for kind in ("Rect", "Dome"):
        light = getattr(ke.scene, kind + "Light")()
        light.texture_path = str(image)
        if kind == "Dome":
            light.texture_format = "latlong"
        prim = app.scene.define_prim("/" + kind, ke.scene.PrimType.LIGHT)
        getattr(prim, "set_" + kind.lower() + "_light")(light)
    app.save_scene(path)
    assert str(directory) not in path.read_text()
    app.load_scene(path)
    folder = directory / "portable"
    folder.mkdir()
    app.save_scene(folder / "lights.usda")
    folder = folder.rename(directory / "moved")
    image.unlink()
    app.load_scene(folder / "lights.usda")
    find = app.scene.get_prim_at_path
    dome = find("/Dome").get_dome_light()
    assert dome.texture_format == "latlong"
    assert dome.texture_path == find("/Rect").get_rect_light().texture_path
    texture, = (folder / "textures").iterdir()
    assert Path(dome.texture_path) == texture
    texture.unlink()
    for missing in (path, folder / "lights.usda"):
        try:
            app.load_scene(missing)
        except ValueError as error:
            assert "texture" in str(error), error
        else:
            raise AssertionError("Missing light texture was ignored")
        assert find("/Dome").get_dome_light().texture_path == dome.texture_path


def check_mesh_paths(app: ke.App, directory: Path):
    # Equal vertex and corner counts must not override vertex interpolation.
    path = directory / "indexed.usda"
    path.write_text("""#usda 1.0
def Mesh "Triangle" {
    double3 xformOp:translate = (3, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [2,0,1]
    texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "vertex")
    int[] primvars:st:indices = [1,2,0]
    uniform token orientation = "leftHanded"
    uniform token subdivisionScheme = "none"
}
""")
    stage = ke.scene.USDScene()
    assert stage.load_scene(str(path))
    snapshot = ke.asset.USDLoader.parse(usd_path=str(path))
    app.load_scene(path)
    local = app.scene.get_prim_at_path("/Triangle").get_mesh_data()
    for mesh in (stage.load_mesh("/Triangle"), snapshot.meshes[0].mesh_data, local):
        ids = np.asarray(mesh.indices)
        points = np.asarray(mesh.vertices)[ids]
        if mesh is not local:
            points = points - [3, 0, 0]
        np.testing.assert_allclose(points, [[0, 1, 0], [1, 0, 0], [0, 0, 0]])
        np.testing.assert_allclose(np.asarray(mesh.uvs)[ids], [[0, 0], [0, 1], [1, 0]])


def check_polygons(app: ke.App, directory: Path):
    path = directory / "polygon.usda"
    path.write_text("""#usda 1.0
def Mesh "Notch" {
    point3f[] points = [(0,0,0), (3,0,0), (3,3,0), (2,1,0), (0,3,0)]
    int[] faceVertexCounts = [5]
    int[] faceVertexIndices = [0,1,2,3,4]
    uniform token subdivisionScheme = "none"
    texCoord2f[] primvars:st = [(0,0), (3,0), (3,3), (2,1), (0,3)] (
        interpolation = "faceVarying"
    )
    def GeomSubset "Annotation" {
        uniform token elementType = "face"
        uniform token familyName = "parts"
        int[] indices = [0]
    }
}
""")
    app.load_scene(path)
    snapshot = ke.asset.USDLoader.parse(usd_path=str(path))
    for mesh in (app.scene.get_prim_at_path("/Notch").get_mesh_data(), snapshot.meshes[0].mesh_data):
        points = np.asarray(mesh.vertices)
        np.testing.assert_allclose(mesh.uvs, points[:, :2])
        a, b, c = points[np.asarray(mesh.indices).reshape(3, 3)].transpose(1, 0, 2)
        areas = np.cross(b - a, c - a)[:, 2] / 2
        assert np.all(areas > 0) and np.isclose(areas.sum(), 6)


def check_external_scene(app: ke.App, directory: Path):
    # A .usd file can also contain ASCII scene data.
    source = directory / "external.usd"
    source.write_text("""#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 0.01
)
def Xform "Lab" {
    double3 xformOp:translate = (3, 4, 5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Cube "Box" {
        color3f[] primvars:displayColor = [(1, 0, 0)]
        quatd xformOp:orient = (0, 1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:orient"]
    }
    def Sphere "Ball" {
        color3f[] primvars:displayColor = [(1, 0, 0), (0, 1, 0)]
        int[] primvars:displayColor:indices = [1]
    }
    def Camera "Camera" {
        float horizontalAperture = 18
        float verticalAperture = 18
        float focalLength = 24
    }
}
""")
    app.load_scene(source)
    light = ke.scene.SpotLight()
    light.direction = ke.Vec3(0, -1, 0)
    app.scene.define_prim("/Lamp", ke.scene.PrimType.LIGHT).set_spot_light(light)
    marker = app.scene.define_prim("/Lamp/Marker", ke.scene.PrimType.XFORM)
    marker.set_local_translation(ke.Vec3(0, 0, -2))
    app.scene.define_prim("/Lamp/KangEmitter", ke.scene.PrimType.XFORM)
    scene = source.with_suffix(".kscene")
    app.save_scene(scene)
    expected = np.diag([1, -1, -1, 1])
    expected[:3, 3] = [3, 4, 5]
    for ext in ("usda", "usdc"):
        app.load_scene(scene)
        target = directory / f"lab.{ext}"
        app.save_scene(target)
        app.load_scene(target)
        box = app.scene.get_prim_at_path("/Lab/Box")
        np.testing.assert_allclose(box.compute_world_matrix(), expected, atol=1e-5)
        for name, color in (("Box", [1, 0, 0]), ("Ball", [0, 1, 0])):
            mesh = app.scene.get_prim_at_path("/Lab/" + name).get_mesh_data()
            assert len(mesh.colors) == len(mesh.vertices)
            assert np.all(np.asarray(mesh.colors) == color)
        lamp = app.scene.get_prim_at_path("/Lamp")
        np.testing.assert_allclose(lamp.get_spot_light().direction, [0, -1, 0], atol=1e-5)
        assert app.scene.get_prim_at_path("/Lamp/KangEmitter")
        marker = app.scene.get_prim_at_path("/Lamp/Marker")
        np.testing.assert_allclose(np.asarray(marker.compute_world_matrix())[:3, 3], [0, 0, -2])

        # Keep Python OpenUSD and the engine's USD libraries in separate processes.
        if find_spec("pxr") is None:
            continue
        edit = """
import sys
from pxr import Gf, Usd, UsdGeom, UsdShade

stage = Usd.Stage.Open(sys.argv[1])
assert UsdGeom.GetStageUpAxis(stage) == "Z"
assert UsdGeom.GetStageMetersPerUnit(stage) == 0.01
cache = UsdGeom.XformCache()
marker = stage.GetPrimAtPath("/World/Lamp/Marker")
assert cache.GetLocalToWorldTransform(marker).ExtractTranslation() == Gf.Vec3d(0, 0, -2)
emitter = stage.GetPrimAtPath("/World/Lamp/KangEmitter")
aim = cache.GetLocalToWorldTransform(emitter).TransformDir(Gf.Vec3d(0, 0, -1))
assert Gf.IsClose(aim, Gf.Vec3d(0, -1, 0), 1e-5)
camera = UsdGeom.Camera.Get(stage, "/World/Lab/Camera")
assert camera.GetHorizontalApertureAttr().Get() == camera.GetVerticalApertureAttr().Get() == 18
assert abs(camera.GetFocalLengthAttr().Get() - 24) < 1e-4
camera.GetFocalLengthAttr().Set(18)
lab = stage.GetPrimAtPath("/World/Lab")
lab.GetAttribute("xformOp:translate").Set((7, 8, 9))
material, _ = UsdShade.MaterialBindingAPI(lab.GetChild("Box")).ComputeBoundMaterial()
surface, _, _ = material.ComputeSurfaceSource()
surface.GetInput("roughness").Set(0.625)
stage.GetRootLayer().Save()
"""
        subprocess.run([sys.executable, "-c", edit, str(target)], check=True)
        app.load_scene(target)
        box = app.scene.get_prim_at_path("/Lab/Box")
        np.testing.assert_allclose(np.asarray(box.compute_world_matrix())[:3, 3], [7, 8, 9])
        assert box.get_material().roughness == 0.625
        camera = app.scene.get_prim_at_path("/Lab/Camera").get_camera_component()
        expected_fov = np.degrees(2 * np.arctan(18 / (2 * 18)))
        np.testing.assert_allclose(camera.vertical_fov_degrees(), expected_fov, atol=1e-4)


def check_animation(app: ke.App, directory: Path):
    source = directory / "rig.usda"
    # The mesh precedes the skeleton and uses the opposite joint order.
    source.write_text("""#usda 1.0
(
    startTimeCode = 10
    endTimeCode = 34
    timeCodesPerSecond = 24
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "Moving" {
    double3 xformOp:translate.timeSamples = {10: (1,0,0), 34: (3,0,0)}
    float xformOp:rotateZ.timeSamples = {10: 0, 34: 360}
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]
}
def Xform "Orbit" {
    double3 xformOp:translate = (1,0,0)
    quatf xformOp:orient.timeSamples = {10: (1,0,0,0), 34: (0,0,0,1)}
    uniform token[] xformOpOrder = ["xformOp:orient", "xformOp:translate"]
}
def SkelRoot "Rig" {
    def Mesh "Quad" (prepend apiSchemas = ["SkelBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        point3f[] points = [(-1,-1,0), (1,-1,0), (1,1,0), (-1,1,0), (2,0,0)]
        int[] faceVertexCounts = [4,3]
        int[] faceVertexIndices = [0,1,2,3,1,4,2]
        texCoord2f[] primvars:st = [(0,0),(1,0),(1,1),(0,1),(0,0),(1,0),(0,1)] (
            interpolation = "faceVarying"
        )
        rel skel:skeleton = </Rig/Bones>
        uniform token[] skel:joints = ["root/tip", "root"]
        matrix4d primvars:skel:geomBindTransform = ((1,0,0,0),(0,1,0,0),(0,0,1,0),(0.25,0,0,1))
        int[] primvars:skel:jointIndices = [1,1,0,0,0] (interpolation = "vertex")
        float[] primvars:skel:jointWeights = [1,1,1,1,1] (interpolation = "vertex")
        def GeomSubset "Painted" (prepend apiSchemas = ["MaterialBindingAPI"]) {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [0]
            rel material:binding = </Paint>
        }
    }
    def Skeleton "Bones" (prepend apiSchemas = ["SkelBindingAPI"]) {
        uniform token[] joints = ["root", "root/tip"]
        uniform matrix4d[] bindTransforms = [
            ((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)),
            ((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,1,0,1))
        ]
        uniform matrix4d[] restTransforms = [
            ((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)),
            ((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,1,0,1))
        ]
        rel skel:animationSource = </Rig/Animation>
    }
    def SkelAnimation "Animation" {
        uniform token[] joints = ["root/tip"]
        float3[] translations.timeSamples = {10: [(0,1,0)], 34: [(1,1,0)]}
        quatf[] rotations = [(1,0,0,0)]
        half3[] scales = [(1,1,1)]
    }
}
def Material "Paint" {
    token outputs:surface.connect = </Paint/Surface.outputs:surface>
    def Shader "Surface" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (1,0.1,0.1)
        token outputs:surface
    }
}
""")
    app.load_scene(source)
    expected = {}
    for ext in (None, "kscene", "usda", "usdc"):
        app.set_scene_frame(30)
        if ext:
            target = directory / f"saved.{ext}"
            app.save_scene(target)
            app.load_scene(target)
        assert app.scene_frame == 30 and app.scene_end_frame == 60
        app.set_camera_view(position=[0, 0, 6], target=[0, 0, 0])
        find = app.scene.get_prim_at_path
        quad = find("/Rig/Quad/Painted").get_mesh_data()
        assert len(quad.indices) == 6 and len(quad.vertices) == 4
        assert len(find("/Rig/Quad/unbound").get_mesh_data().indices) == 3
        bind = np.array(quad.vertices)
        for frame in (0, 30, 60, 0):
            app.set_scene_frame(frame)
            transform = np.asarray(find("/Moving").compute_world_matrix())
            np.testing.assert_allclose(transform[0, 3], 1 + frame / 30)
            np.testing.assert_allclose(transform[0, 0], -1 if frame == 30 else 1, atol=1e-5)
            if frame == 30:
                # Rotating the offset traces an arc between the two keys.
                orbit = np.asarray(find("/Orbit").compute_world_matrix())
                np.testing.assert_allclose(orbit[:3, 3], [0, 1, 0], atol=1e-5)
            app.draw_frame()
            image = app.read_rgb_pixels().copy()
            np.testing.assert_allclose(image, expected.setdefault(frame, image), atol=1)
            np.testing.assert_array_equal(quad.vertices, bind)
        assert np.count_nonzero(expected[0] != expected[60]) > 100

    if find_spec("pxr"):
        verify = """
import sys
from pxr import Usd, UsdGeom, UsdSkel, Gf
stage = Usd.Stage.Open(sys.argv[1])
assert stage.GetTimeCodesPerSecond() == 60
assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (0, 60)
assert not stage.GetPrimAtPath("/World").HasAttribute("KE:endFrame")
cache = UsdSkel.Cache()
root = UsdSkel.Root.Get(stage, "/World/Rig")
assert cache.Populate(root, Usd.PrimDefaultPredicate)
skeleton = UsdSkel.Skeleton.Get(stage, "/World/Rig/Bones")
query = cache.GetSkelQuery(skeleton)
assert list(query.GetJointOrder()) == ["root", "root/tip"]
assert query.GetJointWorldBindTransforms()[1].ExtractTranslation() == Gf.Vec3d(0, 1, 0)
mesh = UsdGeom.Mesh.Get(stage, "/World/Rig/Quad/Painted")
skin = cache.GetSkinningQuery(mesh.GetPrim())
for frame in (0, 30, 60):
    points = mesh.GetPointsAttr().Get()
    assert skin.ComputeSkinnedPoints(query.ComputeSkinningTransforms(frame), points, frame)
    assert Gf.IsClose(points[0], Gf.Vec3f(-0.75, -1, 0), 1e-5)
    assert Gf.IsClose(points[2], Gf.Vec3f(1.25 + frame / 60, 1, 0), 1e-5)
"""
        for ext in ("usda", "usdc"):
            subprocess.run([sys.executable, "-c", verify, str(directory / f"saved.{ext}")], check=True)

    for path in ("/Rig/Quad", "/Rig/Bones", "/Rig"):
        app.scene.get_prim_at_path(path).set_active(False)
        target = directory / "inactive.usda"
        app.save_scene(target)
        app.load_scene(target)
        prim = app.scene.get_prim_at_path(path)
        assert not prim.is_active()
        prim.set_active(True)
        app.set_scene_frame(60)
        app.draw_frame()
        np.testing.assert_allclose(app.read_rgb_pixels(), expected[60], atol=1)

    # A rejected rig must not replace the live scene.
    quad = app.scene.get_prim_at_path("/Rig/Quad/Painted").get_mesh_data()
    original = source.read_text()
    for invalid in (
        original.replace("[1,1,0,0,0]", "[3,1,0,0,0]"),
        original.replace("[1,1,1,1,1]", "[0,1,1,1,1]"),
        original.replace("int[] indices = [0]", "int[] indices = [0,0]"),
    ):
        source.write_text(invalid)
        try:
            app.load_scene(source)
        except ValueError as error:
            assert "/Rig/Quad" in str(error), error
        else:
            raise AssertionError("Invalid skin or material subset was accepted")
        assert app.scene.get_prim_at_path("/Rig/Quad/Painted").get_mesh_data() is quad
    assert app.remove_prim("/Rig")
    app.set_scene_frame(30)
    app.save_scene(directory / "removed.usdc")


def check_failure(app: ke.App, directory: Path):
    box = app.scene.get_prim_at_path("/Group/Box")
    texture = next((directory / "moved-usdc" / "textures").glob("*.png"))
    missing = texture.rename(texture.with_suffix(".missing"))
    try:
        app.load_scene(directory / "moved-usdc" / "boxes.usdc")
    except ValueError as error:
        assert texture.name in str(error) and "/BaseColor" in str(error), error
    else:
        raise AssertionError("Missing texture was ignored")
    missing.rename(texture)
    assert app.scene.get_prim_at_path("/Group/Box") is box

    path = directory / "invalid.usda"
    for body in (
        "int[] faceVertexCounts = [3]\nint[] faceVertexIndices = [0, 1, 4]",
        "int[] faceVertexCounts = [4]\nint[] faceVertexIndices = [0, 1, 2, 0]",
    ):
        path.write_text('#usda 1.0\ndef Mesh "Bad" {\n'
                        'point3f[] points = [(0,0,0), (0,1,0), (1,0,0)]\n' + body + '\n}\n')
        try:
            app.load_scene(path)
        except ValueError as error:
            assert "/Bad" in str(error), error
        else:
            raise AssertionError("Invalid topology was accepted")
        assert app.scene.get_prim_at_path("/Group/Box") is box

    for kind in ("Cube", "Sphere"):
        path.write_text(f'#usda 1.0\ndef {kind} "Bad" {{\n float[] primvars:displayOpacity = [0.2]\n}}\n')
        try:
            app.load_scene(path)
        except ValueError as error:
            assert "displayOpacity" in str(error), error
        else:
            raise AssertionError("Shape opacity was ignored")

    previous = path.read_bytes()
    box.set_attribute_int("unsupported", 1)
    try:
        app.save_scene(path)
    except ValueError as error:
        assert "/Group/Box" in str(error), error
    else:
        raise AssertionError("Unsupported attribute was saved")
    assert path.read_bytes() == previous


def check_baked_motion(app: ke.App, directory: Path):
    # Palette slot zero points to the child, not the root.
    tree = ke.animation.SkeletonTree(
        ["root", "tip"], [-1, 0], [[0, 0, 0], [0, 1, 0]], [[1, 0, 0, 0]] * 2
    )
    motion = ke.animation.SkeletonMotion.from_arrays(
        tree,
        [[0, 0, 0], [0.25, 0, 0]],
        [[[1, 0, 0, 0], [1, 0, 0, 0]], [[1, 0, 0, 0], [0, 0, 0, 1]]],
        fps=30,
    )
    mesh = ke.geometry.create_cube_data(0.4)
    count = len(mesh.vertices)
    inverse_bind = np.eye(4, dtype=np.float32)[None]
    inverse_bind[0, 1, 3] = -1
    asset = ke.visual.SkinnedSurfaceAsset(
        tree,
        np.asarray(mesh.vertices) + [0, 1.5, 0],
        np.asarray(mesh.normals),
        np.asarray(mesh.indices),
        np.tile([0, -1, -1, -1], (count, 1)),
        np.tile([1, 0, 0, 0], (count, 1)),
        np.array([1]),
        inverse_bind,
    )
    surface = ke.visual.SkinnedSurface.create(
        app, "/Rig/body", asset, material=app.create_pbr_material()
    )
    app.set_camera_view(position=[0, 1, 5], target=[0, 1, 0])
    app.bake_motion("/Markers", motion, duration=0.1, loop=True)
    find = app.scene.get_prim_at_path
    find("/Markers").set_local_translation(ke.Vec3(-1, 0, 0))
    find("/Rig").set_local_translation(ke.Vec3(1, 0, 0))

    def capture(frame):
        app.set_scene_frame(frame)
        app.draw_frame()
        return app.read_rgb_pixels().copy()

    # Compare file playback with the original runtime surface at the same time.
    expected = {}
    for frame in (0, 1, 2, 4):
        surface.apply_state(state=motion.sample(time=frame / 60, loop=True))
        expected[frame] = capture(frame)
    np.testing.assert_array_equal(expected[0], expected[4])
    assert np.count_nonzero(expected[0] != expected[2]) > 100
    with np.testing.assert_raises_regex(ValueError, "runtime skin"):
        app.save_scene(directory / "unbound.usdc")
    with np.testing.assert_raises_regex(ValueError, "rig space"):
        app.bake_motion("/Group", motion, surface=surface)
    assert not find("/Group/Skeleton")
    app.bake_motion("/Rig", motion, surface=surface, duration=0.1, loop=True)
    for ext in ("kscene", "usd", "usda", "usdc"):
        assert app.scene_end_frame == 6
        for frame, image in expected.items():
            np.testing.assert_allclose(capture(frame), image, atol=1)
        target = directory / f"motion.{ext}"
        app.save_scene(target)
        app.load_scene(target)
        assert find("/Markers/bones") and find("/Markers/joints")
        np.testing.assert_allclose(capture(1), expected[1], atol=1)


def main():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "original.kscene"
        app = ke.App()
        try:
            app.initialize(width=256, height=192, hide_ui=True, headless=True)
            make_scene(app, path)
            check_baked_motion(app, path.parent)
            app.load_scene(path)
            matrix, image = check_scene(app)
            for ext in ("usd", "usda", "usdc"):
                app.load_scene(path)
                folder = path.parent / ext
                folder.mkdir()
                target = folder / f"boxes.{ext}"
                app.save_scene(target)
                target = folder.rename(path.parent / f"moved-{ext}") / target.name
                data = target.read_bytes()
                assert data.startswith(b"#usda" if ext == "usda" else b"PXR-USDC")
                app.load_scene(target)
                assert target.read_bytes() == data
                saved = path.with_name(ext + ".kscene")
                app.save_scene(saved)
                assert "pickable: false" in saved.read_text()
                app.load_scene(saved)
                restored, pixels = check_scene(app)
                np.testing.assert_allclose(restored, matrix, atol=1e-5)
                np.testing.assert_allclose(pixels, image, atol=1)
            check_failure(app, path.parent)
            app.load_scene(path)
            check_pbr_maps(app, path.parent)
            app.load_scene(path)
            check_materials(app, path.parent)
            check_light_textures(app, path.parent)
            app.load_scene(path)
            check_mesh_paths(app, path.parent)
            check_polygons(app, path.parent)
            check_external_scene(app, path.parent)
            check_animation(app, path.parent)
        finally:
            app.close()
    print("PASS: editable USD scene exchange")


if __name__ == "__main__":
    main()
