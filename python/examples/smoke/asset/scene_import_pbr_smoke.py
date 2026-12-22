"""Exercise the nine PBR slots across three USD Preview Surface layouts."""

from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

import kangengine as ke


def write_scene(source, layout):
    metal, rough = ("r", "r") if layout == "separate" else ("b", "g")
    occlusion = "Data" if layout == "orm" else "Mask"
    source.write_text(f"""#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)
def Material "Paint" {{
    token outputs:surface.connect = </Paint/Surface.outputs:surface>
    def Shader "Surface" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor.connect = </Paint/Data.outputs:rgb>
        color3f inputs:emissiveColor.connect = </Paint/Data.outputs:rgb>
        normal3f inputs:normal.connect = </Paint/Normal.outputs:rgb>
        float inputs:opacity.connect = </Paint/Mask.outputs:r>
        float inputs:opacityThreshold = 0.25
        float inputs:occlusion.connect = </Paint/{occlusion}.outputs:r>
        float inputs:metallic.connect = </Paint/Data.outputs:{metal}>
        float inputs:roughness.connect = </Paint/Data.outputs:{rough}>
        token outputs:surface
    }}
    def Shader "Data" {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @data.png@
        float3 outputs:rgb
        float outputs:r
        float outputs:g
        float outputs:b
    }}
    def Shader "Normal" {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @normal.png@
        float4 inputs:scale = (2,2,2,1)
        float4 inputs:bias = (-1,-1,-1,0)
        float3 outputs:rgb
    }}
    def Shader "Mask" {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @mask.png@
        float outputs:r
    }}
}}
def Mesh "Panel" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    rel material:binding = </Paint>
    point3f[] points = [(-1,-1,0), (1,-1,0), (0,1,0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
    texCoord2f[] primvars:st = [(0,0), (1,0), (0.5,1)] (
        interpolation = "vertex"
    )
}}
""")


def check(app, tasks, folder):
    for name, color in [("data", (234, 120, 40)), ("normal", (128, 128, 255)),
                        ("mask", (255, 255, 255))]:
        Image.new("RGB", (4, 4), color).save(folder / f"{name}.png")

    for layout in ("separate", "mr", "orm"):
        source = folder / f"{layout}.usda"
        write_scene(source, layout)
        path = "/" + layout
        job = ke.asset.SceneImport(app, tasks, path, source)
        for _ in range(300):
            if job.advance():
                break
            app.draw_frame()
        assert job.status() == ke.tasks.TaskStatus.SUCCEEDED, job.progress()
        prim = app.scene.get_prim_at_path(path + "/mesh_0")
        assert not prim.get_render_component().double_sided
        assert prim.get_render_component().alpha_mode == ke.render.AlphaMode.MASK
        assert prim.get_render_component().alpha_cutoff == 0.25
        material = prim.get_material()
        assert len(app.textures) == 4
        color = app.load_texture(folder / "data.png", srgb=True)
        data = app.load_texture(folder / "data.png")
        mask = app.load_texture(folder / "mask.png")
        assert color is not data
        assert material.base_color_texture is color
        assert material.emissive_texture is color
        assert material.normal_texture is app.load_texture(folder / "normal.png")
        assert material.opacity_texture is mask
        assert material.ao_texture is (None if layout == "orm" else mask)
        assert material.metallic_texture is (data if layout == "separate" else None)
        assert material.roughness_texture is (data if layout == "separate" else None)
        assert material.metallic_roughness_texture is (data if layout == "mr" else None)
        assert material.orm_texture is (data if layout == "orm" else None)

        # Check the rendered result as well as the material bindings.
        frames = []
        for strength in (1.0, 0.0):
            material.emissive_strength = strength
            app.draw_frame()
            capture = folder / "frame.png"
            assert app.write_pixels_png(path=str(capture), flip_y=True)
            frames.append(np.asarray(Image.open(capture), dtype=float))
        assert np.max(np.abs(frames[0] - frames[1])) > 10
        app.scene.remove_prim(path)


def main(*, graphics_backend_type=ke.render.BackendType.OPENGL):
    app = ke.App()
    app.initialize(
        width=128, height=128, hide_ui=True, headless=True, up_axis=ke.UpAxis.Y,
        graphics_backend_type=graphics_backend_type,
    )
    try:
        app.set_camera_view(position=(0, 0, 3), target=(0, 0, 0))
        with tempfile.TemporaryDirectory() as tmp, ke.tasks.BackgroundTasks() as tasks:
            check(app, tasks, Path(tmp))
        print("PASS separate, MR and ORM textures, color spaces and emission")
    finally:
        app.close()


if __name__ == "__main__":
    main()
