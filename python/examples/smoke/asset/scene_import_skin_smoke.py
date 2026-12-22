"""Cancel and retry a multi-material character without external FBX assets."""

from pathlib import Path
import tempfile

from PIL import Image

import kangengine as ke


def write_skin(path):
    # One material per triangle exceeds the per-frame registration limit.
    parts = range(14)
    materials = "".join(
        f' Material: {50+i}, "Material::Part{i}", "" {{ ShadingModel: "phong" }}\n'
        for i in parts
    )
    links = "".join(
        f' C: "OO",{50+i},2\n C: "OP",{100+i%2},{50+i},"DiffuseColor"\n'
        for i in parts
    )
    identity = "1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1"
    path.write_text(f"""; FBX 7.4.0 project file
FBXHeaderExtension: {{ FBXHeaderVersion: 1003
 FBXVersion: 7400
}}
Objects: {{
 Geometry: 1, "Geometry::Triangle", "Mesh" {{
  Vertices: *9 {{ a: 0,0,0,100,0,0,0,100,0 }}
  PolygonVertexIndex: *42 {{ a: {",".join("0,1,-3" for _ in parts)} }}
  LayerElementMaterial: 0 {{
   MappingInformationType: "ByPolygon"
   ReferenceInformationType: "IndexToDirect"
   Materials: *14 {{ a: {",".join(map(str, parts))} }}
  }}
 }}
 Model: 2, "Model::Triangle", "Mesh" {{ Version: 232 }}
 Model: 3, "Model::Hip", "LimbNode" {{ Version: 232 }}
 Deformer: 10, "Deformer::Skin", "Skin" {{ Version: 101 }}
 Deformer: 20, "SubDeformer::Hip", "Cluster" {{
  Indexes: *3 {{ a: 0,1,2 }}
  Weights: *3 {{ a: 1,1,1 }}
  Transform: *16 {{ a: {identity} }}
  TransformLink: *16 {{ a: {identity} }}
 }}
 AnimationStack: 30, "AnimStack::Idle", "" {{
  Properties70: {{
   P: "LocalStart", "KTime", "Time", "",0
   P: "LocalStop", "KTime", "Time", "",46186158000
  }}
 }}
 AnimationLayer: 31, "AnimLayer::Base", "" {{ }}
 Texture: 100, "Texture::A", "" {{ RelativeFilename: "a.png" }}
 Texture: 101, "Texture::B", "" {{ RelativeFilename: "b.png" }}
{materials}
}}
Connections: {{
 C: "OO",1,2
 C: "OO",2,0
 C: "OO",3,0
 C: "OO",10,1
 C: "OO",20,10
 C: "OO",3,20
 C: "OO",31,30
{links}
}}
""")
    Image.new("RGB", (4, 4), "red").save(path.parent / "a.png")
    Image.new("RGB", (4, 4), "blue").save(path.parent / "b.png")


def expect_unavailable(job):
    try:
        job.take_character()
    except RuntimeError:
        return
    raise AssertionError("Character transferred twice or before success")


def check(app, tasks, folder):
    source = folder / "skin.fbx"
    write_skin(source)
    motion = folder / "motion.fbx"
    motion.write_bytes(source.read_bytes())
    baseline = len(app.resources)
    get = app.scene.get_prim_at_path
    for retry in (False, True):
        job = ke.asset.SceneImport.from_fbx_character(
            app, tasks, "/Actor", motion if retry else source,
            bind_fbx_path=source if retry else None, fps=24,
        )
        expect_unavailable(job)
        for _ in range(300):
            if job.advance():
                break
            app.draw_frame()
            stage, done, total = job.progress()
            if not retry and stage == "registering" and done:
                assert 0 < done < total and get("/Actor") is None
                app.save_scene(folder / "pending.kscene")
                assert "Actor" not in (folder / "pending.kscene").read_text()
                job.cancel()
                break
        if not retry:
            assert job.status() == ke.tasks.TaskStatus.CANCELLED, job.progress()
            assert get("/Actor") is None and len(app.resources) == baseline + 2
            expect_unavailable(job)

    assert job.progress() == ("ready", 14, 14)
    assert get("/Actor/skeleton_tree")
    actor = job.take_character()
    expect_unavailable(job)
    del job
    for i in range(14):
        prim = get(f"/Actor/mesh_{i}")
        texture = folder / ("b.png" if i % 2 else "a.png")
        assert prim.get_material().base_color_texture is app.load_texture(texture, srgb=True)
        assert prim.get_mesh_component().resource_handle != ke.scene.InvalidResourceHandle
    assert actor.motion().num_frames() > 1
    actor.apply_time(time=0.5)
    app.draw_frame()
    assert actor.remove() and not get("/Actor")
    app.draw_frame()

    # The App delivers the same controller to the callback and the handle.
    options = dict(fbx_path=motion, bind_fbx_path=source, fps=24, scale=0.5)
    direct = app.scene.add_fbx_character("/Direct", **options)
    ready = []
    managed = app.assets.load_character_async("/Managed", **options)
    managed.on_ready(ready.append)
    for _ in range(300):
        app.draw_frame()
        if managed.done():
            break
    assert ready == [managed.result()]
    assert type(ready[0]) is type(direct) is ke.visual.SkinVisual
    assert ready[0].motion().fps() == direct.motion().fps() == 24
    assert ready[0].motion().root_translations_flat() == direct.motion().root_translations_flat()
    assert direct.remove()
    ready[0].apply_time(time=0.5)
    app.draw_frame()
    assert ready[0].remove()

    # A stale controller must never remove a new object at the old path.
    job = ke.asset.SceneImport.from_fbx_character(app, tasks, "/Actor", source)
    for _ in range(300):
        if job.advance():
            break
        app.draw_frame()
    actor = job.take_character()
    app.scene.remove_prim("/Actor")
    replacement = app.scene.define_prim("/Actor", ke.scene.PrimType.XFORM)
    assert not actor.remove()
    assert get("/Actor") is replacement


def main(*, graphics_backend_type=ke.render.BackendType.OPENGL):
    app = ke.App()
    app.initialize(
        width=96, height=96, hide_ui=True, headless=True,
        graphics_backend_type=graphics_backend_type,
    )
    try:
        with tempfile.TemporaryDirectory() as tmp, ke.tasks.BackgroundTasks() as tasks:
            check(app, tasks, Path(tmp))
        print("PASS staged FBX skin, split materials, cancellation and playback")
    finally:
        app.close()


if __name__ == "__main__":
    main()
