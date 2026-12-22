"""Validate SceneContext.add_obj material-subset scene creation."""

from __future__ import annotations

import tempfile
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image

import kangengine as ke


def main(*, graphics_backend_type=ke.render.BackendType.OPENGL):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        obj = root / "robot.obj"
        mtl = root / "robot.mtl"
        Image.new("RGB", (5, 5), (255, 70, 24)).save(root / "paint.png")
        Image.new("L", (5, 5), 255).save(root / "mask.png")

        mtl.write_text(
            "\n".join(
                [
                    "newmtl Body",
                    "Ka 0.1 0.1 0.1",
                    "Kd 0.7 0.7 0.7",
                    "Ks 0.1 0.1 0.1",
                    "Ns 8",
                    "map_Kd paint.png",
                    "map_d mask.png",
                    "",
                    "newmtl Foot",
                    "Ka 0.05 0.05 0.05",
                    "Kd 0.4 0.4 0.4",
                    "Ks 0.05 0.05 0.05",
                    "Ns 4",
                    "d 0.75",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        obj.write_text(
            "\n".join(
                [
                    "mtllib robot.mtl",
                    "v -0.5 -0.5 0.0",
                    "v 0.5 -0.5 0.0",
                    "v 0.5 0.5 0.0",
                    "v -0.5 0.5 0.0",
                    "vt 0.0 0.0",
                    "vt 1.0 0.0",
                    "vt 1.0 1.0",
                    "vt 0.0 1.0",
                    "vn 0.0 0.0 1.0",
                    "usemtl Body",
                    "f 1/1/1 2/2/1 3/3/1",
                    "usemtl Foot",
                    "f 1/1/1 3/3/1 4/4/1",
                    "",
                ]
            ),
            encoding="utf-8",
        )

        app = ke.App()
        app.initialize(
            width=64, height=64, hide_ui=True, headless=True,
            graphics_backend_type=graphics_backend_type,
        )
        result = app.scene.add_obj("/Robot", obj)

        if result.root.get_path() != "/Robot":
            raise AssertionError("add_obj root path mismatch")
        if len(result.views) != 2:
            raise AssertionError("add_obj should create one view per material subset")
        if result.info.subset_count != 2:
            raise AssertionError("OBJ result should expose two subsets")

        child_paths = [view.prim.get_path() for view in result.views]
        if child_paths != ["/Robot/Body", "/Robot/Foot"]:
            raise AssertionError(f"unexpected subset child paths: {child_paths}")

        for view in result.views:
            mesh_component = view.prim.get_mesh_component()
            if mesh_component is None:
                raise AssertionError("subset prim missing MeshComponent")
            if mesh_component.resource_handle == ke.scene.InvalidResourceHandle:
                raise AssertionError("subset mesh was not registered as resource")
            resource_prim = app.resources.resource_prim(mesh_component.resource_handle)
            if resource_prim is None:
                raise AssertionError("subset mesh resource prim missing")
            if not resource_prim.get_path().startswith("/.Resources/Meshes/"):
                raise AssertionError("subset mesh resource path mismatch")
            if view.prim.get_material() is None:
                raise AssertionError("subset prim missing auto material")

        for i, source in enumerate((
            ke.render.TransformSource.SCENE_GRAPH, ke.render.TransformSource.EXTERNAL_BUFFER
        )):
            options = dict(obj_path=obj, transform_source=source, double_sided=bool(i))
            direct = app.add_obj(f"/Direct{i}", **options)
            job = app.scene.add_obj_async(f"/Async{i}", **options)
            ready = []
            job.on_ready(ready.append)
            deadline = monotonic() + 10
            while not job.done():
                assert monotonic() < deadline
                app.draw_frame()
            loaded = job.result()
            assert type(loaded) is type(direct) is ke.app.ObjImportView
            assert ready == [loaded] and loaded is job.result()
            assert loaded.root.get_path() == f"/Async{i}"
            assert len(loaded) == len(direct) == loaded.info.subset_count == 2
            np.testing.assert_array_equal(loaded.info.mesh_data.vertices, direct.info.mesh_data.vertices)
            for actual, expected in zip(loaded, direct):
                assert type(actual) is type(expected)
                assert actual.prim.get_path().split("/")[-1] == expected.prim.get_path().split("/")[-1]
                assert actual.component.transform_source == expected.component.transform_source == source
                assert actual.component.double_sided == expected.component.double_sided == bool(i)
                assert actual.component.alpha_mode == expected.component.alpha_mode
                mesh = actual.prim.get_mesh_component()
                assert app.resources.resource_prim(mesh.resource_handle) is not None
                material = actual.prim.get_material()
                other = expected.prim.get_material()
                assert material.shininess == other.shininess
                assert material.diffuse_map is other.diffuse_map
                assert material.alpha_map is other.alpha_map
        app.close()

    print("PASS synchronous and asynchronous OBJ views, materials and transforms")


if __name__ == "__main__":
    main()
