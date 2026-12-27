"""Check offline clip timing and owner-thread Inspector editing contracts."""

import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import kangengine as ke
import numpy as np
from kangengine.render._scene_control import _gizmo_target
from websockets.protocol import State


def main():
    app = ke.App()
    try:
        app.initialize(viewer="scene", web_port=None)
        assert app._scene_stream.server is None and app.get_graphics_device() is None
        mesh = ke.geometry.create_cube_data(1)
        material = app.create_pbr_material()
        parent = app.scene.define_prim("/parent", ke.scene.PrimType.XFORM)
        parent.set_local_translation(ke.Vec3(5, 0, 0))
        child = app.scene.add_mesh("/parent/child", mesh, material)
        external = app.scene.add_mesh(
            "/external",
            mesh,
            material,
            transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
        )
        app.get_scene_render_system().update_instances(
            external.component, np.eye(4, dtype=np.float32)[None]
        )
        app.draw_frame()
        controls = app._scene_stream.controls
        matrix = np.eye(4, dtype=np.float32)
        matrix[0, 3] = 2
        controls._edit(child.prim, "transform", matrix.T.flatten())
        np.testing.assert_allclose(
            np.asarray(child.prim.compute_local_matrix())[:3, 3], [2, 0, 0]
        )
        np.testing.assert_allclose(
            np.asarray(child.prim.compute_world_matrix())[:3, 3], [7, 0, 0]
        )
        assert _gizmo_target(external.prim) is None
        controls._edit(_gizmo_target(child.prim), "gizmo", matrix.T.flatten())
        np.testing.assert_allclose(
            np.asarray(child.prim.compute_local_matrix())[:3, 3], [-3, 0, 0]
        )
        np.testing.assert_allclose(
            np.asarray(child.prim.compute_world_matrix())[:3, 3], [2, 0, 0]
        )
        child.prim.set_manipulation_policy(ke.scene.ManipulationPolicy.PARENT)
        assert _gizmo_target(child.prim) == parent
        reset = Mock()
        app.enable_scene_controls(reset=reset)
        app.select_prim(child.prim)
        owner, observer = Mock(state=State.OPEN), Mock(state=State.OPEN)
        controls._clients.update((owner, observer))
        controls._execute(app, owner, {"command": "claim"})
        app.scene.define_prim("/rig/skeleton_tree/hip", ke.scene.PrimType.XFORM)
        state = controls._state(app, owner)
        roles = {node["path"]: node["role"] for node in state["prims"]}
        assert roles["/rig"] == roles["/rig/skeleton_tree"] == "Skeleton"
        assert roles["/parent/child"] == "Mesh"
        assert state["target"] == "/parent"
        controls._execute(app, owner, {"command": "resume"})
        controls._execute(app, owner, {"command": "restart"})
        assert not app.is_simulation_paused()
        reset.assert_called_once_with()
        controls._execute(app, owner, {"command": "pause_step"})
        assert app.is_simulation_paused() and app.consume_simulation_step()
        controls._execute(app, owner, {"command": "resume"})
        controls._execute(app, owner, {"command": "reset"})
        assert app.is_simulation_paused() and reset.call_count == 2
        for kind in ("Camera", "Point", "Directional", "Spot", "Rect", "Dome"):
            controls._execute(app, owner, {"command": "add", "path": kind})
            created = app.get_selection().prim
            path = created.get_path()
            state = controls._state(app, owner)
            node = next(node for node in state["prims"] if node["path"] == path)
            assert node["removable"]
            if kind == "Camera":
                controls._execute(
                    app,
                    owner,
                    {"command": "camera", "path": path, "values": [60, 0.1, 200]},
                )
                assert created.get_camera_component().vertical_fov_degrees() == 60
            controls._execute(app, owner, {"command": "delete", "path": path})
            assert app.scene.get_prim_at_path(path) is None
        app.select_prim(child.prim)
        controls._execute(
            app,
            owner,
            {"command": "double_sided", "path": "/parent/child", "visible": True},
        )
        assert child.component.double_sided
        try:
            controls._execute(
                app, owner, {"command": "delete", "path": "/parent/child"}
            )
            raise AssertionError("App-owned mesh was deleted")
        except ValueError:
            pass
        request = {
            "command": "gizmo",
            "path": "/parent/child",
            "target": "/parent",
            "values": matrix.T.flatten(),
        }
        for client, invalid in [
            (observer, request),
            (owner, dict(request, target="/parent/child")),
        ]:
            try:
                controls._execute(app, client, invalid)
                raise AssertionError("Unauthorized or stale gizmo target accepted")
            except ValueError:
                pass
        controls._execute(app, owner, request)
        np.testing.assert_allclose(
            np.asarray(parent.compute_world_matrix())[:3, 3], [2, 0, 0]
        )
        np.testing.assert_allclose(
            np.asarray(child.prim.compute_local_matrix())[:3, 3], [-3, 0, 0]
        )
        child.prim.set_manipulation_policy(ke.scene.ManipulationPolicy.DISABLED)
        assert _gizmo_target(child.prim) is None
        controls._execute(app, owner, {"command": "release"})
        controls._clients.clear()
        for prim, command, values in (
            (external.prim, "gizmo", matrix.T.flatten()),
            (external.prim, "transform", matrix.T.flatten()),
            (child.prim, "transform", [0] * 16),
            (child.prim, "material", [1, 1, 1, 0.5, 0, 0.5, 0, 0, 0]),
            (child.prim, "light", [1, 1, 1, 1]),
            (child.prim, "material", [float("nan")] * 9),
        ):
            try:
                controls._edit(prim, command, values)
                raise AssertionError(f"Invalid {command} accepted")
            except ValueError:
                pass
        controls._edit(child.prim, "material", [1, 0.2, 0.1, 1, 0.7, 0.3, 2, 0, 0])
        np.testing.assert_allclose(material.base_color, [1, 0.2, 0.1, 1])
        light = app.scene.get_prim_at_path("/lights/default_directional")
        controls._edit(light, "light", [0.2, 0.3, 0.4, 4])
        assert light.get_directional_light().intensity == 4

        with TemporaryDirectory() as directory:
            path = Path(directory) / "motion.kclip"
            times = []
            ke.render.export_scene_clip(
                app, path, frame_count=241, fps=60, update=times.append
            )
            assert times == [i / 60 for i in range(241)]
            data = path.read_bytes()
            assert struct.unpack_from("<4sIfI", data) == (b"KCLP", 1, 60, 241)
            offset = 16
            for frame in range(241):
                (size,) = struct.unpack_from("<I", data, offset)
                offset += 4
                magic, version, flags, sequence, base = struct.unpack_from(
                    "<4sIIQQ", data, offset
                )
                assert (magic, version, sequence) == (b"KSCN", 2, frame + 1)
                assert bool(flags & 1) == (frame % 120 == 0)
                assert base == (0 if frame % 120 == 0 else frame)
                offset += size
            assert offset == len(data)

            def fail(time):
                if time > 0:
                    raise RuntimeError("Producer failed")

            try:
                ke.render.export_scene_clip(app, path, frame_count=3, update=fail)
                raise AssertionError("Failed capture succeeded")
            except RuntimeError as error:
                assert str(error) == "Producer failed"
            assert path.read_bytes() == data, (
                "Failed capture overwrote the existing clip"
            )
            assert list(Path(directory).iterdir()) == [path], "Temporary capture leaked"
        print(
            "PASS: offline export, keyframes, atomic failure, Inspector ownership, gizmo policy and lease"
        )
    finally:
        app.close()


if __name__ == "__main__":
    main()
