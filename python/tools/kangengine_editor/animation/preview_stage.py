"""Display editor data in the scene without changing the document's coordinate frame."""

import numpy as np
import torch

import kangengine as ke
from kangengine.utils.batched_rotations import matrix_to_quat_wxyz, quat_wxyz_multiply


def studio_floor(app, path, up_axis):
    material = app.create_pbr_material(
        base_color=(0.12, 0.145, 0.19, 1.0),
        roughness=0.83,
        metallic=0.0,
    )
    floor = app.scene.add_mesh(
        path=path,
        mesh_data=ke.geometry.create_plane_data(100.0, up_axis),
        material=material,
    )
    floor.prim.set_pickable(False)
    floor.set_casts_shadow(False)
    return floor


def studio_lights(fill, rim, center, size, up_axis):
    for prim, offset, color, intensity in (
        (fill, (-1.25, 0.75, 1.1), (0.52, 0.72, 1.0), 7.5),
        (rim, (0.85, 0.9, -1.1), (1.0, 0.69, 0.43), 10.0),
    ):
        if up_axis == ke.UpAxis.Z:
            x, y, z = offset
            offset = (x, -z, y)
        light = ke.scene.PointLight()
        light.position = ke.Vec3(*(center + size * np.asarray(offset)))
        light.color = ke.Vec3(*color)
        light.intensity = intensity * size**2
        light.range = size * 6.0
        prim.set_point_light(light)


class PreviewStage:
    def __init__(self, app, name, up_axis):
        self.app = app
        self.up_axis = up_axis
        self.lights = None
        self.path = f"{app._motion_preview_root()}/{name}"
        self.root = app.scene.define_prim(self.path, ke.scene.PrimType.XFORM)
        self.basis = np.eye(4, dtype=np.float32)
        self.rotation = None
        if up_axis != app.up_axis:
            # Keep side-by-side placement on X when changing the vertical axis.
            sign = 1 if up_axis == ke.UpAxis.Y else -1
            self.basis[1:3, 1:3] = [[0, -sign], [sign, 0]]
            self.rotation = matrix_to_quat_wxyz(torch.from_numpy(self.basis[:3, :3]))
            self.root.set_local_matrix(self.basis.T.copy())

    def setup_studio(self):
        # Leave an open scene or the Motion Viewer studio in control of its lighting.
        if self.app.args.path is not None or self.app.args.studio:
            return
        floor = studio_floor(self.app, f"{self.path}/Floor", self.up_axis)
        floor.prim.set_local_translation(
            (0, -0.002, 0) if self.up_axis == ke.UpAxis.Y else (0, 0, -0.002)
        )
        self.lights = tuple(
            self.app.scene.define_prim(f"{self.path}/{name}", ke.scene.PrimType.LIGHT)
            for name in ("Fill", "Rim")
        )

    def points(self, points):
        points = np.asarray(points, dtype=np.float32)
        if self.rotation is None:
            return points
        return points @ self.basis[:3, :3].T

    def orientation(self, wxyz):
        quat = torch.as_tensor(np.asarray(wxyz, dtype=np.float32))
        return quat_wxyz_multiply(self.rotation, quat).numpy()

    def display_state(self, state):
        # SkeletalVisual uploads world-space instances outside the scene graph.
        if self.rotation is not None:
            state.set_root_translation(self.points(state.root_translation()))
            state.set_joint_quat_wxyz(0, self.orientation(state.get_joint_quat(0)))
        return state

    def set_camera(self, position, target):
        self.app.set_camera_view(
            position=self.points(position), target=self.points(target)
        )
