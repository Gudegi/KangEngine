"""Display editor data in the scene without changing the document's coordinate frame."""

import numpy as np
import torch

import kangengine as ke
from kangengine.utils.batched_rotations import matrix_to_quat_wxyz, quat_wxyz_multiply

from .. import ui

# Keep the joints visible through the character without changing its materials.
_OVERLAY_ALPHA = 0.38
# Offset the camera by a fraction of its distance so a single rig's limbs don't overlap.
SINGLE_VIEW_OFFSET = 0.45


def motion_display(mode):
    return ui.choice("display", ("Mesh", "Skeleton", "Both"), mode, caption="Display")


def set_motion_display(surface, skeleton, mode):
    skeleton.set_visible(mode != "Mesh")
    surface.set_visible(mode != "Skeleton")
    if mode != "Skeleton":
        surface.set_alpha(_OVERLAY_ALPHA if mode == "Both" else 1.0)


def place_skeleton(state, basis, rotation, translation=None):
    # Instanced skeletons use world positions and bypass the parent prim.
    root = basis @ np.asarray(state.root_translation(), dtype=np.float32)
    if translation is not None:
        root += translation
    state.set_root_translation(root)
    quat = torch.as_tensor(np.asarray(state.get_joint_quat(0), dtype=np.float32))
    state.set_joint_quat_wxyz(0, quat_wxyz_multiply(rotation, quat).numpy())
    return state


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


def preview_lights(app, path):
    return tuple(app.scene.define_prim(f"{path}/{name}", ke.scene.PrimType.LIGHT)
                 for name in ("Fill", "Rim"))


def light_skin(app, path, center, size):
    # Parent both lights to the preview so they disappear with the character.
    if app.args.path is not None or app.args.studio:
        return
    # The standard viewport has no studio key light. Add one stop of fill.
    studio_lights(*preview_lights(app, path), center, size, ke.UpAxis.Y, gain=2.0)


def studio_lights(fill, rim, center, size, up_axis, *, gain=1.0):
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
        light.intensity = gain * intensity * size**2
        light.range = size * 6.0
        prim.set_point_light(light)


def frame_preview(app, points, lights=None, *, side_offset=0.0):
    """Fit world-space bounds with margin for the viewport labels and controls."""
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower + upper) * 0.5
    up = 2 if app.up_axis == ke.UpAxis.Z else 1
    depth = 3 - up
    span = upper - lower
    aspect = app.get_render_width() / max(1, app.get_render_height())
    half_fov = np.radians(app.get_camera().get_fov()) * 0.5
    height = max(span[up], span[0] / max(aspect, 0.5), 0.25)
    distance = 0.68 * height / np.tan(half_fov) + span[depth] * 0.5
    offset = (side_offset, -1, 0.14) if up == 2 else (side_offset, 0.14, 1)
    if lights:
        studio_lights(*lights, center, height, app.up_axis)
    app.set_camera_view(position=center + distance * np.asarray(offset), target=center)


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
        self.lights = preview_lights(self.app, self.path)

    def points(self, points):
        points = np.asarray(points, dtype=np.float32)
        if self.rotation is None:
            return points
        return points @ self.basis[:3, :3].T

    def display_state(self, state):
        if self.rotation is not None:
            return place_skeleton(state, self.basis[:3, :3], self.rotation)
        return state

    def set_camera(self, position, target):
        self.app.set_camera_view(
            position=self.points(position), target=self.points(target)
        )
