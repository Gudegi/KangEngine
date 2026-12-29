"""Display editor data in the scene without changing the document's coordinate frame."""

import numpy as np
import torch

import kangengine as ke
from kangengine import imgui
from kangengine.utils.batched_rotations import matrix_to_quat_wxyz

from .. import ui

# Linear colors for the unlit motion guides. The mesh retains its imported material.
_OVERLAY_ALPHA = 0.68
_BONE = (0.54, 0.70, 0.84, 1.0)
JOINT = (0.60, 0.76, 0.88, 0.91)
_JOINT_HALO = (0.17, 0.27, 0.33, 0.055)
PATH_LINE = (0.25, 0.60, 0.46, 0.82)
PATH_POINT = (0.40, 0.85, 0.64, 0.84)
PATH_KEY = (1.0, 0.55, 0.16, 1.0)
PATH_SELECTED = (0.45, 1.0, 0.51, 1.0)
# Offset the camera by a fraction of its distance so a single rig's limbs don't overlap.
SINGLE_VIEW_OFFSET = 0.45


def skeleton_style(size, units_per_meter, *, editing=False):
    # In the editor a faint outer sphere retains the original joint hit area.
    # Its center is a constant-size point, so close finger joints stay distinct.
    config = ke.visual.SkeletalVisualConfig(
        bone_color=_BONE,
        joint_color=_JOINT_HALO if editing else JOINT,
        bone_radius=size * 0.004,
        joint_radius=size * (0.022 if editing else 0.010),
        segments=12,
    )
    config._display_scale = units_per_meter
    return config


def motion_display(mode, *, caption="Display"):
    modes = ("Mesh", "Skeleton", "Both")
    if imgui._editor_brand() and imgui.content_region_avail()[0] < 12 * imgui.calc_text_size("M")[1]:
        return modes[imgui._combo(ui.input_label(caption or "Display"), modes.index(mode), modes)]
    return ui.choice("display", modes, mode, caption=caption, stretch=True)


def set_motion_display(surface, skeleton, mode):
    skeleton.set_visible(mode != "Mesh")
    surface.set_visible(mode != "Skeleton")
    if mode != "Skeleton":
        surface.set_alpha(_OVERLAY_ALPHA if mode == "Both" else 1.0)


def stage_rotation(basis):
    # Convert once per stage or clip, outside the playback loop.
    return ke.Quat.from_wxyz(matrix_to_quat_wxyz(torch.from_numpy(basis)).numpy())


def studio_floor(app, path, up_axis, *, color=(0.12, 0.145, 0.19, 1.0)):
    material = app.create_pbr_material(
        base_color=color,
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


def stage_vector(up_axis, x, y, z):
    """Rotate a Y-up stage offset into the document's world frame."""
    return (x, -z, y) if up_axis == ke.UpAxis.Z else (x, y, z)


def studio_key(up_axis):
    key = ke.scene.DirectionalLight()
    key.direction = ke.Vec3(*stage_vector(up_axis, -0.5, -1.0, -0.65))
    key.color = ke.Vec3(1.0, 0.90, 0.79)
    key.ambient = ke.Vec3(0.09, 0.105, 0.135)
    key.intensity = 2.2
    return key


def studio_points(center, size, up_axis):
    """Scale fill and rim intensity with squared distance in scene units."""
    lights = []
    for offset, color, intensity in (
        ((-1.25, 0.75, 1.1), (0.52, 0.72, 1.0), 7.5),
        ((0.85, 0.9, -1.1), (1.0, 0.69, 0.43), 10.0),
    ):
        light = ke.scene.PointLight()
        offset = np.asarray(stage_vector(up_axis, *offset))
        light.position = ke.Vec3(*(center + size * offset))
        light.color = ke.Vec3(*color)
        light.intensity = intensity * size**2
        light.range = size * 6.0
        lights.append(light)
    return lights


def _frame_camera(app, position, target):
    camera = app.set_camera_view(position=position, target=target)
    # A centimeter clip opened as meters can push the entire rig past the far plane.
    if not app.has_active_scene_camera():
        far = 2.0 * float(np.linalg.norm(position - target))
        if far > camera.get_far_plane():
            camera.set_far_plane(far)


def joint_bounds(points, center):
    # Show neighboring bones for context, independent of rig and scene units.
    extent = float(np.ptp(points, axis=0).max()) * 0.1
    return center - extent, center + extent


def frame_preview(app, points, *, side_offset=0.0, face_x=False):
    """Fit world-space bounds with margin for the viewport labels and controls."""
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower + upper) * 0.5
    up = 2 if app.up_axis == ke.UpAxis.Z else 1
    across, depth = (1, 0) if face_x else (0, 3 - up)
    span = upper - lower
    aspect = app.get_render_width() / max(1, app.get_render_height())
    half_fov = np.radians(app.get_camera().get_fov()) * 0.5
    height = max(span[up], span[across] / max(aspect, 0.5), 0.25 * app.preview_units_per_meter)
    if face_x:
        # Joint bounds omit rigid heads and hands. Leave room for arm travel
        # when the comparison starts from a narrow standing pose.
        center[up] += span[up] * 0.07
        height *= 1.28
    distance = 0.68 * height / np.tan(half_fov) + span[depth] * 0.5
    offset = (1, -side_offset, 0.14) if face_x else stage_vector(app.up_axis, side_offset, 0.14, 1)
    _frame_camera(app, center + distance * np.asarray(offset), center)
    return center, height


def motion_to_scene(app, up_axis):
    """Map column vectors from motion meters to scene units, preserving the X axis."""
    matrix = np.eye(4, dtype=np.float32)
    if up_axis != app.up_axis:
        sign = 1 if up_axis == ke.UpAxis.Y else -1
        matrix[1:3, 1:3] = [[0, -sign], [sign, 0]]
    matrix[:3, :3] *= app.preview_units_per_meter
    return matrix


class PreviewStage:
    """Place a temporary animation rig in the document's coordinate frame."""

    def __init__(self, app, name, up_axis):
        self.app = app
        self.up_axis = up_axis
        self.path = f"{app._motion_preview_root()}/{name}"
        self.root = app.scene.define_prim(self.path, ke.scene.PrimType.XFORM)
        self.units_per_meter = app.preview_units_per_meter
        self.basis = motion_to_scene(app, up_axis)
        self.rotation = None
        # Skeleton instances receive their scale separately from the root rotation.
        if up_axis != app.up_axis:
            self.rotation = stage_rotation(self.basis[:3, :3] / self.units_per_meter)
        if self.rotation is not None or self.units_per_meter != 1:
            self.root.set_local_matrix(self.basis.T.copy())

    def setup_studio(self):
        # Avoid adding a second floor over the scene or Motion Viewer studio.
        if self.app.args.path is not None or self.app.args.studio:
            return
        # Keep the shadow receiver close to the viewport background under the grid.
        floor = studio_floor(self.app, f"{self.path}/Floor", self.up_axis, color=(0.014, 0.017, 0.021, 1.0))
        floor.prim.set_local_translation(
            (0, -0.002, 0) if self.up_axis == ke.UpAxis.Y else (0, 0, -0.002)
        )

    def points(self, points):
        points = np.asarray(points, dtype=np.float32)
        if self.rotation is None and self.units_per_meter == 1:
            return points
        return points @ self.basis[:3, :3].T

    def display_state(self, state):
        if self.rotation is not None:
            state._place_root(self.rotation)
        return state

    def set_camera(self, position, target):
        _frame_camera(self.app, self.points(position), self.points(target))
