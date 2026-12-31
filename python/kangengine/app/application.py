"""Python-friendly base App for KangEngine examples and tools.

The native C++ App still owns the main loop, camera controls, renderer, ImGui
frame lifecycle, and scene rendering.  This wrapper adds default lifecycle
hooks and small input helpers so examples can inherit from `kangengine.App`
without talking directly to the pybind class.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from functools import cached_property
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING

from .._core import _ke
from ..tasks import TaskPriority
from .._public import unwrap_native
from .. import geometry as geometry_api
from .. import input as input_api
from .. import material as material_api
from .. import render as render_api
from ..recording import VideoCaptureController
from ..utils.math import quat_wxyz_to_matrix_numpy
from .capture import CaptureResult
from .playback_controller import PlaybackController

if TYPE_CHECKING:
    import numpy as np
    import torch
    from numpy.typing import NDArray

    from ..asset import AssetJob, AssetManager
    from ..visual import SkinVisual
    from .mcp.scenario import McpScenarioTarget
    from ..animation import SkeletonMotion
    from ..visual import SkeletalVisualConfig, SkinnedSurface
    from ..visual.physics_inspector import PhysicsInspector

keys = _ke.keys
scene = _ke.scene
_NativeApp = _ke.App


def _safe_scene_segment(value, fallback: str = "item") -> str:
    text = str(value or fallback)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text)
    return safe or fallback


def _texture_path_candidate(path) -> Path:
    """Return an existing texture path, accepting OBJ/MTL Windows separators."""
    candidate = Path(path).expanduser()
    if candidate.exists():
        return candidate
    text = str(path)
    if "\\" in text:
        normalized = Path(text.replace("\\", "/")).expanduser()
        if normalized.exists():
            return normalized
    return candidate


def _rotation_matrix(rotation):
    """Adapt optional debug-axis input to a rotation matrix."""
    import numpy as np

    if rotation is None:
        return np.eye(3, dtype=np.float32)
    value = rotation.to_wxyz() if hasattr(rotation, "to_wxyz") else rotation
    array = np.asarray(value, dtype=np.float32)
    if array.shape == (3, 3):
        return array
    return quat_wxyz_to_matrix_numpy(array.reshape(4))


def _sphere_instance_data(centers, radii, colors):
    import numpy as np

    centers = np.asarray(centers, dtype=np.float32).reshape(-1, 3)
    if len(centers) == 0:
        raise ValueError("centers must contain at least one position")
    radii = np.asarray(radii, dtype=np.float32)
    if radii.ndim == 0:
        radii = np.full(len(centers), float(radii), dtype=np.float32)
    else:
        radii = radii.reshape(-1)
        if len(radii) != len(centers):
            raise ValueError("radii must be scalar or match centers length")
    if colors is not None:
        colors = np.asarray(colors, dtype=np.float32).reshape(-1, 4)
        if len(colors) == 1 and len(centers) > 1:
            colors = np.repeat(colors, len(centers), axis=0)
        elif len(colors) != len(centers):
            raise ValueError("colors must have length 1 or match centers")

    transforms = np.repeat(
        np.eye(4, dtype=np.float32)[None, :, :], len(centers), axis=0
    )
    transforms[:, 0, 0] = radii
    transforms[:, 1, 1] = radii
    transforms[:, 2, 2] = radii
    # Native instance matrices use GLM's column-major memory layout.
    transforms[:, 3, :3] = centers
    return transforms, colors


class RenderablePrimView:
    """User-facing view for one scene prim and its renderer resources."""

    def __init__(self, app: "App", prim, component):
        self._app = app
        self.prim = prim
        self.component = component

    @property
    def _render_system(self):
        return self._app.get_scene_render_system()

    @property
    def path(self) -> str:
        return self.prim.get_path()

    def _require_scene_graph_transform(self):
        if self.component.transform_source != render_api.TransformSource.SCENE_GRAPH:
            raise RuntimeError(
                f"{self.path} uses an external transform buffer; "
                "Prim local/world transforms do not drive this renderable"
            )

    def set_local_translation(self, translation):
        """Set the parent-relative translation."""
        self._require_scene_graph_transform()
        self.prim.set_local_translation(translation)
        return self

    def set_local_quat_wxyz(self, quat_wxyz):
        """Set parent-relative rotation from WXYZ values or a Quat."""
        self._require_scene_graph_transform()
        self.prim.set_local_quat_wxyz(quat_wxyz)
        return self

    def set_local_rotation_axis_angle(self, axis, angle_radians: float):
        """Set parent-relative rotation from an axis and angle in radians."""
        self._require_scene_graph_transform()
        self.prim.set_local_rotation_axis_angle(axis, angle_radians)
        return self

    def set_local_scale(self, scale):
        """Set the parent-relative scale."""
        self._require_scene_graph_transform()
        self.prim.set_local_scale(scale)
        return self

    def set_local_matrix(self, matrix):
        """Set the parent-relative transform matrix."""
        self._require_scene_graph_transform()
        self.prim.set_local_matrix(matrix)
        return self

    def set_world_translation(self, translation):
        """Set translation in world space."""
        self._require_scene_graph_transform()
        self.prim.set_world_translation(translation)
        return self

    def set_world_quat_wxyz(self, quat_wxyz):
        """Set world-space rotation from WXYZ values or a Quat."""
        self._require_scene_graph_transform()
        self.prim.set_world_quat_wxyz(quat_wxyz)
        return self

    def set_world_rotation_axis_angle(self, axis, angle_radians: float):
        """Set world rotation from an axis and angle in radians."""
        self._require_scene_graph_transform()
        self.prim.set_world_rotation_axis_angle(axis, angle_radians)
        return self

    def set_world_matrix(self, matrix):
        """Set the transform matrix in world space."""
        self._require_scene_graph_transform()
        self.prim.set_world_matrix(matrix)
        return self

    def get_local_translation(self):
        """Return the effective parent-relative translation."""
        self._require_scene_graph_transform()
        return self.prim.get_local_translation()

    def get_local_quat(self):
        """Return the effective parent-relative quaternion rotation."""
        self._require_scene_graph_transform()
        return self.prim.get_local_quat()

    def get_world_translation(self):
        """Return the effective world-space translation."""
        self._require_scene_graph_transform()
        return self.prim.get_world_translation()

    def get_world_quat(self):
        """Return the effective world-space quaternion rotation."""
        self._require_scene_graph_transform()
        return self.prim.get_world_quat()

    def compute_local_matrix(self):
        """Compute the effective parent-relative transform matrix."""
        self._require_scene_graph_transform()
        return self.prim.compute_local_matrix()

    def compute_world_matrix(self):
        """Compute the effective world-space transform matrix."""
        self._require_scene_graph_transform()
        return self.prim.compute_world_matrix()

    def set_visible(self, visible: bool):
        """Change render visibility while preserving the prim's active state and simulation participation."""
        self.component.visible = bool(visible)
        return self

    def set_double_sided(self, enabled: bool = True):
        """Draw back faces as well as front faces when enabled."""
        self._render_system.set_double_sided(self.component, bool(enabled))
        return self

    def set_casts_shadow(self, enabled: bool = True):
        """Control whether the object contributes to shadow maps independently of receiving light."""
        self._render_system.set_casts_shadow(self.component, bool(enabled))
        return self

    def segmentation_id(self, instance_idx: int = 0) -> int:
        """Return the ID after capturing segmentation, using the original buffer row."""
        return self._render_system.segmentation_id(self.component, instance_idx)

    def set_view_environments(self, env_ids: Sequence[int]) -> RenderablePrimView:
        """Set camera membership by original buffer row, or pass [] to share.

        SceneGraph prims accept one ID. ExternalBuffer batches accept one
        nonnegative ID per transform. IDs may repeat and need not be sorted.
        """
        self._render_system.set_view_environments([self.component], env_ids)
        return self

    def set_alpha_mode(self, mode, cutoff: float = 0.5):
        """Choose opaque, cutout-mask, or blended alpha rendering."""
        self._render_system.set_alpha_mode(self.component, mode, float(cutoff))
        return self

    def set_base_color(self, color):
        """Set the per-instance base-color multiplier for this renderable."""
        self.prim.set_display_color_alpha(color)
        return self

    def get_base_color(self):
        """Return the per-instance base-color multiplier."""
        return self.prim.get_display_color_alpha()

    def set_batch_texture(
        self, texture, role_or_slot=render_api.TextureRole.BASE_COLOR
    ):
        """Override a Native ColorMaterial texture for the entire render batch."""
        self._render_system.set_batch_texture(
            self.component, unwrap_native(texture), role_or_slot
        )
        return self

    # TODO: Remove this alias after callers migrate to set_batch_texture().
    set_texture = set_batch_texture

    def set_material(self, material):
        """Replace this renderable's material and move it to the right batch."""
        self._app._register_material_resource(material)
        self._render_system.set_material(self.component, unwrap_native(material))
        return self

    def set_transform_buffer(
        self,
        transforms,
        *,
        sim_device=None,
        sync_policy=None,
        version=None,
    ):
        """Set an ExternalBuffer renderable's ``[N, 4, 4]`` transform buffer.

        ``version`` lets a versioned producer mark reused storage as changed
        without allocating a new NumPy array or Torch tensor.
        """
        from ..utils.sim_buffer import to_external_transform_desc

        descriptor, _ = to_external_transform_desc(
            transforms,
            sim_device=sim_device,
            dtype="float32",
            name=f"{self.path}:transforms",
            version=version,
            sync_policy=(
                render_api.ExternalSyncPolicy.NONE
                if sync_policy is None
                else sync_policy
            ),
        )

        self._render_system.set_external_buffer(self.component, descriptor)
        return self

    def update_geometry(self, positions, normals=None):
        """Update mesh-local CPU positions and optional normals, shaped [N, 3].

        Vertex count and topology stay fixed; omitted normals retain their values.
        Native updates the shared batch; ovrtx updates this object. Source
        MeshData is unchanged.
        """
        self._render_system.update_geometry(self.component, positions, normals)
        return self

    def update_skinning(self, bone_matrices):
        """Update skinned bone matrices for this renderable."""
        self._render_system.update_skinning(self.component, bone_matrices)
        return self

    def remove(self):
        """Remove the authored scene object.

        Stop using its prim and render handle after removal.
        """
        return self._app.remove_prim(self.prim)


class DebugPrimitiveView(RenderablePrimView):
    """Component-backed instanced debug primitive view."""

    def update_instances(self, transforms, colors=None):
        """Update raw instance transforms and optional colors."""
        self._render_system.update_instances(self.component, transforms, colors)
        return self

    def update_lines(self, starts, ends, colors=None):
        """Update this view as instanced debug lines."""
        scene.DebugDraw.update_component_lines(
            self._app,
            self.component,
            starts,
            ends,
            colors,
        )
        return self

    def update_arrows(self, starts, ends, colors=None):
        """Update this view as instanced debug arrows."""
        scene.DebugDraw.update_component_arrows(
            self._app,
            self.component,
            starts,
            ends,
            colors,
        )
        return self

    def update_spheres(self, centers, radii=0.5, colors=None):
        """Update instanced sphere positions, radii, and colors."""
        transforms, colors = _sphere_instance_data(centers, radii, colors)
        return self.update_instances(transforms, colors)


class ObjImportView:
    """OBJ root, renderable subset views and import metadata."""

    def __init__(self, root, views, info):
        self.root = root
        self.views = views
        self.info = info

    def __iter__(self):
        return iter(self.views)

    def __len__(self):
        return len(self.views)


class DebugGeometry:
    """Scene-registered debug meshes driven by external world transforms."""

    def __init__(self, scene_context: "SceneContext"):
        self._scene = scene_context

    def add_lines(
        self,
        path: str,
        starts,
        ends,
        colors=None,
        *,
        material=None,
        radius: float = 0.005,
        segments: int = 8,
    ):
        """Add instanced line meshes and return a DebugPrimitiveView."""
        if material is None:
            material = self._scene._app.create_standard_materials().debug
        return self._scene.log_lines(
            path, material, starts, ends, colors, radius, segments
        )

    def add_arrows(
        self,
        path: str,
        starts,
        ends,
        colors=None,
        *,
        material=None,
        radius: float = 0.02,
        segments: int = 12,
    ):
        """Add instanced arrow meshes and return a DebugPrimitiveView."""
        if material is None:
            material = self._scene._app.create_standard_materials().debug
        return self._scene.log_arrows(
            path, material, starts, ends, colors, radius, segments
        )

    def add_axes(
        self,
        path: str,
        origin,
        rotation=None,
        *,
        length: float = 1.0,
        material=None,
        radius: float = 0.005,
        segments: int = 8,
    ):
        """Add RGB axis meshes and return a DebugPrimitiveView."""
        import numpy as np

        origin = np.asarray(origin, dtype=np.float32).reshape(3)
        basis = _rotation_matrix(rotation)
        starts = np.repeat(origin[None, :], 3, axis=0)
        # Rotation columns are the world-space directions of local X/Y/Z.
        ends = starts + basis.T * float(length)
        colors = np.array(
            [
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
        return self.add_lines(
            path,
            starts,
            ends,
            colors,
            material=material,
            radius=radius,
            segments=segments,
        )

    def add_spheres(
        self,
        path: str,
        centers,
        radii=0.5,
        colors=None,
        *,
        material=None,
        segments: int = 16,
        rings: int = 12,
    ):
        """Add instanced solid spheres and return a DebugPrimitiveView."""
        transforms, colors = _sphere_instance_data(centers, radii, colors)
        if material is None:
            material = self._scene._app.create_standard_materials().debug
        view = self._scene.add_mesh(
            path,
            geometry_api.create_sphere_data(1.0, segments, rings),
            material,
            transform_source=render_api.TransformSource.EXTERNAL_BUFFER,
        )
        view._render_system.update_instances(view.component, transforms, colors)
        view.set_casts_shadow(False)
        return DebugPrimitiveView(self._scene._app, view.prim, view.component)


class DebugOverlay:
    """Persistent Native/OVRTX debug batches; repeat a path to replace its data."""

    def __init__(self, app: "App"):
        self._app = app

    def lines(
        self,
        path: str,
        starts,
        ends,
        colors=None,
        *,
        width: float = 1.0,
        hidden: bool = False,
        overlay: bool = False,
    ):
        """Draw colored line segments from paired XYZ endpoints for this frame."""
        self._app.log_debug_lines(path, starts, ends, colors, width, hidden, overlay)
        return self

    def arrows(
        self,
        path: str,
        starts,
        ends,
        colors=None,
        *,
        width: float = 1.0,
        hidden: bool = False,
        overlay: bool = False,
    ):
        """Draw world-space arrows using line segments.

        Args:
            path: Debug line batch to replace; delete with ``remove``.
            starts: Arrow origins, shape (N, 3).
            ends: Arrow tips, shape (N, 3). Lengths at most 1e-8 are omitted.
            colors: RGBA colors, shape (N, 4), (1, 4), or (4,), or None for white.
            width: Line width in pixels.
            hidden: Keep the batch hidden.
            overlay: Draw through scene geometry; defaults to False.

        Heads occupy 20% of each arrow's length, with an 8% half-width.
        """
        import numpy as np

        starts = np.asarray(starts, dtype=np.float32)
        ends = np.asarray(ends, dtype=np.float32)
        # Reject broadcasting that would silently change the arrow count.
        if starts.ndim != 2 or starts.shape[1] != 3 or starts.shape != ends.shape:
            raise ValueError("starts and ends must have matching shape (N, 3)")
        vectors = ends - starts
        lengths = np.linalg.norm(vectors, axis=1)
        active = lengths > 1e-8
        starts, ends = starts[active], ends[active]
        vectors, lengths = vectors[active], lengths[active]

        directions = vectors / lengths[:, None]
        reference = np.eye(3)[np.argmin(np.abs(directions), axis=1)]
        sides = np.cross(directions, reference)
        sides /= np.linalg.norm(sides, axis=1)[:, None]
        other_sides = np.cross(directions, sides)
        bases = ends - vectors * 0.2
        sides *= lengths[:, None] * 0.08
        other_sides *= lengths[:, None] * 0.08
        line_starts = np.concatenate([starts, ends, ends, ends, ends])
        line_ends = np.concatenate(
            [
                ends,
                bases + sides,
                bases - sides,
                bases + other_sides,
                bases - other_sides,
            ]
        ).astype(np.float32)
        if colors is not None:
            colors = np.asarray(colors, dtype=np.float32)
            if colors.ndim == 2 and len(colors) > 1:
                colors = np.tile(colors[active], (5, 1))
        return self.lines(
            path,
            line_starts,
            line_ends,
            colors,
            width=width,
            hidden=hidden,
            overlay=overlay,
        )

    def points(
        self,
        path: str,
        points,
        colors=None,
        *,
        size: float = 6.0,
        hidden: bool = False,
        overlay: bool = False,
    ):
        """Draw markers at the supplied XYZ positions for this frame."""
        self._app.log_debug_points(path, points, colors, size, hidden, overlay)
        return self

    def axes(
        self,
        path: str,
        origin,
        rotation=None,
        *,
        length: float = 1.0,
        width: float = 1.0,
        hidden: bool = False,
        overlay: bool = False,
    ):
        """Draw coordinate axes at the supplied origin and orientation for this frame."""
        import numpy as np

        transform = np.eye(4, dtype=np.float32)
        transform[:3, :3] = _rotation_matrix(rotation)
        transform[:3, 3] = np.asarray(origin, dtype=np.float32).reshape(3)
        self._app.log_debug_axes(path, transform, length, width, hidden, overlay)
        return self

    def set_visible(self, path: str, visible: bool):
        """Show or hide existing batches at an exact path without resending data."""
        self._app.set_debug_visible(path, visible)
        return self

    def remove(self, path: str):
        """Delete line/axis/arrow and point batches at an exact path, releasing buffers."""
        self._app.remove_debug(path)
        return self

    def remove_all(self):
        """Delete all debug batches and release their buffers."""
        self._app.remove_all_debug()
        return self

    def clear_lines(self, path: str):
        """Empty line/axis/arrow data at an exact path, retaining reusable buffers."""
        self._app.clear_debug_lines(path)
        return self

    def clear_points(self, path: str):
        """Empty point data at an exact path, retaining reusable buffers."""
        self._app.clear_debug_points(path)
        return self

    def clear(self, path: str):
        """Empty line and point data at an exact path, retaining reusable buffers."""
        self._app.clear_debug_lines(path)
        self._app.clear_debug_points(path)
        return self


class WorldText:
    """Persistent screen-aligned text anchored at world-space positions."""

    def __init__(self, app: "App"):
        self._app = app

    def set(
        self,
        path: str,
        text: str,
        position,
        *,
        color=None,
        pixel_size: float = 18.0,
        alignment=None,
        depth_test: bool = True,
        hidden: bool = False,
    ):
        """Create or replace a label by path.

        Position it in world-space XYZ coordinates and specify text size in pixels.
        """
        if color is None:
            color = _ke.Vec4(1.0, 1.0, 1.0, 1.0)
        if alignment is None:
            alignment = render_api.TextAlignment.CENTER
        depth_mode = (
            render_api.TextDepthMode.DEPTH_TESTED
            if depth_test
            else render_api.TextDepthMode.OVERLAY
        )
        self._app.set_world_text(
            path,
            text,
            position,
            color,
            float(pixel_size),
            alignment,
            depth_mode,
            bool(hidden),
        )
        return self

    def set_text(self, path: str, text: str):
        """Replace the contents of an existing label without repositioning it."""
        self._app.set_world_text_string(path, text)
        return self

    def set_position(self, path: str, position):
        """Move the existing label using world-space XYZ coordinates."""
        self._app.set_world_text_position(path, position)
        return self

    def set_hidden(self, path: str, hidden: bool):
        """Compatibility spelling; prefer set_visible(path, visible)."""
        return self.set_visible(path, not hidden)

    def set_visible(self, path: str, visible: bool):
        """Show or hide this label while retaining its text and placement."""
        self._app.set_world_text_hidden(path, not visible)
        return self

    def remove(self, path: str):
        """Remove the label identified by its path while preserving other labels."""
        self._app.remove_world_text(path)
        return self

    def clear(self):
        """Compatibility spelling; prefer remove_all()."""
        return self.remove_all()

    def remove_all(self):
        """Remove every label registered with this text layer."""
        self._app.clear_world_text()
        return self


class ScreenText:
    """Persistent text positioned in viewport pixel(screen) coordinates."""

    def __init__(self, app: "App"):
        self._app = app

    def set(
        self,
        path: str,
        text: str,
        position,
        *,
        color=None,
        pixel_size: float = 18.0,
        alignment=None,
        anchor=None,
        hidden: bool = False,
    ):
        """Create or replace a label by path.

        Position it in screen pixels relative to the chosen anchor and specify text size
        in pixels.
        """
        if color is None:
            color = _ke.Vec4(1.0, 1.0, 1.0, 1.0)
        if anchor is None:
            anchor = render_api.ScreenAnchor.TOP_LEFT
        if alignment is None:
            if anchor in (
                render_api.ScreenAnchor.TOP_CENTER,
                render_api.ScreenAnchor.CENTER,
                render_api.ScreenAnchor.BOTTOM_CENTER,
            ):
                alignment = render_api.TextAlignment.CENTER
            elif anchor in (
                render_api.ScreenAnchor.TOP_RIGHT,
                render_api.ScreenAnchor.CENTER_RIGHT,
                render_api.ScreenAnchor.BOTTOM_RIGHT,
            ):
                alignment = render_api.TextAlignment.RIGHT
            else:
                alignment = render_api.TextAlignment.LEFT
        self._app.set_screen_text(
            path,
            text,
            position,
            color,
            float(pixel_size),
            alignment,
            anchor,
            bool(hidden),
        )
        return self

    def set_text(self, path: str, text: str):
        """Replace the contents of an existing label without repositioning it."""
        self._app.set_screen_text_string(path, text)
        return self

    def set_position(self, path: str, position):
        """Move the existing label using screen pixels relative to the chosen anchor."""
        self._app.set_screen_text_position(path, position)
        return self

    def set_hidden(self, path: str, hidden: bool):
        """Compatibility spelling; prefer set_visible(path, visible)."""
        return self.set_visible(path, not hidden)

    def set_visible(self, path: str, visible: bool):
        """Show or hide this label while retaining its text and placement."""
        self._app.set_screen_text_hidden(path, not visible)
        return self

    def remove(self, path: str):
        """Remove the label identified by its path while preserving other labels."""
        self._app.remove_screen_text(path)
        return self

    def clear(self):
        """Compatibility spelling; prefer remove_all()."""
        return self.remove_all()

    def remove_all(self):
        """Remove every label registered with this text layer."""
        self._app.clear_screen_text()
        return self


class DebugContext:
    """Access existing debug helpers without changing their scene ownership."""

    overlay: DebugOverlay
    geometry: DebugGeometry
    world_text: WorldText
    screen_text: ScreenText

    def __init__(self, app: "App"):
        self.overlay = app.debug_overlay
        self.geometry = app.scene.debug_geometry
        self.world_text = app.world_text
        self.screen_text = app.screen_text


class SceneContext:
    """Scene-facing facade connected to the owning App renderer.

    Use this for common add/remove workflows. It keeps renderer handles inside
    the app-facing layer while preserving access to the underlying scene backend
    for lower-level operations.
    """

    def __init__(self, app: "App"):
        self._app = app
        self.debug_geometry = DebugGeometry(self)

    @property
    def native(self):
        """Return the native SceneBackend escape hatch.

        Prefer SceneContext helpers such as add_mesh(), add_ground(), and
        define_prim() for authored scene objects. Use native only when a C++ or
        pybind API explicitly requires SceneBackend.
        """
        return self._app.get_native_scene()

    def define_prim(self, path: str, prim_type):
        """Return the scene-owned prim at this path, creating it if needed.

        A native scene creates missing parents as Xforms and keeps the type
        of an existing prim even if you request a different type.
        """
        return self.native.define_prim(path, prim_type)

    def get_prim_at_path(self, path: str):
        """Return the scene-owned prim at an absolute path, or None if the path is absent."""
        return self.native.get_prim_at_path(path)

    def get_root_prim(self):
        """Return the hierarchy root for traversal.

        Its lifetime is bounded by the scene.
        """
        return self.native.get_root_prim()

    def add_renderable(
        self,
        prim,
        material,
        transform_source=None,
    ):
        """Register a scene prim as renderable through RenderComponent.

        This is the preferred public path for authored scene objects. It
        returns a RenderablePrimView facade instead of exposing the native
        renderer handle. Pass a Material describing the render surface.
        """
        if transform_source is None:
            transform_source = render_api.TransformSource.SCENE_GRAPH
        self._app._register_material_resource(material)
        component = self._app._add_scene_renderable(
            unwrap_native(material), prim, transform_source
        )
        if component is None:
            raise RuntimeError(f"failed to register renderable prim: {prim.get_path()}")
        return RenderablePrimView(self._app, prim, component)

    def add_mesh(
        self,
        path: str,
        mesh_data,
        material,
        color=None,
        transform_source=None,
        uri=None,
    ):
        """Author a mesh at the scene path and return a RenderablePrimView.

        The path determines its parent. Supply a material from the owning App and use
        local transforms relative to that parent. Keep the App open while using the
        view.
        """
        prim = self.define_prim(path, scene.PrimType.MESH)
        mesh_handle = self._app._register_mesh_resource(
            mesh_data,
            display_name=Path(path).name or "Mesh",
            uri=uri or f"scene://mesh{path}",
        )
        mesh_component = prim.get_mesh_component()
        if mesh_component is None:
            mesh_component = prim.add_mesh_component()
        # Keep the render prim on the fast path by caching the shared mesh
        # directly. The resource handle remains the editor/resource identity,
        # but renderer registration no longer depends on traversing /.Resources.
        mesh_component.mesh_data = mesh_data
        mesh_component.resource_handle = mesh_handle
        if color is not None:
            prim.set_display_color_alpha(color)
        return self.add_renderable(prim, material, transform_source)

    def _obj_view(self, job, root) -> ObjImportView:
        info, children = job.obj_parts()
        views = [
            RenderablePrimView(self._app, prim, prim.get_render_component())
            for prim in children
        ]
        return ObjImportView(root, views, info)

    def add_obj_async(
        self, path: str, obj_path, *, transform_source=None, double_sided=False,
        priority: TaskPriority = TaskPriority.NORMAL,
    ) -> AssetJob[ObjImportView]:
        """Add an OBJ with the same subset views and metadata as add_obj()."""
        from ..asset import AssetJob

        native = _ke.asset._add_obj(
            self._app, path, obj_path, transform_source, double_sided, priority
        )
        return AssetJob(native, self._obj_view)

    def add_fbx_character(
        self, path: str, fbx_path, *, bind_fbx_path=None,
        clip_index: int = -1, fps: float = -1.0, scale: float | None = None,
    ) -> SkinVisual:
        """Add an FBX character with its first pose applied."""
        return self._app.assets.load_character(
            path, fbx_path, bind_fbx_path=bind_fbx_path, clip_index=clip_index,
            fps=fps, scale=scale,
        )

    def add_fbx_character_async(
        self, path: str, fbx_path, *, bind_fbx_path=None,
        clip_index: int = -1, fps: float = -1.0, scale: float | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
    ) -> AssetJob[SkinVisual]:
        """Add a skinned character and deliver its controller on the App thread."""
        return self._app.assets.load_character_async(
            path, fbx_path, bind_fbx_path=bind_fbx_path, clip_index=clip_index,
            fps=fps, scale=scale, priority=priority,
        )

    def add_obj(
        self,
        path: str,
        obj_path,
        *,
        transform_source=None,
        double_sided=False,
    ) -> ObjImportView:
        """Load an OBJ/MTL file and add material-subset mesh prims.

        Multi-material OBJ files become one Xform root with one renderable child
        per material subset. Single-material OBJ files still use the same code
        path, which keeps resource registration and material creation
        consistent.
        """
        if (
            self._app.graphics_backend_type is not None
            and self._app.scene_backend_type == scene.BackendType.NATIVE
        ):
            native = _ke.asset._add_obj(
                self._app, path, obj_path, transform_source, double_sided, None
            )
            return self._obj_view(native, native.result())

        # Other renderers create their own texture sources and materials.
        obj_path = Path(obj_path)
        info = _ke.asset.load_obj_with_materials(str(obj_path.absolute()))
        root = self.define_prim(path, scene.PrimType.XFORM)

        subsets = list(info.subsets)
        if not subsets:
            subsets = [
                SimpleNamespace(
                    name=obj_path.stem,
                    material_index=int(info.primary_material_index),
                    mesh_data=info.mesh_data,
                )
            ]

        views = []
        used_child_names = set()
        for index, subset in enumerate(subsets):
            material = self._app._create_obj_subset_material(info, subset)
            base_child_name = _safe_scene_segment(
                subset.name if subset.name != "default" else f"subset_{index}",
                f"subset_{index}",
            )
            child_name = base_child_name
            suffix = 1
            while child_name in used_child_names:
                child_name = f"{base_child_name}_{suffix}"
                suffix += 1
            used_child_names.add(child_name)
            child_path = f"{path.rstrip('/')}/{child_name}"
            view = self.add_mesh(
                child_path,
                subset.mesh_data,
                material,
                color=self._app._obj_subset_display_color(info, subset),
                transform_source=transform_source,
                uri=f"{obj_path}#{subset.name or index}",
            )
            if double_sided:
                view.set_double_sided(True)
            if self._app._obj_subset_has_alpha_texture(info, subset):
                view.set_alpha_mode(render_api.AlphaMode.MASK)
            elif self._app._obj_subset_alpha(info, subset) < 1.0:
                view.set_alpha_mode(render_api.AlphaMode.BLEND)
            views.append(view)

        return ObjImportView(root, views, info)

    def add_ground(
        self,
        path: str = "/ground",
        scale: float = 20.0,
        material=None,
    ):
        """Add a checkerboard ground plane."""
        if material is None:
            material = self._app.create_standard_materials().ground
        return self.add_mesh(
            path,
            _ke.geometry.create_plane_data(float(scale), self._app.up_axis),
            material,
        )

    def log_lines(
        self,
        path: str,
        material,
        starts,
        ends,
        colors=None,
        radius: float = 0.005,
        segments: int = 8,
    ):
        """Record debug segments from paired world-space start and end positions."""
        component = scene.DebugDraw.log_component_lines(
            self._app,
            unwrap_native(material),
            path,
            starts,
            ends,
            colors,
            float(radius),
            int(segments),
        )
        if component is None or component.owner is None:
            raise RuntimeError(f"failed to register debug line prim: {path}")
        return DebugPrimitiveView(self._app, component.owner, component)

    def log_arrows(
        self,
        path: str,
        material,
        starts,
        ends,
        colors=None,
        radius: float = 0.02,
        segments: int = 12,
    ):
        """Record debug arrows between world-space endpoints using the supplied appearance settings."""
        component = scene.DebugDraw.log_component_arrows(
            self._app,
            unwrap_native(material),
            path,
            starts,
            ends,
            colors,
            float(radius),
            int(segments),
        )
        if component is None or component.owner is None:
            raise RuntimeError(f"failed to register debug arrow prim: {path}")
        return DebugPrimitiveView(self._app, component.owner, component)

    def remove_prim(self, path_or_prim):
        """Remove a prim and its descendants. Discard their references on success.

        Return ``True`` on removal and ``False`` for a missing path, the scene root
        or a pending import. Linked USD prims and skeletons still bound to meshes
        outside the subtree raise ``ValueError``.
        """
        return self._app.remove_prim(path_or_prim)


class App(_NativeApp):
    """Base class for Python KangEngine apps.

    This mirrors the C++ App lifecycle:

    - `setup()` runs once before the loop starts.
    - `pre_update()` handles per-frame input before simulation updates.
    - `fixed_update(dt)` runs zero or more times in `update_and_draw()`.
    - `pre_render()` runs before scene rendering each frame.
    - `render()` runs inside the render frame; ImGui requires Native rendering.
    - `post_render()` runs after UI rendering and before capture/presentation.

    `start()` repeats `update_and_draw()`. External simulation loops use
    `process_events()` and `draw_frame()`; drawing runs the render hooks without
    invoking `pre_update()` or `fixed_update()`.

    The C++ implementation still handles the default camera controls:
    WASD/mouse navigation, H to hide UI, Escape to close, framebuffer updates,
    and the built-in scene/performance panels.

    Fixed-step simulations may opt into Enter play/pause and Space
    pause/single-step controls with `set_simulation_hotkeys_enabled(True)`.
    """

    def __init__(self):
        super().__init__()
        self._owner_thread = threading.get_ident()
        self._automation = None
        self._physics_inspector = None
        self._mcp_scenario_targets = {}
        self._mcp_server = None
        self._mcp_connection_file = None
        self._closing = False
        self._previous_key_states = {}
        self.width = 1920
        self.height = 1080
        self.hide_ui = False
        self.timing_config = None
        self.run_config = None
        self._video_capture = VideoCaptureController()
        # Lazily populated after the native graphics device/context exists.
        # Pure compute/headless apps can leave this as None.
        self.shaders = None
        self.standard_materials = None
        self.materials = []
        self.textures = []
        self.up_axis = _ke.UpAxis.Y
        self.graphics_backend_type = None
        self.scene_backend_type = scene.BackendType.NATIVE
        self.headless = False
        self.render_backend = "native"
        self._web_viewer_config = None
        self._web_viewer_started = False
        self._scene_stream = None
        self._web_session = None
        self.scene = SceneContext(self)
        self.input = input_api.Input(self)
        self.debug_overlay = DebugOverlay(self)
        self.world_text = WorldText(self)
        self.screen_text = ScreenText(self)
        self.debug = DebugContext(self)
        self.resources = self.get_scene_resource_manager()
        self._resource_handles_by_object_id = {}
        self._resource_counter = 0
        self._textures_by_uri = {}
        self._ui_textures_by_uri = {}
        self._scene_hook_resource_handles = {}
        self._render_hook_resource_usage = {}
        self.playback_controller = PlaybackController(self)

    @property
    def physics_inspector(self) -> PhysicsInspector:
        """Viewport inspector; connect a source after initialize(). Display defaults to off."""
        if self.closed:
            raise RuntimeError("App has been closed")
        if self._physics_inspector is None:
            from ..visual.physics_inspector import PhysicsInspector

            PhysicsInspector(self)
        return self._physics_inspector

    def load_scene(self, path: str | Path) -> None:
        """Open .kscene or .usd/.usda/.usdc (USD builds) between frames.

        Look up prims again after loading.
        """
        super().load_scene(os.fspath(path))

    def save_scene(self, path: str | Path) -> None:
        """Save .kscene YAML or export ASCII (.usda) or binary (.usd, .usdc) USD."""
        super().save_scene(os.fspath(path))

    def bake_motion(
        self,
        path: str,
        motion: SkeletonMotion,
        *,
        surface: SkinnedSurface | None = None,
        config: SkeletalVisualConfig | None = None,
        duration: float | None = None,
        loop: bool = False,
    ) -> None:
        """Bake a motion into the Native scene timeline at 60 fps.

        Args:
            path: Rig root. Place the rig by transforming this prim.
            motion: Local joint rotations and root translations.
            surface: Skinned meshes under the root, in rig space. Omit to
                create a new rig with visible bones and joints.
            config: Marker style for a rig without a surface.
            duration: Seconds to bake. Defaults to the last source key.
            loop: Repeat the clip when baking beyond its duration.
        """
        parts = []
        if surface is None:
            if config is None:
                config = _ke.animation.SkeletalVisualConfig()
        else:
            if config is not None:
                raise ValueError("config only applies to skeleton markers")
            tree = surface.skeleton_tree
            if (
                tree.node_names() != motion.node_names()
                or tree.parent_indices() != motion.parent_indices()
            ):
                raise ValueError("Motion and surface must share the joint hierarchy")
            parts = [view.component for view in surface.views]

        if duration is None:
            duration = motion.duration()
        self._bake_motion(path, motion, parts, config, duration, loop)

    @property
    def scene_frame(self) -> int:
        return super().scene_frame

    @property
    def scene_end_frame(self) -> int:
        """Last frame of the scene timeline, or zero for a static scene."""
        return super().scene_end_frame

    def set_scene_frame(self, frame: int) -> None:
        """Sample the scene at 60 fps, from zero through scene_end_frame."""
        super().set_scene_frame(frame)

    def _on_scene_replaced(self, up_axis) -> None:
        # File -> Open and load_scene() both replace scene-local handles.
        self.up_axis = up_axis
        self._resource_handles_by_object_id.clear()
        # Native file textures belong to the App. Rebind a cached texture
        # to the new scene only when that scene first requests it.
        if self.graphics_backend_type is None:
            self._textures_by_uri.clear()
        self._scene_hook_resource_handles.clear()
        self._render_hook_resource_usage.clear()
        self.standard_materials = None

    def get_native_scene(self):
        """Return the native SceneBackend escape hatch.

        Public Python code should prefer self.scene for authored scene workflows.
        Use this only when a C++ or pybind API explicitly requires SceneBackend.
        """
        return super().get_scene()

    def get_scene(self):
        """Return the Python-friendly SceneContext facade.

        This mirrors the ``app.scene`` property. Use get_native_scene() or
        scene.native only when a C++ or pybind API explicitly requires the
        native SceneBackend.
        """
        return self.scene

    def get_renderer(self):
        """Return the renderer facade exposed through ``ke.render``."""
        return super().get_renderer()

    def create_scene_hook_pipeline(
        self, desc, *, shader_uris=None, shader_languages=None
    ):
        """Create a custom scene pipeline and mirror its authored definition.

        The returned backend pipeline remains caller-owned. Shader sources and
        the pipeline definition are copied into ``/.Resources`` for editor
        inspection; compiled backend objects are not scene resources.
        """
        pipeline = self.get_renderer().create_scene_hook_pipeline(desc)
        uris = list(shader_uris or ())
        languages = list(shader_languages or ())
        shader_handles = []
        for index, stage in enumerate(desc.shader.stages):
            source = scene.ShaderSourceResource()
            source.stage = stage.stage
            source.language = (
                languages[index]
                if index < len(languages)
                else scene.ShaderLanguage.GLSL
            )
            source.source = stage.source
            source.entry_point = stage.entry_point
            stage_name = str(stage.stage).rsplit(".", 1)[-1].lower()
            uri = uris[index] if index < len(uris) else ""
            shader_handles.append(
                self.resources.register_shader_source(
                    f"{desc.shader.name or desc.label}_{stage_name}", source, uri
                )
            )

        authored = scene.PipelineResource()
        authored.type = scene.PipelineType.GRAPHICS
        authored.shader_sources = shader_handles
        authored.state_summary = (
            f"topology={desc.topology}, cull={desc.cull_mode}, "
            f"blend={desc.blend}, depth_test={desc.depth_test}, "
            f"depth_write={desc.depth_write}"
        )
        pipeline_handle = self.resources.register_pipeline(
            desc.label, authored, f"python://pipeline/{desc.label}"
        )
        self._scene_hook_resource_handles[id(pipeline)] = (
            tuple(shader_handles),
            pipeline_handle,
        )
        return pipeline

    def add_render_hook(self, phase, callback, *, pipeline=None):
        """Register a custom draw callback and optionally track its pipeline."""
        pipeline_record = None
        if pipeline is not None:
            pipeline_record = self._scene_hook_resource_handles.get(id(pipeline))
            if pipeline_record is None:
                raise ValueError(
                    "pipeline was not created by App.create_scene_hook_pipeline()"
                )

        handle = self.get_renderer().add_render_hook(phase, callback)
        if pipeline_record is not None:
            _, pipeline_handle = pipeline_record
            usage_path = f"render-hook://{handle}"
            self.resources.add_external_usage(pipeline_handle, usage_path)
            self._render_hook_resource_usage[handle] = (
                pipeline_handle,
                usage_path,
            )
        return handle

    def remove_render_hook(self, handle):
        """Remove a custom scene draw callback."""
        removed = self.get_renderer().remove_render_hook(handle)
        if removed:
            usage = self._render_hook_resource_usage.pop(handle, None)
            if usage is not None:
                pipeline_handle, usage_path = usage
                self.resources.remove_external_usage(pipeline_handle, usage_path)
        return removed

    def add_playback_target(self, target):
        """Link a motion editor or panel to shared play/pause controls.

        Space controls registered targets and the simulation clock. Legacy
        simulation Enter/Space shortcuts are bypassed while targets are registered.
        The first target adopts the App's current paused/running state.
        """
        self.playback_controller.add_target(target)

    @cached_property
    def assets(self) -> AssetManager:
        """Submit scene imports that advance automatically before pre_render."""
        from ..asset import AssetManager

        return AssetManager(self)

    def package_asset_path(self, *parts: str) -> str:
        """Build a path relative to the package's asset directory without checking existence."""
        return str(Path(_ke.__file__).resolve().parent / "assets" / Path(*parts))

    def create_standard_shaders(self, *, force: bool = False):
        """Compatibility alias for the built-in material bundle.

        Standard render paths no longer expose backend Shader objects. New code
        should call :meth:`create_standard_materials` directly.
        """
        self.shaders = self.create_standard_materials(force=force)
        return self.shaders

    def create_standard_materials(self, *, force: bool = False):
        """Create or return the cached standard material bundle.

        The bundle contains shared defaults for common scene and visualization
        work. Use create_phong_material() or create_pbr_material() when an
        object needs independently mutable surface parameters.
        """
        if self.standard_materials is not None and not force:
            return self.standard_materials

        self.standard_materials = SimpleNamespace(
            common=self.create_color_material(),
            common_texture=self.create_color_material(
                style=material_api.ColorStyle.TEXTURED
            ),
            ground=self.create_color_material(
                style=material_api.ColorStyle.CHECKERBOARD
            ),
            debug_checker=self.create_color_material(
                style=material_api.ColorStyle.DEBUG_CHECKER
            ),
            debug=self.create_color_material(),
            skinned=self.create_color_material(),
            skinned_texture=self.create_color_material(
                style=material_api.ColorStyle.TEXTURED
            ),
            skinned_debug=self.create_color_material(),
            skinned_debug_checker=self.create_color_material(
                style=material_api.ColorStyle.DEBUG_CHECKER
            ),
            phong=self.create_phong_material(),
            pbr=self.create_pbr_material(),
            skinned_phong=self.create_phong_material(),
            skinned_pbr=self.create_pbr_material(),
        )
        return self.standard_materials

    #################################################################

    ############# Helpers ###########################################
    def _remember_resource_handle(self, obj, handle):
        if obj is not None:
            # C++ resource entries for materials/textures/shaders are
            # intentionally non-owning. Holding the Python object here keeps
            # those objects alive and prevents stale id() reuse from returning
            # an unrelated handle.
            self._resource_handles_by_object_id[id(obj)] = (obj, handle)
            native = unwrap_native(obj)
            if native is not obj:
                self._resource_handles_by_object_id[id(native)] = (native, handle)
        return handle

    def _existing_resource_handle(self, obj):
        if obj is None:
            return None
        for candidate in (obj, unwrap_native(obj)):
            record = self._resource_handles_by_object_id.get(id(candidate))
            if record is None:
                continue
            recorded_obj, handle = record
            if recorded_obj is candidate:
                return handle
        return None

    def _next_resource_name(self, obj, prefix: str):
        self._resource_counter += 1
        return f"{prefix}_{type(obj).__name__}_{self._resource_counter}"

    def _register_material_resource(self, material):
        if isinstance(material, material_api.Material):
            material._bind_resources(self.resources)
        existing = self._existing_resource_handle(material)
        if existing is not None:
            return existing
        # Loaded resources already have scene-local handles before Python sees them.
        native = unwrap_native(material)
        handle = self.resources._material_handle(native)
        if handle != scene.InvalidResourceHandle:
            return self._remember_resource_handle(material, handle)

        name = self._next_resource_name(material, "Material")
        handle = self.resources.register_material(
            name,
            native,
            f"python://resource/Material/{name}",
        )
        return self._remember_resource_handle(material, handle)

    def _register_texture_resource(self, texture, display_name=None, uri=None):
        if isinstance(texture, render_api.TextureSource):
            if texture._resources is not self.resources:
                raise ValueError("Texture source belongs to a different App")
            return self._remember_resource_handle(texture, texture.resource_handle)
        existing = self._existing_resource_handle(texture)
        if existing is not None:
            return existing
        native = unwrap_native(texture)
        handle = self.resources._texture_handle(native)
        if handle != scene.InvalidResourceHandle:
            return self._remember_resource_handle(texture, handle)

        name = (
            str(display_name)
            if display_name
            else self._next_resource_name(texture, "Texture")
        )
        handle = self.resources.register_texture(
            name,
            native,
            str(uri) if uri is not None else f"python://resource/Texture/{name}",
        )
        return self._remember_resource_handle(texture, handle)

    def _register_mesh_resource(self, mesh_data, display_name=None, uri=None):
        existing = self._existing_resource_handle(mesh_data)
        if existing is not None:
            return existing
        name = (
            str(display_name)
            if display_name
            else self._next_resource_name(mesh_data, "Mesh")
        )
        handle = self.resources.register_mesh(
            name,
            mesh_data,
            str(uri) if uri is not None else f"python://resource/Mesh/{name}",
        )
        return self._remember_resource_handle(mesh_data, handle)

    def _remember_material(self, material):
        """Keep Python-created native materials alive for renderer users."""
        self.materials.append(material)
        self._register_material_resource(material)
        return material

    def create_color_material(
        self, *, style=material_api.ColorStyle.UNTEXTURED
    ) -> material_api.ColorMaterial:
        """Create and retain a color material."""
        return self._remember_material(material_api.ColorMaterial(style))

    create_vertex_color_material = create_color_material

    def _remember_textures(self, *textures):
        """Keep Python-created native textures alive while materials use them."""
        for texture in textures:
            if texture is not None and texture not in self.textures:
                self.textures.append(texture)
                self._register_texture_resource(texture)

    def _cached_texture(self, key):
        texture = self._textures_by_uri.get(key)
        if texture is not None and self._existing_resource_handle(texture) is None:
            handle = _ke.tasks._register_texture_file(self, texture, *key)
            self._remember_resource_handle(texture, handle)
        return texture

    def load_texture(
        self, path, *, flip: bool = True, srgb: bool = False
    ) -> render_api.Texture | render_api.TextureSource:
        """Load and retain a texture, with optional sRGB decoding for color maps.

        Normal, roughness, metallic and other data maps use ``srgb=False``.
        Cache identity includes image orientation and color space.
        External renderers retain a file source instead of a native GPU texture.
        """
        if not self.is_initialized:
            raise RuntimeError("Initialize App before loading textures")
        texture_path = str(_texture_path_candidate(path).resolve())
        key = (texture_path, bool(flip), bool(srgb))
        cached = self._cached_texture(key)
        if cached is not None:
            return cached

        texture, handle = self._create_texture_file(texture_path, srgb, flip)
        texture = self._remember_scene_texture(texture, handle, texture_path, srgb, flip)
        self._textures_by_uri[key] = texture
        return texture

    def load_texture_async(
        self, path, *, flip: bool = True, srgb: bool = False,
        priority: TaskPriority = TaskPriority.NORMAL,
    ) -> AssetJob[render_api.Texture]:
        """Decode on a worker and upload within the native App's frame budget."""
        from ..asset import AssetJob

        file = str(_texture_path_candidate(path).resolve())
        job = _ke.asset._load_texture_async(self, file, flip, srgb, priority)
        return AssetJob(job, read=job.texture_result)

    def load_ui_texture(self, path, *, flip: bool = True) -> render_api.Texture:
        """Load and retain an ImGui texture; requires a window graphics device."""
        if self.render_backend == "native":
            return self.load_texture(path, flip=flip)
        if not self.is_initialized:
            raise RuntimeError("Initialize App before loading UI textures")
        device = self.get_graphics_device()
        if device is None:
            raise RuntimeError("UI textures require a window graphics device")

        texture_path = str(_texture_path_candidate(path).resolve())
        key = (texture_path, bool(flip))
        texture = self._ui_textures_by_uri.get(key)
        if texture is not None:
            return texture

        texture = device.create_texture(texture_path, flip)
        self._remember_textures(texture)
        self._ui_textures_by_uri[key] = texture
        return texture

    def create_texture(
        self, pixels, *, srgb: bool = False, flip: bool = True
    ) -> render_api.Texture | render_api.TextureSource:
        """Create a texture from contiguous uint8 [height, width, 3 or 4] pixels.

        Copies the input as an immutable source. Later edits to the input do not
        change the texture; create a new texture to replace it. ``flip`` and
        ``srgb`` have the same meaning as in :meth:`load_texture`.
        """
        texture, handle = self._create_texture_image(pixels, srgb, flip)
        return self._remember_scene_texture(texture, handle, None, srgb, flip)

    def _remember_scene_texture(self, texture, handle, path, srgb, flip):
        if texture is None:
            texture = render_api.TextureSource(
                path, bool(srgb), bool(flip), handle, self.resources
            )
        self.textures.append(texture)
        self._remember_resource_handle(texture, handle)
        return texture

    def create_phong_material(
        self,
        preset=None,
        *,
        ambient=None,
        diffuse=None,
        specular=None,
        shininess=None,
        diffuse_map=None,
        specular_map=None,
        alpha_map=None,
        normal_map=None,
    ) -> material_api.PhongMaterial:
        """Create and retain a Phong material instance.

        Each call returns a distinct material, so two meshes can share the same
        shader while carrying different colors/textures and batching keys.
        """
        material = material_api.PhongMaterial()
        if preset is not None:
            material.load_from_preset(preset)
        if ambient is not None:
            material.ambient = ambient
        if diffuse is not None:
            material.diffuse = diffuse
        if specular is not None:
            material.specular = specular
        if shininess is not None:
            material.shininess = float(shininess)
        if diffuse_map is not None:
            material.diffuse_map = diffuse_map
        if specular_map is not None:
            material.specular_map = specular_map
        if alpha_map is not None:
            material.alpha_map = alpha_map
        if normal_map is not None:
            material.normal_map = normal_map
        self._remember_textures(diffuse_map, specular_map, alpha_map, normal_map)
        return self._remember_material(material)

    def create_pbr_material(
        self,
        preset=None,
        *,
        base_color=None,
        metallic=None,
        roughness=None,
        emissive_color=None,
        emissive_strength=None,
        base_color_texture=None,
        normal_texture=None,
        metallic_roughness_texture=None,
        metallic_texture=None,
        roughness_texture=None,
        ao_texture=None,
        orm_texture=None,
        emissive_texture=None,
        opacity_texture=None,
    ) -> material_api.PBRMaterial:
        """Create and retain a PBR material instance.

        Material identity is intentionally per instance: sharing one material
        shares its parameters, while separate materials can use the same shader
        with different factors/textures.
        """
        material = material_api.PBRMaterial()
        if preset is not None:
            material.load_from_preset(preset)
        if base_color is not None:
            material.base_color = base_color
        if metallic is not None:
            material.metallic = float(metallic)
        if roughness is not None:
            material.roughness = float(roughness)
        if emissive_color is not None:
            material.emissive_color = emissive_color
        if emissive_strength is not None:
            material.emissive_strength = float(emissive_strength)
        if base_color_texture is not None:
            material.base_color_texture = base_color_texture
        if normal_texture is not None:
            material.normal_texture = normal_texture
        if metallic_roughness_texture is not None:
            material.metallic_roughness_texture = metallic_roughness_texture
        if metallic_texture is not None:
            material.metallic_texture = metallic_texture
        if roughness_texture is not None:
            material.roughness_texture = roughness_texture
        if ao_texture is not None:
            material.ao_texture = ao_texture
        if orm_texture is not None:
            material.orm_texture = orm_texture
        if emissive_texture is not None:
            material.emissive_texture = emissive_texture
        if opacity_texture is not None:
            material.opacity_texture = opacity_texture
        self._remember_textures(
            base_color_texture,
            normal_texture,
            metallic_roughness_texture,
            metallic_texture,
            roughness_texture,
            ao_texture,
            orm_texture,
            emissive_texture,
            opacity_texture,
        )
        return self._remember_material(material)

    def _obj_material_info(self, info, material_index):
        if material_index is None or int(material_index) < 0:
            return None
        materials = list(info.materials)
        index = int(material_index)
        return materials[index] if index < len(materials) else None

    def _obj_subset_alpha(self, info, subset):
        material = self._obj_material_info(info, subset.material_index)
        if material is None:
            return 1.0
        return float(material.diffuse_color[3])

    def _obj_subset_has_alpha_texture(self, info, subset):
        material = self._obj_material_info(info, subset.material_index)
        return bool(material is not None and material.has_alpha_texture)

    def _obj_subset_display_color(self, info, subset):
        material = self._obj_material_info(info, subset.material_index)
        alpha = 1.0 if material is None else float(material.diffuse_color[3])
        return _ke.Vec4(1.0, 1.0, 1.0, alpha)

    def _create_obj_subset_material(self, info, subset):
        material_info = self._obj_material_info(info, subset.material_index)
        if material_info is None:
            return self.create_phong_material(
                diffuse=_ke.Vec3(1.0, 1.0, 1.0),
                specular=_ke.Vec3(0.05, 0.05, 0.05),
                shininess=16.0,
            )

        diffuse_map = None
        specular_map = None
        alpha_map = None
        normal_map = None
        if material_info.has_diffuse_texture:
            diffuse_path = _texture_path_candidate(material_info.diffuse_texture_path)
            if diffuse_path.exists():
                diffuse_map = self.load_texture(diffuse_path, flip=True)
        if material_info.has_specular_texture:
            specular_path = _texture_path_candidate(material_info.specular_texture_path)
            if specular_path.exists():
                specular_map = self.load_texture(specular_path, flip=True)
        if material_info.has_alpha_texture:
            alpha_path = _texture_path_candidate(material_info.alpha_texture_path)
            if alpha_path.exists():
                alpha_map = self.load_texture(alpha_path, flip=True)
        if material_info.has_normal_texture:
            normal_path = _texture_path_candidate(material_info.normal_texture_path)
            if normal_path.exists():
                normal_map = self.load_texture(normal_path, flip=True)

        return self.create_phong_material(
            ambient=_ke.Vec3(
                float(material_info.ambient_color[0]),
                float(material_info.ambient_color[1]),
                float(material_info.ambient_color[2]),
            ),
            diffuse=_ke.Vec3(
                float(material_info.diffuse_color[0]),
                float(material_info.diffuse_color[1]),
                float(material_info.diffuse_color[2]),
            ),
            specular=_ke.Vec3(
                float(material_info.specular_color[0]),
                float(material_info.specular_color[1]),
                float(material_info.specular_color[2]),
            ),
            shininess=float(material_info.shininess),
            diffuse_map=diffuse_map,
            specular_map=specular_map,
            alpha_map=alpha_map,
            normal_map=normal_map,
        )

    def _add_renderable(self, material, prim, transform_source=None):
        """Low-level renderer handle path used by internal bridges."""
        if transform_source is None:
            transform_source = render_api.TransformSource.SCENE_GRAPH
        return super().add_renderable(unwrap_native(material), prim, transform_source)

    def _add_skinned_renderable(
        self,
        material,
        prim,
        skinned_mesh_data,
        transform_source=None,
    ):
        """Low-level skinned renderer handle path used by internal bridges."""
        if transform_source is None:
            transform_source = render_api.TransformSource.SCENE_GRAPH
        return super().add_skinned_renderable(
            unwrap_native(material),
            prim,
            skinned_mesh_data,
            transform_source,
        )

    def add_ground(
        self,
        path: str = "/ground",
        scale: float = 20.0,
        material=None,
    ):
        """Create a ground plane for rendering and return its scene view.

        Add a physics ground separately for collisions.
        """
        return self.scene.add_ground(path, scale, material)

    def add_mesh(
        self,
        path: str,
        mesh_data,
        material=None,
        color=None,
        *,
        uri=None,
    ):
        """Create a mesh at the scene path and return its RenderablePrimView.

        Pass a material explicitly.
        """
        if material is None:
            raise ValueError("add_mesh requires a material")
        return self.scene.add_mesh(path, mesh_data, material, color=color, uri=uri)

    def add_obj(self, path: str, obj_path, **kwargs) -> ObjImportView:
        """Import the OBJ file at the scene path and return an ObjImportView containing the root and material subsets."""
        return self.scene.add_obj(path, obj_path, **kwargs)

    def add_obj_async(self, path: str, obj_path, **kwargs) -> AssetJob[ObjImportView]:
        """Submit the same OBJ options as add_obj() and deliver an ObjImportView."""
        return self.scene.add_obj_async(path, obj_path, **kwargs)

    def add_skinned_mesh(
        self,
        prim,
        material,
        skinned_mesh_data,
        transform_source=None,
    ):
        """Register a skinned mesh prim and return a RenderablePrimView.

        The bind mesh is registered as the shared resource identity. Runtime
        skinning and deformable vertex updates remain per-renderable state.
        """
        if transform_source is None:
            transform_source = render_api.TransformSource.SCENE_GRAPH
        self._ensure_prim_mesh_resource(prim)
        self._register_material_resource(material)
        self._add_skinned_renderable(
            material,
            prim,
            skinned_mesh_data,
            transform_source,
        )
        component = prim.get_render_component()
        if component is None:
            raise RuntimeError(
                f"failed to register skinned renderable prim: {prim.get_path()}"
            )
        return RenderablePrimView(self, prim, component)

    def _ensure_prim_mesh_resource(self, prim):
        """Attach resource identity to a prim's bind/source mesh."""
        mesh_component = prim.get_mesh_component()
        if mesh_component is None or mesh_component.mesh_data is None:
            raise ValueError("add_skinned_mesh requires mesh data on the prim")
        if mesh_component.resource_handle == scene.InvalidResourceHandle:
            prim_path = prim.get_path()
            mesh_component.resource_handle = self._register_mesh_resource(
                mesh_component.mesh_data,
                display_name=Path(prim_path).name or "Mesh",
                uri=f"scene://mesh{prim_path}",
            )
        return mesh_component.resource_handle

    def as_vec3(self, value):
        """Convert three ordered XYZ components to an engine Vec3."""
        if isinstance(value, _ke.Vec3):
            return value
        if hasattr(value, "tolist"):
            value = value.tolist()
        if len(value) != 3:
            raise ValueError("vec3 value expected 3 elements")
        return _ke.Vec3(float(value[0]), float(value[1]), float(value[2]))

    def resize_headless(self, *, width: int, height: int) -> None:
        """Resize a windowless App between frames on its creating thread.

        Camera aspect follows the new pixel dimensions. Pending captures keep
        their original size. Native WebGPU supports this with headless=True.
        """
        super().resize_headless(width, height)

    def set_camera_view(self, position, target):
        """Aim the camera from a world-space position toward a world-space target.

        Choose distinct XYZ points. Return the updated camera.
        """
        camera = self.get_camera()
        camera.set_camera_pos(self.as_vec3(position))
        camera.set_target_pos(self.as_vec3(target))
        return camera

    def set_render_hz(self, hz: float):
        return super().set_render_hz(float(hz))

    def configure_timing(self, config):
        """Apply a SimulationTimingConfig to this application loop."""
        from ..sim.timing import SimulationTimingConfig

        if not isinstance(config, SimulationTimingConfig):
            raise TypeError("config must be a SimulationTimingConfig")
        self.set_render_hz(config.render_hz)
        self.set_fixed_update_hz(config.fixed_update_hz)
        self.set_max_catch_up_steps(config.max_catch_up_steps)
        self.set_max_frame_delta(config.max_frame_delta)
        self.timing_config = config
        return config

    def configure_run(self, config):
        """Apply the rendering policy used by App-owned services."""
        from ..sim.run_mode import SimulationRunConfig

        if not isinstance(config, SimulationRunConfig):
            raise TypeError("config must be a SimulationRunConfig")
        self.run_config = config
        self._video_capture.configure(run_mode=config.mode)
        return config

    def set_video_recording_dir(self, output_dir):
        """Choose the output directory for subsequent recordings."""
        self._video_capture.configure(
            run_mode=self._recording_run_mode(), output_dir=output_dir
        )
        return self

    def set_video_recording_fps(self, fps: float):
        """Set the recording rate in frames per second independently of the physics timestep."""
        self._video_capture.configure(run_mode=self._recording_run_mode(), fps=fps)
        return self

    def set_video_recording_resolution(
        self, width: int | None, height: int | None = None
    ):
        """Set the recording resolution cap, or pass None for native size."""
        self._video_capture.set_max_resolution(width, height)
        return self

    def start_video_recording(self, output_path=None, fps: float | None = None):
        """Start framebuffer recording using the configured run mode."""
        self._video_capture.configure(run_mode=self._recording_run_mode())
        return self._video_capture.start(self, output_path, fps)

    def stop_video_recording(self):
        """Stop framebuffer recording and finalize the output file."""
        return self._video_capture.stop(self)

    def toggle_video_recording(self):
        """Toggle framebuffer recording, matching the Shift+T shortcut."""
        if not self._video_capture.is_recording:
            self._video_capture.configure(run_mode=self._recording_run_mode())
        return self._video_capture.toggle(self)

    def is_video_recording(self) -> bool:
        """Return whether the recorder is accepting frames."""
        return self._video_capture.is_recording

    def get_video_recording_path(self):
        """Return the current or last recording path, or ``None`` before the first recording."""
        return self._video_capture.output_path

    def register_mcp_scenario_target(
        self, name: str, target: McpScenarioTarget
    ) -> None:
        """Register an optional MCP extension for scenario playback and capture.

        Args:
            name: Unique nonempty name used by MCP scenario tools.
            target: An implementation of
                ``kangengine.app.mcp.scenario.McpScenarioTarget``.
                Register before running frames; registration does not start MCP.
        """
        self._check_owner_thread()
        if self.closed:
            raise RuntimeError("App is closed")
        if not isinstance(name, str) or not name or name in self._mcp_scenario_targets:
            raise ValueError("MCP scenario target name must be nonempty and unique")
        self._mcp_scenario_targets[name] = target

    @property
    def automation(self):
        """Common observation service; create it on the App thread before sharing."""
        if self._automation is None:
            self._check_owner_thread()
            if self.closed:
                raise RuntimeError("App is closed")
            from .automation import AutomationService

            self._automation = AutomationService(self)
            self._request_automation_frame()
        return self._automation

    def capture_frame(
        self, *, output_path: str | Path | None = None
    ) -> Future[CaptureResult]:
        """Request the next scene frame as a future of CaptureResult.

        Args:
            output_path: Optional PNG beneath ``tmp/captures``. Relative paths
                are relative to that directory; existing files are rejected.

        Returns:
            A future containing PNG bytes and native frame identity. Wait from
            a worker thread or after rendering a frame, never in a render hook.
        """
        return self.automation.submit("viewport_capture", output_path=output_path)

    def enable_mcp(self, *, port: int = 8765, token: str | None = None):
        """Start the optional loopback observation server on this App.

        Connection credentials are saved per session in the user's MCP runtime
        or cache directory, with owner-only POSIX permissions. Enable it also by
        ``KANGENGINE_MCP=1`` when calling :meth:`start`.
        """
        self._check_owner_thread()
        if self.closed:
            raise RuntimeError("App is closed")
        if self._mcp_server is not None:
            return self._mcp_server
        from ..adapters.mcp import McpServer
        from ..adapters.mcp._connection import write_connection

        service = self.automation
        server = McpServer(service, port=port, token=token)
        server.start()
        try:
            connection_file = write_connection(
                url=server.url,
                token=server.token,
                app_session_id=service.app_session_id,
            )
        except Exception:
            server.close()
            raise
        self._mcp_server = server
        self._mcp_connection_file = connection_file
        print(f"KangEngine MCP: {server.url} (credentials: {connection_file})")
        return server

    def _check_owner_thread(self):
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("App operations must run on the creating thread")

    def _on_frame_started_internal(self):
        """Internal native-loop callback; application subclasses should not override it."""
        if self._scene_stream is not None:
            self._scene_stream.controls.before_frame(self)
        if self._automation is not None:
            self._automation.on_frame_started()

    def _on_frame_rendered_internal(self):
        """Internal native-loop callback; application subclasses should not override it."""
        if self._automation is not None:
            self._automation.on_frame_rendered()
        self._video_capture.on_frame_rendered(self)

    def _recording_run_mode(self):
        if self.run_config is not None:
            return self.run_config.mode
        return "offscreen_fast" if self.headless else "paced"

    #################################################################

    def setup(self):
        pass

    def pre_update(self):
        pass

    def fixed_update(self, fixed_dt):
        pass

    def pre_render(self):
        pass

    def render(self):
        pass

    def post_render(self):
        pass

    def cleanup(self):
        """Override this hook to release resources when the main loop exits.

        The default hook does nothing. Release visualizers before their simulation worlds.
        """
        pass

    def start(self):
        self._check_owner_thread()
        try:
            if os.environ.get("KANGENGINE_MCP") == "1":
                self.enable_mcp(
                    port=int(os.environ.get("KANGENGINE_MCP_PORT", "8765")),
                    token=os.environ.get("KANGENGINE_MCP_TOKEN"),
                )
            if self._web_viewer_config is not None:
                if self.closed or self._web_viewer_started:
                    raise RuntimeError(
                        "App.start requires an open App and can only be called once"
                    )
                from .remote_ui import run

                self._web_viewer_started = True
                return run(self, *self._web_viewer_config)
            return super().start()
        finally:
            self.close()

    def process_events(self):
        self._check_owner_thread()
        if self.closed:
            raise RuntimeError("App is closed")
        if self._web_viewer_config is not None and not self._web_viewer_started:
            from .remote_ui import RemoteUISession

            self._web_session = RemoteUISession(self, *self._web_viewer_config)
            self._web_viewer_started = True
        if self._web_session is not None:
            self._web_session.before_frame()
        return super().process_events()

    def enable_scene_controls(self, *, reset: Callable[[], None] | None = None) -> None:
        """Allow one browser ImGui session to control this scene viewer.

        Pause/resume and single-step use the App simulation clock. Externally
        stepped loops must honor its paused state and consume step requests.
        Controls are read-only until a browser takes the control lease.

        Args:
            reset: Optional no-argument callback on the App thread. It resets
                application-owned state. Stop pauses before calling it.
        """
        self._check_owner_thread()
        if self._scene_stream is None:
            raise RuntimeError("Scene controls require viewer='scene'")
        self._scene_stream.controls.enable(reset)

    def draw_frame(self):
        result = super().draw_frame()
        if self._web_session is not None and not self.should_close():
            self._web_session.after_frame()
        return result

    def render_camera_batch(
        self, camera_paths: Sequence[str], *, out: NDArray[np.uint8] | torch.Tensor | None = None,
        depth: NDArray[np.float32] | torch.Tensor | None = None,
        normals: NDArray[np.float32] | torch.Tensor | None = None,
        segmentation: NDArray[np.int32] | torch.Tensor | None = None,
        env_ids: Sequence[int] | None = None, shadows: bool = True, tiled: bool = False,
        optical_poses: NDArray[np.float32] | None = None,
        msaa: bool = True, postprocess: bool = True,
    ) -> None:
        """Capture color and/or visible surfaces on the App thread between frames.

        Supply at least one output. Use either writable C-contiguous NumPy arrays
        or contiguous CUDA tensors on the rendering GPU throughout the batch.
        Outputs must share the [views, height, width] prefix, use top-down rows
        and occupy disjoint storage.
        Surface outputs require ``view_surfaces`` and use zero for background.
        NumPy writes complete on return. CUDA writes require ``view_cuda`` and
        are ordered on the current Torch stream. Wait on that stream before
        using the result on another stream. Use outside CUDA graph capture.
        The call preserves the viewport and simulation clock.

        Args:
            camera_paths: Active perspective camera paths in output order.
            optical_poses: Optional contiguous CPU float32 array [views, 7] of
                world positions XYZ and unit quaternions XYZW. Local axes are
                +X right, +Y down and +Z forward. Overrides poses for this call
                only. Repeat a path to share its lens across multiple mounts.
            out: Reusable uint8 color output with top-down rows.
                Use [views, height, width, 3] for RGB or [views, height, width, 4]
                for straight-alpha RGBA on a transparent background. RGBA
                requires the ``multi_view_rgba`` capability.
            depth: Float32 [views, height, width] positive optical-axis depth
                in scene units (meters for a meter-scale scene).
            normals: Float32 [views, height, width, 3] world-space unit face normals.
            segmentation: Int32 [views, height, width] render instance IDs.
            env_ids: One environment ID per camera. Include matching and shared
                objects in both color and shadows. None renders the full scene.
                Requires the ``view_environments`` capability.
            shadows: Follow the renderer's shadow settings by default. False
                skips the shadow pass for all views in this call and requires
                the ``view_shadows`` capability.
            msaa: Use 4× multisampling for color. False uses one sample.
            postprocess: Apply viewer color processing. False writes clamped
                linear RGB8 without exposure, tone mapping, gamma or bloom.
                Straight-alpha RGBA requires postprocessing.
            tiled: Share geometry draws across views on renderers with ``view_tiles``.
                Shapes and order stay the same. Group sizes depend on resolution,
                outputs and shadows. Tile placement can slightly change depth,
                normals, edge coverage and shadow filtering.
        """
        self._render_views(camera_paths, out, env_ids, shadows, depth, normals, segmentation,
                           tiled, optical_poses, msaa, postprocess)

    def close(self):
        """Finalize App services and release graphics resources on the owner thread.

        This is idempotent and is called by ``start`` even after a callback
        raises. Manually stepped apps must call it in a ``finally`` block.
        App-owned native views must not be used after this call.
        """
        self._check_owner_thread()
        if self.closed or self._closing:
            return
        if self.in_frame:
            raise RuntimeError(
                "Cannot close App during a frame; use request_close instead"
            )
        self._closing = True
        try:
            if self._scene_stream is not None:
                self._scene_stream.close()
                self._scene_stream = None
            if self._web_session is not None:
                self._web_session.close()
                self._web_session = None
            if self._automation is not None:
                self._automation.close()
            if self._mcp_server is not None:
                self._mcp_server.close()
                self._mcp_server = None
            if self._mcp_connection_file is not None:
                from ..adapters.mcp._connection import remove_connection

                remove_connection(
                    self._mcp_connection_file,
                    app_session_id=self._automation.app_session_id,
                )
                self._mcp_connection_file = None
        finally:
            try:
                self.cleanup()
            finally:
                try:
                    try:
                        if self._physics_inspector is not None:
                            self._physics_inspector.release()
                    finally:
                        self._video_capture.close(self)
                finally:
                    self.standard_materials = None
                    self.shaders = None
                    self.materials = []
                    self.textures = []
                    self._resource_handles_by_object_id.clear()
                    self._textures_by_uri.clear()
                    self._ui_textures_by_uri.clear()
                    self._scene_hook_resource_handles.clear()
                    self._render_hook_resource_usage.clear()
                    self._mcp_scenario_targets.clear()
                    super().close()

    def initialize(
        self,
        width=1920,
        height=1080,
        hide_ui=False,
        up_axis=None,
        graphics_backend_type=None,
        scene_backend_type=None,
        headless=False,
        *,
        renderer=None,
        viewer="local",
        web_host="0.0.0.0",
        web_port=8080,
        web_root=None,
        # TODO: Remove the legacy render_backend keyword.
        render_backend=None,
    ):
        """Initialize the selected renderer and viewer.

        Native uses WebGPU on macOS when built with WebGPU support and OpenGL
        otherwise. Set ``graphics_backend_type`` to select a backend explicitly.

        ``viewer="web"`` uses Native WebGPU without a window and serves the
        scene and panels when ``start()`` or ``process_events()`` runs.
        External loops use ``process_events()`` then ``draw_frame()`` and wait
        while no browser is connected. Keyboard control starts off.
        ``web_host`` and ``web_port`` set the listening address (default: ``*:8080``).
        OVRTX web viewing is not supported yet.

        ``viewer="scene"`` sends PBR scene data, CPU instances, skin palettes,
        and CPU mesh deformation to the WASM viewer without server rendering.
        Browser ImGui panels inspect the scene; ``enable_scene_controls()``
        enables selection, visibility, Inspector edits, and simulation commands
        for one viewer.
        Server-side image capture is unavailable.
        GPU producer buffers require an explicit synchronized CPU snapshot.
        ``web_root`` points to the built web files (source default: build/web/viewer).
        ``web_port=None`` keeps snapshots without starting a server, for
        ``ke.render.export_scene_clip()``. This needs no built web files.

        Native WebGPU with ``headless=True`` renders without GLFW or a window
        surface. Set ``hide_ui=False`` to capture panels with ``request_ui_image``.
        Headless OpenGL still uses a hidden window and requires a desktop session.

        ovrtx supports skinning, CPU deformation, CPU/CUDA instances, picking,
        and built-in Color/Phong/PBR materials with unlit and alpha masking.
        Standard checker ground uses a filtered texture; Phong ground and grid
        emission are unsupported. Lit PBR BLEND uses USD opacity; unlit/color
        fading and DebugChecker are unsupported.
        Its window requires CUDA–OpenGL interop on the same GPU.
        Use ``headless=True, hide_ui=True`` for CPU image output
        without a window. CUDA instance inputs also require ``cuda-bindings``.
        Unsupported scene features raise when submitted.
        """
        if render_backend is not None:
            if renderer is not None and renderer != render_backend:
                raise ValueError(
                    "renderer and render_backend select different renderers"
                )
            renderer = render_backend
        if renderer is None:
            renderer = "native"
        if renderer not in ("native", "ovrtx"):
            raise ValueError("renderer must be 'native' or 'ovrtx'")
        if viewer not in ("local", "web", "scene"):
            raise ValueError("viewer must be 'local', 'web', or 'scene'")
        if viewer == "scene":
            if renderer != "native" or graphics_backend_type is not None:
                raise ValueError(
                    "viewer='scene' uses the browser renderer; omit renderer and graphics_backend_type"
                )
            headless = True
            hide_ui = True
        if viewer == "web":
            if renderer != "native":
                raise ValueError("viewer='web' currently requires renderer='native'")
            if graphics_backend_type not in (None, render_api.BackendType.WEBGPU):
                raise ValueError("viewer='web' requires WebGPU; omit graphics_backend_type")
            if hide_ui:
                raise ValueError("viewer='web' includes panels; omit hide_ui=True")
            graphics_backend_type = render_api.BackendType.WEBGPU
            headless = True
        if renderer != "native" and graphics_backend_type is not None:
            raise ValueError(
                "ovrtx manages its graphics device; omit graphics_backend_type"
            )
        self.initial_width = width
        self.initial_height = height
        self.hide_ui = hide_ui
        self.headless = headless
        self.render_backend = renderer
        self._web_viewer_config = (web_host, web_port) if viewer == "web" else None

        self.up_axis = _ke.UpAxis.Y if up_axis is None else up_axis
        if scene_backend_type is None:
            scene_backend_type = scene.BackendType.NATIVE
        self.graphics_backend_type = graphics_backend_type
        self.scene_backend_type = scene_backend_type

        if viewer == "scene":
            from ..render._scene_stream import SceneStreamAdapter

            def create_scene_stream(width, height):
                self._scene_stream = SceneStreamAdapter(
                    self, web_host, web_port, web_root
                )
                return self._scene_stream

            result = self._initialize_scene_renderer(
                width,
                height,
                self.up_axis,
                scene_backend_type,
                create_scene_stream,
                hide_ui=True,
                headless=True,
                scene_output=True,
            )
        elif renderer == "native":
            if self.graphics_backend_type is None:
                self.graphics_backend_type = self._default_graphics_backend()
            result = super().initialize(
                self.initial_width,
                self.initial_height,
                self.hide_ui,
                self.up_axis,
                self.graphics_backend_type,
                self.scene_backend_type,
                self.headless,
            )
        else:
            from ..render._ovrtx_scene import OvrtxAppAdapter

            self.graphics_backend_type = None
            result = self._initialize_scene_renderer(
                self.initial_width,
                self.initial_height,
                self.up_axis,
                self.scene_backend_type,
                OvrtxAppAdapter,
                hide_ui=self.hide_ui,
                headless=self.headless,
                gpu_output=not (self.headless and self.hide_ui),
            )
        # Native initialize() recreates the SceneBackend. Keep the resource
        # registry mirrored into the live scene used by ScenePanel/rendering.
        self.resources.bind_scene(self.get_native_scene())
        if self.run_config is None:
            from ..sim.run_mode import SimulationRunConfig, SimulationRunMode

            mode = (
                SimulationRunMode.OFFSCREEN_FAST
                if self.headless and viewer == "local"
                else SimulationRunMode.PACED
            )
            self.configure_run(SimulationRunConfig(mode=mode))
        return result

    def set_camera_input_callback(
        self, callback: Callable[[str, float, float], bool] | None
    ) -> None:
        """Override individual native viewport actions before camera movement.

        Args:
            callback: Receives (action, x, y). Return True to consume the action
                or False to keep its default behavior. For "orbit" and "look",
                x and y are logical pixel deltas. For "move" they are right and
                up displacements in world units. For "zoom", y is the wheel
                step count and x is zero. Pass None to remove the callback.
        """
        self._set_camera_input_callback(callback)

    def is_key_down(self, key):
        """Return whether the key is currently held, including frames after the initial press."""
        return self.is_key_pressed(key)

    def was_key_pressed(self, key):
        """Detect an up-to-down transition since the previous edge query for this key.

        Poll once per frame. This query and ``was_key_released`` share the
        previous state, so only the first query can detect a transition.
        """
        down = self.is_key_pressed(key)
        was_down = self._previous_key_states.get(key, False)
        self._previous_key_states[key] = down
        return down and not was_down

    def was_key_released(self, key):
        """Detect a down-to-up transition since the previous edge query for this key.

        Press and release queries share history.
        """
        down = self.is_key_pressed(key)
        was_down = self._previous_key_states.get(key, False)
        self._previous_key_states[key] = down
        return not down and was_down

    def should_close_shortcut_pressed(self):
        """Return whether Escape is held.

        The caller decides when to close the application.
        """
        return self.is_key_pressed(keys.ESCAPE)
