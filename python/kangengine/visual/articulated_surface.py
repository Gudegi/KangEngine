"""Kinematics-owned rigid-link surfaces."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy.typing as npt
import numpy as np

from .._core import _ke
from ..utils import CoordinateSystem

if TYPE_CHECKING:
    from ..animation import SkeletonState, SkeletonTree
    from ..app import App, RenderablePrimView
    from ..material import Material
    from ..scene import Prim


def _mesh_asset_path(
    asset_path: Path,
    scale: float,
    order: Literal["DFS", "BFS"],
    target_coordinate_system: CoordinateSystem,
) -> str:
    stem = re.sub(r"[^A-Za-z0-9_]+", "_", asset_path.name).strip("_") or "robot"
    key = f"{asset_path}|{float(scale):.9g}|{order}|{target_coordinate_system.value}".encode()
    digest = hashlib.sha1(key).hexdigest()[:10]
    return f"/.Resources/Meshes/ArticulatedSurfaces/{stem}_{digest}"


def _copy_skeleton_tree(tree: Any) -> Any:
    translations = np.empty((tree.num_joints(), 3), dtype=np.float32)
    rotations = np.empty((tree.num_joints(), 4), dtype=np.float32)
    for index in range(tree.num_joints()):
        translation = tree.local_translation(index)
        rotation = tree.local_rotation(index)
        translations[index] = (translation.x, translation.y, translation.z)
        rotations[index] = (rotation.w, rotation.x, rotation.y, rotation.z)
    return _ke.animation.SkeletonTree(
        tree.node_names(), tree.parent_indices(), translations, rotations
    )


def _alpha_from_color(color: npt.ArrayLike) -> float | None:
    if hasattr(color, "w"):
        return float(color.w)
    values = np.asarray(color, dtype=np.float32).reshape(-1)
    return float(values[3]) if len(values) >= 4 else None


class ArticulatedSurfaceAsset:
    """Reusable articulation skeleton and rigid-link mesh asset."""

    def __init__(self, native: Any, mesh_asset_path: str):
        self._native = native
        self._mesh_asset_path = mesh_asset_path
        self._defined_apps: set[int] = set()
        self._skeleton_tree = None

    @classmethod
    def from_mjcf(
        cls,
        mjcf_path: str | Path,
        *,
        scale: float = 1.0,
        order: Literal["DFS", "BFS"] = "DFS",
        target_coordinate_system: CoordinateSystem = CoordinateSystem.Z_UP_X_FORWARD,
    ) -> ArticulatedSurfaceAsset:
        """Load a reusable kinematic surface asset from MJCF."""
        asset, _ = cls._load_mjcf(mjcf_path, scale, order, target_coordinate_system)
        return asset

    @classmethod
    def _load_mjcf(cls, mjcf_path, scale, order, target_coordinate_system):
        """Keep the parsed description available for a matching coordinate layout."""
        path = Path(mjcf_path).expanduser().resolve()
        data = _ke.asset.MJCFLoader.load(
            mjcf_path=str(path),
            order=order,
            target_coordinate_system=target_coordinate_system.value,
        )
        return cls._from_data(data, path, scale, order, target_coordinate_system), data

    @classmethod
    def _from_data(cls, data, path, scale, order, target_coordinate_system):
        native = _ke.animation.ArticulationVisualAsset.from_data(
            data=data, scale=float(scale), asset_path=str(path)
        )
        mesh_path = _mesh_asset_path(path, scale, order, target_coordinate_system)
        return cls(native, mesh_path)

    @classmethod
    def from_urdf(
        cls,
        urdf_path: str | Path,
        *,
        scale: float = 1.0,
        order: Literal["DFS", "BFS"] = "DFS",
        target_coordinate_system: CoordinateSystem = CoordinateSystem.Z_UP_X_FORWARD,
    ) -> ArticulatedSurfaceAsset:
        """Load a reusable kinematic surface asset from URDF."""
        path = Path(urdf_path).expanduser().resolve()
        native = _ke.animation.ArticulationVisualAsset.from_urdf(
            str(path), float(scale), order, target_coordinate_system.value
        )
        return cls(
            native, _mesh_asset_path(path, scale, order, target_coordinate_system)
        )

    @property
    def num_bodies(self) -> int:
        return self._native.num_bodies()

    def create(
        self,
        app: App,
        path: str,
        *,
        material: Material,
        color: npt.ArrayLike | None = None,
    ) -> ArticulatedSurface:
        """Create an independently posed surface instance."""
        scene = app.scene.native
        app_key = id(app)
        if app_key not in self._defined_apps:
            self._native.define_mesh_assets(scene, self._mesh_asset_path, True)
            self._defined_apps.add(app_key)
        native = self._native.instantiate(
            scene, path.rstrip("/"), self._mesh_asset_path, True
        )
        views = [
            app.scene.add_renderable(prim, material) for prim in native.render_prims()
        ]
        surface = ArticulatedSurface(
            app, path.rstrip("/"), self, native, views, material
        )
        if color is not None:
            surface.set_color(color)
        return surface


class ArticulatedSurface:
    """Application-owned FK surface composed of rigid link meshes."""

    def __init__(
        self,
        app: App,
        path: str,
        asset: ArticulatedSurfaceAsset,
        native: Any,
        views: list[RenderablePrimView],
        material: Material,
    ):
        self._app = app
        self._path = path
        self._asset = asset
        self._native = native
        self._views = views
        self._material = material
        if asset._skeleton_tree is None:
            asset._skeleton_tree = _copy_skeleton_tree(native.skeleton())
        self._skeleton_tree = asset._skeleton_tree
        self._removed = False
        self._opaque_alpha_modes = [_ke.AlphaMode.OPAQUE] * len(views)

    @classmethod
    def create_from_mjcf(
        cls,
        app: App,
        path: str,
        mjcf_path: str | Path,
        *,
        material: Material,
        color: npt.ArrayLike | None = None,
        scale: float = 1.0,
        order: Literal["DFS", "BFS"] = "DFS",
        target_coordinate_system: CoordinateSystem = CoordinateSystem.Z_UP_X_FORWARD,
    ) -> ArticulatedSurface:
        """Load an MJCF asset and create its first kinematic instance."""
        asset = ArticulatedSurfaceAsset.from_mjcf(
            mjcf_path,
            scale=scale,
            order=order,
            target_coordinate_system=target_coordinate_system,
        )
        return asset.create(app, path, material=material, color=color)

    @classmethod
    def create_from_urdf(
        cls,
        app: App,
        path: str,
        urdf_path: str | Path,
        *,
        material: Material,
        color: npt.ArrayLike | None = None,
        scale: float = 1.0,
        order: Literal["DFS", "BFS"] = "DFS",
        target_coordinate_system: CoordinateSystem = CoordinateSystem.Z_UP_X_FORWARD,
    ) -> ArticulatedSurface:
        """Load a URDF asset and create its first kinematic instance."""
        asset = ArticulatedSurfaceAsset.from_urdf(
            urdf_path,
            scale=scale,
            order=order,
            target_coordinate_system=target_coordinate_system,
        )
        return asset.create(app, path, material=material, color=color)

    def _require_alive(self) -> None:
        if self._removed:
            raise RuntimeError("ArticulatedSurface has been removed from the scene")

    @property
    def asset(self) -> ArticulatedSurfaceAsset:
        return self._asset

    @property
    def skeleton_tree(self) -> SkeletonTree:
        self._require_alive()
        return self._skeleton_tree

    @property
    def prims(self) -> tuple[Prim, ...]:
        self._require_alive()
        return tuple(view.prim for view in self._views)

    @property
    def views(self) -> tuple[RenderablePrimView, ...]:
        self._require_alive()
        return tuple(self._views)

    def create_instance(
        self,
        path: str,
        *,
        material: Material | None = None,
        color: npt.ArrayLike | None = None,
    ) -> ArticulatedSurface:
        """Create a visual-only instance initialized from the current pose."""
        self._require_alive()
        instance = self._asset.create(
            self._app,
            path,
            material=self._material if material is None else material,
            color=color,
        )
        instance.apply_state(self._native.state())
        if color is None:
            for source, target in zip(self._views, instance._views):
                source_color = source.get_base_color()
                target.set_base_color(source_color)
                if source_color.w < 1.0:
                    target.set_alpha_mode(_ke.AlphaMode.BLEND)
        return instance

    def apply_state(self, state: SkeletonState) -> ArticulatedSurface:
        """Apply a SkeletonState to the rigid links."""
        self._require_alive()
        if not hasattr(state, "num_joints"):
            raise TypeError("state must be a SkeletonState")
        if state.num_joints() != self.skeleton_tree.num_joints():
            raise ValueError("state skeleton does not match the articulated surface")
        self._native.set_root_translation(state.root_translation())
        for index in range(state.num_joints()):
            self._native.set_joint_quat_wxyz(index, state.get_joint_quat(index))
        self._native.apply_pose()
        return self

    def apply_pose(
        self,
        root_translation: npt.ArrayLike,
        local_rotations_wxyz: npt.ArrayLike,
    ) -> ArticulatedSurface:
        """Apply a raw root translation and WXYZ local joint rotations."""
        state = _ke.animation.SkeletonState.from_rotation_and_root_translation(
            self.skeleton_tree,
            local_rotations_wxyz,
            root_translation,
            True,
        )
        return self.apply_state(state)

    def set_color(self, color: npt.ArrayLike) -> ArticulatedSurface:
        """Change the surface base color and return the surface.

        Use an RGBA value to supply opacity.
        """
        self._require_alive()
        for view in self._views:
            view.set_base_color(color)
        alpha = _alpha_from_color(color)
        if alpha is not None and alpha < 1.0:
            self.set_alpha(alpha)
        return self

    def set_alpha_mode(self, mode: Any, cutoff: float = 0.5) -> ArticulatedSurface:
        """Choose opaque, masked or blended rendering.

        The cutoff controls rejection of pixels in mask mode. Return this surface.
        """
        self._require_alive()
        for index, view in enumerate(self._views):
            view.set_alpha_mode(mode, cutoff)
            if mode != _ke.AlphaMode.BLEND:
                self._opaque_alpha_modes[index] = mode
        return self

    def set_alpha(self, alpha: float) -> ArticulatedSurface:
        """Set opacity without changing RGB and return this surface.

        Opacity below 1 enables blending. At 1 the previous non-blend mode is restored.
        Values outside the inclusive range 0 to 1 raise ValueError.
        """
        self._require_alive()
        alpha = float(alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        for index, view in enumerate(self._views):
            color = view.get_base_color()
            view.set_base_color((color.x, color.y, color.z, alpha))
            mode = (
                _ke.AlphaMode.BLEND if alpha < 1.0 else self._opaque_alpha_modes[index]
            )
            view.set_alpha_mode(mode)
        return self

    def set_visible(self, visible: bool) -> ArticulatedSurface:
        """Set render visibility for all parts of the surface and return it.

        Source mesh data is preserved.
        """
        self._require_alive()
        for view in self._views:
            view.set_visible(visible)
        return self

    def set_casts_shadow(self, enabled: bool = True) -> ArticulatedSurface:
        """Toggle shadow casting for the surface and return it for further changes."""
        self._require_alive()
        for view in self._views:
            view.set_casts_shadow(enabled)
        return self

    def set_pickable(self, pickable: bool) -> ArticulatedSurface:
        """Control whether viewport picking can select this surface.

        Return the surface for chaining.
        """
        self._require_alive()
        self._native.set_pickable(bool(pickable))
        return self

    def remove(self) -> bool:
        """Remove the instance while preserving its shared asset resources."""
        if self._removed:
            return False
        removed = bool(self._app.remove_prim(self._path))
        self._removed = True
        return removed


__all__ = ["ArticulatedSurface", "ArticulatedSurfaceAsset"]
