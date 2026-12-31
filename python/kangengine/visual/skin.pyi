"""Integrated FBX skinned-character visualization."""

from __future__ import annotations

import numpy.typing as npt

from .. import UpAxis, Vec4
from ..animation import SkeletonMotion, SkeletonState, SkeletonTree
from ..app import App
from ..material import Material

class SkinVisual:
    """FBX skinning with an imported clip or an external compatible skeleton.

    With skeleton_tree, fbx_path supplies only the skin. Bone names must match;
    this does not retarget different proportions or joint axes. Apply external
    poses with apply_state/apply_pose; motion/apply_time require an imported clip.
    Do not combine skeleton_tree with bind_fbx_path, clip_index or fps.
    """

    @staticmethod
    def from_fbx(
        app: App,
        material: Material,
        fbx_path: str,
        bind_fbx_path: str | None = None,
        path: str = "/fbx_character",
        clip_index: int = -1,
        fps: float = -1.0,
        scale: float | None = None,
        use_materials: bool = True,
        *,
        skeleton_tree: SkeletonTree | None = None,
        up_axis: UpAxis | None = UpAxis.Y,
    ) -> SkinVisual: ...

    def apply_time(self, time: float, loop: bool = True) -> SkeletonState:
        """Sample the bound motion at a time in seconds and return the state applied to the skin.

        Looping wraps playback.
        """
    def apply_state(self, state: SkeletonState) -> SkeletonState:
        """Update the skin from a SkeletonState and return the applied state.

        Use apply_pose for raw rotations.
        """
    def apply_pose(
        self,
        root_translation: npt.ArrayLike,
        local_rotations_wxyz: npt.ArrayLike,
    ) -> SkeletonState:
        """Pose the skin using root translation and local joint rotations in WXYZ order.

        Return the resulting skeleton state.
        """
    def set_visible(self, visible: bool) -> None:
        """Show or hide the skinned meshes while retaining their current pose."""
    def set_pickable(self, pickable: bool) -> None: ...
    def set_color(self, color: Vec4 | npt.ArrayLike) -> None:
        """Set the RGBA tint of the skin's render meshes."""
    def set_casts_shadow(self, enabled: bool = True) -> None:
        """Include or exclude the skinned meshes from shadow casting."""
    def remove(self) -> bool: ...
    def motion(self) -> SkeletonMotion:
        """Return the motion associated with this visual for playback and sampling."""
    def num_meshes(self) -> int:
        """Return the number of render meshes controlled by this skin."""
