"""Interactive angle-retarget configuration editor."""

from __future__ import annotations

from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass, replace
from enum import Enum, auto
from pathlib import Path
import re

import numpy as np
import torch

import kangengine as ke
from kangengine import animation, asset, imgui, scene, visual
from kangengine.animation.retarget.angle_processor import _load_skeleton
from kangengine.animation.retarget.io import load_retarget_dataset_motion
from kangengine.exports import save_motion_bvh
from kangengine.utils.batched_rotations import (
    quat_wxyz_conjugate,
    quat_wxyz_from_angle_axis,
    quat_wxyz_multiply,
)

from .. import ui
from .clip_loading import LoadedClip, default_scale
from .preview_stage import PreviewStage, joint_bounds
from .retarget_commands import Calibration
from .retarget_joints import auto_map_joints
from .retarget_pose import pose_rotations, same_rotation
from .motion_units import MotionUnits, bind_height
from .retarget_editor_common import (
    JOINT_RADIUS,
    PREVIEW_FRAMES,
    PREVIEW_OFFSET,
    SOURCE_BONE,
    SOURCE_JOINT,
    TARGET_BONE,
    TARGET_COLOR_INDEX,
    TARGET_JOINT,
    TARGET_SURFACE_ALPHA,
    RetargetFileDialogs,
    RetargetMotionPreview,
    RetargetReview,
    RetargetSourceLoader,
    RetargetSourcePanel,
    RetargetSourceSettings,
    RetargetViewMode,
    config_output_path,
    confirm_clear,
    coordinates,
    PairBrowser,
    floor_delta,
    frame_subjects,
    quick_scale,
    retarget_assets_directory,
    retarget_button as _button,
    show_status,
    validate_same_skeleton,
    viewport_controls,
)


def _mapped_joints(mapping, source_name, target_name):
    result = {
        source: target for source, target in mapping.items()
        if source != source_name and target != target_name
    }
    if target_name is not None:
        result[source_name] = target_name
    return result


class EditMode(Enum):
    INSPECT = auto()
    FACING = auto()
    SCALE = auto()
    RETARGET_POSE = auto()
    MAPPING = auto()


def _motion_output_path(path: Path) -> Path:
    return path if path.suffix.lower() == ".bvh" else path.with_suffix(".bvh")


def _quat_tuple(rotation) -> tuple[float, float, float, float]:
    return (rotation.w, rotation.x, rotation.y, rotation.z)


def _vec3_tuple(value) -> tuple[float, float, float]:
    return (value.x, value.y, value.z)


def _safe_name(name: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return value or "joint"


def _slice_motion(
    motion: animation.SkeletonMotion, frame_count: int
) -> animation.SkeletonMotion:
    count = min(frame_count, motion.num_frames())
    return motion._slice(
        0, count, motion_name=f"{motion.motion_name()} ({count} frames)"
    )


class EditableSkeleton:
    """Keep the imported bind tree separate from the editable retarget pose."""

    def __init__(
        self,
        editor: RetargetEditor,
        label: str,
        tree: animation.SkeletonTree,
        asset_path: Path,
        bind_root: tuple[float, float, float],
        x_offset: float,
        color: tuple[float, float, float, float],
        joint_color: tuple[float, float, float, float],
        initial_local_rotations: np.ndarray | None = None,
        *,
        meshes=None,
        import_scale=None,
    ) -> None:
        self.app = app = editor.app
        self.label = label
        self.tree = tree
        self.names = tree.node_names()
        # Both pose layers are keyed by joint name. A collision would shift
        # subsequent edits onto the wrong joints when saving the pose.
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"Rig {label} has duplicate joint names")
        self.bind_root = bind_root
        self.color = np.asarray(color, dtype=np.float32)
        self.joint_color = np.asarray(joint_color, dtype=np.float32)
        self.asset_path = asset_path
        self.import_scale = default_scale(asset_path) if import_scale is None else import_scale
        self.root_path = f"{editor.stage.path}/Calibration/{label}"
        if app.scene.native.get_prim_at_path(self.root_path) is not None:
            self.root_path += "_1"
        self.root_prim = scene.Prim.define_manipulation_group(
            app.scene.native, self.root_path
        )
        self.anchor_x = x_offset
        self.root_prim.set_local_translation(ke.Vec3(x_offset, 0.0, 0.0))
        self.joint_prims = []
        self.joint_paths: dict[str, int] = {}
        self.handles = []
        self.skin: visual.SkinnedSurface | None = None
        self.surface: visual.ArticulatedSurface | None = None
        self.bvh_overlay: visual.SkeletalVisual | None = None
        sphere = scene.Prim.create_sphere_data(JOINT_RADIUS, 12, 8)
        self.bind_local_wxyz = {
            name: _quat_tuple(tree.local_rotation(idx)) for idx, name in enumerate(self.names)
        }
        if label == "A":
            self.units = MotionUnits(bind_height(tree, ke.UpAxis.Y, list(self.bind_local_wxyz.values())))

        for joint, name in enumerate(self.names):
            parent = tree.parent_index(joint)
            parent_path = (
                self.root_path if parent < 0 else self.joint_prims[parent].get_path()
            )
            path = f"{parent_path}/j{joint:03d}_{_safe_name(name)}"
            prim = scene.Prim.define_manipulation_group(app.scene.native, path)
            translation = bind_root if joint == 0 else tree.local_translation(joint)
            prim.set_local_translation(translation)
            rotation = (
                self.bind_local_wxyz[name]
                if initial_local_rotations is None else initial_local_rotations[joint]
            )
            prim.set_local_quat_wxyz(ke.Quat(*rotation))
            handle = app.scene.add_mesh(f"{path}/handle", sphere, app.control_material())
            handle.set_base_color(joint_color)
            handle.set_casts_shadow(False)
            self.joint_prims.append(prim)
            self.joint_paths[path] = joint
            self.handles.append(handle)

        if asset_path.suffix.lower() == ".fbx":
            try:
                if meshes:
                    self.skin = visual.SkinnedSurface._from_fbx_meshes(
                        app, f"{self.root_path}/skin", tree, meshes, material=editor.materials.common,
                        color=(*color[:3], 0.18), use_imported_materials=False,
                    )
                    self.skin.set_alpha(0.18)
                    for prim in self.skin.prims:
                        prim.set_pickable(False)
                    self.sync_skin()
            except Exception as error:
                self.skin = None
                app.remove_prim(f"{self.root_path}/skin")
                editor.status = f"Skeleton loaded; skinned mesh unavailable: {error}"
        elif asset_path.suffix.lower() == ".xml":
            try:
                self.surface = visual.ArticulatedSurface.create_from_mjcf(
                    app=app,
                    path=f"{self.root_path}/surface",
                    mjcf_path=asset_path,
                    material=editor.materials.common,
                    color=(*color[:3], 0.18),
                    scale=default_scale(asset_path),
                    order="DFS",
                    target_coordinate_system=ke.utils.CoordinateSystem.Y_UP_Z_FORWARD,
                )
                self.surface.set_pickable(False)
            except Exception as error:
                editor.status = f"Skeleton loaded; MJCF surface unavailable: {error}"
        elif asset_path.suffix.lower() == ".bvh":
            try:
                config = visual.SkeletalVisualConfig(
                    bone_color=ke.Vec4(*color),
                    joint_color=ke.Vec4(*joint_color),
                    bone_radius=0.008,
                    joint_radius=0.0,
                    segments=8,
                    visible=True,
                    show_joints=False,
                )
                config._display_scale = app.preview_units_per_meter
                state = self._world_position_state()
                self.bvh_overlay = visual.SkeletalVisual.define(
                    app=app,
                    material=editor.materials.common,
                    path=f"{self.root_path}/bvh_overlay",
                    state=state,
                    config=config,
                )
                app.set_renderable_casts_shadow(self.bvh_overlay.bone_handle())
                self.bvh_overlay.set_pickable(False)
            except Exception as error:
                editor.status = f"Skeleton loaded; BVH surface unavailable: {error}"

    def remove(self):
        self.clear_debug()
        for child in (self.skin, self.surface, self.bvh_overlay):
            if child is not None:
                child.remove()
        self.app.remove_prim(self.root_path)

    def joint_from_prim(self, prim) -> int | None:
        if prim is None:
            return None
        target = prim.resolve_manipulation_target()
        if target is None:
            return None
        return self.joint_paths.get(target.get_path())

    def local_rotations(self) -> np.ndarray:
        rotations = np.empty((self.tree.num_joints(), 4), dtype=np.float32)
        for joint, prim in enumerate(self.joint_prims):
            rotations[joint] = _quat_tuple(prim.get_local_quat())
        return rotations

    def sync_skin(self) -> None:
        if self.skin is not None:
            self.skin.apply_pose(self.bind_root, self.local_rotations())
        if self.surface is not None:
            state = animation.SkeletonState.from_rotation_and_root_translation(
                self.tree, self.local_rotations(), self.bind_root, True
            )
            self.surface.apply_state(state)
        if self.bvh_overlay is not None:
            self.bvh_overlay.apply_state(self._world_position_state())

    def world_points(self):
        return np.asarray(
            [_vec3_tuple(prim.get_world_translation()) for prim in self.joint_prims],
            dtype=np.float32,
        )

    def _world_position_state(self) -> animation.SkeletonState:
        positions = self.world_points() / self.app.preview_units_per_meter
        parents = self.tree.parent_indices()
        translations = positions.copy()
        for joint, parent in enumerate(parents):
            if parent >= 0:
                translations[joint] -= positions[parent]
        rotations = np.zeros((self.tree.num_joints(), 4), dtype=np.float32)
        rotations[:, 0] = 1.0
        world_tree = animation.SkeletonTree(
            self.tree.node_names(), parents, translations, rotations
        )
        return animation.SkeletonState.from_rotation_and_root_translation(
            world_tree,
            rotations,
            positions[0],
            True,
        )

    def set_local_rotations(
        self, rotations: dict[str, tuple[float, float, float, float]]
    ) -> None:
        for name, prim in zip(self.names, self.joint_prims):
            if name in rotations:
                prim.set_local_quat_wxyz(ke.Quat(*rotations[name]))

    def load_retarget_pose(self, bind, pose):
        if not pose:
            # A v2 pair stores absolute calibration rotations in its bind map.
            self.set_local_rotations(bind)
            return False

        # Carry local edits across a change of bind frame: P' = B' (B^-1 P).
        changed = [
            name for name, value in self.bind_local_wxyz.items()
            if name in bind and not same_rotation(value, bind[name])
        ]
        if changed:
            previous_bind = torch.tensor([bind[name] for name in changed], dtype=torch.float64)
            current_bind = torch.tensor([self.bind_local_wxyz[name] for name in changed], dtype=torch.float64)
            saved_pose = torch.tensor([pose.get(name, bind[name]) for name in changed], dtype=torch.float64)
            edits = quat_wxyz_multiply(quat_wxyz_conjugate(previous_bind), saved_pose)
            pose = pose | dict(zip(changed, quat_wxyz_multiply(current_bind, edits).tolist()))
        self.set_local_rotations(bind | pose)
        return bool(changed)

    def set_bind_root(self, value: tuple[float, float, float]) -> None:
        self.bind_root = value
        self.joint_prims[0].set_local_translation(value)

    def reset_joint(self, joint: int) -> None:
        self.joint_prims[joint].set_local_quat_wxyz(self.tree.local_rotation(joint))
        if joint == 0:
            # Facing is folded into the calibrated root rotation on export.
            self.root_prim.set_local_quat_wxyz(ke.Quat(1, 0, 0, 0))

    def reset_all(self) -> None:
        for joint in range(self.tree.num_joints()):
            self.reset_joint(joint)

    def set_visible(self, visible: bool) -> None:
        for handle in self.handles:
            handle.set_visible(visible)
        if self.skin is not None:
            self.skin.set_visible(visible)
        if self.surface is not None:
            self.surface.set_visible(visible)
        if self.bvh_overlay is not None:
            self.bvh_overlay.set_visible(visible)
        if not visible:
            self.clear_debug()

    def clear_debug(self):
        self.app.clear_debug_lines(f"{self.root_path}/bones")
        for joint in range(self.tree.num_joints()):
            self.app.clear_debug_lines(f"{self.root_path}/axis/{joint}")

    def align_floor(self, *, center=False):
        points = self.world_points() / self.app.preview_units_per_meter
        path = None
        if self.surface is not None:
            # Loading a pair or undoing a pose edit can precede the next render.
            self.sync_skin()
            path = f"{self.root_path}/surface"
        delta = floor_delta(self.app, points, path)
        # Translate only the display group. Bind height remains an explicit edit.
        t = self.root_prim.get_local_translation()
        x, z = t.x, t.z
        if center:
            # The first frame can start meters away from the target bind origin.
            x += self.anchor_x - points[0, 0]
            z += points[0, 1] if self.app.up_axis == ke.UpAxis.Z else -points[0, 2]
        self.root_prim.set_local_translation((x, t.y + delta, z))

    def sync_handle_scale(self) -> None:
        # Handles are editor affordances, not skeleton geometry. Cancel the
        # editable root's uniform scale so their world-space radius stays
        # constant while A or B is resized for calibration.
        inverse_scale = 1.0 / max(self.uniform_root_scale(), 1.0e-4)
        scale = ke.Vec3(inverse_scale, inverse_scale, inverse_scale)
        for handle in self.handles:
            handle.set_local_scale(scale)

    def sync_debug(self, show_axes: bool) -> None:
        starts = []
        ends = []
        for joint, prim in enumerate(self.joint_prims):
            parent = self.tree.parent_index(joint)
            if parent >= 0:
                starts.append(
                    _vec3_tuple(self.joint_prims[parent].get_world_translation())
                )
                ends.append(_vec3_tuple(prim.get_world_translation()))
            axis_path = f"{self.root_path}/axis/{joint}"
            if show_axes:
                self.app.log_debug_axes(
                    axis_path,
                    np.asarray(prim.compute_world_matrix(), dtype=np.float32),
                    0.09,
                    1.2,
                )
            else:
                self.app.clear_debug_lines(axis_path)
        if starts:
            colors = np.repeat(self.color[None], len(starts), axis=0)
            bone_path = f"{self.root_path}/bones"
            self.app.log_debug_lines(
                bone_path,
                np.asarray(starts, dtype=np.float32),
                np.asarray(ends, dtype=np.float32),
                colors,
                2.0,
            )
            bone_prim = self.app.scene.get_prim_at_path(bone_path)
            if bone_prim is not None:
                bone_prim.set_pickable(False)

    def uniform_root_scale(self) -> float:
        matrix = np.asarray(self.root_prim.compute_local_matrix(), dtype=np.float32)
        scales = np.linalg.norm(matrix[:3, :3], axis=0)
        return float(np.mean(scales))

    def force_uniform_root_scale(self) -> float:
        value = max(self.uniform_root_scale(), 1.0e-4)
        self.root_prim.set_local_scale(ke.Vec3(value, value, value))
        return value

    def multiply_root_scale(self, factor: float) -> float:
        value = max(self.uniform_root_scale() * factor, 1.0e-4)
        self.root_prim.set_local_scale(ke.Vec3(value, value, value))
        return value


@dataclass
class _Inputs:
    """Stage a matching pair without changing either currently displayed rig."""

    source: Path | None
    target: Path | None
    settings: RetargetSourceSettings
    target_axes: ke.utils.CoordinateSystem
    pair: animation.AngleRetargetConfig | None = None
    config_path: Path | None = None
    clip: LoadedClip | None = None
    target_tree: animation.SkeletonTree | None = None
    target_meshes: list | None = None

    def source_loader(self):
        return RetargetSourceLoader(
            self.settings.profile(self.source), ke.utils.CoordinateSystem.Y_UP_Z_FORWARD
        )


class RetargetEditor:
    def __init__(
        self,
        app,
        source_path: Path | None = None,
        target_path: Path | None = None,
        config_path: Path | None = None,
        *,
        output_path: Path | None = None,
        ascend_person: str = "second_person",
        ascend_pose_key: str = "opt_pose",
        ascend_translation_key: str = "opt_trans",
        ascend_fps: float = 30.0,
    ) -> None:
        self.app = app
        source_path_text = "" if source_path is None else str(source_path)
        self.target_path_text = "" if target_path is None else str(target_path)
        self.config_path_text = "" if config_path is None else str(config_path)
        self.motion_path_text = (
            str(output_path) if output_path else "retargeted_motion.bvh"
        )
        self.source_panel = RetargetSourcePanel(
            path_text=source_path_text,
            dialog_key="angle_source_motion",
        )
        self.target_coordinates = ke.utils.CoordinateSystem.Y_UP_Z_FORWARD
        self.output_coordinates = ke.utils.CoordinateSystem.Y_UP_Z_FORWARD
        self.ascend_person = ascend_person
        self.ascend_pose_key = ascend_pose_key
        self.ascend_translation_key = ascend_translation_key
        self.ascend_fps = ascend_fps
        self.config: animation.AngleRetargetConfig | None = None
        self._pending_config: animation.AngleRetargetConfig | None = None
        self._saved_config = None
        self.editing = None
        self._result_config = None

    def setup(self, *, background=False) -> None:
        self.stage = PreviewStage(self.app, "Angle", ke.UpAxis.Y)
        self.stage.setup_studio()
        self.materials = self.app.create_standard_materials()
        self.stage.set_camera(position=(0.0, 1.8, 6.0), target=(0.0, 1.0, 0.0))
        self.app.set_interaction_mode(ke.InteractionMode.INSPECT)
        self.edit_mode = EditMode.INSPECT
        self.source_motion: animation.SkeletonMotion | None = None
        self.source_edit: EditableSkeleton | None = None
        self.target_edit: EditableSkeleton | None = None
        self.selected_source_joint: int | None = None
        self.selected_target_joint: int | None = None
        self.selected_side: str | None = None
        self.result_motion: animation.SkeletonMotion | None = None
        self.retarget_source_motion: animation.SkeletonMotion | None = None
        self.source_preview: RetargetMotionPreview | None = None
        self.target_preview: RetargetMotionPreview | None = None
        self.sequencer = ke.MotionSequencerPanel()
        self.sequencer.set_playing(False)
        self.dialogs = RetargetFileDialogs()
        self.browser = PairBrowser()
        self.frame_requested = False
        self.review = None
        self.preview_overlay = False
        self.saved_motion = None
        self.view_mode = RetargetViewMode.EDIT_MAPPING
        self.preview_needs_rebuild = True
        self.confirm_clear_all = False
        self.scale_side = "B"
        self.pose_scope = "Both"
        self.pose_error = ""
        self.overlapped = False
        self.target_position_before_overlap: tuple[float, float] | None = None
        self.status = ""

        if self.config_path_text:
            self.open_config(self.config_path_text, background=background)
        elif background and (self.source_path_text or self.target_path_text):
            self._replace_inputs(
                source=self._path(self.source_path_text) if self.source_path_text else None,
                target=self._path(self.target_path_text) if self.target_path_text else None,
                background=True,
            )
        else:
            if self.source_path_text:
                self._load_source()
            if self.target_path_text:
                self._load_target()

    def _path(self, value: str | Path) -> Path:
        return Path(value).expanduser().resolve()

    @property
    def source_path_text(self) -> str:
        return self.source_panel.path_text

    @source_path_text.setter
    def source_path_text(self, value: str) -> None:
        self.source_panel.path_text = str(value)

    @property
    def source_settings(self) -> RetargetSourceSettings:
        assert self.source_panel.settings is not None
        return self.source_panel.settings

    @property
    def source_coordinates(self):
        return self.source_settings.coordinate_system

    @source_coordinates.setter
    def source_coordinates(self, value) -> None:
        self.source_settings.coordinate_system = ke.animation.CoordinateSystem(value)

    @property
    def source_translation_unit_scale(self) -> float:
        return self.source_settings.translation_unit_scale

    @source_translation_unit_scale.setter
    def source_translation_unit_scale(self, value: float) -> None:
        self.source_settings.translation_unit_scale = float(value)

    @property
    def source_has_armature_joint(self) -> bool:
        return self.source_settings.has_armature_joint

    @source_has_armature_joint.setter
    def source_has_armature_joint(self, value: bool) -> None:
        self.source_settings.has_armature_joint = bool(value)

    def _render_coordinate_selector(self, label: str, attribute: str) -> None:
        current = getattr(self, attribute)
        selected = coordinates(label, current)
        if selected != current:
            setattr(self, attribute, selected)
            if attribute == "output_coordinates":
                self.saved_motion = None
            self.status = (
                "Output axes apply when saving."
                if attribute == "output_coordinates"
                else "Reload the asset to apply the new axes."
            )

    def _read_source(self, inputs: _Inputs) -> LoadedClip:
        path, settings = inputs.source, inputs.settings
        if not path.is_file():
            raise FileNotFoundError(path)
        if animation.datasets.detect_dataset_type(path) is None:
            return inputs.source_loader().load(path, skin=True)

        config = inputs.pair or self.config
        coordinates = ke.utils.CoordinateSystem.Y_UP_Z_FORWARD
        if config is None or config.source_profile.reference_skeleton is None:
            raise ValueError("Open an Angle config with a reference skeleton first.")
        reference = Path(config.source_profile.reference_skeleton)
        skeleton = animation.convert_skeleton_coordinates(
            _load_skeleton(
                reference, scale=settings.translation_unit_scale,
                has_armature_joint=settings.has_armature_joint,
            ),
            source=settings.coordinate_system,
            target=coordinates,
        )
        motion = load_retarget_dataset_motion(
            path,
            skeleton,
            target_coordinate_system=coordinates,
            root_translation_offset=config.source_bind_root,
            ascend_person=self.ascend_person,
            ascend_pose_key=self.ascend_pose_key,
            ascend_translation_key=self.ascend_translation_key,
            ascend_fps=self.ascend_fps,
        )
        return LoadedClip(motion)

    def _replace_inputs(self, *, source=None, target=None, background=False, unit_scale=None):
        # A reference BVH can have fewer helper joints than the FBX. Use the
        # pair's mapped joints for the initial clip in either loading order.
        if source and (self._pending_config is not None or self._replacing_reference(source)):
            return self.open_config(self.config_path_text, source=source, background=background)

        settings = self.source_settings
        if source:
            current = self.source_edit is not None and source == self.source_edit.asset_path
            settings = settings.for_file(source, unit_scale=unit_scale, keep_scale=current or self.config is not None)
        inputs = _Inputs(source, target, settings, self.target_coordinates)
        return self._load_inputs(inputs, background=background)

    def _load_inputs(self, inputs: _Inputs, *, background):
        source, target = inputs.source, inputs.target
        if target and target.suffix.lower() == ".xml":
            # The MJCF loader returns Z-up. Save the same basis for headless jobs.
            inputs.target_axes = ke.utils.CoordinateSystem.Z_UP_X_FORWARD
        if background:
            return self.app.loading.start(
                (inputs.config_path or source or target).name, self._read_inputs(inputs),
                document=self.editing and self.editing.doc,
            )
        if source:
            inputs.clip = self._read_source(inputs)
        if target:
            if target.suffix.lower() == ".fbx":
                result = asset.FBXLoader._parse_clip(str(target), default_scale(target), clip_index=None)
                inputs.target_tree, inputs.target_meshes = result.bind_tree, result.meshes
            else:
                inputs.target_tree = _load_skeleton(target, scale=default_scale(target))
        self._install_inputs(inputs)

    def _read_inputs(self, inputs):
        tasks = self.app.loading.tasks
        source, target = inputs.source, inputs.target
        if source and source.suffix.lower() in (".bvh", ".fbx"):
            inputs.clip = yield from inputs.source_loader().load_async(tasks, source, skin=True)
        elif source:
            inputs.clip = self._read_source(inputs)

        if target:
            scale = default_scale(target)
            if target.suffix.lower() == ".fbx":
                result = yield asset.FBXLoader._parse_clip_async(tasks, str(target), scale, clip_index=None)
                inputs.target_tree, inputs.target_meshes = result.bind_tree, result.meshes
            elif target.suffix.lower() == ".bvh":
                inputs.target_tree = yield asset.BVHLoader.load_skeleton_async(tasks, str(target), scale=scale)
            else:
                inputs.target_tree = _load_skeleton(target, scale=scale)
        self._install_inputs(inputs)

    def _install_inputs(self, inputs: _Inputs):
        source, target = inputs.source, inputs.target
        if inputs.pair is not None:
            output = ke.utils.CoordinateSystem(inputs.pair.output_coordinate_system)
        if target:
            inputs.target_tree = animation.convert_skeleton_coordinates(
                inputs.target_tree, source=inputs.target_axes, target=ke.utils.CoordinateSystem.Y_UP_Z_FORWARD
            )
        pair = self._prepare_calibration(inputs)
        source_rig, target_rig, rebased = self._stage_rigs(inputs, pair)

        self._clear_preview()
        if self.overlapped:
            self._toggle_overlap()
        self.selected_source_joint = self.selected_target_joint = self.selected_side = None
        if source is not None:
            if self.source_edit is not None:
                self.source_edit.remove()
            self.source_motion = inputs.clip.motion
            self.source_edit = source_rig
            source_rig.align_floor(center=True)
            self.source_panel.settings = inputs.settings
            self.source_path_text = str(source)
        if target is not None:
            if self.target_edit is not None:
                self.target_edit.remove()
            self.target_edit = target_rig
            target_rig.align_floor(center=True)
            self.target_coordinates = inputs.target_axes
            self.target_path_text = str(target)

        self.status = ""
        self.browser = PairBrowser()
        self.frame_requested = True
        if inputs.pair is not None:
            self._pending_config = None
            self.config_path_text = str(inputs.config_path)
            self.output_coordinates = output
        if pair is None:
            self._check_loaded()
        else:
            self.config = pair
            self.config = self._working_config()
            self._set_edit_mode(EditMode.MAPPING)
        if inputs.pair is not None:
            self._saved_config = self._copy_config(self.config)
            self.status = f"Loaded {inputs.config_path.name}"
        if rebased:
            self.status = f"Using the bind pose from {source.name}. Save config to reuse this calibration."
        if self.editing:
            self.editing.reopen()

    def _prepare_calibration(self, inputs: _Inputs):
        source, target, pair = inputs.source, inputs.target, inputs.pair
        motion = inputs.clip.motion if source is not None else self.source_motion
        # Keep calibration when changing clips, including unsaved manual mappings.
        rescaling = (
            source is not None and self.source_edit is not None
            and source == self.source_edit.asset_path
            and inputs.settings.translation_unit_scale != self.source_translation_unit_scale
        )
        if pair is None and self.config is not None and (
            self.config.joint_map or rescaling or self.has_unsaved_edits()
        ):
            if source is not None:
                validate_same_skeleton(self.source_motion, motion)
            if target is not None:
                validate_same_skeleton(self.target_edit.tree, inputs.target_tree)
            pair = self._working_config()
            if rescaling:
                # The bind root is in source coordinates. Pair and target scales stay fixed.
                factor = inputs.settings.translation_unit_scale / self.source_translation_unit_scale
                pair.source_bind_root = tuple(v * factor for v in pair.source_bind_root)
                pair.source_profile = replace(
                    pair.source_profile, translation_unit_scale=inputs.settings.translation_unit_scale
                )
            if target is not None:
                pair.target_profile = replace(
                    pair.target_profile, skeleton=target, name=target.stem
                )
        if pair is not None:
            target_tree = inputs.target_tree if target is not None else self.target_edit.tree
            for side, mapped, names in (
                ("source", pair.joint_map, motion.node_names()),
                ("target", pair.joint_map.values(), target_tree.node_names()),
            ):
                missing = set(mapped).difference(names)
                if missing:
                    raise ValueError(
                        f"Missing {side} joints: " + ", ".join(sorted(missing))
                    )
        return pair

    def _stage_rigs(self, inputs: _Inputs, pair):
        source, target = inputs.source, inputs.target
        # Build replacements alongside the live rigs until both are ready.
        source_rig = target_rig = None
        rebased = False
        with ExitStack() as pending:
            if source is not None:
                clip = inputs.clip
                motion = clip.motion
                source_rig = EditableSkeleton(
                    self,
                    "A",
                    clip.rest_tree,
                    source,
                    _vec3_tuple(clip.bind_tree.local_translation(0))
                    if clip.bind_tree is not None
                    else tuple(float(v) for v in motion.root_translations()[0]),
                    -PREVIEW_OFFSET,
                    SOURCE_BONE,
                    SOURCE_JOINT,
                    motion.local_rotations_wxyz()[0]
                    if inputs.settings.has_armature_joint and source.suffix.lower() == ".bvh"
                    else None,
                    meshes=clip.meshes,
                    import_scale=inputs.settings.translation_unit_scale,
                )
                pending.callback(source_rig.remove)
                if pair is not None:
                    rebased = source_rig.load_retarget_pose(
                        pair.source_bind_local_wxyz, pair.source_retarget_local_wxyz
                    )
                    if rebased and source.suffix.lower() in (".bvh", ".fbx"):
                        pair.source_profile = inputs.settings.profile(source)
                    source_rig.set_bind_root(pair.source_bind_root)
                    scale = pair.translation_scale
                    if target is None:
                        scale *= self.target_edit.uniform_root_scale()
                    source_rig.root_prim.set_local_scale(ke.Vec3(scale, scale, scale))
            if target is not None:
                tree = inputs.target_tree
                target_rig = EditableSkeleton(
                    self,
                    "B",
                    tree,
                    target,
                    _vec3_tuple(tree.local_translation(0)),
                    PREVIEW_OFFSET,
                    TARGET_BONE,
                    TARGET_JOINT,
                    meshes=inputs.target_meshes,
                )
                pending.callback(target_rig.remove)
                if pair is not None:
                    target_rig.load_retarget_pose(
                        pair.target_bind_local_wxyz, pair.target_retarget_local_wxyz
                    )
                    target_rig.set_bind_root(pair.target_bind_root)
                    if source is None:
                        scale = (
                            self.source_edit.uniform_root_scale()
                            / pair.translation_scale
                        )
                        target_rig.root_prim.set_local_scale(ke.Vec3(scale, scale, scale))
            pending.pop_all()
        return source_rig, target_rig, rebased

    def _load_source(self) -> None:
        try:
            self._replace_inputs(source=self._path(self.source_path_text))
        except Exception as error:
            if self.source_edit is not None:
                self.source_path_text = str(self.source_edit.asset_path)
            elif not self._path(self.source_path_text).is_file():
                self.source_path_text = ""
            self.status = f"Source load failed: {error}"

    def _load_target(self) -> None:
        try:
            self._replace_inputs(target=self._path(self.target_path_text))
        except Exception as error:
            if self.target_edit is not None:
                self.target_path_text = str(self.target_edit.asset_path)
            self.status = f"Target load failed: {error}"

    def _check_loaded(self) -> None:
        if self.source_edit is None or self.target_edit is None:
            return
        self.config = animation.AngleRetargetConfig(
            joint_map={},
            output_coordinate_system=self.output_coordinates.value,
            source_profile=self.source_settings.profile(self.source_edit.asset_path),
            target_profile=animation.AngleTargetProfile(
                name=self.target_edit.asset_path.stem,
                skeleton=self.target_edit.asset_path,
                coordinate_system=self.target_coordinates.value,
            ),
        )
        self._set_edit_mode(EditMode.MAPPING)
        self.frame_requested = True
        self.config = self._working_config()
        self._saved_config = self._copy_config(self.config)

    def _end_review(self):
        if self.review:
            self.review.close()
            self.review = None

    def _show_calibration(self) -> None:
        self._end_review()
        if self.showing_result:
            self.frame_requested = True
        self.sequencer.set_playing(False)
        self.app.playback_controller.remove_target(self.sequencer)
        self.view_mode = RetargetViewMode.EDIT_MAPPING
        self.preview_needs_rebuild = True
        if self.source_edit is not None:
            self.source_edit.set_visible(True)
        if self.target_edit is not None:
            self.target_edit.set_visible(True)
        if self.source_preview is not None:
            self.source_preview.set_visible(False)
        if self.target_preview is not None:
            self.target_preview.set_visible(False)

    def _clear_preview(self) -> None:
        if self.showing_result:
            self.edit_mode = EditMode.MAPPING
        self._show_calibration()
        self.app.clear_selection()
        self._remove_preview_visuals()
        self.result_motion = None
        self.saved_motion = None
        self._result_config = None
        self.retarget_source_motion = None
        self.sequencer.set_current_time(0.0)
        self.status = "Preview cleared."

    def _remove_preview_visuals(self) -> None:
        # Bridges retain render-component and texture state in addition to
        # their scene prims. Release those owners before the parent fallback.
        for preview in (self.source_preview, self.target_preview):
            if preview is not None:
                preview.remove()
        self.app.remove_prim(f"{self.stage.path}/Preview")
        self.source_preview = None
        self.target_preview = None
        self.view_mode = RetargetViewMode.EDIT_MAPPING
        self.preview_needs_rebuild = False

    def _clear_all(self) -> None:
        self._clear_preview()
        self.clear_debug()
        for rig in (self.source_edit, self.target_edit):
            if rig is not None:
                rig.remove()
        self.app.remove_prim(f"{self.stage.path}/Calibration")
        self.source_motion = None
        self.source_edit = None
        self.target_edit = None
        self.config = self._saved_config = None
        self._pending_config = None
        if self.editing:
            self.editing.reopen()
        self.selected_source_joint = None
        self.selected_target_joint = None
        self.selected_side = None
        self.overlapped = False
        self.target_position_before_overlap = None
        self.source_panel.clear()
        self.target_path_text = ""
        self.config_path_text = ""
        self.motion_path_text = "retargeted_motion.bvh"
        self.edit_mode = EditMode.INSPECT
        self.scale_side = "B"
        self.pose_scope = "Both"
        self.app.set_interaction_mode(ke.InteractionMode.INSPECT)
        self.confirm_clear_all = False
        self.status = ""

    def _set_edit_mode(self, mode: EditMode) -> None:
        self.pose_error = ""
        if mode in (EditMode.FACING, EditMode.SCALE, EditMode.RETARGET_POSE):
            self._invalidate_result()
        self.edit_mode = mode
        self._show_calibration()
        self.app.clear_selection()
        self.resume()

    def resume(self):
        if self.showing_result:
            return
        mode = self.edit_mode
        if mode in (EditMode.INSPECT, EditMode.MAPPING):
            self.app.set_interaction_mode(ke.InteractionMode.INSPECT)
        else:
            self.app.set_interaction_mode(ke.InteractionMode.EDIT)
        if mode == EditMode.FACING and self.target_edit is not None:
            self.app.set_gizmo_operation(ke.GizmoOperation.ROTATE)
            self.app.set_gizmo_space(ke.GizmoSpace.WORLD)
            self.app.select_prim(self.target_edit.root_prim)
        elif mode == EditMode.SCALE and self.target_edit is not None:
            self._select_scale_root(self.scale_side)
        elif mode == EditMode.RETARGET_POSE:
            self.app.set_gizmo_operation(ke.GizmoOperation.ROTATE)
            self.app.set_gizmo_space(ke.GizmoSpace.LOCAL)
            if self.has_joint_selection():
                rig, idx = self._selected_joint()
                self.app.select_prim(rig.joint_prims[idx])
            self.status = ""
        else:
            self.status = ""

    def _select_scale_root(self, side: str) -> None:
        editable = self.source_edit if side == "A" else self.target_edit
        if editable is None:
            return
        self.scale_side = side
        self.app.set_gizmo_operation(ke.GizmoOperation.SCALE)
        self.app.set_gizmo_space(ke.GizmoSpace.LOCAL)
        self.app.select_prim(editable.root_prim)
        self.status = f"Scaling {side}; uniform scale is enforced."

    def _toggle_overlap(self) -> None:
        if self.source_edit is None or self.target_edit is None:
            return
        target_root = self.target_edit.root_prim
        current = target_root.get_local_translation()
        if self.overlapped:
            x, z = self.target_position_before_overlap
            target_root.set_local_translation((x, current.y, z))
            self.overlapped = False
            return
        self.target_position_before_overlap = (current.x, current.z)
        a = self.source_edit.joint_prims[0].get_world_translation()
        b = self.target_edit.joint_prims[0].get_world_translation()
        depth = b.y - a.y if self.app.up_axis == ke.UpAxis.Z else a.z - b.z
        scale = self.stage.units_per_meter
        target_root.set_local_translation(
            (current.x + (a.x - b.x) / scale, current.y, current.z + depth / scale)
        )
        self.overlapped = True

    def _calibration_changed(self):
        self.preview_needs_rebuild = True
        if self.editing:
            self.editing.pending = True

    def _multiply_scale(self, side: str, factor: float) -> None:
        editable = self.source_edit if side == "A" else self.target_edit
        if editable is None:
            return
        self._invalidate_result()
        value = editable.multiply_root_scale(factor)
        editable.align_floor()
        self.frame_requested = True
        if self.showing_result:
            self._show_calibration()
        self._calibration_changed()
        self.status = (
            f"Scaled {side} by {factor:g}; current scale is {value:g}. "
            "Recompute preview to apply the new retarget scale."
        )

    def _rotate_target_facing_y(self, degrees: float) -> None:
        if self.target_edit is None:
            return
        angle = torch.tensor(np.deg2rad(degrees), dtype=torch.float32)
        axis = torch.tensor((0.0, 1.0, 0.0), dtype=torch.float32)
        delta = quat_wxyz_from_angle_axis(angle, axis)
        current = torch.tensor(
            _quat_tuple(self.target_edit.root_prim.get_local_quat()),
            dtype=torch.float32,
        )
        rotation = quat_wxyz_multiply(delta, current)
        self.target_edit.root_prim.set_local_quat_wxyz(ke.Quat(*rotation.tolist()))
        self._calibration_changed()
        self.status = f"Rotated target B facing by {degrees:+g} degrees around Y."

    def _match_target_root_height(self) -> None:
        if self.source_edit is None or self.target_edit is None:
            return
        scale = (
            self.source_edit.uniform_root_scale()
            / self.target_edit.uniform_root_scale()
        )
        target = list(self.target_edit.bind_root)
        target[1] = self.source_edit.bind_root[1] * scale
        self._invalidate_result()
        self.target_edit.set_bind_root(tuple(target))
        self.target_edit.align_floor()
        self._calibration_changed()
        self.status = f"Matched target B bind-root height to A: Y={target[1]:g}."

    def has_unsaved_edits(self) -> bool:
        return self.config is not None and self._working_config() != self._saved_config

    @staticmethod
    def _copy_config(source: animation.AngleRetargetConfig) -> animation.AngleRetargetConfig:
        # The mapping is edited in place. Keep snapshots independent of the UI.
        config = copy(source)
        config.joint_map = source.joint_map.copy()
        return config

    def _working_config(self) -> animation.AngleRetargetConfig:
        return self._calibration().config

    def _calibration(self) -> Calibration:
        if self.source_edit is None or self.target_edit is None or self.config is None:
            raise RuntimeError("source and target are not ready")
        config = self._copy_config(self.config)
        source_rotations = self.source_edit.local_rotations()
        target_rotations = self.target_edit.local_rotations()
        facing = _quat_tuple(self.target_edit.root_prim.get_local_quat())
        root_rotation = tuple(target_rotations[0].tolist())
        target_rotations[0] = quat_wxyz_multiply(
            torch.tensor(facing, dtype=torch.float32), torch.from_numpy(target_rotations[0])
        ).numpy()
        config.source_bind_local_wxyz = self.source_edit.bind_local_wxyz
        config.target_bind_local_wxyz = self.target_edit.bind_local_wxyz
        config.source_retarget_local_wxyz = pose_rotations(
            self.source_edit, source_rotations, config.source_retarget_local_wxyz
        )
        config.target_retarget_local_wxyz = pose_rotations(
            self.target_edit, target_rotations, config.target_retarget_local_wxyz
        )
        source_scale = self.source_edit.uniform_root_scale()
        target_scale = self.target_edit.uniform_root_scale()
        # The gizmo scales are the factors needed to display A and B at the
        # same size: source_scale * A == target_scale * B. Therefore B/A,
        # which scales source root motion into target units, is A-scale/B-scale.
        config.translation_scale = source_scale / target_scale
        # Bind roots belong to the motion/skeleton coordinate systems. The
        # editor's side-by-side and overlap transforms are viewport-only.
        config.source_bind_root = self.source_edit.bind_root
        config.target_bind_root = self.target_edit.bind_root
        if config.source_profile is None or config.target_profile is None:
            raise RuntimeError("retarget profiles are not initialized")
        config.source_profile = replace(
            config.source_profile,
            coordinate_system=self.source_coordinates.value,
            translation_unit_scale=self.source_translation_unit_scale,
            has_armature_joint=self.source_has_armature_joint,
        )
        config.target_profile = replace(
            config.target_profile,
            coordinate_system=self.target_coordinates.value,
        )
        config.output_coordinate_system = self.output_coordinates.value
        return Calibration(config, facing, root_rotation, source_scale, target_scale)

    def _replacing_reference(self, source: Path) -> bool:
        return (
            self.config is not None and bool(self.config_path_text)
            and source.suffix.lower() == ".fbx"
            and self.source_edit.asset_path.suffix.lower() == ".bvh"
            and self.source_edit.asset_path == self.config.source_profile.reference_skeleton
            and not self.has_unsaved_edits()
        )

    def open_config(self, path: str | Path, *, source: Path | None = None, background=False) -> None:
        try:
            config_path = self._path(path)
            if source is None:
                source = self.source_edit.asset_path if self.source_edit else (
                    self._path(self.source_path_text) if self.source_path_text else None
                )
            pair = animation.AngleRetargetConfig._load_for_clip(config_path, source)
            source = source or pair.source_profile.reference_skeleton
            target = pair.target_profile.skeleton
            if source is None:
                if not target.is_file():
                    raise FileNotFoundError(target)
                self._pending_config = pair
                self.config_path_text = str(config_path)
                self.status = ""
                return

            settings = RetargetSourceSettings()
            settings.apply_profile(pair.source_profile)
            inputs = _Inputs(
                source, target, settings, ke.utils.CoordinateSystem(pair.target_profile.coordinate_system),
                pair=pair, config_path=config_path,
            )
            self._load_inputs(inputs, background=background)
        except Exception as error:
            self.status = f"Config load failed: {error}"

    def save_config(self, path: str | Path) -> None:
        try:
            output_path = config_output_path(self._path(path), "angle")
            if self.editing:
                self.editing.before_save()
                config = self._copy_config(self.editing.doc.history.state.config)
            else:
                config = self._working_config()
            # Save As must not rewrite profiles referenced by the original pair.
            config.source_profile_path = config.target_profile_path = ""
            config.save(output_path)
            self.config_path_text = str(output_path)
            self.config = config
            self._saved_config = self._copy_config(self.config)
            if self.editing:
                self.editing.saved()
            self.status = f"Config saved: {output_path}"
        except Exception as error:
            if self.editing:
                self.editing.file_failed("file.save", error)
            self.status = f"Config save failed: {error}"

    def _map_pair(self) -> None:
        if (
            self.config is None
            or self.source_edit is None
            or self.target_edit is None
            or self.selected_source_joint is None
            or self.selected_target_joint is None
        ):
            self.status = "Select one source A joint and one target B joint first."
            return
        source_name = self.source_edit.tree.node_name(self.selected_source_joint)
        target_name = self.target_edit.tree.node_name(self.selected_target_joint)
        if self.editing:
            self.editing.doc.ui("retarget.angle.map_joint", source_joint=source_name, target_joint=target_name)
        else:
            self.config.joint_map = _mapped_joints(self.config.joint_map, source_name, target_name)
            self._invalidate_result()
        self.status = f"Mapped {source_name} -> {target_name}"

    def _auto_map_joints(self) -> None:
        if self.config is None or self.source_edit is None or self.target_edit is None:
            return
        before = len(self.config.joint_map)
        if self.editing:
            self.editing.doc.ui("retarget.angle.auto_map")
        else:
            self.config.joint_map = auto_map_joints(
                self.source_edit.names, self.target_edit.names, self.config.joint_map
            )
            if len(self.config.joint_map) != before:
                self._invalidate_result()
        count = len(self.config.joint_map)
        total = len(self.target_edit.names)
        self.status = f"Mapped {count} of {total} target joints ({count - before} new)."

    def _unmap_pair(self) -> None:
        if self.config is None:
            return
        source_name = (
            None
            if self.selected_source_joint is None or self.source_edit is None
            else self.source_edit.tree.node_name(self.selected_source_joint)
        )
        if self.editing and source_name in self.config.joint_map:
            self.editing.doc.ui("retarget.angle.map_joint", source_joint=source_name, target_joint=None)
            self.selected_target_joint = None
            self.status = f"Unmapped {source_name}."
        elif self.config.joint_map.pop(source_name, None) is not None:
            self._invalidate_result()
            self.selected_target_joint = None
            self.status = f"Unmapped {source_name}."

    def _invalidate_result(self):
        if self.result_motion is not None:
            self._clear_preview()
            self.status = "Calibration changed. Preview again before saving."

    def _compute_retarget(self, frame_limit: int | None) -> None:
        if self.source_motion is None or self.target_edit is None:
            return
        try:
            config = self._working_config()
            if not config.joint_map:
                raise ValueError("Map at least one joint first.")
            source = (
                self.source_motion
                if frame_limit is None
                else _slice_motion(self.source_motion, frame_limit)
            )
            self.result_motion = animation.AngleRetargeter(
                source.skeleton_tree, self.target_edit.tree, config
            ).retarget_motion(source)
            self.saved_motion = None
            self._result_config = config
            self.retarget_source_motion = source
            self._preview_retarget_result(force_rebuild=True)
            self.status = ""
        except Exception as error:
            self._clear_preview()
            self.status = f"Retarget failed: {error}"

    def _preview_retarget_result(self, *, force_rebuild: bool = False) -> None:
        if self.result_motion is None or self.retarget_source_motion is None:
            self.status = "Compute a retarget result before previewing it."
            return
        self._start_preview(
            RetargetViewMode.PREVIEW_RESULT, force_rebuild=force_rebuild
        )

    @property
    def showing_result(self) -> bool:
        return self.view_mode is not RetargetViewMode.EDIT_MAPPING

    def _preview_source(self) -> None:
        if self.source_motion is not None and self.source_edit is not None:
            self._start_preview(RetargetViewMode.PREVIEW_SOURCE)

    def _start_preview(
        self, mode: RetargetViewMode, *, force_rebuild: bool = False
    ) -> None:
        paired = mode is RetargetViewMode.PREVIEW_RESULT
        if not force_rebuild and self.view_mode is mode:
            self.sequencer.set_current_time(0.0)
            self.sequencer.set_playing(False)
            self._apply_preview_time(0.0)
            label = "Retarget" if paired else "Source"
            self.status = f"{label} preview reset to its first frame."
            return
        self._end_review()
        if force_rebuild or self.preview_needs_rebuild:
            self._remove_preview_visuals()
        # A hidden calibration joint must not keep its gizmo over playback.
        self.app.clear_selection()
        self.app.set_interaction_mode(ke.InteractionMode.INSPECT)
        for rig in (self.source_edit, self.target_edit):
            if rig is not None:
                rig.set_visible(False)
        self.clear_debug()

        source = self.retarget_source_motion if paired else self.source_motion
        self.source_preview = self._prepare_preview(
            self.source_preview,
            source,
            self.source_edit,
            self.source_edit.asset_path,
            x=-PREVIEW_OFFSET if paired else 0.0,
        )
        if paired:
            self.target_preview = self._prepare_preview(
                self.target_preview,
                self.result_motion,
                self.target_edit,
                self.target_edit.asset_path,
                x=PREVIEW_OFFSET,
            )
        elif self.target_preview is not None:
            self.target_preview.set_visible(False)

        self.app.playback_controller.add_target(self.sequencer)
        if paired:
            self.sequencer.set_motions(
                ["Source", "Retargeted"],
                [source.num_frames(), self.result_motion.num_frames()],
                [source.fps(), self.result_motion.fps()],
            )
            self.sequencer._set_motion_color_index(1, TARGET_COLOR_INDEX)
            self.review = RetargetReview(
                self.stage, self.source_preview, self.target_preview.path,
                self.target_preview.set_opacity, self.target_preview.points,
            )
            self.status = ""
        else:
            self.sequencer.set_motion("Source", source.num_frames(), source.fps())
            self.status = f"Previewing source motion: {source.num_frames()} frames."
        self.sequencer.set_playing(False)
        self.view_mode = mode
        self.preview_overlay = False
        self.frame_requested = True
        self.preview_needs_rebuild = False

    def _prepare_preview(
        self, preview, motion, rig, asset_path: Path, *, x: float
    ) -> RetargetMotionPreview:
        scale = rig.uniform_root_scale()
        motion = animation.scale_skeleton_motion(motion, scale)
        offset = (x, 0.0, 0.0)
        if preview is not None:
            preview.offset = offset
            preview.set_motion(motion)
            preview.align_floor()
            preview.set_visible(True)
            return preview

        target = rig is self.target_edit
        side = "B" if target else "A"
        color = TARGET_BONE if target else SOURCE_BONE
        preview = RetargetMotionPreview(
            self.stage,
            self.app.rig_material(),
            f"{self.stage.path}/Preview/{side}",
            motion,
            offset=offset,
            config=visual.SkeletalVisualConfig(
                bone_color=color,
                joint_color=TARGET_JOINT if target else SOURCE_JOINT,
                bone_radius=0.007,
                joint_radius=0.013,
                show_joints=True,
            ),
        )
        if asset_path.suffix.lower() == ".fbx":
            preview.skin = visual.SkinVisual.from_fbx(
                app=self.app,
                material=self.materials.common,
                fbx_path=str(asset_path),
                path=f"{preview.path}/skin",
                scale=rig.import_scale * scale,
                use_materials=True,
                skeleton_tree=motion.skeleton_tree,
            )
            preview.skin.set_pickable(False)
        elif target and asset_path.suffix.lower() == ".xml":
            preview.surface = visual.ArticulatedSurface.create_from_mjcf(
                app=self.app,
                path=f"{preview.path}/surface",
                mjcf_path=asset_path,
                material=self.materials.common,
                color=(*color[:3], TARGET_SURFACE_ALPHA),
                scale=default_scale(asset_path),
                order="DFS",
                target_coordinate_system=ke.utils.CoordinateSystem.Y_UP_Z_FORWARD,
            )
            preview.surface.set_pickable(False)
        preview.align_floor()
        return preview

    def _apply_preview_time(self, time: float) -> None:
        loop = self.sequencer.loop()
        if self.review:
            self.review.refresh_visibility()
        if not self.review or self.review.show_source:
            self.source_preview.apply_time(time, loop=loop)
        if self.view_mode is RetargetViewMode.PREVIEW_RESULT and self.review.show_target:
            self.target_preview.apply_time(time, loop=loop)

    def _save_motion(self) -> None:
        if self.result_motion is None:
            self.status = "Compute a preview or full motion before saving."
            return
        try:
            # Check live gizmo edits at export, without sampling every joint per frame.
            current = self._working_config()
            result = self._result_config
            if (
                current.joint_map != result.joint_map
                or current.source_retarget_local_wxyz != result.source_retarget_local_wxyz
                or current.target_retarget_local_wxyz != result.target_retarget_local_wxyz
                or current.source_bind_root != result.source_bind_root
                or current.target_bind_root != result.target_bind_root
                or current.translation_scale != result.translation_scale
            ):
                self._invalidate_result()
                return
            if not self.motion_path_text.strip():
                self.motion_path_text = "retargeted_motion.bvh"
            output_path = _motion_output_path(self._path(self.motion_path_text))
            self.motion_path_text = str(output_path)
            output_motion = animation.convert_motion_coordinates(
                self.result_motion,
                source=ke.utils.CoordinateSystem.Y_UP_Z_FORWARD,
                target=self.output_coordinates,
            )
            path = save_motion_bvh(output_path, output_motion)
            self.saved_motion = path
            if self.editing:
                self.editing.commands.record(self.editing.doc, "file.export", "exported")
            self.status = f"Motion saved: {path}"
        except Exception as error:
            if self.editing:
                self.editing.file_failed("file.export", error)
            self.status = f"Motion save failed: {error}"

    def _picked_joint(self, prim):
        for rig in (self.source_edit, self.target_edit):
            if rig is not None:
                joint = rig.joint_from_prim(prim)
                if joint is not None:
                    return rig, joint
        return None

    def has_joint_selection(self):
        return self.selected_side is not None and not self.showing_result

    def _selected_joint(self):
        if self.selected_side == "A":
            return self.source_edit, self.selected_source_joint
        return self.target_edit, self.selected_target_joint

    def selection_bounds(self):
        if self.showing_result:
            return None
        if self.edit_mode in (EditMode.SCALE, EditMode.FACING):
            scale_source = self.edit_mode == EditMode.SCALE and self.scale_side == "A"
            rig = self.source_edit if scale_source else self.target_edit
            if rig is not None:
                points = rig.world_points()
                return points.min(axis=0), points.max(axis=0)
        if not self.has_joint_selection():
            return None
        rig, idx = self._selected_joint()
        if idx is not None:
            points = rig.world_points()
            return joint_bounds(points, points[idx])
        return None

    def hover_label(self, result):
        if not self.showing_result and result.hit:
            picked = self._picked_joint(result.prim)
            if picked:
                rig, joint = picked
                return f"{rig.label}   /   {rig.tree.node_name(joint)}"
        return ""

    def on_ray_picked(self, result) -> None:
        if self.showing_result or not result.hit or result.prim is None:
            return
        if self.edit_mode in (EditMode.FACING, EditMode.SCALE):
            manipulation_target = result.prim.resolve_manipulation_target()
            editable = (
                self.source_edit
                if self.edit_mode == EditMode.SCALE and self.scale_side == "A"
                else self.target_edit
            )
            if editable is not None and (
                manipulation_target is None
                or manipulation_target.get_path() != editable.root_prim.get_path()
            ):
                self.app.select_prim(editable.root_prim)
            return
        picked = self._picked_joint(result.prim)
        if picked:
            rig, joint = picked
            if self.config is not None and self.edit_mode == EditMode.MAPPING:
                if rig is self.source_edit:
                    self._select_source(joint)
                elif self.selected_source_joint is None:
                    name = rig.names[joint]
                    source = next(
                        (s for s, t in self.config.joint_map.items() if t == name), None
                    )
                    if source:
                        self._select_source(self.source_edit.names.index(source))
            self.app.set_gizmo_operation(ke.GizmoOperation.ROTATE)
            self.app.set_gizmo_space(ke.GizmoSpace.LOCAL)
            self.selected_side = rig.label
            if rig is self.source_edit:
                self.selected_source_joint = joint
            else:
                self.selected_target_joint = joint
            self.status = f"Selected {rig.label}: {rig.tree.node_name(joint)}"

    def clear_debug(self):
        if self.review:
            self.review.clear_paths()
        for rig in (self.source_edit, self.target_edit):
            if rig is not None:
                rig.clear_debug()

    def pre_render(self) -> None:
        if self.showing_result:
            self.sequencer._advance(self.app.get_delta_time())
            self._apply_preview_time(self.sequencer.current_time())
            if self.review:
                self.review.update_paths(self.source_preview, self.target_preview)
                if self.frame_requested:
                    self.frame_requested = not self.review.frame_visible()
            elif self.frame_requested:
                frame_subjects(self.stage, self.source_preview.points())
                self.frame_requested = False
            return

        if self.edit_mode == EditMode.RETARGET_POSE:
            self.app.set_gizmo_operation(ke.GizmoOperation.ROTATE)
            self.app.set_gizmo_space(ke.GizmoSpace.LOCAL)
        for rig in (self.source_edit, self.target_edit):
            if rig is None:
                continue
            if self.edit_mode == EditMode.SCALE:
                rig.force_uniform_root_scale()
            rig.sync_handle_scale()
            rig.sync_skin()
            rig.sync_debug(self.edit_mode == EditMode.RETARGET_POSE)
        if self.frame_requested and (self.source_edit or self.target_edit):
            frame_subjects(
                self.stage,
                self.source_edit.world_points() if self.source_edit else None,
                self.target_edit.world_points() if self.target_edit else None,
            )
            self.frame_requested = False

    def _render_inputs(self):
        if self._pending_config is not None:
            profile = self._pending_config.source_profile
            ui.status(f"Missing reference for {profile.name}. Open a compatible motion.", "warning")
            row = ui.ButtonRow(("Open source...", "Cancel config"))
            chosen = self.source_panel.choose(
                self.dialogs, row=row, loaded=False,
                filters="Motion files{.bvh,.fbx}",
            )
            if chosen:
                self._replace_inputs(source=chosen, background=True)
            if row.button("Cancel config"):
                self.app.loading.cancel()
                self._pending_config = None
                self.config_path_text = ""
                self.status = ""
            return

        brand = imgui._editor_brand()
        source, target = self.source_edit, self.target_edit
        row = None if brand or self.review else ui.ButtonRow(("Open source...", "Open target..."))
        source_asset = target_asset = None
        if brand or self.review:
            source_asset = (source.asset_path.name, "Source A") if source else (
                "Open source", "Motion   ·   BVH, FBX or dataset"
            )
            target_asset = (target.asset_path.name, "Target B") if target else (
                "Open target", "Skeleton   ·   BVH, FBX or MJCF"
            )
        chosen = self.source_panel.choose(
            self.dialogs, row=row, loaded=self.source_motion is not None, asset=source_asset,
            layer=self.review.source if self.review else None,
        )
        if chosen:
            self._replace_inputs(source=chosen, background=True)
        target = self.dialogs.choose(
            "target_skeleton",
            "Open target",
            "Skeleton files{.bvh,.fbx,.xml}",
            self.target_path_text,
            primary=self.source_edit is not None and self.target_edit is None,
            row=row,
            asset=target_asset,
            layer=self.review.target if self.review else None,
        )
        if target:
            self.target_path_text = target
            self._replace_inputs(target=self._path(target), background=True)
        if self.review:
            self.review.draw_display()
            return
        source, target = self.source_edit, self.target_edit
        if not brand:
            ui.property_row("Source A", source.asset_path.name if source else "BVH / FBX / dataset")
        if source and source.asset_path.suffix.lower() in (".bvh", ".fbx"):
            scale = source.units.draw(source.import_scale, compact=brand)
            if scale is not None:
                self._replace_inputs(source=source.asset_path, unit_scale=scale, background=True)
        if not brand:
            ui.property_row("Target B", target.asset_path.name if target else "BVH / FBX / MJCF")

    def _select_source(self, idx):
        self.selected_source_joint = idx
        self.selected_side = "A"
        name = self.source_edit.names[idx]
        match = self.config.joint_map.get(name)
        self.selected_target_joint = (
            self.target_edit.names.index(match) if match else None
        )
        self.browser.search = ""

    def _selection(self):
        a, b = self.selected_source_joint, self.selected_target_joint
        return (
            self.source_edit.names[a] if a is not None else None,
            self.target_edit.names[b] if b is not None else None,
        )

    def draw_pair(self):
        if self._pending_config is not None:
            ui.section("Pair setup")
            ui.property_row("Source A", self._pending_config.source_profile.name)
            ui.property_row("Target B", self._pending_config.target_profile.skeleton.name)
            ui.property_row("Joint pairs", str(len(self._pending_config.joint_map)))
            ui.hint("Choose Open source to apply this config.")
            return
        if self.config is None:
            ui.section("Pair setup")
            ui.hint("Open a motion and a target skeleton, or load an Angle config.")
            return
        if self.showing_result:
            ui.section("Preview")
            ui.property_row("Source", self.source_edit.asset_path.name)
            ui.property_row("Target", self.target_edit.asset_path.name)
            ui.property_row("Frame rate", f"{self.source_motion.fps():g} fps")
            ui.property_row("Joint pairs", str(len(self.config.joint_map)))
            ui.hint("Switch to Mapping to edit the retarget pose or joint pairs.")
            if _button("Clear preview", wide=imgui._editor_brand()):
                self._clear_preview()
            return

        self._render_calibration()
        if self.edit_mode != EditMode.MAPPING:
            return
        if not imgui._editor_brand():
            ui.section("Joint assignment")
        self.browser.update(
            self.source_motion, self.target_edit.names, self.config.joint_map
        )
        source, previous_target = self._selection()
        current = self.config.joint_map.get(source)
        target, assign, remove = self.browser.choose_target(source, previous_target, current)
        if target and target != previous_target:
            self.selected_target_joint = self.target_edit.names.index(target)
            self.selected_side = "B"
        if assign:
            self._map_pair()
        if remove:
            self._unmap_pair()
            self.selected_side = "A"
            target = None
        if source:
            rig = self.source_edit
            ui.rotation(
                "Source local rotation",
                rig.joint_prims[self.selected_source_joint].get_local_quat(),
            )
        if target:
            rig = self.target_edit
            ui.rotation(
                "Target local rotation",
                rig.joint_prims[self.selected_target_joint].get_local_quat(),
            )

    def _render_calibration(self):
        modes = {
            "Joints": EditMode.MAPPING,
            "Pose": EditMode.RETARGET_POSE,
            "Facing": EditMode.FACING,
            "Scale": EditMode.SCALE,
            "Inspect": EditMode.INSPECT,
        }
        current = next(label for label, mode in modes.items() if self.edit_mode == mode)
        selected = ui.choice("calibration", modes, current, stretch=True)
        if selected != current:
            if self.edit_mode in (EditMode.SCALE, EditMode.RETARGET_POSE, EditMode.FACING):
                self.source_edit.align_floor()
                self.target_edit.align_floor()
            self._set_edit_mode(modes[selected])
        if self.edit_mode == EditMode.MAPPING:
            return
        if self.edit_mode == EditMode.RETARGET_POSE:
            self._draw_retarget_pose()
            return
        if _button("Match B Root Height to A", "primary", wide=True):
            self._match_target_root_height()
        ui.hint("Updates the reference height for root motion.")

        if self.edit_mode == EditMode.FACING:
            action = ui.actions("Rotate Y -90 deg", "Rotate Y +90 deg")
            if action == "Rotate Y -90 deg":
                self._rotate_target_facing_y(-90.0)
            elif action == "Rotate Y +90 deg":
                self._rotate_target_facing_y(90.0)
        elif self.edit_mode == EditMode.SCALE:
            ui.hint("Retarget scale adjusts the fit between A and B. Set file units under Character inputs.")
            side = ui.choice("Scale rig", ("A", "B"), self.scale_side, caption="Rig")
            if side != self.scale_side:
                self._select_scale_root(side)
            source_scale = self.source_edit.uniform_root_scale()
            target_scale = self.target_edit.uniform_root_scale()
            ui.property_row("Translation A/B", f"{source_scale / target_scale:.4f}")
            for side, value in (("A", source_scale), ("B", target_scale)):
                factor = quick_scale(side, value)
                if factor is not None:
                    self._multiply_scale(side, factor)

    def _draw_retarget_pose(self):
        ui.section("Auto-align arms")
        scopes = {"Both": "both", "Source A": "source", "Target B": "target"}
        scope = ui.choice("pose_rig", scopes, self.pose_scope, caption="Rig")
        if scope != self.pose_scope:
            self.pose_scope = scope
            self.pose_error = ""
        poses = {"T-Pose": "T", "A-Pose (30°)": "A"}
        action = ui.actions(*poses)
        if action:
            try:
                receipt = self.editing.doc.ui(
                    "retarget.angle.align_pose", pose=poses[action], side=scopes[scope]
                )
                self.pose_error = ""
                self.status = f"Arms already match {action}." if receipt["status"] == "unchanged" else ""
            except ValueError as error:
                self.pose_error = str(error)
        if self.pose_error:
            ui.status(self.pose_error, "warning")

        ui.section("Retarget pose")
        if self.has_joint_selection():
            rig, idx = self._selected_joint()
            ui.property_row(f"Joint {rig.label}", rig.names[idx])
            ui.rotation("Bind local", rig.tree.local_rotation(idx))
            ui.rotation("Retarget local", rig.joint_prims[idx].get_local_quat())
            if _button("Reset joint to bind", wide=True):
                rig.reset_joint(idx)
                rig.align_floor()
                self._calibration_changed()
        else:
            ui.hint("Select a joint to fine-tune its rotation. The bind pose stays unchanged.")
        ui.section("Restore bind rotations")
        action = ui.actions("Reset A to bind", "Reset B to bind")
        if action:
            rig = self.source_edit if action == "Reset A to bind" else self.target_edit
            rig.reset_all()
            rig.align_floor()
            self._calibration_changed()

    def draw_output(self):
        brand = imgui._editor_brand()
        if not brand and not self.review:
            ui.section("BVH motion")
        if self.config is None:
            if brand:
                ui.heading("BVH motion")
                if self.source_motion is None or self._pending_config is not None:
                    ui.hint("Open a source motion in Retarget to continue.")
                else:
                    ui.hint("Open a target skeleton or an Angle config.")
            elif self._pending_config is None:
                ui.hint("Load both rigs to preview the motion.")
            show_status(self.status)
            return
        count = len(self.config.joint_map)
        total = self.source_motion.num_frames()
        if self.review:
            ui.section("Retarget result")
            ui.property_row("Joint pairs", str(count))
        elif brand:
            imgui._motion_header("Skeleton motion", f"{count} joint pairs   ·   {total} frames", "BVH")
        else:
            ui.property_row("Mapping", f"{count} joint pairs   /   {total} frames")
        if not count:
            ui.hint("Map at least one joint to enable preview.")
        else:
            frames = self.result_motion.num_frames() if self.result_motion else 0
            if frames:
                ui.status(
                    f"{frames} of {total} frames ready",
                    "success" if frames == total else "preview",
                )
                ui.progress(frames / total)
            if frames < total:
                label = f"First {PREVIEW_FRAMES}"
                excerpt = not frames and total > PREVIEW_FRAMES
                row = ui.ButtonRow(("Preview full motion", label) if excerpt else ("Preview full motion",))
                if row.button("Preview full motion", "primary"):
                    self._compute_retarget(None)
                elif excerpt and row.button(label):
                    self._compute_retarget(PREVIEW_FRAMES)
            if frames:
                if self.review:
                    ui.section("Export")
                    self._render_coordinate_selector("BVH output", "output_coordinates")
                path = self.dialogs.save(
                    "save_retarget_motion",
                    "Save motion" if frames == total else "Save excerpt",
                    "BVH motion{.bvh}",
                    self.motion_path_text,
                    primary=frames == total,
                )
                if path:
                    self.motion_path_text = path
                    self._save_motion()

        show_status(self.status)

    def draw_viewport_header(self):
        if self.source_motion is None:
            step = 0
        elif not self.target_edit:
            step = 1
        elif not self.config.joint_map:
            step = 2
        elif (
            not self.result_motion
            or self.result_motion.num_frames() < self.source_motion.num_frames()
        ):
            step = 3
        else:
            step = 5 if self.saved_motion else 4
        paired = self.view_mode is RetargetViewMode.PREVIEW_RESULT
        overlay = self.preview_overlay if paired else self.overlapped
        mode, selected = viewport_controls(
            self, step, overlay=overlay, ready=self.result_motion is not None
        )
        if mode is not self.view_mode:
            if mode is RetargetViewMode.EDIT_MAPPING:
                self._set_edit_mode(EditMode.MAPPING)
            elif mode is RetargetViewMode.PREVIEW_SOURCE:
                self._preview_source()
            else:
                self._preview_retarget_result()
        elif selected != overlay:
            if paired:
                self.preview_overlay = selected
                self.source_preview.offset = (
                    0.0 if selected else -PREVIEW_OFFSET,
                    0.0,
                    0.0,
                )
                self.target_preview.offset = (
                    0.0 if selected else PREVIEW_OFFSET,
                    0.0,
                    0.0,
                )
            else:
                self._toggle_overlap()
            self.frame_requested = True

    def draw_viewport_overlay(self):
        if self.review:
            self.review.draw_labels("Target", self.preview_overlay)
            return
        source = "Source" if self.source_edit else ""
        target = (
            "Target"
            if self.target_edit
            and self.view_mode is not RetargetViewMode.PREVIEW_SOURCE
            else ""
        )
        if source and target and self.overlapped:
            source, target = "Source  +  Target", ""
        a, b = self.selected_source_joint, self.selected_target_joint
        if self.showing_result:
            ui.viewport_pair(self.app, source, target)
        else:
            ui.viewport_pair(
                self.app,
                source,
                target,
                self.source_edit.joint_prims[a].get_world_translation()
                if a is not None
                else None,
                self.target_edit.joint_prims[b].get_world_translation()
                if b is not None
                else None,
            )

    def draw(self) -> None:
        brand = imgui._editor_brand()
        if self.review:
            ui.section("Motion review")
        elif not brand:
            ui.section("Character inputs")
        self._render_inputs()
        if self.review:
            self.draw_output()
        if self.config is not None:
            reference = self.config.source_profile.reference_skeleton
            if self.source_edit.asset_path.suffix.lower() in (".bvh", ".fbx") and (
                reference.suffix.lower() != self.source_edit.asset_path.suffix.lower()
            ):
                ui.hint(
                    f"Bind pose uses {reference.name}. Check joint axes before exporting."
                )
        if not brand and not self.review:
            ui.section("Angle config")
        row = ui.ButtonRow(("Open config...", "Save config...") if self.config else ("Open config...",))
        path = self.dialogs.choose(
            "retarget_config",
            "Open config",
            "JSON files{.json}",
            retarget_assets_directory() / "angle" / "pairs",
            row=row,
        )
        if path:
            self.app.files.request("Angle", path)
        if self._pending_config is not None:
            ui.property_row("Config", Path(self.config_path_text).name)
            return
        if self.config is None:
            ui.hint(
                "A saved config loads the reference skeleton, target and joint pairs."
            )
        else:
            path = self.dialogs.save(
                "save_retarget_config",
                "Save config",
                "JSON files{.json}",
                "retarget_config_angle_retarget.json",
                row=row,
            )
            if path:
                self.save_config(path)
        if self.config and self.config.joint_map != self._saved_config.joint_map:
            ui.status("Unsaved mapping changes", "warning")
        elif self.editing and self.editing.doc and self.editing.doc.history.dirty:
            ui.status("Unsaved calibration changes", "warning")
        elif self.config and self.edit_mode in (
            EditMode.SCALE,
            EditMode.FACING,
            EditMode.RETARGET_POSE,
        ):
            ui.hint("Save config to keep changes to the calibration.")
        if self.review:
            if _button("Clear preview", "quiet", wide=True):
                self._clear_preview()
            return
        if imgui._editor_disclosure("Import and output settings", secondary=True):
            if self.source_panel.render_options():
                self._replace_inputs(source=self._path(self.source_path_text), background=True)
            self.target_path_text = ui.text_input("Target path", self.target_path_text)
            self._render_coordinate_selector("Target B input", "target_coordinates")
            if _button("Load target with these settings"):
                self._replace_inputs(target=self._path(self.target_path_text), background=True)
            self._render_coordinate_selector("BVH output", "output_coordinates")
            confirm_clear(self)
        if self.config and not self.showing_result:
            if _button(
                "Auto-map joints",
                "neutral" if self.config.joint_map else "primary",
                wide=True,
                tooltip="Match joint roles and names. Keep existing pairs and skip ambiguous matches.",
            ):
                self._auto_map_joints()
            self.browser.update(
                self.source_motion, self.target_edit.names, self.config.joint_map
            )
            idx = self.browser.draw(*self._selection())
            if idx is not None:
                if self.edit_mode not in (EditMode.MAPPING, EditMode.RETARGET_POSE):
                    self._set_edit_mode(EditMode.MAPPING)
                self._select_source(
                    self.source_edit.names.index(self.browser.pairs[idx][0])
                )
                if self.edit_mode == EditMode.RETARGET_POSE:
                    self.app.select_prim(self.source_edit.joint_prims[self.selected_source_joint])
        elif self.showing_result and not imgui._editor_brand():
            ui.hint(
                "Use the timeline to play or scrub. Return to Mapping to adjust the fit."
            )
