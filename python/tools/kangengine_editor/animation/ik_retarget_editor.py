"""Visually edit pair-specific scale in an articulation IK retarget config.

The tool is deliberately separate from ``angle_retarget_editor.py``. It preserves
the shared motion and robot profiles referenced by ``*_ik_retarget.json`` and
writes only the pair configuration.

Example::

    python python/tools/kangengine_editor --retarget ik \
        --config assets/retarget/ik/pairs/mixamo_to_g1_ik_retarget.json \
        --motion source.fbx --output tuned_mixamo_to_g1_ik_retarget.json
"""

from __future__ import annotations

import gc
import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from operator import attrgetter
from pathlib import Path
from time import monotonic
from uuid import uuid4

# The editor repeatedly recompiles differently shaped preview problems. Let
# JAX grow its allocation on demand so CUDA Graph instantiation still has room.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

import kangengine as ke
from kangengine.animation.retarget.ik import (
    _MissingSourceJoint,
    _source_joints,
    _target_position_key,
    build_ik_target_motion,
)
from kangengine import imgui

from .. import ui
from .preview_stage import PreviewStage, joint_bounds
from .motion_units import MotionUnits, bind_height
from .retarget_editor_common import (
    JOINT_RADIUS,
    SOURCE_BONE,
    SOURCE_JOINT,
    TARGET_COLOR_INDEX,
    PREVIEW_FRAMES,
    PREVIEW_OFFSET,
    RetargetFileDialogs,
    RetargetMotionPreview,
    RetargetReview,
    RetargetSourceLoader,
    RetargetSourcePanel,
    RetargetSourceSettings,
    RetargetViewMode,
    config_output_path,
    confirm_clear,
    PairBrowser,
    frame_subjects,
    quick_scale,
    retarget_assets_directory,
    retarget_button,
    show_status,
    validate_same_skeleton,
    viewport_controls,
)


_TARGET_COORDINATES = ke.animation.CoordinateSystem.Z_UP_X_FORWARD
_CONFIG_FIELDS = (
    "region_scales", "root_height_offset", "source_root_joint", "target_root_link",
    "link_mappings", "auxiliary_points", "local_alignment_pairs", "foot_shape_pairs",
    "contact_links",
)
_config_values = attrgetter("config", "source_scale", "root_scale", *_CONFIG_FIELDS)
_TARGET_COLOR = np.asarray([[0.1, 0.85, 1.0, 1.0]], dtype=np.float32)


def _edited(item, **values):
    if all(getattr(item, name) == value for name, value in values.items()):
        return item
    return replace(item, **values)


def _weight_slider(label, value):
    # ImGui returns a float32 even when the original weight was untouched.
    ui.hint(label)
    imgui.set_next_item_width(-1)
    changed, weight = imgui.slider_float(f"##{label}", value, 0.0, 10.0)
    return weight if changed else value


@dataclass(frozen=True)
class _PendingSolve:
    future: Future
    request_key: tuple
    progress: deque
    started: float
    job_id: str
    revision: int
    document_id: str | None


class IKRetargetConfigEditor:
    """Side-by-side source scale and target articulation preview."""

    def __init__(
        self,
        app,
        source_path: Path | None = None,
        output_path: Path | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.app = app
        self.editing = None
        self._pending_solve = None
        self.source_path = None
        source_path_text = "" if source_path is None else str(source_path)
        self.output_path_text = (
            "tuned_ik_retarget.json" if output_path is None else str(output_path)
        )
        self.config_path_text = "" if config_path is None else str(config_path)
        self.config = None
        self._saved_config = None
        self.target_profile_path_text = ""
        self.target_profile = None
        self.source_motion = None
        self.source_visual = None
        self._scaled_motion = None
        self._scaled_key = None
        self.view_mode = RetargetViewMode.EDIT_MAPPING
        self.dialogs = RetargetFileDialogs()
        self.browser = PairBrowser()
        self.frame_requested = False
        self.target_visual = None
        self.source_panel = RetargetSourcePanel(
            path_text=source_path_text,
            dialog_key="ik_source_motion",
        )
        self._target_path = None
        self.source_scale = 1.0
        self.default_region_scales = {}
        self.region_scales = dict(self.default_region_scales)
        self.default_root_scale = None
        self.root_scale = None
        self.root_height_offset = 0.0
        self.source_root_joint = ""
        self.target_root_link = ""
        self.link_mappings = []
        self.auxiliary_points = []
        self.local_alignment_pairs = []
        self.foot_shape_pairs = []
        self.contact_links = []
        self.detect_contacts = True
        self.selected_mapping = -1
        self.selected_source_joint_name = None
        self.selected_target_link_name = None
        self._focus_robot = False
        self.selected_auxiliary = -1
        self.new_pair_first = ""
        self.new_pair_second = ""
        self.new_region_name = ""
        self.target_link_names = ()
        self.pyroki_model = None
        self._solver_topology_key = None
        self.motion_output_path_text = "ik_retargeted_motion.npz"
        self.confirm_clear_all = False
        self.review = None
        self.overlap_preview = False
        self._config_inputs = None
        self._cached_config = None
        self._config_error = ""
        self._preview_config = None
        self._preview_key = None
        self._preview_error = ""
        self._target_preview_positions = None
        self._displayed_points = None
        self._tracked_solution = None
        self.sequencer = ke.MotionSequencerPanel()
        self._clear_solution()
        self.sequencer.set_playing(False)
        self.status = ""

    @property
    def frame(self) -> int:
        return self.sequencer.current_frame()

    def _clear_solution(self) -> None:
        if self._pending_solve:
            self._pending_solve.future.cancel()
            if self.editing:
                self.editing.commands.job(self.editing.doc, self._pending_solve.job_id, "cancelled")
        self._pending_solve = None
        self.saved_motion = None
        self._result_origin = None
        self.solve_result = None
        self.solved_q = None
        self._solved_request_key = None
        self._displayed_target = None
        self._sync_solution(None)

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

    def setup(self, *, background=False) -> None:
        self.stage = PreviewStage(self.app, "IK", ke.UpAxis.Z)
        self.stage.setup_studio()
        self.stage.set_camera([2.5, -4.5, 1.8], [0.0, 0.0, 1.0])
        self.app.create_standard_materials()
        if self.config_path_text:
            self.open_config(self.config_path_text, background=background)
        elif self.source_path_text:
            if background:
                self._request_source()
            else:
                self._try_load_source_motion()

    def _sync_source_visual(self) -> None:
        source = self._scaled_source()
        self.source_visual.offset = (self._source_x(), 0.0, 0.0)
        if self.source_visual.motion is source:
            self.source_visual.apply_frame(self.frame)
        else:
            self.source_visual.set_motion(source)
            self.source_visual.align_floor()
            self.source_visual.apply_frame(self.frame)
            self.frame_requested = True

    def _build_source_visual(self, path, motion):
        return RetargetMotionPreview(
            self.stage,
            self.app.rig_material(),
            path,
            motion,
            offset=(self._source_x(), 0.0, 0.0),
            config=ke.visual.SkeletalVisualConfig(
                bone_color=SOURCE_BONE,
                joint_color=SOURCE_JOINT,
                joint_radius=JOINT_RADIUS,
                bone_radius=0.007,
                show_joints=True,
            ),
            joint_pickable=True,
        )

    def _apply_view_mode(self, mode: RetargetViewMode) -> None:
        if mode is self.view_mode:
            return
        transition = (self.view_mode, mode)
        if self.review:
            self.review.close()
            self.review = None
        if self.source_visual is not None and RetargetViewMode.EDIT_MAPPING in transition:
            self.source_visual.set_joint_pickable(mode is RetargetViewMode.EDIT_MAPPING)
        if self.target_visual is not None and RetargetViewMode.PREVIEW_SOURCE in transition:
            self.target_visual.set_visible(mode is not RetargetViewMode.PREVIEW_SOURCE)
        if mode is RetargetViewMode.PREVIEW_RESULT and self._target_path is not None:
            self.review = RetargetReview(
                self.stage, self.source_visual, self._target_path, self.target_visual.set_alpha, self._robot_points
            )
        self.view_mode = mode
        self.frame_requested = True

    def _set_view_mode(self, mode: RetargetViewMode) -> None:
        if mode is RetargetViewMode.PREVIEW_RESULT:
            self._sync_solution(self._solution_range())
            if self._tracked_solution is None:
                return
        self._apply_view_mode(mode)

    def _preview_path(self, name, current):
        path = f"{self.stage.path}/{name}"
        if current and (current == path or current.startswith(path + "/")):
            path += "_1"
        if self.app.scene.native.get_prim_at_path(path) is not None:
            raise ValueError(f"Preview path is already in use: {path}")
        return path

    def _stage_source(self, motion, multiplier) -> RetargetMotionPreview:
        current = self.source_visual.path if self.source_visual is not None else None
        path = self._preview_path("Source", current)
        scaled = ke.animation.scale_skeleton_motion(motion, multiplier)
        try:
            preview = self._build_source_visual(f"{path}/Skeleton", scaled)
            preview.align_floor()
            return preview
        except Exception:
            self.app.remove_prim(path)
            raise

    def _create_target(
        self, profile, profile_path, *, pair=None, source=None
    ) -> RetargetMotionPreview | None:
        from kangengine.adapters.pyroki import load_urdf_model

        visual = profile.visual_skeleton
        if visual is None:
            raise ValueError("IK target profile requires visual_skeleton")
        if not visual.is_file():
            raise FileNotFoundError(visual)
        if ke.animation.CoordinateSystem(profile.coordinate_system) != _TARGET_COORDINATES:
            raise ValueError("IK editor targets must use z_up_x_forward coordinates")

        # Validate current edits, but keep the original mapping defaults for Reset.
        defaults = candidate = pair
        if pair is None and self.config is not None:
            target = dict(target_profile=profile, target_profile_path=profile_path)
            defaults = replace(self.config, **target)
            candidate = replace(self._working_config(), **target)
        model = load_urdf_model(candidate if candidate is not None else profile)

        # Retargeting only displays joint coordinates. Leave PhysX available
        # for the scene's live preview in the same process.
        asset, data = ke.visual.ArticulatedSurfaceAsset._load_mjcf(
            visual,
            scale=1.0,
            order="DFS",
            target_coordinate_system=_TARGET_COORDINATES,
        )
        layout = ke.animation.ArticulationCoordinateLayout.from_data(
            data=data, free_root=True
        )
        joint_order = profile.joint_order
        offsets = {
            block.joint_name: block.q_offset
            for block in layout.blocks
            if block.q_size == 1
        }
        missing = sorted(set(joint_order) - offsets.keys())
        if missing:
            raise ValueError("target MJCF is missing joints: " + ", ".join(missing))

        mapper = ke.animation.ArticulationMotionMapper(layout)
        rest_q = np.zeros(layout.nq, dtype=np.float32)
        # Free root starts 0.8 m above ground with an identity wxyz rotation.
        rest_q[2] = 0.8
        rest_q[3] = 1.0
        for name, value in zip(joint_order, profile.rest_configuration or ()):
            rest_q[offsets[name]] = value

        # Stage both visuals under unused preview paths before releasing live assets.
        path = self._preview_path("Target", self._target_path)
        x = self._target_x()
        try:
            target = asset.create(
                app=self.app, path=path, material=self.app.standard_materials.pbr
            )
            state = self._show_target_pose(target, mapper, rest_q, x)
            if pair is None and self.view_mode is RetargetViewMode.PREVIEW_SOURCE:
                target.set_visible(False)
            if self.pyroki_model is not None:
                import jax

                jax.clear_caches()
                gc.collect()
            preview = self._stage_source(source, 1.0) if source is not None else None
        except Exception:
            self.app.remove_prim(path)
            raise

        if pair is not None:
            self._release_loaded_assets()
        else:
            self._release_target()

        self.config = defaults
        self.target_profile = profile
        self.target_profile_path_text = str(profile_path)
        self.pyroki_model = model
        self._solver_topology_key = None
        self.layout = layout
        self.mapper = mapper
        self.target_link_names = model.link_names
        self._config_inputs = None
        self.rest_q = rest_q
        self.target_visual = target
        self._target_state = state
        self._target_points = self._link_points = None
        self._robot_origin = np.zeros(3, dtype=np.float32)
        self._rest_origin = None
        self.frame_requested = True
        self._target_path = path
        self._displayed_target = (None, x)
        return preview

    def _source_loader(self, source_path, config, settings) -> RetargetSourceLoader:
        name = None if config is None else config.source_profile.name
        profile = settings.profile(source_path, name=name)
        if config is None:
            return RetargetSourceLoader(profile, _TARGET_COORDINATES)
        return RetargetSourceLoader(
            profile, _TARGET_COORDINATES,
            pair_scale=config.translation_scale,
            required_joints=_source_joints(config),
        )

    def _load_source_motion(self, path: str | Path) -> None:
        source_path = Path(path).expanduser().resolve()
        settings = self._source_import_settings(source_path)
        loader = self._source_loader(source_path, self.config, settings)
        self._replace_source(source_path, loader.load(source_path))
        self.source_panel.settings = settings

    def _source_import_settings(self, source, unit_scale=None):
        if unit_scale is None and self.config is not None and source != self.source_path:
            unit_scale = self.config.source_profile.translation_unit_scale
        return self.source_settings.for_file(source, unit_scale=unit_scale, keep_scale=source == self.source_path)

    def _request_source(self, source=None, unit_scale=None):
        if source is None:
            source = Path(self.source_path_text).expanduser().resolve()
        settings = self._source_import_settings(source, unit_scale)

        def load():
            loader = self._source_loader(source, self.config, settings)
            clip = yield from loader.load_async(self.app.loading.tasks, source)
            self._replace_source(source, clip)
            self.source_panel.settings = settings

        return self.app.loading.start(source.name, load(), document=self.editing and self.editing.doc)

    def _replace_source(self, source_path, clip):
        if self.source_motion is not None:
            validate_same_skeleton(self.source_motion, clip.motion)
        preview = self._stage_source(clip.motion, self._source_multiplier)
        self._install_source(source_path, clip, preview)
        if self.editing:
            self.editing.reopen()

    def _install_source(self, source_path, clip, preview):
        motion = clip.motion
        # The IK loader already applied the pair scale. Show the uncalibrated input size.
        self.units = MotionUnits(bind_height(clip.rest_tree, ke.UpAxis.Z) / self.default_source_scale)
        if self.source_motion is not None:
            self._clear_solution()
            self._release_source()
        # New previews already start visible and pickable in mapping mode.
        self._apply_view_mode(RetargetViewMode.EDIT_MAPPING)
        self.source_path = source_path
        self.source_path_text = str(source_path)
        self.source_motion = motion
        self.source_visual = preview
        self._source_indices = {name: i for i, name in enumerate(motion.node_names())}
        self.browser = PairBrowser()
        self._select_pair()
        self.frame_requested = True
        self._scaled_key = (motion, self._source_multiplier)
        self._scaled_motion = preview.motion
        self.app.playback_controller.add_target(self.sequencer)
        self.sequencer.set_motion("Source", motion.num_frames(), motion.fps())
        self.sequencer.set_playing(False)
        self._preview_config = self._preview_key = None
        self._config_inputs = None
        self._preview_error = self.status = ""

    def _try_load_source_motion(self) -> None:
        try:
            self._load_source_motion(self.source_path_text)
        except Exception as error:
            self.source_path_text = str(self.source_path or "")
            self.status = f"Source load failed: {error}"

    def _release_loaded_assets(self) -> None:
        self.sequencer.clear_motions()
        self.app.playback_controller.remove_target(self.sequencer)
        self.clear_debug()
        self._config_inputs = self._cached_config = None
        self._preview_config = None
        self._preview_key = self._target_preview_positions = None
        self._preview_error = ""
        self._release_target()
        self._release_source()
        self.browser = PairBrowser()
        self.view_mode = RetargetViewMode.EDIT_MAPPING

    def _release_source(self) -> None:
        self._scaled_key = self._scaled_motion = None
        if self.source_visual is not None:
            self.source_visual.remove()
            self.app.remove_prim(self.source_visual.path.rsplit("/", 1)[0])
        self.source_visual = None
        self.source_motion = None
        self.source_path = None

    def _release_target(self) -> None:
        self._clear_solution()
        if self.target_visual is not None:
            self.target_visual.remove()
            self.target_visual = None
            self._target_state = self._target_points = self._link_points = None
            self._target_path = None

    def _load_target_profile(self, path: str | Path) -> None:
        profile_path = Path(path).expanduser().resolve()
        profile = ke.animation.IKTargetProfile.load(profile_path)
        self._create_target(profile, profile_path)
        if self.editing:
            self.editing.reopen()
        self.status = f"Loaded target profile: {profile.name}"

    def _try_load_target_profile(self) -> None:
        try:
            self._load_target_profile(self.target_profile_path_text)
        except Exception as error:
            self.status = f"Target profile load failed: {error}"

    def _load_config(self, path: str | Path, *, background=False) -> None:
        config_path = Path(path).expanduser().resolve()
        config = ke.animation.IKRetargetConfig.load(config_path)
        settings = RetargetSourceSettings()
        settings.apply_profile(config.source_profile)
        clip = source_path = None
        if self.source_path or self.source_path_text:
            source_path = (
                self.source_path or Path(self.source_path_text).expanduser().resolve()
            )
            loader = self._source_loader(source_path, config, settings)
            if background:
                def load():
                    loaded = yield from loader.load_async(self.app.loading.tasks, source_path)
                    self._install_config(config_path, config, settings, source_path, loaded)

                self.app.loading.start(config_path.name, load(), document=self.editing and self.editing.doc)
                return
            clip = loader.load(source_path)
        self._install_config(config_path, config, settings, source_path, clip)

    def _install_config(self, config_path, config, settings, source_path, clip):
        preview = self._create_target(
            config.target_profile,
            config.target_profile_path,
            pair=config,
            source=clip.motion if clip is not None else None,
        )
        self._saved_config = config
        self.config_path_text = str(config_path)
        self.source_panel.settings = settings
        self.default_region_scales = {
            name: tuple(values) for name, values in config.region_scales.items()
        }
        self.default_root_scale = config.root_position_scale
        self._reset_all()
        self.selected_auxiliary = -1
        if clip is not None:
            self._install_source(source_path, clip, preview)
        else:
            self.status = ""
        if self.editing:
            self.editing.reopen()

    def open_config(self, path: str | Path, *, background=False) -> None:
        try:
            self._load_config(path, background=background)
        except Exception as error:
            self.status = f"Config load failed: {error}"

    def save_config(self, path: str | Path) -> None:
        try:
            self._save(path)
        except Exception as error:
            if self.editing:
                self.editing.file_failed("file.save", error)
            self.status = f"Config save failed: {error}"

    @staticmethod
    def _show_target_pose(visual, mapper, q, x):
        pose = q.copy()
        pose[0] += x
        state = mapper.to_skeleton_state(pose)
        visual.apply_state(state)
        return state

    def _apply_target_pose(self, q=None) -> None:
        if self.target_visual is None:
            return
        x = self._target_x()
        key = (None if q is None else self.frame, x)
        if key == self._displayed_target:
            return
        self._target_points = self._link_points = None
        self._target_state = self._show_target_pose(
            self.target_visual, self.mapper, self.rest_q if q is None else q, x
        )
        self._displayed_target = key

    def _save(self, path: str | Path) -> None:
        if self.config is None:
            self.status = "Load an IK retarget config before saving."
            return
        if self.editing:
            self.editing.before_save()
        config = self._working_config()
        output_path = config_output_path(Path(path).expanduser().resolve(), "ik")
        config.save(output_path)
        self._saved_config = config
        if self.editing:
            self.editing.saved()
        self.output_path_text = str(output_path)
        self.status = f"Config saved: {output_path}"

    def _reset_source(self) -> None:
        self.sequencer.set_current_frame(0)
        self._source_multiplier = 1.0
        self.status = "Source frame and scale reset to config defaults."

    @property
    def default_source_scale(self) -> float:
        return float(self.config.translation_scale) if self.config is not None else 1.0

    @property
    def _source_multiplier(self):
        return self.source_scale / self.default_source_scale

    @_source_multiplier.setter
    def _source_multiplier(self, value):
        self.source_scale = self.default_source_scale * float(value)

    def _multiply_source_scale(self, factor: float) -> None:
        self._source_multiplier *= factor
        self.status = (
            f"Scaled source by {factor:g}; current multiplier is "
            f"{self._source_multiplier:g}."
        )

    def _reset_all(self) -> None:
        self._config_inputs = None
        self._reset_source()
        self.region_scales = dict(self.default_region_scales)
        self.root_scale = self.default_root_scale
        self.root_height_offset = float(self.config.root_height_offset)
        self.source_root_joint = self.config.source_root_joint
        self.target_root_link = self.config.target_root_link
        self.link_mappings = list(self.config.link_mappings)
        self._select_pair()
        self.auxiliary_points = list(self.config.auxiliary_points)
        self.local_alignment_pairs = list(self.config.local_alignment_pairs)
        self.foot_shape_pairs = list(self.config.foot_shape_pairs)
        self.contact_links = list(self.config.contact_links)
        self.status = "Restored the pair settings and link mappings."

    def _cache_config(self, values, config):
        self._config_inputs = tuple(
            value.copy() if isinstance(value, (dict, list)) else value for value in values
        )
        self._cached_config = config
        self._config_error = ""
        if self.source_motion is not None:
            self.browser.update(self.source_motion, self.target_link_names, self.link_mappings)

    def _panel_config(self):
        # Panels share the pose evaluation snapshot. A load or reset can occur during drawing.
        return self._current_config() if self._config_inputs is None else self._cached_config

    def _validate_profile(self, config):
        if self.pyroki_model is not None and self.source_motion is not None:
            from kangengine.adapters.pyroki import validate_profile

            validate_profile(config, self.pyroki_model)

    def _current_config(self):
        # Compare live lists before packing the immutable solver input.
        values = _config_values(self)
        if self._config_inputs != values:
            base, scale, root_scale, *fields = values
            try:
                config = replace(
                    base,
                    translation_scale=scale,
                    root_position_scale=root_scale,
                    **{
                        name: tuple(value) if isinstance(value, list) else value
                        for name, value in zip(_CONFIG_FIELDS, fields)
                    },
                )
                self._validate_profile(config)
            except ValueError as error:
                self._cache_config(values, None)
                self._config_error = str(error)
            else:
                self._cache_config(values, config)
        return self._cached_config

    def has_unsaved_edits(self) -> bool:
        return self.config is not None and self._current_config() != self._saved_config

    def _working_config(self):
        if self.config is None:
            raise RuntimeError("load an IK retarget config first")
        config = self._current_config()
        if config is None:
            raise ValueError(self._config_error)
        return config

    def _scale3_controls(
        self, label: str, value: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        return self._vec3_controls(label, value, minimum=0.25, maximum=2.0)

    def _vec3_controls(
        self,
        label: str,
        value: tuple[float, float, float],
        *,
        minimum: float,
        maximum: float,
    ) -> tuple[float, float, float]:
        result = list(value)
        ui.hint(label)
        for axis, axis_name in enumerate("xyz"):
            changed, component = imgui.slider_float(
                f"{axis_name.upper()}##{label}",
                float(result[axis]),
                minimum,
                maximum,
            )
            if changed:
                result[axis] = float(component)
        return tuple(result)

    def _quat_controls(self, label: str, value) -> tuple[float, float, float, float]:
        result = list(value)
        ui.hint(label)
        for index, component_name in enumerate("wxyz"):
            changed, component = imgui.slider_float(
                f"{component_name.upper()}##{label}", float(result[index]), -1.0, 1.0
            )
            if changed:
                result[index] = float(component)
        if tuple(result) == value:
            return value
        norm = float(np.linalg.norm(result))
        if norm <= 1.0e-8:
            return (1.0, 0.0, 0.0, 0.0)
        return tuple(float(component) / norm for component in result)

    def _source_x(self) -> float:
        return 0.0 if self.overlap_preview else -PREVIEW_OFFSET

    def _target_x(self) -> float:
        return 0.0 if self.overlap_preview else PREVIEW_OFFSET

    def _scaled_source(self):
        ratio = self._source_multiplier
        key = (self.source_motion, ratio)
        if key != self._scaled_key:
            self._scaled_motion = ke.animation.scale_skeleton_motion(
                self.source_motion, ratio
            )
            self._scaled_key = key
        return self._scaled_motion

    def _update_target_preview(self, config) -> None:
        if config is None:
            self.clear_debug()
            self._preview_key = None
            self._preview_error = f"Target preview unavailable: {self._config_error}"
            return
        if config is not self._preview_config:
            source = self._scaled_source()
            key = (source, _target_position_key(config))
            if key != self._preview_key:
                try:
                    targets = build_ik_target_motion(source, config)
                except _MissingSourceJoint as error:
                    self.clear_debug()
                    self._target_preview_positions = None
                    self._preview_error = f"Target preview unavailable: {error}"
                else:
                    self._target_preview_positions = np.asarray(
                        targets.positions, dtype=np.float32
                    )
                    self._displayed_points = None
                self._preview_key = key
            self._preview_config = config

        if self._target_preview_positions is None:
            return
        self._preview_error = ""
        key = (self.frame, self._source_x())
        if key == self._displayed_points:
            return
        frame, x = key
        points = self._target_preview_positions[frame].copy()
        points[:, 0] += x
        if self.source_visual is not None:
            points -= self.source_visual.origin
        self.app.log_debug_points(
            f"{self.stage.path}/scaled_targets", self.stage.points(points), _TARGET_COLOR, 5.0
        )
        self._displayed_points = key

    def _source_slice(self, start: int, end: int):
        source = self._scaled_source()
        return source._slice(
            start, end, motion_name=f"{source.motion_name()}_{start:06d}_{end:06d}",
        )

    def _solve(self, *, start: int, count: int | None) -> None:
        if self.editing:
            result = self.editing.commands.execute(
                self.editing.doc.id, "retarget.ik.solve", dict(start=start, count=count), origin="ui"
            )
            if "code" in result:
                self.status = result["reason"]
        else:
            self._start_solve(start=start, count=count)

    def _start_solve(self, *, start: int, count: int | None) -> None:
        if self._pending_solve is not None:
            return
        if self.source_motion is None or self.config is None:
            self.status = "Load a config and source motion before solving."
            return
        try:
            from kangengine.adapters.pyroki import (
                PyrokiTrajectoryIKConfig,
                retarget_motion_offline,
            )

            config = self._working_config()
            end = self.source_motion.num_frames()
            if count is not None:
                end = min(end, start + count)
            request_key = (config, start, end, self.detect_contacts)
            if request_key == self._solved_request_key:
                self._preview_solution(start)
                self.status = f"Reused solved {end - start} frame(s)."
                return
            if self.pyroki_model is None:
                raise RuntimeError("load an IK retarget config before solving")
            topology_key = (
                end - start,
                tuple(mapping.target_link for mapping in config.link_mappings),
                tuple(point.target_link for point in config.auxiliary_points),
                tuple(config.local_alignment_pairs),
                tuple(config.foot_shape_pairs),
                tuple(config.contact_links) if self.detect_contacts else (),
                any(mapping.rotation_weight > 0.0 for mapping in config.link_mappings),
            )
            self._clear_solution()
            if (
                self._solver_topology_key is not None
                and topology_key != self._solver_topology_key
            ):
                import jax

                jax.clear_caches()
                gc.collect()
            self._solver_topology_key = topology_key
            source = self._source_slice(start, end)
            # The worker owns a motion slice and solver inputs. All scene and
            # timeline updates stay on the editor thread.
            progress = deque(maxlen=1)
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Retarget")
            try:
                future = executor.submit(
                    retarget_motion_offline,
                    source,
                    self.pyroki_model,
                    config,
                    self.layout,
                    detect_contacts=self.detect_contacts,
                    config=PyrokiTrajectoryIKConfig(
                        whole_trajectory_max_frames=1000,
                        window_size=512,
                        window_overlap=32,
                    ),
                    progress_callback=progress.append,
                )
            finally:
                executor.shutdown(wait=False)
            doc = self.editing.doc if self.editing else None
            job_id = uuid4().hex
            self._pending_solve = _PendingSolve(
                future, request_key, progress, monotonic(), job_id,
                doc.history.revision if doc else 0, doc.id if doc else None,
            )
            self.status = ""
        except Exception as error:
            self._clear_solution()
            self.status = f"IK solve failed: {error}"

    def _finish_solve(self):
        pending = self._pending_solve
        self._pending_solve = None
        doc = self.editing.doc if self.editing else None
        config, _, _, contacts = pending.request_key
        if (doc and (doc.id != pending.document_id or doc.history.revision != pending.revision)
                or config != self._current_config() or contacts != self.detect_contacts):
            if doc:
                self.editing.commands.job(doc, pending.job_id, "discarded")
            self.status = "Solve inputs changed. Solve again."
            return
        try:
            result = pending.future.result()
            self.solve_result = result
            self.solved_q = result.motion.q
            self._solved_request_key = pending.request_key
            self._displayed_target = None
            self._preview_solution(pending.request_key[1])
            if doc:
                self.editing.commands.job(doc, pending.job_id, "completed")
            self.status = ""
        except Exception as error:
            if doc:
                self.editing.commands.job(doc, pending.job_id, "failed", reason=str(error))
            self._clear_solution()
            self.status = f"IK solve failed: {error}"

    def _sync_solution(self, solved: range | None) -> None:
        if solved is None and self.view_mode is RetargetViewMode.PREVIEW_RESULT:
            self._apply_view_mode(RetargetViewMode.EDIT_MAPPING)
        if solved != self._tracked_solution:
            if solved is None and self.saved_motion:
                self.status = "Settings changed. Solve again to save a new motion."
            frames = (solved[0], solved[-1]) if solved is not None else None
            self.sequencer._set_result_track("IK Result", frames, TARGET_COLOR_INDEX)
            self._tracked_solution = solved

    def _preview_solution(self, start: int) -> None:
        self.sequencer.set_playing(False)
        self.sequencer.set_current_frame(start)
        self._set_view_mode(RetargetViewMode.PREVIEW_RESULT)

    def _save_solved_motion(self) -> None:
        solved = self._solution_range()
        if solved is None:
            self.status = "Solve an IK motion before saving it."
            return
        try:
            path = (
                Path(self.motion_output_path_text)
                .expanduser()
                .resolve()
                .with_suffix(".npz")
            )
            saved = ke.animation.save_articulation_motion_npz(
                self.solve_result.motion, path
            )
            self.saved_motion = saved
            if self.editing:
                self.editing.commands.record(self.editing.doc, "file.export", "exported")
            self.motion_output_path_text = str(saved)
            if len(solved) == self.source_motion.num_frames():
                self.status = f"Saved IK motion to {saved}"
            else:
                self.status = f"Saved IK excerpt (frames {solved[0]} - {solved[-1]}) to {saved}"
        except Exception as error:
            if self.editing:
                self.editing.file_failed("file.export", error)
            self.status = f"IK motion save failed: {error}"

    def _solution_range(self):
        return self._matching_solution(self._current_config()) if self._solved_request_key else None

    def _matching_solution(self, current):
        if self._solved_request_key is None:
            return None
        config, start, end, contacts = self._solved_request_key
        if contacts != self.detect_contacts:
            return None
        if config != current:
            return None
        return range(start, end)

    def check_output_range(self, frames: range) -> None:
        if self.view_mode is not RetargetViewMode.PREVIEW_RESULT:
            return
        solved = self._solution_range()
        if not solved:
            raise ValueError("Solve the current IK settings before exporting the result.")
        if frames[0] not in solved or frames[-1] not in solved:
            raise ValueError(
                f"Choose frames within the IK result ({solved[0]} to {solved[-1]})."
            )

    def clear_debug(self):
        if self.review:
            self.review.clear_paths()
        self._clear_targets()

    def _clear_targets(self):
        if self._displayed_points is not None:
            self.app.clear_debug_points(f"{self.stage.path}/scaled_targets")
            self._displayed_points = None

    @property
    def _target_visible(self) -> bool:
        return (
            self.target_visual is not None
            and self.view_mode is not RetargetViewMode.PREVIEW_SOURCE
        )

    def pre_render(self) -> None:
        self._update_pose()
        has_target = self._target_visible
        if has_target and (not self.review or self.review.show_target):
            self._align_robot()
        has_source = self.source_visual is not None
        if self.review:
            self.review.update_paths(
                self.source_visual, robot_q=self.solved_q, robot_x=self._target_x(),
                robot_origin=self._result_origin,
            )
            if self.frame_requested:
                self.frame_requested = not self.review.frame_visible()
        elif self.frame_requested and (has_source or has_target):
            frame_subjects(
                self.stage,
                self.source_visual.points() if has_source else None,
                self._robot_points() if has_target else None,
            )
            self.frame_requested = False

    def _update_pose(self) -> None:
        if self._pending_solve and self._pending_solve.future.done():
            self._finish_solve()
        config = self._current_config() if self.config is not None else None
        if self.source_motion is None:
            self._apply_target_pose()
            return
        self.sequencer._advance(self.app.get_delta_time())
        solved = self._matching_solution(config)
        self._sync_solution(solved)
        if self.review:
            self.review.refresh_visibility()
        if self.source_visual is not None and (not self.review or self.review.show_source):
            self._sync_source_visual()
        try:
            if (
                self.config is None
                or self.view_mode is not RetargetViewMode.EDIT_MAPPING
            ):
                self._clear_targets()
            else:
                self._update_target_preview(config)
        except Exception as error:
            self.clear_debug()
            self._preview_error = f"Target preview unavailable: {error}"
        if self.review and not self.review.show_target:
            return
        if self.view_mode is RetargetViewMode.PREVIEW_RESULT and self.frame in solved:
            self._apply_target_pose(self.solved_q[self.frame - solved.start])
        else:
            self._apply_target_pose()

    def _picked_item(self, result):
        if self.view_mode is not RetargetViewMode.EDIT_MAPPING or not result.hit:
            return None
        if self.source_visual is not None:
            joint = self.source_visual.joint_from_pick(result)
            if joint is not None:
                return "Source", self.source_motion.skeleton_tree.node_name(joint)
        if result.prim:
            binding = result.prim.get_articulation_binding_component()
            if (
                binding
                and binding.articulation_root_path == self._target_path
                and binding.body_name in self.target_link_names
            ):
                return "Robot", binding.body_name
        return None

    def hover_label(self, result):
        picked = self._picked_item(result)
        return "   /   ".join(picked) if picked else ""

    def _select_pair(self, source=None, target=None):
        self.browser.search = ""
        self._focus_robot = target is not None and source is None
        self.selected_mapping = -1
        for idx, mapping in enumerate(self.link_mappings):
            if (
                (source is None or mapping.source_joint == source)
                and (target is None or mapping.target_link == target)
                and (source or target)
            ):
                self.selected_mapping = idx
                source, target = mapping.source_joint, mapping.target_link
                break
        self.selected_source_joint_name = source
        self.selected_target_link_name = target or None

    def on_ray_picked(self, result) -> None:
        picked = self._picked_item(result)
        if picked:
            side, name = picked
            if side == "Source":
                self._select_pair(source=name)
            elif self.selected_source_joint_name:
                self.selected_target_link_name = name
                self._focus_robot = True
                self.browser.search = ""
            else:
                self._select_pair(target=name)

    def _clear_all(self) -> None:
        self._release_loaded_assets()
        self.config = self._saved_config = None
        if self.editing:
            self.editing.reopen()
        self._reset_source()
        self.target_profile = None
        self.target_profile_path_text = ""
        self.config_path_text = ""
        self.source_panel.clear()
        self.pyroki_model = None
        self._solver_topology_key = None
        self.link_mappings = []
        self.selected_source_joint_name = None
        self.selected_target_link_name = None
        self.auxiliary_points = []
        self.local_alignment_pairs = []
        self.foot_shape_pairs = []
        self.contact_links = []
        self.confirm_clear_all = False
        self.status = ""

    def _render_alignment_panel(self) -> None:
        changed, frame = imgui.slider_float(
            "source frame",
            float(self.frame),
            0.0,
            float(max(0, self.source_motion.num_frames() - 1)),
        )
        if changed:
            self.sequencer.set_current_frame(round(frame))
        ui.hint("Retarget scale multiplier")
        imgui.set_next_item_width(-1)
        changed, scale_multiplier = imgui.slider_float(
            "##source_multiplier", self._source_multiplier, 0.01, 100.0
        )
        if changed:
            self._source_multiplier = scale_multiplier
        ui.hint("Root height offset")
        imgui.set_next_item_width(-1)
        changed, root_height = imgui.slider_float(
            "##root_height", self.root_height_offset, -0.5, 0.5
        )
        if changed:
            self.root_height_offset = float(root_height)
        imgui.text_wrapped(
            f"frame {self.frame}/{self.source_motion.num_frames() - 1} | "
            f"{self.source_motion.fps():g} fps | pair scale {self.source_scale:.6g}"
        )
        if retarget_button("Reset source alignment", "warning"):
            self._reset_source()

    def draw_pair(self):
        if not imgui._editor_brand():
            ui.section("Link assignment")
        if self._pending_solve or self.view_mode is not RetargetViewMode.EDIT_MAPPING:
            ui.hint("Return to Mapping to edit links and weights.")
            return
        if self.config is None or self.source_motion is None:
            ui.hint("Open a motion and a robot pair to inspect the link assignments.")
            return
        self._panel_config()
        source = self.selected_source_joint_name
        previous = (
            self.link_mappings[self.selected_mapping]
            if self.selected_mapping >= 0
            else None
        )
        target, assign, remove = self.browser.choose_target(
            source,
            self.selected_target_link_name,
            previous.target_link if previous else None,
        )
        if target != self.selected_target_link_name:
            self._focus_robot = bool(target)
        self.selected_target_link_name = target
        if assign:
            # Preserve calibrated weights and offsets when replacing a link.
            pair = (
                replace(previous, target_link=target)
                if previous
                else ke.animation.IKEffectorMapping(source, target)
            )
            if previous:
                self.link_mappings[self.selected_mapping] = pair
            else:
                self.link_mappings.append(pair)
            self.link_mappings = [
                m for m in self.link_mappings if m is pair or m.target_link != target
            ]
            self._select_pair(source, target)
            self.status = f"Mapped {source} -> {target}"
        elif remove:
            self.link_mappings.pop(self.selected_mapping)
            self._select_pair(source)
            self.status = f"Unmapped {source}"
        if self.selected_mapping >= 0:
            # One source joint can drive several effectors, e.g. ankle and toe.
            ui.same_line_if_fits("Add link")
            if retarget_button(
                "Add link",
                tooltip="Keep this pair and choose another link for the same joint",
            ):
                self.selected_mapping = -1
                self.selected_target_link_name = None
                self.browser.search = ""
                return
            ui.section("Weights and offsets")
            self._render_mapping_panel()

    def _render_mapping_panel(self) -> None:
        if 0 <= self.selected_mapping < len(self.link_mappings):
            mapping = self.link_mappings[self.selected_mapping]
            region = ui.text_input("Mapping region", mapping.region or "")
            position_weight = _weight_slider("position weight", mapping.position_weight)
            rotation_weight = _weight_slider("rotation weight", mapping.rotation_weight)
            position_offset = self._vec3_controls(
                "position offset",
                mapping.position_offset,
                minimum=-1.0,
                maximum=1.0,
            )
            use_position_scale = mapping.position_scale is not None
            _, use_position_scale = imgui.checkbox(
                "custom position scale", use_position_scale
            )
            position_scale = (
                (1.0, 1.0, 1.0)
                if mapping.position_scale is None
                else mapping.position_scale
            )
            if use_position_scale:
                position_scale = self._scale3_controls("position scale", position_scale)
            else:
                position_scale = None
            rotation_offset = self._quat_controls(
                "rotation offset", mapping.rotation_offset_wxyz
            )
            try:
                self.link_mappings[self.selected_mapping] = _edited(
                    mapping,
                    region=region or None,
                    position_weight=position_weight,
                    rotation_weight=rotation_weight,
                    position_scale=position_scale,
                    position_offset=position_offset,
                    rotation_offset_wxyz=rotation_offset,
                )
            except ValueError as error:
                self.status = f"Mapping edit rejected: {error}"

    def _render_scale_panel(self) -> None:
        ui.hint("Cyan points show the scaled IK targets.")
        remove_region = None
        for name, values in tuple(self.region_scales.items()):
            self.region_scales[name] = self._scale3_controls(name, values)
            if retarget_button(f"Remove region##{name}", "danger"):
                remove_region = name
        if remove_region is not None:
            del self.region_scales[remove_region]
        _, self.new_region_name = imgui.input_text("new region", self.new_region_name)
        ui.same_line_if_fits("Add region")
        if retarget_button("Add region", "success") and self.new_region_name:
            self.region_scales.setdefault(self.new_region_name, (1.0, 1.0, 1.0))
            self.new_region_name = ""
        use_root_scale = self.root_scale is not None
        changed, use_root_scale = imgui.checkbox(
            "custom root position scale", use_root_scale
        )
        if changed:
            self.root_scale = (1.0, 1.0, 1.0) if use_root_scale else None
        if use_root_scale and self.root_scale is not None:
            self.root_scale = self._scale3_controls("root", self.root_scale)

    def _render_auxiliary_panel(self) -> None:
        imgui.begin_child(
            "ik_auxiliary_points",
            0.0,
            130.0,
            True,
            imgui.WindowFlags_HorizontalScrollbar,
        )
        for index, point in enumerate(self.auxiliary_points):
            if imgui.selectable(
                f"{point.name}: {point.source_joint} -> {point.target_link}##aux_{index}",
                self.selected_auxiliary == index,
            ):
                self.selected_auxiliary = index
        imgui.end_child()
        if 0 <= self.selected_auxiliary < len(self.auxiliary_points):
            point = self.auxiliary_points[self.selected_auxiliary]
            name = ui.text_input("Point name", point.name)
            source_joint = ui.text_input("Point source joint", point.source_joint)
            target_link = ui.text_input("Point robot link", point.target_link)
            region = ui.text_input("Point region", point.region or "")
            source_offset = self._vec3_controls(
                "source offset", point.source_offset, minimum=-1.0, maximum=1.0
            )
            target_offset = self._vec3_controls(
                "target offset", point.target_offset, minimum=-1.0, maximum=1.0
            )
            weight = _weight_slider("Point weight", point.weight)
            try:
                self.auxiliary_points[self.selected_auxiliary] = _edited(
                    point,
                    name=name,
                    source_joint=source_joint,
                    target_link=target_link,
                    region=region or None,
                    source_offset=source_offset,
                    target_offset=target_offset,
                    weight=weight,
                )
            except ValueError as error:
                self.status = f"Auxiliary edit rejected: {error}"
            if retarget_button("Remove selected auxiliary", "danger"):
                self.auxiliary_points.pop(self.selected_auxiliary)
                self.selected_auxiliary = -1
        if retarget_button("Add auxiliary", "success"):
            try:
                self.auxiliary_points.append(
                    ke.animation.AuxiliaryRetargetPoint(
                        name=f"aux_{len(self.auxiliary_points)}",
                        source_joint=self.selected_source_joint_name or "",
                        target_link=self.selected_target_link_name or "",
                        target_offset=(0.0, 0.0, 0.0),
                    )
                )
                self.selected_auxiliary = len(self.auxiliary_points) - 1
            except Exception as error:
                self.status = f"Auxiliary add failed: {error}"

    def _render_pair_list(self, label: str, values: list[tuple[str, str]]) -> None:
        imgui.text(label)
        remove = None
        for index, pair in enumerate(values):
            imgui.text_wrapped(f"{pair[0]} -> {pair[1]}")
            ui.same_line_if_fits("Remove")
            if retarget_button(f"Remove##{label}_{index}", "danger"):
                remove = index
        if remove is not None:
            values.pop(remove)

    def _render_constraints_panel(self) -> None:
        self._render_pair_list("Local alignment", self.local_alignment_pairs)
        self._render_pair_list("Foot shape", self.foot_shape_pairs)
        _, self.new_pair_first = imgui.input_text(
            "pair first link", self.new_pair_first
        )
        _, self.new_pair_second = imgui.input_text(
            "pair second link", self.new_pair_second
        )
        if retarget_button("Add local alignment", "success"):
            self.local_alignment_pairs.append(
                (self.new_pair_first, self.new_pair_second)
            )
        ui.same_line_if_fits("Add foot shape")
        if retarget_button("Add foot shape", "success"):
            self.foot_shape_pairs.append((self.new_pair_first, self.new_pair_second))

    def _render_contact_panel(self) -> None:
        _, self.detect_contacts = imgui.checkbox(
            "detect contacts while solving", self.detect_contacts
        )
        imgui.begin_child("ik_contact_links", 0.0, 150.0, True)
        for link in self.target_link_names:
            enabled = link in self.contact_links
            changed, enabled = imgui.checkbox(f"{link}##contact", enabled)
            if changed and enabled:
                self.contact_links.append(link)
            elif changed:
                self.contact_links.remove(link)
        imgui.end_child()

    def _render_solve_panel(self, solved):
        total = self.source_motion.num_frames()
        config = self._panel_config()
        sources = self.browser.mapped
        if self.review:
            ui.section("Solve result")
        elif imgui._editor_brand():
            imgui._motion_header("Robot motion", f"{sources} joints   ·   {len(self.link_mappings)} links", "NPZ",
                                 model=True)
        else:
            ui.property_row("Mapping", f"Joints {sources}   /   Links {len(self.link_mappings)}")
        if config is None or not self.link_mappings:
            ui.status(
                self._config_error or "Add a link mapping before solving.", "warning"
            )
            return
        if self._preview_error:
            ui.status(self._preview_error, "danger")
            return
        if solved is None or len(solved) < total:
            label = f"Next {PREVIEW_FRAMES}"
            excerpt = total - self.frame > PREVIEW_FRAMES
            row = ui.ButtonRow(("Preview frame", label) if excerpt else ("Preview frame",))
            if row.button(
                "Preview frame", "primary" if solved is None else "neutral"
            ):
                self._solve(start=self.frame, count=1)
            elif excerpt and row.button(label):
                self._solve(start=self.frame, count=PREVIEW_FRAMES)
            if retarget_button("Solve full motion", "primary" if solved else "neutral", wide=True):
                self._solve(start=0, count=None)
            solved = self._tracked_solution
        if self._pending_solve:
            return
        if solved is None:
            ui.hint("Check one pose before solving the full clip.")
            return
        solve = self.solve_result.solve
        full = len(solved) == total
        partial = "preview" if imgui._editor_brand() else "warning"
        ui.status(f"{len(solved):,} / {total:,} frames solved", "success" if full else partial)
        ui.progress(len(solved) / total)
        if not full:
            span = f"frames {solved[0]} - {solved[-1]}"
            if retarget_button(f"Zoom to {span}", wide=True):
                self.sequencer._frame_range(solved[0], solved[-1])
        if self.review:
            ui.property_row("Mapped", f"{sources} joints   ·   {len(self.link_mappings)} links")
            ui.property_row("RMSE", f"{solve.initial_position_rmse:.4f} to {solve.position_rmse:.4f} m")
            ui.property_row("Iterations", str(solve.iterations))
            if self.frame not in solved:
                ui.status("Outside the solved range. The robot is in its rest pose.", "warning")
                if retarget_button("Go to solved frame", wide=True):
                    self.sequencer.set_current_frame(solved.start)
        else:
            ui.hint(
                f"RMSE {solve.initial_position_rmse:.4f} -> {solve.position_rmse:.4f} m"
                f"   /   {solve.iterations} iterations"
            )
        if not solve.converged:
            ui.status(
                "Solver did not converge. Check the pose before saving.", "warning"
            )
        if self.review:
            ui.section("Export")
        selected = self.dialogs.save(
            "motion_output",
            "Save motion" if full else "Save excerpt",
            "NPZ motion{.npz}",
            self.motion_output_path_text,
            primary=full,
        )
        if selected:
            self.motion_output_path_text = selected
            self._save_solved_motion()

    def _render_inputs(self):
        brand = imgui._editor_brand()
        row = None if brand or self.review else ui.ButtonRow(("Open source...", "Open pair..."))
        source_asset = robot_asset = None
        if brand or self.review:
            source_asset = (self.source_path.name, "Source") if self.source_motion else (
                "Open source", "Motion   ·   BVH or FBX"
            )
            robot_asset = (self.target_profile.name, "Robot") if self.target_visual else (
                "Open pair", "Robot and link mappings   ·   JSON"
            )
        profile_scale = self.config.source_profile.translation_unit_scale if self.config else None
        chosen = self.source_panel.choose(
            self.dialogs,
            row=row,
            loaded=self.source_motion is not None,
            asset=source_asset,
            layer=self.review.source if self.review else None,
            filters="Motion files{.bvh,.fbx}",
        )
        if chosen:
            self._request_source(chosen, profile_scale)
        path = self.dialogs.choose(
            "pair_config",
            "Open pair",
            "JSON files{.json}",
            retarget_assets_directory() / "ik" / "pairs",
            primary=self.source_motion is not None and self.config is None,
            row=row,
            asset=robot_asset,
            layer=self.review.target if self.review else None,
        )
        if path:
            self.app.files.request("IK", path)
        if self.review:
            self.review.draw_display()
            return
        if not brand:
            ui.property_row("Source", self.source_path.name if self.source_path else "BVH / FBX")
        if self.source_motion is not None:
            scale = self.units.draw(self.source_settings.translation_unit_scale, compact=brand)
            if scale is not None:
                self._request_source(self.source_path, scale)
            if profile_scale is not None and self.source_settings.translation_unit_scale != profile_scale:
                ui.hint(f"Clip override only. The pair profile uses {profile_scale:g}.")
        if not brand:
            ui.property_row("Robot", self.target_profile.name if self.target_profile else "From pair config")
        if self.config is None:
            ui.hint("A pair JSON loads the robot and link mappings together.")
        else:
            ui.property_row("Profile", self.config.source_profile.name)

    def _render_options(self):
        if self.source_panel.render_options():
            self._request_source()
        if self.source_motion is not None:
            factor = quick_scale("Retarget", self._source_multiplier)
            if factor is not None:
                self._multiply_source_scale(factor)
        self.target_profile_path_text = ui.text_input(
            "Robot profile", self.target_profile_path_text
        )
        path = self.dialogs.choose(
            "target_profile",
            "Open profile",
            "JSON files{.json}",
            retarget_assets_directory() / "ik" / "targets",
        )
        ui.same_line_if_fits("Load profile")
        if path:
            self.target_profile_path_text = path
        if retarget_button("Load profile") or path:
            self._try_load_target_profile()
        if self.target_profile is not None:
            ui.property_row("URDF", str(self.target_profile.skeleton))
            ui.property_row("Visual", str(self.target_profile.visual_skeleton))

    def draw_viewport_header(self):
        solved = self._tracked_solution
        if self.source_motion is None:
            step = 0
        elif self.config is None:
            step = 1
        elif (
            not self.link_mappings
            or self._preview_error
            or self._panel_config() is None
        ):
            step = 2
        elif solved is None:
            step = 3
        else:
            step = 5 if self.saved_motion else 4
        mode, overlay = viewport_controls(
            self,
            step,
            overlay=self.overlap_preview,
            ready=solved is not None,
            busy=self._pending_solve is not None,
        )
        if mode is not self.view_mode:
            self._set_view_mode(mode)
        if overlay != self.overlap_preview:
            self.overlap_preview = overlay
            self.frame_requested = True

    def _align_robot(self):
        # Measure the rest pose and the first solved pose independently. Apply
        # only a constant display offset, even when scrubbing an excerpt.
        solved = self._displayed_target[0] is not None
        origin = self._result_origin if solved else self._rest_origin
        if origin is self._robot_origin:
            return
        root = self.app.scene.native.get_prim_at_path(self._target_path)
        if origin is None:
            bottom = imgui._editor_mesh_floor(root, self.app.up_axis)
            origin = np.zeros(3, dtype=np.float32)
            if bottom is not None:
                origin[2] = bottom / self.stage.units_per_meter + self._robot_origin[2]
            if solved:
                origin[:2] = self.solved_q[0, :2]
                self._result_origin = origin
            else:
                self._rest_origin = origin
        root.set_local_translation(ke.Vec3(*-origin))
        self._robot_origin = origin
        self._target_points = self._link_points = None

    def _robot_points(self):
        if self._target_points is None:
            local = np.asarray(self._target_state.compute_global_matrices())[:, :3, 3]
            local -= self._robot_origin
            self._target_points = self.stage.points(local)
        return self._target_points

    def _link_point(self, name):
        # Some fixed URDF links (e.g. a sole) have no separate MJCF body.
        # The mapping view always shows the robot in its rest configuration.
        if self._link_points is None:
            tree = self._target_state.skeleton_tree
            self._link_points = dict(zip(tree.node_names(), self._robot_points()))
            missing = set(self.target_link_names).difference(self._link_points)
            if missing:
                urdf = self.pyroki_model.urdf
                profile = self.target_profile
                if profile.rest_configuration:
                    urdf.update_cfg(
                        dict(zip(profile.joint_order, profile.rest_configuration))
                    )
                root = self.rest_q[:3] - self._robot_origin
                root[0] += self._target_x()
                for link in missing:
                    self._link_points[link] = self.stage.points(
                        root + urdf.get_transform(link)[:3, 3]
                    )
        return self._link_points.get(name)

    def has_joint_selection(self):
        return self.view_mode is RetargetViewMode.EDIT_MAPPING and bool(
            self.selected_source_joint_name or self.selected_target_link_name
        )

    def selection_bounds(self):
        if not self.has_joint_selection():
            return None
        if self._focus_robot and self._target_visible and self.selected_target_link_name:
            point = self._link_point(self.selected_target_link_name)
            if point is not None:
                return joint_bounds(self._robot_points(), point)
        if self.source_visual is not None and self.selected_source_joint_name in self._source_indices:
            points = self.source_visual.points()
            return joint_bounds(points, points[self._source_indices[self.selected_source_joint_name]])
        return None

    def draw_viewport_overlay(self):
        if self.review:
            self.review.draw_labels("Robot", self.overlap_preview)
            return
        has_source = self.source_visual is not None
        has_target = self._target_visible
        if not has_source and not has_target:
            return

        source = "Source" if has_source else ""
        target = "Robot" if has_target else ""
        if has_source and has_target and self.overlap_preview:
            source, target = "Source  +  Robot", ""
        a = b = None
        if self.view_mode is RetargetViewMode.EDIT_MAPPING:
            if has_source and self.selected_source_joint_name in self._source_indices:
                a = ke.Vec3(
                    *self.source_visual.points()[
                        self._source_indices[self.selected_source_joint_name]
                    ]
                )
            if has_target and self.selected_target_link_name:
                point = self._link_point(self.selected_target_link_name)
                if point is not None:
                    b = ke.Vec3(*point)
        ui.viewport_pair(self.app, source, target, a, b)

    def draw_output(self):
        pending = self._pending_solve
        if pending:
            _, start, end, _ = pending.request_key
            ui.section("Solving robot motion")
            ui.property_row("Robot", self.target_profile.name)
            ui.property_row("Frames", f"{start} - {end - 1}")
            ui.property_row("Elapsed", f"{monotonic() - pending.started:.0f} s")
            if pending.progress:
                step = pending.progress[-1]
                ui.progress(step.frames_completed / step.frame_count)
                ui.property_row(
                    "Solved", f"{step.frames_completed} of {step.frame_count} frames"
                )
            else:
                ui.progress()
            ui.hint("You can scrub the source while the robot motion is being solved.")
            return
        if not imgui._editor_brand() and not self.review:
            ui.section("NPZ motion")
        if self.source_motion is not None and self.config is not None:
            self._render_solve_panel(self._tracked_solution)
        elif imgui._editor_brand():
            ui.heading("NPZ motion")
            ui.hint("Open a source motion in Retarget." if self.source_motion is None else
                    "Open a pair JSON to load the robot and its link mappings.")
        else:
            ui.hint("Open a source motion and a robot pair to preview the result.")
        show_status(self.status)

    def draw(self) -> None:
        brand = imgui._editor_brand()
        if self.review:
            ui.section("Motion review")
        elif not brand:
            ui.section("Robot inputs")
        if self._pending_solve:
            ui.status("Solving motion. Editing resumes when the solve finishes.")
            return
        self._render_inputs()
        if self.review:
            self.draw_output()
            if not self.review:
                return
        if self.config is not None:
            if not brand and not self.review:
                ui.section("Pair config")
            row = None if self.review else ui.ButtonRow(("Save config...", "Reset edits"))
            path = self.dialogs.save(
                "output_config",
                "Save config",
                "JSON files{.json}",
                self.output_path_text,
                row=row,
            )
            if path:
                self.save_config(path)
            if row and row.button("Reset edits", "neutral" if brand else "warning",
                          tooltip="Restore link mappings and weights from the pair config"):
                self._reset_all()
            if self._panel_config() != self._saved_config:
                ui.status("Unsaved pair changes", "warning")
        if self.review:
            return
        if imgui._editor_disclosure("Import and robot settings", secondary=True):
            self._render_options()
            if self.source_motion or self.target_profile:
                confirm_clear(self)
        if self.source_motion is None or self.config is None:
            return
        if self.view_mode is not RetargetViewMode.EDIT_MAPPING:
            if not brand:
                ui.hint("Use the timeline to scrub. Switch to Mapping to edit links.")
            return
        if imgui._editor_disclosure("Pair settings", secondary=True):
            self.source_root_joint = ui.text_input(
                "Source root joint", self.source_root_joint
            )
            self.target_root_link = ui.text_input(
                "Robot root link", self.target_root_link
            )
            for title, panel in (
                ("Alignment", self._render_alignment_panel),
                ("Target scale", self._render_scale_panel),
                ("Auxiliary points", self._render_auxiliary_panel),
                ("Alignment and foot shape", self._render_constraints_panel),
                ("Contacts", self._render_contact_panel),
            ):
                if imgui._editor_disclosure(title):
                    panel()
        self._panel_config()
        idx = self.browser.draw(
            self.selected_source_joint_name, self.selected_target_link_name
        )
        if idx is not None:
            self._select_pair(*self.browser.pairs[idx])
