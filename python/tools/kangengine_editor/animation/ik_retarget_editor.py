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
from dataclasses import replace
from operator import attrgetter
from pathlib import Path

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

from .preview_stage import PreviewStage
from .retarget_editor_common import (
    RetargetFileDialogs,
    RetargetMotionPreview,
    RetargetSourceLoader,
    RetargetSourcePanel,
    RetargetSourceSettings,
    RetargetViewMode,
    retarget_assets_directory,
    retarget_button,
    retarget_path_input,
    retarget_view_mode_buttons,
    validate_same_skeleton,
)


_TARGET_COORDINATES = ke.animation.CoordinateSystem.Z_UP_X_FORWARD
_PREVIEW_OFFSET = 1.25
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
    changed, weight = imgui.slider_float(label, value, 0.0, 10.0)
    return weight if changed else value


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
        self.selected_auxiliary = -1
        self.new_source_joint = ""
        self.new_target_link = ""
        self.new_pair_first = ""
        self.new_pair_second = ""
        self.new_region_name = ""
        self.target_link_names = ()
        self.pyroki_model = None
        self._solver_topology_key = None
        self.motion_output_path_text = "ik_retargeted_motion.npz"
        self.confirm_clear_all = False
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
        self.status = "Load an IK pair config, then choose a source motion."

    @property
    def frame(self) -> int:
        return self.sequencer.current_frame()

    def _clear_solution(self) -> None:
        self.solve_result = None
        self.solved_q = None
        self._solved_request_key = None
        self._displayed_target = None
        self._sync_solution()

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

    def setup(self) -> None:
        self.stage = PreviewStage(self.app, "IK", ke.UpAxis.Z)
        self.stage.set_camera([5.0, -8.0, 3.0], [0.0, 0.0, 1.0])
        self.app.create_standard_materials()
        if self.config_path_text:
            self._try_load_config()
        elif self.source_path_text:
            self._try_load_source_motion()

    def _sync_source_visual(self) -> None:
        source = self._scaled_source()
        self.source_visual.offset = (self._source_x(), 0.0, 0.0)
        if self.source_visual.motion is source:
            self.source_visual.apply_frame(self.frame)
        else:
            self.source_visual.set_motion(source, frame=self.frame)

    def _build_source_visual(self, path, motion):
        return RetargetMotionPreview(
            self.stage,
            self.app.standard_materials.pbr,
            path,
            motion,
            offset=(self._source_x(), 0.0, 0.0),
            config=ke.visual.SkeletalVisualConfig(
                bone_color=ke.Vec4(0.25, 0.65, 1.0, 1.0),
                joint_color=ke.Vec4(1.0, 0.82, 0.2, 1.0),
                joint_radius=0.035,
                show_joints=True,
            ),
            joint_pickable=True,
        )

    def _apply_view_mode(self, mode: RetargetViewMode) -> None:
        if mode is self.view_mode:
            return
        transition = (self.view_mode, mode)
        if self.source_visual is not None and RetargetViewMode.EDIT_MAPPING in transition:
            self.source_visual.set_joint_pickable(mode is RetargetViewMode.EDIT_MAPPING)
        if self.target_visual is not None and RetargetViewMode.PREVIEW_SOURCE in transition:
            self.target_visual.set_visible(mode is not RetargetViewMode.PREVIEW_SOURCE)
        self.view_mode = mode

    def _set_view_mode(self, mode: RetargetViewMode) -> None:
        if mode is RetargetViewMode.PREVIEW_RESULT and self._sync_solution() is None:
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
            return self._build_source_visual(f"{path}/Skeleton", scaled)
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
            self._show_target_pose(target, mapper, rest_q, x)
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
        self.rest_q = rest_q
        self.target_visual = target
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
        loader = self._source_loader(source_path, self.config, self.source_settings)
        motion = loader.load(source_path)
        if self.source_motion is not None:
            validate_same_skeleton(self.source_motion, motion)
        preview = self._stage_source(motion, self._source_multiplier)
        self._install_source(source_path, motion, preview)

    def _install_source(self, source_path, motion, preview):
        if self.source_motion is not None:
            self._release_source()
            self._clear_solution()
        # New previews already start visible and pickable in mapping mode.
        self._apply_view_mode(RetargetViewMode.EDIT_MAPPING)
        self.source_path = source_path
        self.source_path_text = str(source_path)
        self.source_motion = motion
        self.source_visual = preview
        self._scaled_key = (motion, self._source_multiplier)
        self._scaled_motion = preview.motion
        self.app.playback_controller.add_target(self.sequencer)
        self.sequencer.set_motion("Source", motion.num_frames(), motion.fps())
        self.sequencer.set_playing(False)
        self._preview_config = self._preview_key = None
        self.status = f"Loaded source motion: {source_path.name}"

    def _try_load_source_motion(self) -> None:
        try:
            self._load_source_motion(self.source_path_text)
        except Exception as error:
            self.status = f"Source load failed: {error}"

    def _release_loaded_assets(self) -> None:
        self.sequencer.clear_motions()
        self.app.playback_controller.remove_target(self.sequencer)
        self.clear_debug()
        self._config_inputs = self._cached_config = None
        self._preview_config = None
        self._preview_key = self._target_preview_positions = None
        self._preview_error = ""
        self._release_source()
        self._release_target()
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
            self._target_path = None

    def _load_target_profile(self, path: str | Path) -> None:
        profile_path = Path(path).expanduser().resolve()
        profile = ke.animation.IKTargetProfile.load(profile_path)
        self._create_target(profile, profile_path)
        self.status = f"Loaded target profile: {profile.name}"

    def _try_load_target_profile(self) -> None:
        try:
            self._load_target_profile(self.target_profile_path_text)
        except Exception as error:
            self.status = f"Target profile load failed: {error}"

    def _load_config(self, path: str | Path) -> None:
        config_path = Path(path).expanduser().resolve()
        config = ke.animation.IKRetargetConfig.load(config_path)
        settings = RetargetSourceSettings()
        settings.apply_profile(config.source_profile)
        source = None
        if self.source_path_text:
            source_path = Path(self.source_path_text).expanduser().resolve()
            source = self._source_loader(source_path, config, settings).load(source_path)
        preview = self._create_target(
            config.target_profile, config.target_profile_path, pair=config, source=source
        )
        self._saved_config = config
        self.config_path_text = str(config_path)
        self.source_panel.settings = settings
        self.default_region_scales = {
            name: tuple(values) for name, values in config.region_scales.items()
        }
        self.default_root_scale = config.root_position_scale
        self._reset_all()
        self.selected_mapping = -1
        self.selected_source_joint_name = None
        self.selected_target_link_name = None
        self.selected_auxiliary = -1
        if source is not None:
            self._install_source(source_path, source, preview)
        else:
            self.status = f"Loaded config: {config_path.name}; choose a source motion."

    def _try_load_config(self) -> None:
        try:
            self._load_config(self.config_path_text)
        except Exception as error:
            self.status = f"Config load failed: {error}"

    def _try_save(self) -> None:
        try:
            self._save()
        except Exception as error:
            self.status = f"Config save failed: {error}"

    @staticmethod
    def _show_target_pose(visual, mapper, q, x):
        pose = q.copy()
        pose[0] += x
        visual.apply_state(mapper.to_skeleton_state(pose))

    def _apply_target_pose(self, q=None) -> None:
        if self.target_visual is None:
            return
        x = self._target_x()
        key = (None if q is None else self.frame, x)
        if key == self._displayed_target:
            return
        self._show_target_pose(
            self.target_visual, self.mapper, self.rest_q if q is None else q, x
        )
        self._displayed_target = key

    def _save(self) -> None:
        if self.config is None:
            self.status = "Load an IK retarget config before saving."
            return
        if not self.output_path_text.strip():
            self.status = "Choose an output config path before saving."
            return
        config = self._working_config()
        output_path = Path(self.output_path_text).expanduser().resolve()
        config.save(output_path)
        self._saved_config = config
        self.output_path_text = str(output_path)
        self.status = f"Saved {output_path}"
        print(self.status)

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
        self._reset_source()
        self.region_scales = dict(self.default_region_scales)
        self.root_scale = self.default_root_scale
        self.root_height_offset = float(self.config.root_height_offset)
        self.source_root_joint = self.config.source_root_joint
        self.target_root_link = self.config.target_root_link
        self.link_mappings = list(self.config.link_mappings)
        self.auxiliary_points = list(self.config.auxiliary_points)
        self.local_alignment_pairs = list(self.config.local_alignment_pairs)
        self.foot_shape_pairs = list(self.config.foot_shape_pairs)
        self.contact_links = list(self.config.contact_links)
        self.status = "All scale values reset to config defaults."

    def _current_config(self):
        # Compare live lists before packing the immutable solver input.
        values = _config_values(self)
        if self._config_inputs != values:
            self._config_inputs = tuple(
                value.copy() if isinstance(value, (dict, list)) else value
                for value in values
            )
            base, scale, root_scale, *fields = values
            try:
                self._cached_config = replace(
                    base,
                    translation_scale=scale,
                    root_position_scale=root_scale,
                    **{
                        name: tuple(value) if isinstance(value, list) else value
                        for name, value in zip(_CONFIG_FIELDS, fields)
                    },
                )
            except ValueError as error:
                self._cached_config = None
                self._config_error = str(error)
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
        for axis, axis_name in enumerate("xyz"):
            changed, component = imgui.slider_float(
                f"{label} {axis_name}",
                float(result[axis]),
                minimum,
                maximum,
            )
            if changed:
                result[axis] = float(component)
        return tuple(result)

    def _quat_controls(self, label: str, value) -> tuple[float, float, float, float]:
        result = list(value)
        for index, component_name in enumerate("wxyz"):
            changed, component = imgui.slider_float(
                f"{label} {component_name}", float(result[index]), -1.0, 1.0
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
        return 0.0 if self.overlap_preview else -_PREVIEW_OFFSET

    def _target_x(self) -> float:
        return 0.0 if self.overlap_preview else _PREVIEW_OFFSET

    def _scaled_source(self):
        ratio = self._source_multiplier
        key = (self.source_motion, ratio)
        if key != self._scaled_key:
            self._scaled_motion = ke.animation.scale_skeleton_motion(
                self.source_motion, ratio
            )
            self._scaled_key = key
        return self._scaled_motion

    def _update_target_preview(self) -> None:
        config = self._current_config()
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
        self.app.log_debug_points(
            f"{self.stage.path}/scaled_targets", self.stage.points(points), _TARGET_COLOR, 11.0
        )
        self._displayed_points = key

    def _source_slice(self, start: int, end: int):
        source = self._scaled_source()
        return source._slice(
            start, end, motion_name=f"{source.motion_name()}_{start:06d}_{end:06d}",
        )

    def _solve(self, *, start: int, count: int | None) -> None:
        if self.source_motion is None or self.config is None:
            self.status = "Load a config and source motion before solving."
            return
        try:
            from kangengine.adapters.pyroki import (
                PyrokiTrajectoryIKConfig,
                retarget_motion_offline,
                validate_profile,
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
            validate_profile(config, self.pyroki_model)
            topology_key = (
                end - start,
                tuple(mapping.target_link for mapping in config.link_mappings),
                tuple(point.target_link for point in config.auxiliary_points),
                tuple(config.local_alignment_pairs),
                tuple(config.foot_shape_pairs),
                tuple(config.contact_links) if self.detect_contacts else (),
                any(mapping.rotation_weight > 0.0 for mapping in config.link_mappings),
            )
            if (
                self._solver_topology_key is not None
                and topology_key != self._solver_topology_key
            ):
                import jax

                self._clear_solution()
                jax.clear_caches()
                gc.collect()
            self._solver_topology_key = topology_key
            source = self._source_slice(start, end)
            self.status = f"Solving {source.num_frames()} frame(s)..."
            result = retarget_motion_offline(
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
            )
            self.solve_result = result
            self.solved_q = result.motion.q
            self._solved_request_key = request_key
            self._displayed_target = None
            self._preview_solution(start)
            solve = result.solve
            self.status = (
                f"Solved {result.motion.num_frames()} frame(s): "
                f"RMSE {solve.initial_position_rmse:.4f} → "
                f"{solve.position_rmse:.4f} m, iterations={solve.iterations}, "
                f"converged={solve.converged}"
            )
        except Exception as error:
            self.status = f"IK solve failed: {error}"

    def _sync_solution(self) -> range | None:
        solved = self._solution_range()
        if solved is None and self.view_mode is RetargetViewMode.PREVIEW_RESULT:
            self._apply_view_mode(RetargetViewMode.EDIT_MAPPING)
        if solved != self._tracked_solution:
            self._set_solution_tracks(solved)
            self._tracked_solution = solved
        return solved

    def _set_solution_tracks(self, solved: range | None) -> None:
        if solved is None:
            self.sequencer._set_key_tracks([])
            return

        # An IK sample corresponds to exactly one source frame. Keep the
        # original clock and loop bounds when solving only a subrange.
        self.sequencer._set_key_tracks(
            [
                (
                    "Source",
                    ke.Vec4(*ke.preset_rgba(ke.ColorType.PASTEL_SKY)),
                    [(0, self.source_motion.num_frames() - 1)],
                ),
                (
                    "IK Result",
                    ke.Vec4(*ke.preset_rgba(ke.ColorType.PASTEL_GREEN)),
                    [(solved[0], solved[-1])],
                ),
            ]
        )

    def _preview_solution(self, start: int) -> None:
        self.sequencer.set_current_frame(start)
        self._set_view_mode(RetargetViewMode.PREVIEW_RESULT)

    def _save_solved_motion(self) -> None:
        if self._solution_range() is None:
            self.status = "Solve an IK motion before saving it."
            return
        try:
            path = Path(self.motion_output_path_text).expanduser().resolve()
            saved = ke.animation.save_articulation_motion_npz(
                self.solve_result.motion, path
            )
            self.motion_output_path_text = str(saved)
            self.status = f"Saved IK motion: {saved}"
        except Exception as error:
            self.status = f"IK motion save failed: {error}"

    def _solution_range(self):
        if self._solved_request_key is None:
            return None
        config, start, end, contacts = self._solved_request_key
        if contacts != self.detect_contacts:
            return None
        if config != self._current_config():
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
        if self._displayed_points is not None:
            self.app.clear_debug_points(f"{self.stage.path}/scaled_targets")
            self._displayed_points = None

    def pre_render(self) -> None:
        if self.source_motion is None:
            self._apply_target_pose()
            return
        self.sequencer._advance(self.app.get_delta_time())
        solved = self._sync_solution()
        if self.source_visual is not None:
            self._sync_source_visual()
        try:
            if (
                self.config is None
                or self.view_mode is not RetargetViewMode.EDIT_MAPPING
            ):
                self.clear_debug()
            else:
                self._update_target_preview()
        except Exception as error:
            self.clear_debug()
            self._preview_error = f"Target preview unavailable: {error}"
        if self.view_mode is RetargetViewMode.PREVIEW_RESULT and self.frame in solved:
            self._apply_target_pose(self.solved_q[self.frame - solved.start])
        else:
            self._apply_target_pose()

    def on_ray_picked(self, result) -> None:
        if (
            self.view_mode is RetargetViewMode.EDIT_MAPPING
            and self.source_visual is not None
            and self.source_motion is not None
        ):
            joint = self.source_visual.joint_from_pick(result)
            if joint is not None:
                name = self.source_motion.skeleton_tree.node_name(joint)
                self.selected_source_joint_name = name
                self.new_source_joint = name
                self.status = f"Selected source joint: {name}"
                return
        if (
            self.view_mode is RetargetViewMode.EDIT_MAPPING
            and result.hit
            and result.prim
        ):
            binding = result.prim.get_articulation_binding_component()
            if (
                binding
                and binding.articulation_root_path == self._target_path
                and binding.body_name in self.target_link_names
            ):
                self.selected_target_link_name = self.new_target_link = (
                    binding.body_name
                )
                self.status = f"Selected target link: {binding.body_name}"

    def _clear_all(self) -> None:
        self._release_loaded_assets()
        self.config = self._saved_config = None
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
        self.status = "Editor cleared. Load an IK pair config to begin."

    def _render_alignment_panel(self) -> None:
        imgui.separator()
        imgui.text("1. Source / Target Alignment")
        _, self.overlap_preview = imgui.checkbox(
            "overlay source and target", self.overlap_preview
        )
        changed, frame = imgui.slider_float(
            "source frame",
            float(self.frame),
            0.0,
            float(max(0, self.source_motion.num_frames() - 1)),
        )
        if changed:
            self.sequencer.set_current_frame(round(frame))
        changed, scale_multiplier = imgui.slider_float(
            "source scale multiplier", self._source_multiplier, 0.01, 100.0
        )
        if changed:
            self._source_multiplier = scale_multiplier
        changed, root_height = imgui.slider_float(
            "root height offset", self.root_height_offset, -0.5, 0.5
        )
        if changed:
            self.root_height_offset = float(root_height)
        imgui.text(
            f"frame {self.frame}/{self.source_motion.num_frames() - 1} | "
            f"{self.source_motion.fps():g} fps | pair scale {self.source_scale:.6g}"
        )
        if retarget_button("Reset source alignment", "warning"):
            self._reset_source()

    def _render_mapping_panel(self) -> None:
        imgui.separator()
        imgui.text("2. Link Mapping")
        _, self.source_root_joint = imgui.input_text(
            "source root joint", self.source_root_joint
        )
        _, self.target_root_link = imgui.input_text(
            "target root link", self.target_root_link
        )
        imgui.text("Source joints")
        imgui.same_line()
        imgui.text("                              Target links")
        imgui.begin_child(
            "ik_source_joint_list",
            440.0,
            220.0,
            True,
            imgui.WindowFlags_HorizontalScrollbar,
        )
        mapped_from_source = {
            mapping.source_joint: mapping.target_link for mapping in self.link_mappings
        }
        for source_name in self.source_motion.node_names():
            mapped = mapped_from_source.get(source_name)
            label = f"{source_name} -> {mapped}" if mapped is not None else source_name
            if imgui.selectable(
                f"{label}##ik_source_{source_name}",
                self.selected_source_joint_name == source_name,
            ):
                self.selected_source_joint_name = source_name
                self.new_source_joint = source_name
        imgui.end_child()
        imgui.same_line()
        imgui.begin_child(
            "ik_target_link_list",
            440.0,
            220.0,
            True,
            imgui.WindowFlags_HorizontalScrollbar,
        )
        mapped_to_target = {
            mapping.target_link: mapping.source_joint for mapping in self.link_mappings
        }
        for target_name in self.target_link_names:
            mapped = mapped_to_target.get(target_name)
            label = f"{target_name} <- {mapped}" if mapped is not None else target_name
            if imgui.selectable(
                f"{label}##ik_target_{target_name}",
                self.selected_target_link_name == target_name,
            ):
                self.selected_target_link_name = target_name
                self.new_target_link = target_name
        imgui.end_child()
        selected_source = self.selected_source_joint_name or "<none>"
        selected_target = self.selected_target_link_name or "<none>"
        imgui.text(f"Selected: {selected_source} -> {selected_target}")
        if retarget_button("Map Pair", "primary"):
            if (
                self.selected_source_joint_name is None
                or self.selected_target_link_name is None
            ):
                self.status = "Select one source joint and one target link first."
            else:
                source_name = self.selected_source_joint_name
                target_name = self.selected_target_link_name
                retained = [
                    mapping
                    for mapping in self.link_mappings
                    if mapping.source_joint != source_name
                    and mapping.target_link != target_name
                ]
                previous = next(
                    (
                        mapping
                        for mapping in self.link_mappings
                        if mapping.source_joint == source_name
                    ),
                    None,
                )
                retained.append(
                    ke.animation.IKEffectorMapping(source_name, target_name)
                    if previous is None
                    else replace(previous, target_link=target_name)
                )
                self.link_mappings = retained
                self.selected_mapping = len(retained) - 1
                self.status = f"Mapped {source_name} -> {target_name}"
        imgui.begin_child("ik_link_mappings", 0.0, 190.0, True)
        for index, mapping in enumerate(self.link_mappings):
            label = f"{mapping.source_joint} -> {mapping.target_link}"
            if imgui.selectable(
                f"{label}##mapping_{index}", self.selected_mapping == index
            ):
                self.selected_mapping = index
        imgui.end_child()
        if 0 <= self.selected_mapping < len(self.link_mappings):
            mapping = self.link_mappings[self.selected_mapping]
            _, source_joint = imgui.input_text(
                "source joint##mapping", mapping.source_joint
            )
            _, target_link = imgui.input_text(
                "target link##mapping", mapping.target_link
            )
            _, region = imgui.input_text("region##mapping", mapping.region or "")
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
                    source_joint=source_joint,
                    target_link=target_link,
                    region=region or None,
                    position_weight=position_weight,
                    rotation_weight=rotation_weight,
                    position_scale=position_scale,
                    position_offset=position_offset,
                    rotation_offset_wxyz=rotation_offset,
                )
            except ValueError as error:
                self.status = f"Mapping edit rejected: {error}"
            if retarget_button("Remove selected mapping", "danger"):
                self.link_mappings.pop(self.selected_mapping)
                self.selected_mapping = -1
        _, self.new_source_joint = imgui.input_text(
            "new source joint", self.new_source_joint
        )
        _, self.new_target_link = imgui.input_text(
            "new target link", self.new_target_link
        )
        if retarget_button("Add mapping", "success"):
            try:
                self.link_mappings.append(
                    ke.animation.IKEffectorMapping(
                        self.new_source_joint, self.new_target_link
                    )
                )
                self.selected_mapping = len(self.link_mappings) - 1
            except Exception as error:
                self.status = f"Mapping add failed: {error}"

    def _render_scale_panel(self) -> None:
        imgui.separator()
        imgui.text("3. Target Scale")
        imgui.text("Cyan points show the current scaled IK targets.")
        remove_region = None
        for name, values in tuple(self.region_scales.items()):
            self.region_scales[name] = self._scale3_controls(name, values)
            if retarget_button(f"Remove region##{name}", "danger"):
                remove_region = name
        if remove_region is not None:
            del self.region_scales[remove_region]
        _, self.new_region_name = imgui.input_text("new region", self.new_region_name)
        imgui.same_line()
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
        imgui.separator()
        imgui.text("4. Auxiliary Points")
        imgui.begin_child("ik_auxiliary_points", 0.0, 130.0, True)
        for index, point in enumerate(self.auxiliary_points):
            if imgui.selectable(
                f"{point.name}: {point.source_joint} -> {point.target_link}##aux_{index}",
                self.selected_auxiliary == index,
            ):
                self.selected_auxiliary = index
        imgui.end_child()
        if 0 <= self.selected_auxiliary < len(self.auxiliary_points):
            point = self.auxiliary_points[self.selected_auxiliary]
            _, name = imgui.input_text("name##aux", point.name)
            _, source_joint = imgui.input_text("source joint##aux", point.source_joint)
            _, target_link = imgui.input_text("target link##aux", point.target_link)
            _, region = imgui.input_text("region##aux", point.region or "")
            source_offset = self._vec3_controls(
                "source offset", point.source_offset, minimum=-1.0, maximum=1.0
            )
            target_offset = self._vec3_controls(
                "target offset", point.target_offset, minimum=-1.0, maximum=1.0
            )
            weight = _weight_slider("weight##aux", point.weight)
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
                        source_joint=self.new_source_joint,
                        target_link=self.new_target_link,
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
            imgui.text(f"{pair[0]} -> {pair[1]}")
            imgui.same_line()
            if retarget_button(f"Remove##{label}_{index}", "danger"):
                remove = index
        if remove is not None:
            values.pop(remove)

    def _render_constraints_panel(self) -> None:
        imgui.separator()
        imgui.text("5. Alignment / Foot Shape")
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
        imgui.same_line()
        if retarget_button("Add foot shape", "success"):
            self.foot_shape_pairs.append((self.new_pair_first, self.new_pair_second))

    def _render_contact_panel(self) -> None:
        imgui.separator()
        imgui.text("6. Contacts")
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

    def _render_solve_panel(self) -> None:
        imgui.separator()
        imgui.text("7. Solve / Preview")
        if retarget_button("Preview Current Frame", "primary"):
            self._solve(start=self.frame, count=1)
        imgui.same_line()
        if retarget_button("Solve 100 Frames", "primary"):
            self._solve(start=self.frame, count=100)
        if retarget_button("Solve Full Motion", "success"):
            self._solve(start=0, count=None)
        solved = self._sync_solution()
        if solved is not None:
            solve = self.solve_result.solve
            imgui.text_wrapped(
                f"RMSE {solve.initial_position_rmse:.4f} -> "
                f"{solve.position_rmse:.4f} m | iterations {solve.iterations} | "
                f"converged {solve.converged}"
            )
            _, self.motion_output_path_text = imgui.input_text(
                "Motion output", self.motion_output_path_text
            )
            imgui.same_line()
            if retarget_button("Browse##motion_output"):
                self.dialogs.open_save(
                    "motion_output",
                    "Save IK Articulation Motion",
                    "NPZ motion{.npz}",
                    self.motion_output_path_text,
                )
            selected = self.dialogs.selected("motion_output")
            if selected is not None:
                self.motion_output_path_text = selected
                self._save_solved_motion()
            if retarget_button("Save Solved Motion", "success"):
                self._save_solved_motion()

    def draw(self) -> None:
        if retarget_button("Clear All", "danger"):
            self.confirm_clear_all = True
        if self.confirm_clear_all:
            imgui.same_line()
            imgui.text("Remove config, source, target, preview, and solved motion?")
            if retarget_button("Confirm Clear All", "danger"):
                self._clear_all()
            imgui.same_line()
            if retarget_button("Cancel Clear"):
                self.confirm_clear_all = False
        imgui.separator()
        imgui.text("1. Source Motion")
        source_action = self.source_panel.render(
            self.dialogs,
            label="Source motion",
            loaded=self.source_motion is not None,
            current_scale=(
                None
                if self.source_motion is None
                else self._source_multiplier
            ),
            filters="Motion files{.bvh,.fbx}",
            use_file_scale_on_select=self.config is None,
        )
        if source_action.load_requested:
            self._try_load_source_motion()
        if source_action.selected_path is not None:
            self.status = "Source selected. Review import settings, then load it."
        if source_action.scale_factor is not None:
            self._multiply_source_scale(source_action.scale_factor)
        imgui.separator()
        imgui.text("2. Target Profile")
        _, self.target_profile_path_text = retarget_path_input(
            "Target profile", self.target_profile_path_text
        )
        imgui.same_line()
        if retarget_button("Browse##target_profile"):
            self.dialogs.open_file(
                "target_profile",
                "Select IK Target Profile",
                "JSON files{.json}",
                str(retarget_assets_directory() / "ik" / "targets"),
            )
        imgui.same_line()
        if retarget_button("Load##target_profile", "primary"):
            self._try_load_target_profile()
        selected_path = self.dialogs.selected("target_profile")
        if selected_path is not None:
            self.target_profile_path_text = selected_path
            self.status = "Target profile selected. Load it when ready."
        if self.target_profile is not None:
            imgui.text(f"Robot: {self.target_profile.name}")
            imgui.text_wrapped(f"Kinematics (URDF): {self.target_profile.skeleton}")
            imgui.text_wrapped(
                f"Visual/articulation: {self.target_profile.visual_skeleton}"
            )
        imgui.separator()
        imgui.text("3. Pair Config")
        _, self.config_path_text = retarget_path_input(
            "Pair config", self.config_path_text
        )
        imgui.same_line()
        if retarget_button("Browse##pair_config"):
            self.dialogs.open_file(
                "pair_config",
                "Select IK Retarget Config",
                "JSON files{.json}",
                str(retarget_assets_directory()),
            )
        imgui.same_line()
        if retarget_button("Load##pair_config", "primary"):
            self._try_load_config()
        selected_path = self.dialogs.selected("pair_config")
        if selected_path is not None:
            self.config_path_text = selected_path
            self.status = "Pair config selected. Load it when ready."

        imgui.separator()
        selected_mode = retarget_view_mode_buttons(
            self.view_mode,
            source_available=self.source_motion is not None,
            result_available=self._solution_range() is not None,
        )
        if selected_mode is not self.view_mode:
            self._set_view_mode(selected_mode)
        imgui.text_disabled("Edit Mapping enables picking; previews are read-only.")

        if self.config is None:
            imgui.text_wrapped(self.status)
            return

        imgui.text(
            f"Motion profile: {self.config.source_profile.name}  "
            f"({self.config.source_profile.coordinate_system})"
        )
        if self.source_motion is None:
            imgui.text_wrapped(self.status)
            return

        self._render_alignment_panel()
        self._render_mapping_panel()
        self._render_scale_panel()
        self._render_auxiliary_panel()
        self._render_constraints_panel()
        self._render_contact_panel()
        self._render_solve_panel()
        imgui.separator()
        imgui.text("8. Save Pair Config")
        if retarget_button("Reset all", "warning"):
            self._reset_all()
        imgui.separator()
        _, self.output_path_text = imgui.input_text(
            "Output config", self.output_path_text
        )
        imgui.same_line()
        if retarget_button("Browse##output_config"):
            self.dialogs.open_save(
                "output_config",
                "Save IK Retarget Config",
                "JSON files{.json}",
                self.output_path_text,
            )
        selected_path = self.dialogs.selected("output_config")
        if selected_path is not None:
            self.output_path_text = selected_path
            self._try_save()
        if retarget_button("Save IK retarget config", "success"):
            self._try_save()
        imgui.separator()
        if self._preview_error and self.view_mode is RetargetViewMode.EDIT_MAPPING:
            imgui.text_wrapped(self._preview_error)
        imgui.text_wrapped(self.status)
