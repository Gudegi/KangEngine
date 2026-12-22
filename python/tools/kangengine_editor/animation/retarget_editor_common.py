"""Shared source-motion plumbing for the angle and IK retarget editors."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import kangengine as ke
from kangengine import imgui
from kangengine.animation.retarget import load_retarget_motion
from kangengine.app.playback_controller import _motion_frame

from ..ui import button as retarget_button


class RetargetViewMode(Enum):
    """Shared high-level viewport modes used by both retarget editors."""

    EDIT_MAPPING = "edit_mapping"
    PREVIEW_SOURCE = "preview_source"
    PREVIEW_RESULT = "preview_result"


def retarget_view_mode_buttons(
    mode: RetargetViewMode,
    *,
    source_available: bool,
    result_available: bool,
) -> RetargetViewMode:
    """Draw the common Mapping/Source/Result mode switch."""

    options = (
        (RetargetViewMode.EDIT_MAPPING, "Mapping", True),
        (RetargetViewMode.PREVIEW_SOURCE, "Source", source_available),
        (RetargetViewMode.PREVIEW_RESULT, "Result", result_available),
    )
    selected = mode
    for index, (candidate, label, enabled) in enumerate(options):
        if index:
            imgui.same_line()
        active = candidate is mode
        if enabled and retarget_button(
            label, "selected" if active else "neutral"
        ):
            selected = candidate
        elif not enabled:
            imgui.text_disabled(label)
    return selected


def dialog_location(value: str) -> tuple[str, str]:
    candidate = Path(value).expanduser()
    if candidate.is_dir():
        return str(candidate), ""
    parent = candidate.parent
    if not parent.is_dir():
        parent = Path.cwd()
    return str(parent.resolve()), candidate.name


def retarget_assets_directory() -> Path:
    return Path(ke.__file__).resolve().parent / "assets" / "retarget"


def retarget_path_input(label: str, value: str) -> tuple[bool, str]:
    imgui.text(label)
    imgui.set_next_item_width(-imgui.calc_text_size("Browse  Load    ")[0] - 14)
    return imgui.input_text(f"##{label}", value)


_COORDINATES = tuple(ke.utils.CoordinateSystem)
_COORDINATE_LABELS = ("Y up / +Z forward", "Y up / -Z forward", "Z up / +X forward")


def coordinates(label, value):
    idx = _COORDINATES.index(value)
    imgui.text(label)
    imgui.same_line()
    if imgui.button(f"{_COORDINATE_LABELS[idx]}##{label}"):
        return _COORDINATES[(idx + 1) % len(_COORDINATES)]
    return value


class RetargetFileDialogs:
    """Small adapter around the shared ImGui file-dialog lifecycle."""

    @staticmethod
    def open_file(key: str, title: str, filters: str, current_value: str = "") -> None:
        directory, _ = dialog_location(current_value)
        ke.imgui.open_file_dialog(key, title, filters, directory)

    @staticmethod
    def open_save(key: str, title: str, filters: str, current_value: str = "") -> None:
        directory, file_name = dialog_location(current_value)
        ke.imgui.open_save_dialog(key, title, filters, directory, file_name)

    @staticmethod
    def selected(key: str) -> str | None:
        finished, selected_path = ke.imgui.display_file_dialog(key)
        return selected_path if finished else None


class RetargetMotionPreview:
    """Own one skeletal preview and its sampled motion state."""

    def __init__(
        self,
        stage,
        material,
        path: str,
        motion,
        *,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        config=None,
        joint_pickable: bool = False,
    ) -> None:
        self.stage = stage
        self.path = path
        self.skin = None
        self.surface = None
        self._rotations = None
        self.motion = motion
        self.offset = tuple(float(value) for value in offset)
        visual_config = ke.visual.SkeletalVisualConfig() if config is None else config
        self.visual = ke.visual.SkeletalVisual.define(
            app=stage.app,
            material=material,
            path=path,
            state=self._sample_display_state(0),
            config=visual_config,
        )
        self.visual.set_bone_pickable(False)
        self.visual.set_joint_pickable(joint_pickable)
        self._displayed_state = (0, self.offset, None, None)

    def joint_from_pick(self, result) -> int | None:
        """Resolve a picked joint-sphere instance to its motion joint index."""

        if result is None or not getattr(result, "hit", False):
            return None
        if int(getattr(result, "handle", -1)) != int(self.visual.joint_handle()):
            return None
        joint = int(getattr(result, "instance_index", -1))
        if not 0 <= joint < self.motion.skeleton_tree.num_joints():
            return None
        return joint

    def _sample_display_state(self, frame: int):
        state = self.motion.frame(frame)
        root = state.root_translation()
        translation = (
            root.x + self.offset[0],
            root.y + self.offset[1],
            root.z + self.offset[2],
        )
        state.set_root_translation(translation)

        # Scene children inherit the stage basis. Only the external skeleton
        # buffer needs the world-space conversion, which mutates this state.
        if self.skin is not None:
            if self._rotations is None:
                self._rotations = self.motion.local_rotations_wxyz()
            self.skin.apply_pose(translation, self._rotations[frame])
        if self.surface is not None:
            self.surface.apply_state(state)
        return self.stage.display_state(state)

    def set_motion(self, motion, *, frame: int = 0) -> None:
        self.motion = motion
        self._rotations = None
        self._displayed_state = None
        self.apply_frame(frame)

    def apply_frame(self, frame: int) -> None:
        frame = max(0, min(int(frame), self.motion.num_frames() - 1))
        key = (frame, self.offset, self.skin, self.surface)
        if key == self._displayed_state:
            return
        self.visual.apply_state(self._sample_display_state(frame))
        self._displayed_state = key

    def apply_time(self, time: float, *, loop: bool = True) -> None:
        self.apply_frame(_motion_frame(self.motion, time, loop))

    def set_visible(self, visible: bool) -> None:
        self.visual.set_visible(visible=visible)
        for child in (self.skin, self.surface):
            if child is not None:
                child.set_visible(visible)

    def set_joint_pickable(self, pickable: bool) -> None:
        self.visual.set_joint_pickable(bool(pickable))

    def remove(self) -> bool:
        for child in (self.skin, self.surface):
            if child is not None:
                child.remove()
        return bool(self.visual.remove())


@dataclass(frozen=True)
class RetargetSourceLoader:
    """Load one clip according to a motion-family profile."""

    profile: ke.animation.MotionSourceProfile
    target_coordinates: ke.animation.CoordinateSystem
    pair_scale: float = 1.0
    required_joints: tuple[str, ...] = ()

    def load(self, path: str | Path):
        motion = load_retarget_motion(
            path,
            self.profile,
            target_coordinate_system=self.target_coordinates,
            pair_scale=self.pair_scale,
        )
        self.validate(motion)
        return motion

    def validate(self, motion) -> None:
        available = set(motion.node_names())
        missing = sorted(set(self.required_joints) - available)
        if missing:
            raise ValueError(
                "motion is incompatible with the source profile; missing joints: "
                + ", ".join(missing)
            )


@dataclass
class RetargetSourceSettings:
    """Source import settings shared by angle and IK retarget editors."""

    coordinate_system: ke.animation.CoordinateSystem = (
        ke.animation.CoordinateSystem.Y_UP_Z_FORWARD
    )
    translation_unit_scale: float = 1.0
    has_armature_joint: bool = False

    @staticmethod
    def default_scale(path: str | Path) -> float:
        return 0.01 if Path(path).suffix.lower() == ".fbx" else 1.0

    def use_file_defaults(self, path: str | Path) -> None:
        self.translation_unit_scale = self.default_scale(path)

    def apply_profile(self, profile: ke.animation.MotionSourceProfile) -> None:
        self.coordinate_system = ke.animation.CoordinateSystem(
            profile.coordinate_system
        )
        self.translation_unit_scale = float(profile.translation_unit_scale)
        self.has_armature_joint = bool(profile.has_armature_joint)

    def profile(self, path: str | Path, *, name: str | None = None):
        source_path = Path(path).expanduser().resolve()
        return ke.animation.MotionSourceProfile(
            name=name or source_path.stem or "source",
            coordinate_system=self.coordinate_system.value,
            translation_unit_scale=self.translation_unit_scale,
            has_armature_joint=self.has_armature_joint,
            reference_skeleton=source_path,
        )

    def render(self, label: str = "Source input") -> None:
        self.coordinate_system = coordinates(label, self.coordinate_system)
        changed, scale = imgui.slider_float(
            f"Import scale##{label}",
            self.translation_unit_scale,
            0.0001,
            100.0,
        )
        if changed:
            self.translation_unit_scale = scale
        _, self.has_armature_joint = imgui.checkbox(
            f"Source has armature joint##{label}", self.has_armature_joint
        )
        imgui.text_wrapped("Removes the top-level container before loading.")


@dataclass(frozen=True)
class RetargetSourcePanelAction:
    load_requested: bool = False
    selected_path: str | None = None
    scale_factor: float | None = None


@dataclass
class RetargetSourcePanel:
    """Shared source-motion import and post-load scale controls."""

    path_text: str = ""
    settings: RetargetSourceSettings | None = None
    dialog_key: str = "source_motion"

    def __post_init__(self) -> None:
        if self.settings is None:
            self.settings = RetargetSourceSettings()
            if self.path_text:
                self.settings.use_file_defaults(self.path_text)

    def clear(self) -> None:
        self.path_text = ""
        self.settings = RetargetSourceSettings()

    def render(
        self,
        dialogs: RetargetFileDialogs,
        *,
        label: str,
        loaded: bool,
        current_scale: float | None = None,
        filters: str = "Motion files{.bvh,.fbx,.npz,.npy,.pkl}",
        use_file_scale_on_select: bool = True,
    ) -> RetargetSourcePanelAction:
        assert self.settings is not None
        self.settings.render(f"{label} input")
        _, self.path_text = retarget_path_input(label, self.path_text)
        imgui.same_line()
        if retarget_button(f"Browse##{self.dialog_key}"):
            dialogs.open_file(
                self.dialog_key,
                f"Select {label}",
                filters,
                self.path_text,
            )
        imgui.same_line()
        load_requested = retarget_button(f"Load##{self.dialog_key}", "primary")

        selected_path = dialogs.selected(self.dialog_key)
        if selected_path is not None:
            self.path_text = selected_path
            if use_file_scale_on_select:
                self.settings.use_file_defaults(selected_path)

        scale_factor = None
        if loaded:
            scale_text = "?" if current_scale is None else f"{current_scale:g}"
            imgui.text(f"Source quick scale: {scale_text}")
            imgui.same_line()
            factors = (100.0, 10.0, 0.1, 0.01)
            for index, factor in enumerate(factors):
                if retarget_button(
                    f"x{factor:g}##{self.dialog_key}_quick_scale_{factor:g}"
                ):
                    scale_factor = factor
                if index != len(factors) - 1:
                    imgui.same_line()

        return RetargetSourcePanelAction(
            load_requested=load_requested,
            selected_path=selected_path,
            scale_factor=scale_factor,
        )


def validate_same_skeleton(reference, candidate) -> None:
    if candidate.node_names() != reference.node_names():
        raise ValueError("replacement motion joint names differ from the loaded motion")
    if candidate.parent_indices() != reference.parent_indices():
        raise ValueError("replacement motion hierarchy differs from the loaded motion")


__all__ = [
    "RetargetFileDialogs",
    "RetargetMotionPreview",
    "RetargetSourceLoader",
    "RetargetSourcePanel",
    "RetargetSourcePanelAction",
    "RetargetSourceSettings",
    "RetargetViewMode",
    "dialog_location",
    "retarget_button",
    "retarget_path_input",
    "retarget_view_mode_buttons",
    "retarget_assets_directory",
    "validate_same_skeleton",
]
