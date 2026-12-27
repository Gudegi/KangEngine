"""Shared source-motion plumbing for the angle and IK retarget editors."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
from functools import cache
from pathlib import Path

import numpy as np

import kangengine as ke
from kangengine import imgui
from kangengine.animation.retarget.io import _source_coordinates, _source_options
from kangengine.app.playback_controller import _motion_frame

from .. import ui
from .clip_loading import LoadedClip, default_scale
from .preview_stage import frame_preview
from ..ui import button as retarget_button, same_line_if_fits


PREVIEW_FRAMES = 100
JOINT_RADIUS = 0.019
PREVIEW_OFFSET = 1.1


class RetargetViewMode(Enum):
    """Shared high-level viewport modes used by both retarget editors."""

    EDIT_MAPPING = "edit_mapping"
    PREVIEW_SOURCE = "preview_source"
    PREVIEW_RESULT = "preview_result"


def retarget_view_mode_buttons(
    mode: RetargetViewMode,
    *,
    result_available: bool,
) -> RetargetViewMode:
    """Draw the common Mapping/Source/Result mode switch."""

    options = (
        (RetargetViewMode.EDIT_MAPPING, "Mapping", True),
        (RetargetViewMode.PREVIEW_SOURCE, "Source", True),
        (RetargetViewMode.PREVIEW_RESULT, "Result", result_available),
    )
    selected = mode
    row = ui.ButtonRow(("Mapping", "Source", "Result"), stretch=False)
    for candidate, label, enabled in options:
        imgui.begin_disabled(not enabled)
        if row.button(label, "selected" if candidate is mode else "neutral"):
            selected = candidate
        imgui.end_disabled()
    return selected


def dialog_location(value: str) -> tuple[str, str]:
    candidate = Path(value).expanduser()
    if candidate.is_dir():
        return str(candidate), ""
    parent = candidate.parent
    if not parent.is_dir():
        parent = Path.cwd()
    return str(parent.resolve()), candidate.name


@cache
def retarget_assets_directory() -> Path:
    return Path(ke.__file__).resolve().parent / "assets" / "retarget"


def config_output_path(path: Path, method: str) -> Path:
    suffix = f"_{method}_retarget.json"
    if path.name.endswith(suffix):
        return path
    name = path.stem if path.suffix.lower() == ".json" else path.name
    return path.with_name(name + suffix)


def confirm_clear(editor):
    if retarget_button("Clear all", "danger"):
        editor.confirm_clear_all = True
    if editor.confirm_clear_all:
        ui.hint("Discard all inputs, mapping and results?")
        if retarget_button("Discard all", "danger"):
            editor.app.loading.cancel()
            editor._clear_all()
        same_line_if_fits("Cancel")
        if retarget_button("Cancel"):
            editor.confirm_clear_all = False


class PairBrowser:
    """Keep the full names for edits while showing compact skeleton labels."""

    def __init__(self):
        self.table = ui.MappingList()
        self.search = ""
        self.rows = []
        self.pairs = []
        self._mapping = None

    def update(self, motion, targets, mapping):
        # Rebuild only when inputs change, including in-place mapping edits.
        if (
            self._mapping == mapping
            and self.motion is motion
            and self.targets is targets
        ):
            return
        self.motion = motion
        self.targets = targets
        self._mapping = mapping.copy()
        sources = motion.node_names()
        if isinstance(mapping, dict):
            pairs = list(mapping.items())
        else:
            pairs = [(m.source_joint, m.target_link) for m in mapping]
        by_source = {a for a, _ in pairs}
        by_target = Counter(b for _, b in pairs)
        self.owners = {b: a for a, b in pairs}
        available = set(sources)
        valid_targets = set(targets)
        self.pairs = pairs + [(a, "") for a in sources if a not in by_source]
        self.rows = [
            (
                a.rsplit(":", 1)[-1],
                b.rsplit(":", 1)[-1],
                a not in available
                or (bool(b) and b not in valid_targets)
                or by_target[b] > 1,
            )
            for a, b in self.pairs
        ]
        self.issues = sum(row[2] for row in self.rows)
        self.mapped = len(by_source)
        self.missing = len(self.rows) - len(pairs)

    def draw(self, source, target):
        ui.section("Joint map")
        if isinstance(self._mapping, dict):
            ui.property_row(
                "Mapped joints",
                f"A  {self.mapped} / {len(self.rows)}     B  {len(self.owners)} / {len(self.targets)}",
            )
        else:
            ui.property_row(
                "Source joints", f"{self.mapped} mapped   /   {self.missing} unmapped"
            )
        if self.issues:
            ui.status(f"Check {self.issues} conflicting or missing entries.", "warning")
        selected = next(
            (
                idx
                for idx, pair in enumerate(self.pairs)
                if pair[0] == source and (not target or pair[1] == target)
            ),
            None,
        )
        idx = self.table.draw("joints or links", self.rows, selected)
        if idx is not None:
            self.search = ""
            return idx
        return None

    def choose_target(self, source, target, current):
        ui.property_row("Source joint", source or "Select a row in Joint map")
        ui.property_row("Current target", current or "Unmapped")
        self.search = ui.text_input("Find a target", self.search)
        query = self.search.casefold()
        if imgui.begin_child(
            "targets", height=imgui.calc_text_size("Ag")[1] * 6, border=True
        ):
            for name in self.targets:
                if query and query not in name.casefold():
                    continue
                label = name + (
                    "   (in use)" if name in self.owners and name != current else ""
                )
                if imgui.selectable(label, target == name):
                    target = name
        imgui.end_child()
        if target:
            ui.property_row("Selected", target)
        owner = self.owners.get(target)
        if owner and target != current:
            ui.status(f"Replacing this link will unmap {owner}.", "warning")
        imgui.begin_disabled(not source or not target or target == current)
        label = "Replace pair" if current or owner else "Map pair"
        row = ui.ButtonRow((label, "Unmap"))
        assign = row.button(label, "primary")
        imgui.end_disabled()
        imgui.begin_disabled(not current)
        remove = row.button("Unmap")
        imgui.end_disabled()
        return target, assign, remove


def floor_delta(app, points, surface_path=None):
    """Vertical display correction in meters, independent of the bind and solve data."""
    if surface_path:
        root = app.scene.native.get_prim_at_path(surface_path)
        bottom = imgui._editor_mesh_floor(root, app.up_axis)
        if bottom is not None:
            return -bottom / app.preview_units_per_meter
    up = 2 if app.up_axis == ke.UpAxis.Z else 1
    return JOINT_RADIUS - float(points[:, up].min())


def frame_subjects(stage, *groups):
    points = np.concatenate([p for p in groups if p is not None])
    frame_preview(stage.app, points)


def viewport_controls(editor, step, *, overlay, ready, busy=False):
    ui.steps(("Source", "Target", "Mapping", "Preview", "Save"), step)
    if busy:
        return editor.view_mode, overlay
    if editor.source_motion is None:
        return editor.view_mode, overlay
    mode = retarget_view_mode_buttons(editor.view_mode, result_available=ready)
    if mode is not RetargetViewMode.PREVIEW_SOURCE and editor.config is not None:
        ui.toolbar_divider()
        same_line_if_fits("Side by side")
        view = ui.choice(
            "compare",
            ("Side by side", "Overlay"),
            "Overlay" if overlay else "Side by side",
        )
        overlay = view == "Overlay"
    ui.align_end(("Frame all",))
    if retarget_button("Frame all", tooltip="Fit the visible rigs in the viewport"):
        editor.frame_requested = True
    return mode, overlay


def show_status(message):
    if not message:
        return
    if "failed" in message or "rejected" in message:
        tone = "danger"
    elif message.startswith("Saved ") or " saved:" in message:
        tone = "success"
    else:
        tone = "selected"
    ui.status(message, tone)


def quick_scale(label, value):
    ui.property_row(f"{label} scale", f"{value:g}")
    row = ui.ButtonRow(("x100", "x10", "x0.1", "x0.01"))
    for factor in (100.0, 10.0, 0.1, 0.01):
        text = f"x{factor:g}"
        if row.button(f"{text}##{label}"):
            return factor
    return None


_COORDINATES = tuple(ke.utils.CoordinateSystem)
_COORDINATE_LABELS = ("Y up / +Z forward", "Y up / -Z forward", "Z up / +X forward")


def coordinate_label(value):
    return _COORDINATE_LABELS[_COORDINATES.index(value)]


def coordinates(label, value):
    ui.field_label(label)
    if ui.button(f"{coordinate_label(value)}##{label}", wide=True):
        idx = _COORDINATES.index(value)
        return _COORDINATES[(idx + 1) % len(_COORDINATES)]
    return value


class RetargetFileDialogs:
    """Small adapter around the shared ImGui file-dialog lifecycle."""

    def choose(self, key, label, filters, path, *, primary=False, row=None, asset=None, layer=None):
        if layer:
            clicked = layer.draw(key, *asset, label, path)
        elif asset:
            name, detail = asset
            clicked = imgui._retarget_input(key, label, name, detail, key in ("target_skeleton", "pair_config"),
                                            key == "pair_config")
        else:
            button = row.button if row else retarget_button
            clicked = button(f"{label}...##{key}", "primary" if primary else "neutral")
        if clicked:
            self.open_file(key, label, filters, str(path))
        return self.selected(key)

    def save(self, key, label, filters, path, *, primary=False, row=None):
        label_id = f"{label}...##{key}"
        tone = "primary" if primary else "neutral"
        clicked = row.button(label_id, tone) if row else retarget_button(label_id, tone, wide=True)
        if clicked:
            self.open_save(key, label, filters, path)
        return self.selected(key)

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
        self.motion = motion
        self.offset = tuple(float(value) for value in offset)
        self.origin = (0.0, 0.0, 0.0)
        visual_config = ke.visual.SkeletalVisualConfig() if config is None else config
        visual_config._display_scale = stage.units_per_meter
        self.visual = ke.visual.SkeletalVisual.define(
            app=stage.app,
            material=material,
            path=path,
            state=self._sample_display_state(0),
            config=visual_config,
        )
        stage.app.set_renderable_casts_shadow(self.visual.bone_handle())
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
            root.x + self.offset[0] - self.origin[0],
            root.y + self.offset[1] - self.origin[1],
            root.z + self.offset[2] - self.origin[2],
        )
        state.set_root_translation(translation)

        # Scene children inherit the stage basis. Only the external skeleton
        # buffer needs the world-space conversion, which mutates this state.
        for child in (self.skin, self.surface):
            if child is not None:
                child.apply_state(state)
        self.display_state = self.stage.display_state(state)
        self._points = None
        return self.display_state

    def points(self):
        if self._points is None:
            self._points = np.asarray(self.display_state.compute_global_matrices())[
                :, :3, 3
            ] * self.stage.units_per_meter
        return self._points

    def align_floor(self):
        # Sample once at the start of a clip. Re-snapping every frame erases jumps.
        self.apply_frame(0)
        path = f"{self.path}/surface" if self.surface is not None else None
        delta = floor_delta(self.stage.app, self.points() / self.stage.units_per_meter, path)
        root = self.motion.root_translation(0)
        if self.stage.up_axis == ke.UpAxis.Z:
            self.origin = (root.x, root.y, self.origin[2] - delta)
        else:
            self.origin = (root.x, self.origin[1] - delta, root.z)
        self._displayed_state = None
        self.apply_frame(0)

    def set_motion(self, motion, *, frame: int = 0) -> None:
        self.motion = motion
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

    def load(self, path: str | Path, *, skin=False) -> LoadedClip:
        loader, options = _source_options(path, self.profile, self.pair_scale)
        if loader is ke.asset.FBXLoader:
            clip = LoadedClip.from_fbx(loader._parse_clip(**options, skin=skin))
        else:
            clip = LoadedClip(loader.load_motion(**options))
        return self._prepare(clip)

    def load_async(self, tasks, path, *, skin=False):
        loader, options = _source_options(path, self.profile, self.pair_scale)
        if loader is ke.asset.FBXLoader:
            result = yield loader._parse_clip_async(tasks, **options, skin=skin)
            clip = LoadedClip.from_fbx(result)
        else:
            motion = yield loader.load_motion_async(tasks, **options)
            clip = LoadedClip(motion)
        return self._prepare(clip)

    def _prepare(self, clip: LoadedClip) -> LoadedClip:
        self.validate(clip.motion)
        clip.motion = _source_coordinates(clip.motion, self.profile, self.target_coordinates)
        if clip.bind_tree is not None:
            # Match the offline processor's quaternion normalization even for Y-up input.
            clip.bind_tree = ke.animation.convert_skeleton_coordinates(
                clip.bind_tree, source=ke.animation.CoordinateSystem(self.profile.coordinate_system),
                target=self.target_coordinates,
            )
        return clip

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

    def for_file(self, path, *, unit_scale=None, keep_scale=False):
        # Stage settings until loading succeeds. Typed paths and file dialogs
        # use the same units unless a pair or an explicit reimport supplies them.
        if unit_scale is None:
            unit_scale = self.translation_unit_scale if keep_scale else default_scale(path)
        return replace(self, translation_unit_scale=unit_scale)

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
        _, self.has_armature_joint = imgui.checkbox(
            f"Source has armature joint##{label}", self.has_armature_joint
        )
        imgui.text_wrapped("Removes the top-level container before loading.")


@dataclass
class RetargetSourcePanel:
    """Shared source file selection and import settings."""

    path_text: str = ""
    settings: RetargetSourceSettings | None = None
    dialog_key: str = "source_motion"

    def __post_init__(self) -> None:
        if self.settings is None:
            self.settings = RetargetSourceSettings()
            if self.path_text:
                self.settings = self.settings.for_file(self.path_text)

    def clear(self) -> None:
        self.path_text = ""
        self.settings = RetargetSourceSettings()

    def choose(
        self,
        dialogs,
        *,
        loaded,
        row=None,
        filters="Motion files{.bvh,.fbx,.npz,.npy,.pkl}",
    ):
        path = dialogs.choose(
            self.dialog_key, "Open source", filters, self.path_text, primary=not loaded, row=row
        )
        if not path:
            return None
        return Path(path).expanduser().resolve()

    def render_options(self):
        self.path_text = ui.text_input("Source path", self.path_text)
        self.settings.render()
        return retarget_button("Load source with these settings")


def validate_same_skeleton(reference, candidate) -> None:
    if candidate.node_names() != reference.node_names():
        raise ValueError("replacement motion joint names differ from the loaded motion")
    if candidate.parent_indices() != reference.parent_indices():
        raise ValueError("replacement motion hierarchy differs from the loaded motion")


__all__ = [
    "PREVIEW_FRAMES",
    "RetargetFileDialogs",
    "RetargetMotionPreview",
    "RetargetSourceLoader",
    "RetargetSourcePanel",
    "RetargetSourceSettings",
    "RetargetViewMode",
    "config_output_path",
    "confirm_clear",
    "dialog_location",
    "retarget_button",
    "PairBrowser",
    "frame_subjects",
    "viewport_controls",
    "quick_scale",
    "retarget_view_mode_buttons",
    "retarget_assets_directory",
    "validate_same_skeleton",
]
