"""Play skeletal and articulation motions on a shared PBR stage."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
import weakref

import numpy as np

import kangengine as ke
from kangengine import animation, asset, imgui, scene, visual
from kangengine.animation._editing.motion_document import FBXSkin
from kangengine.utils import CoordinateSystem, coordinate_conversion_matrix

from .. import ui
from ..commands import Commands, Document
from ..loading import Loading
from . import kw_walk
from .clip_loading import ClipImport, default_scale
from .motion_units import MotionUnits
from .preview_stage import (
    SINGLE_VIEW_OFFSET,
    frame_preview,
    joint_bounds,
    motion_display,
    motion_to_scene,
    set_motion_display,
    skeleton_style,
    stage_rotation,
    studio_floor,
    studio_key,
    studio_points,
)


_STAGE_COORDINATES = CoordinateSystem.Y_UP_Z_FORWARD
_ROBOT_COORDINATES = CoordinateSystem.Z_UP_X_FORWARD
_SCREENSHOT_DIR = Path("output/motion_viewer")
_WINDOW = "Motion Viewer"
_MODEL_FILES = "Robot models{.xml,.urdf}"
_MOTION_FILES = "Motion files{.npz,.bvh,.fbx}"


def _file(value: str, label: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Choose a valid {label}: {value}")
    return path.resolve()


def _scale(value: str, default: float) -> float:
    scale = float(value) if value.strip() else default
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Motion scale must be positive and finite")
    return scale


PreviewVisual = visual.SkeletalVisual | visual.SkinnedSurface | visual.ArticulatedSurface


@dataclass
class ModelImport:
    model_path: str = ""
    motion_path: str = ""
    angle_config_path: str = ""
    input_coordinates: CoordinateSystem = _STAGE_COORDINATES
    bvh_scale: str = ""
    free_root: bool = True
    clamp_to_limits: bool = False
    reload_model: bool = False


@dataclass
class Clip:
    source: Path
    motion: animation.SkeletonMotion
    visual: PreviewVisual
    basis: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float32))
    parent: scene.Prim | None = None
    # Source axes and meters per file unit, before any conversion to the preview stage.
    coordinates: CoordinateSystem = _STAGE_COORDINATES
    source_scale: float = 1.0
    root: scene.Prim | None = field(init=False, default=None)
    # The local eye controls track membership. Ancestors only affect rendering.
    visible: bool = field(init=False, default=True)
    shown: bool = field(init=False, default=True)
    skin: FBXSkin | None = None
    display: str = "Mesh"
    overlay: visual.SkeletalVisual | None = None
    imported: ClipImport | None = None
    model: Path | None = None
    model_version: tuple[int, int, int] | None = None
    model_import: ModelImport | None = None
    layout: animation.ArticulationCoordinateLayout | None = None
    track_idx: int = field(init=False, default=-1)
    color_idx: int = field(init=False)
    label: str = field(init=False)
    detail: str = field(init=False)
    compact_detail: str = field(init=False)
    summary: str = field(init=False)
    import_note: str = field(init=False, default="")
    mirror: ui.MotionMirror | None = field(init=False, default=None)
    contacts: ui.MotionContacts | None = field(init=False, default=None)
    document: Document | None = field(init=False, default=None)
    # Manual offsets are in stage axes, in meters, relative to the automatic layout.
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    floor_height: float = 0.0
    units: MotionUnits | None = field(init=False, default=None)
    displayed: animation.SkeletonMotion = field(init=False)
    _sample: animation.SkeletonState = field(init=False)
    _rotation: ke.Quat = field(init=False)
    _placement: ke.Vec3 = field(init=False)
    translation: np.ndarray = field(init=False)
    lower: np.ndarray = field(init=False)
    upper: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.label = self.source.name
        frames, rate = self.motion.num_frames(), self.motion.fps()
        self.detail = f"{frames} frames  ·  {rate:g} fps"
        self.compact_detail = f"{frames}f  ·  {rate:g} fps"
        model = f"{self.model.name}  ·  " if self.model else ""
        self.summary = f"{model}{self.motion.num_joints()} joints  ·  {self.motion.duration():.2f} s"
        if self.imported:
            self.source_scale = self.imported.scale
            self.units = MotionUnits(self.imported.bind_height_m)
        self.set_displayed(self.motion)
        self._rotation = stage_rotation(self.basis)
        self._placement = ke.Vec3(0, 0, 0)
        self.translation = np.zeros(3, dtype=np.float32)

    def set_displayed(self, motion) -> None:
        self.displayed = motion
        self._sample = motion.frame(0)
        points = self.points(self._sample)
        self.lower, self.upper = points.min(axis=0), points.max(axis=0)

    def points(self, state: animation.SkeletonState) -> np.ndarray:
        return np.asarray(state.compute_global_matrices())[:, :3, 3] @ self.basis.T

    def stage_points(self, points):
        return points @ self.basis.T + self.translation

    def is_shown(self) -> bool:
        return self.root.is_visible_in_hierarchy() and self.root.is_active_in_hierarchy()

    def sync_visibility(self) -> None:
        self.shown = self.is_shown()
        self.visible = self.shown or self.root.is_visible()

    def set_visible(self, visible: bool) -> None:
        # Preserve the individual bone and mesh eyes below the preview group.
        self.root.set_visible(visible)
        self.sync_visibility()

    def align_floor(self, app, path):
        from .retarget_editor_common import floor_delta

        # Measure rigid soles once. A constant offset preserves jumps and root travel.
        rigid = isinstance(self.visual, visual.ArticulatedSurface)
        if rigid:
            self._place_surface()
            self.visual.apply_state(self.motion.frame(0))
        self.floor_height = floor_delta(app, self.lower[None], path if rigid else None)

    def place(self, position: float, up: int, across: int) -> None:
        center = (self.lower + self.upper) * 0.5
        self.translation[:] = -center
        self.translation[across] += position
        self.translation[up] = self.floor_height
        self.translation += self.offset
        self._placement = ke.Vec3(*self.translation)
        self._place_surface()

    def _place_surface(self):
        if self.parent is not None:
            # Keep the surface in clip coordinates under one placement transform.
            transform = np.eye(4, dtype=np.float32)
            transform[:3, :3] = self.basis
            transform[:3, 3] = self.translation
            # Prim expects GLM columns as contiguous rows.
            self.parent.set_local_matrix(transform.T.copy())

    def apply(self, time: float, loop: bool) -> None:
        state = self._sample
        self.displayed.sample_into(time, state, loop)
        visual = self.visual
        if self.parent is not None:
            if self.display != "Skeleton":
                self.visual.apply_state(state)
            if self.display == "Mesh":
                return
            visual = self.overlay

        # Instanced bones bypass the surface parent.
        state._place_root(self._rotation, self._placement)
        visual.apply_state(state)


class MotionTools:
    """Shared motion preview and controls for an initialized App."""

    preview_units_per_meter = 1.0
    sequencer: ke.MotionSequencerPanel | None = None
    skeletal_clip: Clip | None = None
    _rig_material = None
    _control_material = None
    _robot_material = None

    def control_material(self):
        if self._control_material is None:
            self._control_material = self.create_color_material()
            self._control_material.native._debug_only = True
        return self._control_material

    def robot_material(self):
        if self._robot_material is None:
            self._robot_material = self.create_pbr_material(
                base_color=(0.54, 0.71, 0.82, 1.0), metallic=0.24, roughness=0.38
            )
        return self._robot_material

    def rig_material(self):
        # Keep joint markers readable through a skin, independent of scene lights.
        if self._rig_material is None:
            self._rig_material = self.create_color_material().set_unlit()
        return self._rig_material

    def setup(self) -> None:
        super().setup()
        self._frames_left = self.args.frames
        self.pending_png = self.args.screenshot
        # Scripted captures and headless callers require a fully loaded first frame.
        self._interactive_start = not (self.headless or self._frames_left or self.pending_png)

    def _start_motion_tools(self) -> None:
        args = self.args
        if not (args.studio or args.motion or args.articulation or args.screenshot):
            return

        self._ensure_motion_tools()
        if args.studio:
            self._create_stage()
        if self.skeletal_path:
            if self._interactive_start and self.render_backend == "native":
                self._try_load("skeletal")
            else:
                self._open_skeletal(background=False)
        if args.articulation:
            self._install_clip("articulation", self._load_articulation, self._model_defaults)
        if args.studio and not self.clips:
            self.frame_subjects()

    def _ensure_motion_tools(self) -> None:
        if self.sequencer is not None:
            return

        from .retarget_editor_common import RetargetFileDialogs

        args = self.args
        self.stage_coordinates = (
            _ROBOT_COORDINATES if self.up_axis == ke.UpAxis.Z else _STAGE_COORDINATES
        )
        self.clips: dict[str, Clip] = {}
        self._face_x = False
        self._selected_motion: str | None = None
        self._motion_import: str | None = None
        self._import_target: str | None = None
        self._dialog_target: str | None = None
        self.clip_id = 0
        self.skeletal_path = args.motion
        self.skeletal_scale = args.motion_scale
        self.skeletal_coordinates = _STAGE_COORDINATES
        self.bvh_armature = False
        self.fbx_clip = "-1"
        self._model_defaults = ModelImport(args.model, args.articulation, args.angle_config)
        self._model_input = replace(self._model_defaults)
        self.status = ""
        self.status_tone = "success"
        self.screenshot_dir = _SCREENSHOT_DIR
        self.applied_pose = None
        self.dialogs = RetargetFileDialogs()

        self.floor = None
        self.sequencer = ke.MotionSequencerPanel()
        self.sequencer.set_loop(True)
        self.sequencer.set_playing(False)

    def _on_scene_replaced(self, up_axis) -> None:
        self.loading.cancel()
        self.loading.error = ""
        super()._on_scene_replaced(up_axis)
        self._clear_preview()

    def cleanup(self):
        self.loading.close()
        self._clear_preview()
        super().cleanup()

    def _clear_preview(self):
        self._rig_material = None
        self._control_material = None
        self._robot_material = None
        if self.sequencer is None:
            return

        # Discard old handles without removing matching paths in the new scene.
        self.playback_controller.remove_target(self.sequencer)
        self.commands.close("Viewer")
        self.skeletal_clip = None
        self.clips.clear()
        self.sequencer = self.floor = None
        self.pending_png = None

    def _create_stage(self) -> None:
        self.set_interaction_mode(ke.InteractionMode.INSPECT)
        self.set_background_color(ke.Vec4(0.035, 0.046, 0.074, 1.0))
        self.get_camera().set_fov(34.0)

        stage = f"{self._motion_preview_root()}/Studio"
        self.floor = studio_floor(self, f"{stage}/Floor", ke.UpAxis.Y)

    def _open_skeletal(self, *, background, imported=None, replace_id=None):
        current = self.clips.get(replace_id)
        if imported is None:
            source = _file(self.skeletal_path, "BVH or FBX motion")
            scale = (
                current.imported.scale if current and current.imported and current.source == source
                else _scale(self.skeletal_scale, default_scale(source))
            )
            imported = ClipImport(
                source, scale, self.skeletal_coordinates,
                clip_index=int(self.fbx_clip) if source.suffix.lower() == ".fbx" else -1,
                armature=self.bvh_armature,
            )

        def install(result):
            self._install_clip("skeletal", self._skeletal_clip, imported, result, replace_id=replace_id)

        def load():
            result = yield from imported.load(self)
            install(result)

        if background:
            # Selecting another skeleton detaches this document without closing the clip.
            return self.loading.start(
                imported.path.name, load(), document=current.document if current else None,
                is_current=(lambda: self.clips.get(replace_id) is current) if current else None,
            )
        install(imported.read())

    def _skeletal_clip(self, path, imported, result):
        imported = imported.measured(result)
        source, coordinates = imported.path, imported.coordinates
        if not result.meshes:
            return self._skeleton_clip(path, source, result.motion, coordinates, imported)
        parent = self.scene.define_prim(path, scene.PrimType.XFORM)
        surface = result.create_surface(self, f"{path}/Skin")
        basis = coordinate_conversion_matrix(coordinates, self.stage_coordinates)
        clip = Clip(
            source, result.motion, surface, basis, parent, coordinates,
            skin=FBXSkin(str(source), imported.scale, imported.clip_index, coordinates),
            imported=imported,
        )
        return clip, ""

    def _walk(self, path):
        motion = kw_walk.motion()
        parent = self.scene.define_prim(path, scene.PrimType.XFORM)
        surface = kw_walk.surface(self, f"{path}/KW")
        basis = motion_to_scene(self, ke.UpAxis.Y)[:3, :3] / self.preview_units_per_meter
        return Clip(Path(motion.motion_name()), motion, surface, basis, parent), ""

    def _skeleton_clip(self, path, source, motion, coordinates, imported=None):
        # Keep the file axes for BVH output. Only the displayed pose belongs to the stage.
        skeleton = self._create_skeleton(path, motion)
        basis = coordinate_conversion_matrix(coordinates, self.stage_coordinates)
        return Clip(source, motion, skeleton, basis, coordinates=coordinates, imported=imported), ""

    def _create_skeleton(self, path, motion):
        points = np.asarray(motion.frame(0).compute_global_matrices())[:, :3, 3]
        size = max(float(np.ptp(points, axis=0).max()), 0.1)
        return visual.SkeletalVisual.define(
            app=self, path=path, material=self.rig_material(), motion=motion,
            config=skeleton_style(size, self.preview_units_per_meter),
        )

    def _load_articulation(self, path: str, settings: ModelImport) -> tuple[Clip, str]:
        model = _file(settings.model_path, "MJCF or URDF model")
        source = _file(settings.motion_path, "articulation motion")

        # An explicit model import also refreshes external meshes and MJCF includes.
        stat = model.stat()
        version = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        shared = None
        if not settings.reload_model:
            for clip in self.clips.values():
                if (clip.model == model and clip.model_version == version
                        and clip.model_import.free_root == settings.free_root):
                    shared = clip
                    if clip is self.selected_clip:
                        break
        if shared:
            layout = shared.layout
        else:
            if model.suffix.lower() == ".xml":
                data = asset.MJCFLoader.load(mjcf_path=str(model), order="DFS")
                load_surface = visual.ArticulatedSurfaceAsset.from_mjcf
            elif model.suffix.lower() == ".urdf":
                data = asset.URDFLoader.load(urdf_path=str(model), order="DFS")
                load_surface = visual.ArticulatedSurfaceAsset.from_urdf
            else:
                raise ValueError("Robot model must be an MJCF XML or URDF file")
            layout = animation.ArticulationCoordinateLayout.from_data(data=data, free_root=settings.free_root)
        mapper = animation.ArticulationMotionMapper(layout)

        # Normalize robot motion before building the playback skeleton.
        detail = ""
        suffix = source.suffix.lower()
        if suffix == ".npz":
            articulation = animation.load_articulation_motion_npz(source, layout)
            source_coordinates = _ROBOT_COORDINATES
            source_scale = 1.0
        else:
            if settings.angle_config_path:
                from kangengine.animation.retarget import load_retarget_motion

                processor = animation.AngleRetargetProcessor(
                    _file(settings.angle_config_path, "angle config")
                )
                clip = load_retarget_motion(source, processor.config.source_profile)
                motion = processor.process_motion(clip)
                source_coordinates = processor.source_coordinates
                source_scale = processor.config.source_profile.translation_unit_scale
                coordinates = processor.output_coordinates
            elif suffix == ".bvh":
                coordinates = source_coordinates = settings.input_coordinates
                source_scale = _scale(settings.bvh_scale, 1.0)
                motion = asset.BVHLoader.load_motion(
                    bvh_path=str(source),
                    scale=source_scale,
                )
            else:
                raise ValueError(
                    "Load a canonical NPZ, a target-aligned BVH, or a clip with an angle config"
                )
            if coordinates != _ROBOT_COORDINATES:
                motion = animation.convert_motion_coordinates(
                    motion,
                    source=coordinates,
                    target=_ROBOT_COORDINATES,
                )
            mapped = mapper.to_articulation_motion(
                motion, clamp_to_limits=settings.clamp_to_limits
            )
            articulation = mapped.motion
            degrees = np.rad2deg(np.max(mapped.residual_angles, initial=0.0))
            detail = f"Max axis fit error  {degrees:.1f}°"
        motion = mapper.to_skeleton_motion(articulation)
        if self.stage_coordinates != _ROBOT_COORDINATES:
            motion = animation.convert_motion_coordinates(
                motion, source=_ROBOT_COORDINATES, target=self.stage_coordinates
            )
        if shared:
            surface_asset = shared.visual.asset
        elif self.stage_coordinates == _ROBOT_COORDINATES:
            surface_asset = visual.ArticulatedSurfaceAsset._from_data(
                data, model, 1.0, "DFS", self.stage_coordinates
            )
        else:
            # The joint layout uses canonical robot axes even for a Y-up display.
            surface_asset = load_surface(model, order="DFS", target_coordinate_system=self.stage_coordinates)
        surface = surface_asset.create(
            app=self,
            path=path,
            material=self.robot_material(),
            color=(1.0, 1.0, 1.0, 1.0),
        )
        return Clip(
            source, motion, surface, model=model, model_version=version, layout=layout,
            model_import=replace(settings, reload_model=False), coordinates=source_coordinates, source_scale=source_scale,
        ), detail

    @property
    def selected_clip(self) -> Clip | None:
        return self.clips.get(self._selected_motion) if self.sequencer is not None else None

    @property
    def contacts(self) -> ui.MotionContacts | None:
        return self.skeletal_clip.contacts if self.skeletal_clip else None

    @property
    def mirror(self) -> ui.MotionMirror | None:
        return self.skeletal_clip.mirror if self.skeletal_clip else None

    def _install_clip(self, kind, load, *args, replace_id=None):
        if kind == "skeletal":
            self.loading.cancel()
        self.clip_id += 1
        subjects = f"{self._motion_preview_root()}/Subjects"
        scale = self.preview_units_per_meter
        if scale != 1:
            parent = self.scene.define_prim(subjects, scene.PrimType.XFORM)
            parent.set_local_scale(ke.Vec3(scale, scale, scale))
        path = f"{subjects}/{kind}_{self.clip_id}"
        clip_id = replace_id or f"clip_{self.clip_id}"
        old = self.clips.get(clip_id)
        try:
            clip, detail = load(path, *args)
            clip.root = self.scene.get_prim_at_path(path)
            clip.sync_visibility()
            clip.import_note = detail
            clip.align_floor(self, path)

            # Keep a clip's color when it is replaced or another track is hidden.
            if old:
                clip.color_idx = old.color_idx
                clip.offset[:] = old.offset
                if not old.visible:
                    clip.set_visible(False)
            else:
                used = {item.color_idx for item in self.clips.values()}
                clip.color_idx = next(idx for idx in range(len(used) + 1) if idx not in used)
            if kind == "skeletal":
                clip.mirror = ui.MotionMirror(
                    clip.motion, name=clip.source.stem, coordinates=clip.coordinates,
                    preview=lambda motion: self._preview_mirror(clip_id, motion), remote=True,
                )
                clip.contacts = ui.MotionContacts(
                    clip.motion, self.sequencer, remote=True,
                    up_axis=2 if clip.coordinates == _ROBOT_COORDINATES else 1,
                )
        except Exception:
            self.scene.remove_prim(path)
            raise

        # Assigning an existing key preserves row order. Retain the old visual
        # until the new clip has joined the shared timeline successfully.
        self.clips[clip_id] = clip
        select = old is None or self._selected_motion == clip_id
        try:
            self._arrange(fit_camera=select)
        except Exception:
            if old:
                self.clips[clip_id] = old
            else:
                del self.clips[clip_id]
            self._dispose_clip(clip)
            self._arrange(fit_camera=False)
            raise
        if old:
            self._dispose_clip(old)
        if select:
            self._select_motion(clip_id)
        elif self.skeletal_clip is old:
            self._focus_skeleton(clip)
        self.status = ""
        self.status_tone = "success"
        return clip.visual

    def _focus_skeleton(self, clip: Clip | None) -> None:
        # The command session and timeline expose one set of contact rows.
        # Detach the old document while retaining its state on its own clip.
        if self.skeletal_clip is clip:
            return
        if self.contacts:
            self.contacts.sync_timeline(visible=False)
        self.skeletal_clip = clip
        if clip is None:
            self.commands.close("Viewer")
        elif clip.document:
            self.commands.attach(clip.document)
        else:
            clip.document = self.commands.open(
                "Viewer", None, clip.mirror.commands() | clip.contacts.commands(), inspect=self._inspect_viewer,
            )

    def _select_motion(self, clip_id: str | None) -> None:
        self._selected_motion = clip_id
        self._motion_import = self._import_target = None
        clip = self.selected_clip
        if clip and clip.mirror:
            self._focus_skeleton(clip)
            self._skeletal_inputs(clip)
        elif clip and clip.model_import:
            self._model_input = replace(clip.model_import)

    def _skeletal_inputs(self, clip: Clip | None = None) -> None:
        imported = clip.imported if clip else None
        self.skeletal_path = str(imported.path) if imported else ""
        self.skeletal_coordinates = imported.coordinates if imported else _STAGE_COORDINATES
        self.fbx_clip = str(imported.clip_index) if imported else "-1"
        self.bvh_armature = imported.armature if imported else False

    def _dispose_clip(self, clip: Clip) -> None:
        clip.visual.remove()
        # The placement prim also owns the optional skeleton overlay.
        if clip.parent is not None:
            self.scene.remove_prim(clip.parent)

    def _remove(self, clip_id: str) -> None:
        clip = self.clips.pop(clip_id)
        self._dispose_clip(clip)
        if self._selected_motion == clip_id:
            self._select_motion(next(reversed(self.clips), None))
        if self.skeletal_clip is clip:
            self._focus_skeleton(next((c for c in reversed(self.clips.values()) if c.mirror), None))

    def _inspect_viewer(self, state, offset, limit):
        return dict(self.mirror.inspect(state, offset, limit), contacts=self.contacts.inspect(offset, limit))

    def _preview_mirror(self, clip_id, motion):
        clip = self.clips[clip_id]
        clip.set_displayed(motion)
        clip.contacts.update(motion)
        if clip.visible:
            self._reposition()

    def _reposition(self) -> None:
        # Placement and mirror changes must not reset playback, loop ranges or the camera.
        self._place_clips()
        self.applied_pose = None
        self._apply_pose()

    def _place_clips(self):
        clips = [clip for clip in self.clips.values() if clip.visible]
        up = 2 if self.up_axis == ke.UpAxis.Z else 1
        # Z-up models face +X. Keep the comparison axis stable when hiding a row.
        self._face_x = up == 2 and len(self.clips) > 1 and all(c.model for c in self.clips.values())
        across = 1 if self._face_x else 0
        widths = [float(clip.upper[across] - clip.lower[across]) for clip in clips]
        gap = 0.8
        left = -(sum(widths) + gap * (len(clips) - 1)) * 0.5
        for clip, width in zip(clips, widths):
            clip.place(left + width * 0.5, up, across)
            left += width + gap
        return clips

    def _arrange(self, *, fit_camera=True) -> None:
        names = {}
        for clip in self.clips.values():
            name = clip.source.name
            names[name] = names.get(name, 0) + 1
            clip.label = name if names[name] == 1 else f"{name} ({names[name]})"
            clip.track_idx = -1
        clips = self._place_clips()
        self._sync_tracks(clips)
        self.applied_pose = None
        self._apply_pose()
        if fit_camera and (clips or self.floor is not None):
            self.frame_subjects()

    def _sync_visibility(self):
        # Scene Graph and Inspector can change a group's eye independently of the motion list.
        if self.sequencer is None:
            return
        tracks_changed = False
        for clip in self.clips.values():
            was_shown = clip.shown
            clip.sync_visibility()
            if clip.shown and not was_shown:
                self.applied_pose = None
            if clip.visible != (clip.track_idx >= 0):
                tracks_changed = True
        if tracks_changed:
            self._arrange(fit_camera=False)

    def _sync_tracks(self, clips):
        if self.clips:
            # Even when all tracks are hidden, unloading a clip shortens the saved timeline.
            tracks = clips or self.clips.values()
            hidden_duration = max(
                (c.motion.num_frames() / c.motion.fps() for c in self.clips.values() if not c.visible),
                default=0.0,
            )
            self.sequencer._replace_motion_tracks(
                [clip.label for clip in tracks],
                [clip.motion.num_frames() for clip in tracks],
                [clip.motion.fps() for clip in tracks],
                hidden_duration=hidden_duration,
            )
        if clips:
            self.playback_controller.add_target(self.sequencer, initial_playing=False)
            for idx, clip in enumerate(clips):
                clip.track_idx = idx
                self.sequencer._set_motion_color_index(idx, clip.color_idx)
        else:
            # A fully hidden comparison can be shown again at the same time.
            if self.clips:
                self.sequencer.set_playing(False)
            else:
                self.sequencer.clear_motions()
            self.playback_controller.remove_target(self.sequencer)

    def _clip_world_points(self, clip):
        state = clip.displayed.sample(time=self.sequencer.current_time(), loop=self.sequencer.loop())
        return (clip.points(state) + clip.translation) * self.preview_units_per_meter

    def _viewer_selection_bounds(self, pick):
        if not pick.hit:
            return None
        for clip in self.clips.values():
            if not clip.shown:
                continue
            rig = clip.overlay or clip.visual
            if isinstance(rig, ke.visual.SkeletalVisual) and pick.handle in (rig.joint_handle(), rig.bone_handle()):
                points = self._clip_world_points(clip)
                idx = pick.instance_index
                if idx < 0:
                    return points.min(axis=0), points.max(axis=0)
                if pick.handle == rig.joint_handle():
                    return joint_bounds(points, points[idx])
                # Bone instances skip roots and follow child joint order.
                parents = np.asarray(clip.motion.skeleton_tree.parent_indices())
                child = np.flatnonzero(parents >= 0)[idx]
                return joint_bounds(points, (points[child] + points[parents[child]]) * 0.5)
            if clip.parent and pick.prim and pick.prim.get_path().startswith(clip.parent.get_path() + "/"):
                points = self._clip_world_points(clip)
                return points.min(axis=0), points.max(axis=0)
            if isinstance(clip.visual, ke.visual.ArticulatedSurface) and pick.prim in clip.visual.prims:
                binding = pick.prim.get_articulation_binding_component()
                points = self._clip_world_points(clip)
                return joint_bounds(points, points[binding.body_index])
        return None

    def frame_subjects(self) -> None:
        clips = [clip for clip in self.clips.values() if clip.shown]
        if len(clips) == 1 and clips[0].parent and isinstance(clips[0].visual, visual.ArticulatedSurface):
            clip = clips[0]
            poses = clip.displayed.global_positions().reshape(-1, 3)
            points = clip.stage_points(poses) * self.preview_units_per_meter
            center, size = kw_walk.frame_walk(self, points)
        elif clips:
            bounds = np.concatenate([self._clip_world_points(clip) for clip in clips])
            side = SINGLE_VIEW_OFFSET if len(clips) == 1 else (0.25 if self._face_x else 0.0)
            center, size = frame_preview(self, bounds, side_offset=side, face_x=self._face_x)
        else:
            # An empty studio has a Y-up floor and no subject bounds yet.
            default = np.array([[-0.6, 0.0, -0.25], [0.6, 1.7, 0.25]])
            center, size = frame_preview(self, default * self.preview_units_per_meter, side_offset=SINGLE_VIEW_OFFSET)
        if self.floor is not None:
            self._light_studio(center, size)

    def _apply_pose(self) -> None:
        pose = (self.sequencer.current_time(), self.sequencer.loop())
        if pose != self.applied_pose:
            for clip in self.clips.values():
                if clip.shown:
                    clip.apply(*pose)
            self.applied_pose = pose

    def pre_render(self) -> None:
        panel = self.sequencer
        if panel is None:
            return
        panel._advance(self.get_delta_time())
        self._apply_pose()

    def _path_input(self, label: str, field_name: str, filters: str) -> None:
        value = getattr(self._model_input, field_name)
        imgui.text_wrapped(label)
        browse = f"Browse##{field_name}"
        imgui._set_width_before_button(browse)
        changed, value = imgui.input_text(f"##{field_name}", value)
        ui.same_line_if_fits(browse)
        if ui.button(browse):
            self.dialogs.open_file(field_name, label, filters, value)
        selected = self.dialogs.selected(field_name)
        if field_name == "model_path" and (changed or selected is not None):
            self._model_input.reload_model = True
        setattr(self._model_input, field_name, value if selected is None else selected)

    def _try_load(self, kind, *, imported=None, replace_id=None):
        try:
            if kind == "skeletal":
                return self._open_skeletal(
                    background=self.render_backend == "native", imported=imported, replace_id=replace_id,
                )
            self._install_clip(kind, self._load_articulation, self._model_input, replace_id=replace_id)
        except Exception as error:
            if kind == "skeletal":
                self.loading.cancel()
            self.status = f"Load failed. {error}"
            self.status_tone = "danger"

    def _open_motion_dialog(self, replace_id=None) -> None:
        self._dialog_target = replace_id
        self.dialogs.open_file("view_motion", "Open motion", "Motion files{.bvh,.fbx}", self.skeletal_path)

    def _begin_model_import(self, *, reuse=False, replace_id=None) -> None:
        self._motion_import = "articulation"
        self._import_target = replace_id
        if replace_id and self.selected_clip.model_import:
            self._model_input = replace(self.selected_clip.model_import, reload_model=not reuse)
        elif reuse:
            self._model_input = replace(self.selected_clip.model_import, motion_path="")
        else:
            self._model_input = replace(self._model_defaults, motion_path="")

    def _motion_list(self, compact: bool) -> None:
        if not self.clips:
            ui.heading("Motions")
            if not self._motion_import:
                row = ui.ButtonRow(("Open motion...", "Preview walk"))
                if row.button("Open motion...", "primary", tooltip="Open a BVH or FBX file"):
                    self._open_motion_dialog()
                if row.button("Preview walk", tooltip="Load the sample walk without editing"):
                    self._install_clip("skeletal", self._walk)
                if imgui._action_row("Motion with model...", "folder", "Load a motion with an MJCF or URDF model"):
                    self._begin_model_import()
            return

        if imgui._begin_key_menu(imgui._motion_list_header(), "Add motion", anchored=True):
            try:
                if self.selected_clip.model_import and ui.menu_item("Add with this model..."):
                    self._begin_model_import(reuse=True)
                if imgui._menu_item("Motion with model...", True, "MJCF / URDF"):
                    self._begin_model_import()
                if imgui._menu_item("Open motion...", True, "BVH / FBX"):
                    self._open_motion_dialog()
                if ui.menu_item("Preview walk"):
                    self._install_clip("skeletal", self._walk)
                if ui.menu_item("Import settings..."):
                    self._motion_import = "skeletal"
                    self._import_target = None
                    self._skeletal_inputs()
            finally:
                imgui._end_key_menu()

        for clip_id, clip in self.clips.items():
            detail = clip.compact_detail if compact else clip.detail
            select, toggle = imgui._motion_asset(
                clip_id, clip.label, detail, clip.visible, clip_id == self._selected_motion,
                str(clip.source), clip.mirror is not None, clip.color_idx,
            )
            if select:
                self._select_motion(clip_id)
            if toggle:
                clip.set_visible(not clip.visible)
                self._arrange(fit_camera=False)

    def _motion_details(self, compact: bool, edit_motion) -> None:
        clip_id = self._selected_motion
        clip = self.selected_clip
        motion = clip.motion
        brand = imgui._editor_brand()
        ui.section("Selected clip" if brand else "Clip details", align=True)
        ui.align_end(("Unload",))
        if ui.button(f"Unload##{clip_id}", "quiet", tooltip="Remove this preview from the viewer"):
            self._remove(clip_id)
            self._arrange()
            self.status = ""
            return

        if brand:
            ui.hint(clip.summary)
        else:
            if clip.model:
                ui.property_row("Model", clip.model.name)
            ui.property_row("Joints", str(motion.num_joints()))
            ui.property_row("Length" if compact else "Duration", f"{motion.duration():.2f} s")
        if clip.import_note:
            ui.status(clip.import_note, "selected")

        if clip.mirror and clip.visible and edit_motion:
            label = "Edit Original" if clip.mirror.enabled else "Edit Motion"
            if ui.button(label, "primary", wide=True, tooltip="Edit the source clip at the current frame"):
                edit_motion()
                return

        if clip.mirror:
            if imgui._action_row("Replace motion...", "folder", "Choose another BVH or FBX file"):
                self._open_motion_dialog(clip_id)
        elif clip.model:
            if imgui._action_row("Replace motion...", "folder", str(clip.source)):
                self._begin_model_import(reuse=True, replace_id=clip_id)
                self.dialogs.open_file("motion_path", "Replace motion", _MOTION_FILES, str(clip.source))
            if imgui._action_row("Replace model...", "folder", str(clip.model)):
                self._begin_model_import(replace_id=clip_id)
                self.dialogs.open_file("model_path", "Replace model", _MODEL_FILES, str(clip.model))
        elif imgui._action_row("Replace motion...", "folder", "Choose a motion and model"):
            self._begin_model_import(replace_id=clip_id)

        moved = any(clip.offset)
        if imgui._editor_disclosure("Placement", "Adjusted" if moved else "",
                                    open=brand and len(self.clips) > 1 and not compact):
            changed, offset = ui.vector3("Offset (m)", clip.offset)
            imgui.begin_disabled(not changed and not moved)
            tip = "Return to automatic placement" if moved else "Already at the automatic position"
            reset = ui.button("Reset offset", "quiet", tooltip=tip)
            imgui.end_disabled()
            if reset:
                clip.offset.fill(0)
                self._reposition()
            elif changed:
                clip.offset[:] = offset
                self._reposition()

        if clip.mirror:
            self._skeletal_options(clip)
        elif clip.model and imgui._editor_disclosure("Import settings##model"):
            self._model_settings()
            if ui.button("Reload motion", wide=True):
                self._try_load("articulation", replace_id=clip_id)

    def _draw_motion_timeline(self):
        contacts = self.contacts
        if contacts:
            contacts.sync_timeline(visible=self.skeletal_clip.visible)
        selected = self.selected_clip.track_idx
        track = self.sequencer._build_motion_timeline(selected)
        if contacts:
            contacts.clicked_joint()
        if track != selected:
            self._select_motion(next(key for key, clip in self.clips.items() if clip.track_idx == track))

    def _draw_motion_overlay(self):
        if self.sequencer is None:
            return
        for clip in self.clips.values():
            if clip.shown and clip.contacts and clip.contacts.enabled:
                clip.contacts.draw_overlay(self, lambda p, c=clip: c.stage_points(p) * self.preview_units_per_meter)

    def _skeletal_options(self, clip: Clip) -> None:
        if clip.visible and clip.parent is not None:
            mode = motion_display(clip.display)
            if mode != clip.display:
                # Mesh-only playback needs no skeleton buffers.
                if clip.overlay is None:
                    clip.overlay = self._create_skeleton(f"{clip.parent.get_path()}/Rig", clip.motion)
                clip.display = mode
                set_motion_display(clip.visual, clip.overlay, mode)
                if clip.shown:
                    clip.apply(self.sequencer.current_time(), self.sequencer.loop())

        contacts = clip.contacts
        contacts.draw(clip.document)
        joint = contacts.selected_joint
        if joint is not None and clip.visible:
            span = contacts.interval(joint, contacts.frame())
            if span:
                name = contacts.labels[contacts.data.foot_indices.index(joint)]
                ui.property_row("Contact", f"{name}    /    {span[0]} - {span[1] - 1}")

        ui.section("Mirror Motion")
        clip.mirror.draw(clip.document)

        if clip.imported:
            ui.section("Source units")
            scale = clip.units.draw(clip.imported.scale, compact=imgui._editor_brand())
            if scale is not None:
                self._try_load(
                    "skeletal", imported=replace(clip.imported, scale=scale), replace_id=self._selected_motion,
                )
                return
        if imgui._editor_disclosure("Import settings##character", secondary=True):
            self._character_settings(self._selected_motion)

    def _model_settings(self) -> None:
        from .retarget_editor_common import coordinates

        settings = self._model_input
        if Path(settings.motion_path).suffix.lower() != ".npz":
            self._path_input(
                "Angle config (optional)",
                "angle_config_path",
                "Angle config{.json}",
            )
            if not settings.angle_config_path:
                settings.input_coordinates = coordinates(
                    "BVH axes", settings.input_coordinates
                )
                settings.bvh_scale = ui.text_input(
                    "BVH scale (blank = 1)", settings.bvh_scale
                )
            _, settings.clamp_to_limits = imgui.checkbox(
                "Clamp to joint limits", settings.clamp_to_limits
            )
        _, settings.free_root = imgui.checkbox("Free root", settings.free_root)

    def _model_import(self) -> None:
        ui.section("Motion with model")
        self._path_input("Model   /   MJCF, URDF", "model_path", _MODEL_FILES)
        self._path_input("Motion   /   NPZ, BVH, FBX", "motion_path", _MOTION_FILES)
        if imgui._editor_disclosure("Import settings##robot", secondary=True):
            self._model_settings()
        ready = bool(self._model_input.model_path and self._model_input.motion_path)
        row = ui.ButtonRow(("Load motion", "Cancel"))
        imgui.begin_disabled(not ready)
        load = row.button("Load motion", "primary", tooltip=None if ready else "Choose a model and motion.")
        imgui.end_disabled()
        if row.button("Cancel"):
            self._select_motion(self._selected_motion)
        elif load:
            self._try_load("articulation", replace_id=self._import_target)

    def _draw_motion_tools(self, edit_motion=None) -> None:
        compact = imgui.content_region_avail()[0] < 6 * ui.row_height()
        self._motion_list(compact)
        if self._motion_import == "articulation":
            self._model_import()
        elif self._motion_import == "skeletal":
            ui.section("Import settings")
            self._character_settings()
            if ui.button("Cancel", "quiet", wide=True):
                self._select_motion(self._selected_motion)
        elif self.clips:
            self._motion_details(compact, edit_motion)
        elif imgui._editor_disclosure("Import settings##character", secondary=True):
            self._character_settings()

        # The file picker can finish after the add menu closes.
        selected = self.dialogs.selected("view_motion")
        if selected:
            if self._dialog_target is None and self.clips:
                self._skeletal_inputs()
            self.skeletal_path = selected
            self._try_load("skeletal", replace_id=self._dialog_target)
            self._dialog_target = None

        brand = imgui._editor_brand()
        if self.status:
            ui.status(self.status, self.status_tone)
        if not self.clips and self.floor is None:
            return
        if brand:
            if not imgui._editor_disclosure("View", "", True):
                return
        else:
            ui.section("View")
        if self.floor is not None:
            changed, visible = imgui.checkbox("Floor", self.floor.prim.is_visible())
            if changed:
                self.floor.prim.set_visible(visible)
        fit = "Fit visible subjects at the current frame"
        if brand:
            if self.clips and imgui._action_row("Frame subjects", "frame", fit):
                self.frame_subjects()
            save = imgui._action_row("Save PNG...", "camera", "Capture the scene without the editor UI")
        else:
            row = ui.ButtonRow(("Frame subjects", "Save PNG...") if self.clips else ("Save PNG...",))
            if self.clips and row.button("Frame subjects", tooltip=fit):
                self.frame_subjects()
            save = row.button("Save PNG...")
        if save:
            self.sequencer.set_playing(False)
            day = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            default = str(self.screenshot_dir / f"motion-{day}.png")
            self.screenshot_dir.mkdir(parents=True, exist_ok=True)
            self.dialogs.open_save(
                "capture", "Save Scene PNG", "PNG image{.png}", default
            )
        screenshot = self.dialogs.selected("capture")
        if screenshot is not None:
            self.pending_png = Path(screenshot)

    def _character_settings(self, replace_id=None):
        from .retarget_editor_common import coordinates

        self.skeletal_path = ui.text_input("Motion file", self.skeletal_path)
        self.skeletal_coordinates = coordinates("Motion axes", self.skeletal_coordinates)
        if Path(self.skeletal_path).suffix.lower() == ".fbx":
            self.fbx_clip = ui.text_input("FBX clip (-1 = auto)", self.fbx_clip)
        else:
            _, self.bvh_armature = imgui.checkbox("BVH has armature root", self.bvh_armature)
        if ui.button("Load motion", wide=True, tooltip="Load the file with these settings"):
            self._try_load("skeletal", replace_id=replace_id)

    def render(self) -> None:
        if self.sequencer is not None and self.mirror and not self.hide_ui:
            self.mirror.process_dialog(self.commands.documents["Viewer"])
        if self._frames_left > 0:
            self._frames_left -= 1
            if not self._frames_left:
                self.request_close()

    def post_render(self) -> None:
        if self.pending_png is None:
            return
        path = self.pending_png.expanduser().with_suffix(".png").resolve()
        self.pending_png = None
        try:
            if path.exists():
                raise FileExistsError(f"PNG already exists: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not self.write_pixels_png(str(path)):
                raise OSError(f"Could not write {path}")
            self.screenshot_dir = path.parent
            self.status = f"Saved {path}"
            self.status_tone = "success"
            print(self.status)
        except (OSError, RuntimeError) as error:
            self.status_tone = "danger"
            if self.hide_ui:
                raise
            self.status = f"Capture failed: {error}"
        if self.hide_ui:
            self.request_close()


class MotionViewer(MotionTools, ke.App):
    """Standalone viewer for external renderers and headless captures."""

    def __init__(self, args) -> None:
        super().__init__()
        self.args = args
        self.docked = False
        self.commands = Commands()
        self.loading = Loading(self.commands)

    def _motion_preview_root(self) -> str:
        # The standalone viewer owns its entire scene.
        return ""

    def _create_stage(self):
        super()._create_stage()
        self.scene.get_prim_at_path("/lights/default_directional").set_directional_light(
            studio_key(ke.UpAxis.Y)
        )
        self.studio_lights = [
            self.scene.define_prim(f"/Studio/{name}", scene.PrimType.LIGHT)
            for name in ("Fill", "Rim")
        ]

    def _light_studio(self, center, size):
        for prim, light in zip(self.studio_lights, studio_points(center, size, self.up_axis)):
            prim.set_point_light(light)

    def setup(self) -> None:
        super().setup()
        self.set_ui_layout_mode(ke.UILayoutMode.EDITOR)
        self._start_motion_tools()
        self.sequencer.set_overlay(True)
        self.sequencer.set_overlay_width_ratio(1.0)
        if not self.hide_ui:
            owner = weakref.ref(self)
            self._set_editor_controls(None, None, None, None, None, lambda: owner()._draw_motion_overlay())

    def pre_render(self):
        self.loading.poll()
        self._sync_visibility()
        super().pre_render()

    def render(self) -> None:
        super().render()
        if self.hide_ui:
            return
        self.loading.draw()
        if not self.docked:
            self.docked = imgui.dock_window(_WINDOW, "Inspector")
        if imgui.begin(_WINDOW):
            ui.heading("Motion Viewer")
            self._draw_motion_tools()
        imgui.end()
        if any(clip.visible for clip in self.clips.values()):
            if self.contacts:
                self.contacts.sync_timeline(visible=self.skeletal_clip.visible)
            self.sequencer.build_panel()
            if self.contacts:
                self.contacts.clicked_joint()


def add_motion_arguments(parser) -> None:
    parser.add_argument("--motion", default="", help="BVH or FBX to open on startup")
    parser.add_argument(
        "--motion-scale", default="", help="Scale for the startup skeletal motion"
    )
    parser.add_argument(
        "--articulation", default="", help="Robot NPZ, BVH, or FBX to open on startup"
    )
    parser.add_argument("--model", default="", help="Target robot MJCF or URDF")
    parser.add_argument(
        "--angle-config",
        default="",
        help="Optional angle retarget config for the robot clip",
    )
