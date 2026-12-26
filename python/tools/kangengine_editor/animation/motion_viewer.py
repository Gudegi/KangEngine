"""Play skeletal and articulation motions on a shared PBR stage."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
import weakref

import numpy as np
import torch

import kangengine as ke
from kangengine import animation, asset, imgui, scene, visual
from kangengine.animation._editing.motion_document import FBXSkin
from kangengine.utils import CoordinateSystem, coordinate_conversion_matrix
from kangengine.utils.batched_rotations import matrix_to_quat_wxyz

from .. import ui
from ..commands import Commands
from ..loading import Loading
from .clip_loading import ClipImport, default_scale
from .motion_units import MotionUnits
from .preview_stage import (
    SINGLE_VIEW_OFFSET,
    frame_preview,
    joint_bounds,
    motion_display,
    place_skeleton,
    set_motion_display,
    studio_floor,
    studio_key,
    studio_points,
)


_STAGE_COORDINATES = CoordinateSystem.Y_UP_Z_FORWARD
_ROBOT_COORDINATES = CoordinateSystem.Z_UP_X_FORWARD
_SCREENSHOT_DIR = Path("output/motion_viewer")
_WINDOW = "Motion Viewer"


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
class Clip:
    source: Path
    motion: animation.SkeletonMotion
    visual: PreviewVisual
    basis: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float32))
    parent: scene.Prim | None = None
    coordinates: CoordinateSystem = _STAGE_COORDINATES
    visible: bool = True
    skin: FBXSkin | None = None
    display: str = "Mesh"
    overlay: visual.SkeletalVisual | None = None
    rotation: torch.Tensor | None = None
    imported: ClipImport | None = None
    units: MotionUnits | None = field(init=False, default=None)
    displayed: animation.SkeletonMotion = field(init=False)
    translation: np.ndarray = field(init=False)
    lower: np.ndarray = field(init=False)
    upper: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.imported:
            self.units = MotionUnits(self.imported.bind_height_m)
        self.set_displayed(self.motion)
        self.translation = np.zeros(3, dtype=np.float32)

    def set_displayed(self, motion) -> None:
        self.displayed = motion
        points = self.points(motion.frame(0))
        self.lower, self.upper = points.min(axis=0), points.max(axis=0)

    def points(self, state: animation.SkeletonState) -> np.ndarray:
        return np.asarray(state.compute_global_matrices())[:, :3, 3] @ self.basis.T

    def stage_points(self, points):
        return points @ self.basis.T + self.translation

    def align_floor(self, app, path):
        from .retarget_editor_common import floor_delta

        # Measure rigid soles once. A constant offset preserves jumps and root travel.
        rigid = isinstance(self.visual, visual.ArticulatedSurface)
        if rigid:
            self.visual.apply_state(self.motion.frame(0))
        up = 2 if app.up_axis == ke.UpAxis.Z else 1
        self.translation[up] = floor_delta(app, self.lower[None], path if rigid else None)

    def place(self, center_x: float, up: int) -> None:
        center = (self.lower + self.upper) * 0.5
        self.translation[0] = center_x - center[0]
        self.translation[3 - up] = -center[3 - up]
        if self.parent is not None:
            # Move the FBX surface as a whole so its vertices and bind pose stay aligned.
            transform = np.eye(4, dtype=np.float32)
            transform[:3, :3] = self.basis
            transform[:3, 3] = self.translation
            # Prim expects GLM columns as contiguous rows.
            self.parent.set_local_matrix(transform.T.copy())

    def apply(self, time: float, loop: bool) -> None:
        state = self.displayed.sample(time=time, loop=loop)
        if self.parent is not None:
            if self.display != "Skeleton":
                self.visual.apply_state(state)
            if self.display != "Mesh":
                self.overlay.apply_state(
                    place_skeleton(state, self.basis, self.rotation, self.translation)
                )
            return
        if self.rotation is not None:
            self.visual.apply_state(place_skeleton(state, self.basis, self.rotation, self.translation))
            return
        root = state.root_translation()
        state.set_root_translation(
            np.asarray((root.x, root.y, root.z)) + self.translation
        )
        self.visual.apply_state(state)


class MotionTools:
    """Shared motion preview and controls for an initialized App."""

    preview_units_per_meter = 1.0
    sequencer: ke.MotionSequencerPanel | None = None
    contacts: ui.MotionContacts | None = None
    _rig_material = None
    _control_material = None

    def control_material(self):
        if self._control_material is None:
            self._control_material = self.create_color_material()
            self._control_material.native._debug_only = True
        return self._control_material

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
                self._replace("skeletal")
        if self.robot_motion_path:
            self._replace("articulation")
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
        self.mirror = None
        self.contacts = None
        self.clip_id = 0
        self.skeletal_path = args.motion
        self.skeletal_scale = args.motion_scale
        self.skeletal_coordinates = _STAGE_COORDINATES
        self.bvh_armature = False
        self.fbx_clip = "-1"
        self.robot_path = args.model
        self.robot_motion_path = args.articulation
        self.angle_config_path = args.angle_config
        self.robot_input_coordinates = _STAGE_COORDINATES
        self.robot_bvh_scale = ""
        self.free_root = True
        self.clamp_to_limits = False
        self.status = ""
        self.status_tone = "success"
        self.screenshot_dir = _SCREENSHOT_DIR
        self.applied_pose = None
        self.dialogs = RetargetFileDialogs()

        self.floor = None
        self.robot_material = None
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
        if self.sequencer is None:
            return

        # Discard old handles without removing matching paths in the new scene.
        self.playback_controller.remove_target(self.sequencer)
        self.commands.close("Viewer")
        self.mirror = None
        self.contacts = None
        self.clips.clear()
        self.sequencer = self.floor = None
        self.robot_material = None
        self.pending_png = None

    def _create_stage(self) -> None:
        self.set_interaction_mode(ke.InteractionMode.INSPECT)
        self.set_background_color(ke.Vec4(0.035, 0.046, 0.074, 1.0))
        self.get_camera().set_fov(34.0)

        stage = f"{self._motion_preview_root()}/Studio"
        self.floor = studio_floor(self, f"{stage}/Floor", ke.UpAxis.Y)

    def _open_skeletal(self, *, background, imported=None):
        if imported is None:
            source = _file(self.skeletal_path, "BVH or FBX motion")
            current = self.clips.get("skeletal")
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
            self._install_clip("skeletal", self._skeletal_clip, imported, result)

        def load():
            result = yield from imported.load(self)
            install(result)

        if background:
            return self.loading.start(imported.path.name, load(), document=self.commands.documents.get("Viewer"))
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
        from kangengine.animation._editing.sample_motion import walking_clip

        motion = walking_clip()
        return self._skeleton_clip(path, Path(motion.motion_name()), motion, _STAGE_COORDINATES)

    def _skeleton_clip(self, path, source, motion, coordinates, imported=None):
        # Keep the file axes for BVH output. Only the displayed pose belongs to the stage.
        skeleton = self._create_skeleton(path, motion, self.create_standard_materials().common)
        basis = coordinate_conversion_matrix(coordinates, self.stage_coordinates)
        rotation = matrix_to_quat_wxyz(torch.from_numpy(basis))
        return Clip(source, motion, skeleton, basis, coordinates=coordinates, rotation=rotation, imported=imported), ""

    def _create_skeleton(self, path, motion, material):
        points = np.asarray(motion.frame(0).compute_global_matrices())[:, :3, 3]
        size = max(float(np.ptp(points, axis=0).max()), 0.1)
        config = visual.SkeletalVisualConfig(
            bone_color=ke.preset_rgba(ke.ColorType.STEEL_BLUE),
            joint_color=ke.preset_rgba(ke.ColorType.PASTEL_CYAN),
            bone_radius=size * 0.012,
            joint_radius=size * 0.018,
            segments=12,
        )
        config._display_scale = self.preview_units_per_meter
        return visual.SkeletalVisual.define(
            app=self, path=path, material=material, motion=motion, config=config,
        )

    def _load_articulation(self, path: str) -> tuple[Clip, str]:
        model = _file(self.robot_path, "MJCF or URDF model")
        source = _file(self.robot_motion_path, "articulation motion")
        if model.suffix.lower() == ".xml":
            data = asset.MJCFLoader.load(mjcf_path=str(model), order="DFS")
            load_surface = visual.ArticulatedSurfaceAsset.from_mjcf
        elif model.suffix.lower() == ".urdf":
            data = asset.URDFLoader.load(urdf_path=str(model), order="DFS")
            load_surface = visual.ArticulatedSurfaceAsset.from_urdf
        else:
            raise ValueError("Robot model must be an MJCF XML or URDF file")
        layout = animation.ArticulationCoordinateLayout.from_data(
            data=data, free_root=self.free_root
        )
        mapper = animation.ArticulationMotionMapper(layout)

        # Normalize robot motion before building the playback skeleton.
        detail = ""
        suffix = source.suffix.lower()
        if suffix == ".npz":
            articulation = animation.load_articulation_motion_npz(source, layout)
        else:
            coordinates = self.robot_input_coordinates
            if self.angle_config_path:
                from kangengine.animation.retarget import load_retarget_motion

                processor = animation.AngleRetargetProcessor(
                    _file(self.angle_config_path, "angle config")
                )
                clip = load_retarget_motion(source, processor.config.source_profile)
                motion = processor.process_motion(clip)
                coordinates = processor.output_coordinates
            elif suffix == ".bvh":
                motion = asset.BVHLoader.load_motion(
                    bvh_path=str(source),
                    scale=_scale(self.robot_bvh_scale, 1.0),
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
                motion, clamp_to_limits=self.clamp_to_limits
            )
            articulation = mapped.motion
            degrees = np.rad2deg(np.max(mapped.residual_angles, initial=0.0))
            detail = f"Axis fit error ≤ {degrees:.1f}°"
        motion = mapper.to_skeleton_motion(articulation)
        if self.stage_coordinates != _ROBOT_COORDINATES:
            motion = animation.convert_motion_coordinates(
                motion, source=_ROBOT_COORDINATES, target=self.stage_coordinates
            )
        surface_asset = load_surface(
            model, order="DFS", target_coordinate_system=self.stage_coordinates
        )
        if self.robot_material is None:
            self.robot_material = self.create_pbr_material(
                base_color=(0.54, 0.71, 0.82, 1.0), metallic=0.24, roughness=0.38
            )
        surface = surface_asset.create(
            app=self,
            path=path,
            material=self.robot_material,
            color=(1.0, 1.0, 1.0, 1.0),
        )
        return Clip(source, motion, surface), detail

    def _replace(self, slot: str) -> None:
        if slot == "skeletal":
            self._open_skeletal(background=False)
        else:
            self._install_clip(slot, self._load_articulation)

    def _install_clip(self, slot, load, *args):
        if slot == "skeletal":
            self.loading.cancel()
        self.clip_id += 1
        subjects = f"{self._motion_preview_root()}/Subjects"
        scale = self.preview_units_per_meter
        if scale != 1:
            parent = self.scene.define_prim(subjects, scene.PrimType.XFORM)
            parent.set_local_scale(ke.Vec3(scale, scale, scale))
        path = f"{subjects}/{slot}_{self.clip_id}"
        try:
            clip, detail = load(path, *args)
            clip.align_floor(self, path)
        except Exception:
            self.scene.remove_prim(path)
            raise
        self._remove(slot)
        self.clips[slot] = clip
        try:
            if slot == "skeletal":
                self.mirror = ui.MotionMirror(
                    clip.motion, name=clip.source.stem, coordinates=clip.coordinates,
                    preview=self._preview_mirror, remote=True,
                )
                self.contacts = ui.MotionContacts(
                    clip.motion, self.sequencer, remote=True,
                    up_axis=2 if clip.coordinates == _ROBOT_COORDINATES else 1,
                )
                self.commands.open(
                    "Viewer", None, self.mirror.commands() | self.contacts.commands(),
                    inspect=self._inspect_viewer,
                )
            self._arrange()
        except Exception:
            self._remove(slot)
            self._arrange()
            raise
        self.status = detail
        self.status_tone = "success"
        return clip.visual

    def _remove(self, slot: str) -> None:
        clip = self.clips.pop(slot, None)
        if clip is not None:
            if slot == "skeletal":
                self.commands.close("Viewer")
                self.mirror = None
                self.contacts = None
            clip.visual.remove()
            # Only skinned FBX clips have a placement prim outside the visual.
            if clip.parent is not None:
                self.scene.remove_prim(clip.parent)

    def _inspect_viewer(self, state, offset, limit):
        return dict(self.mirror.inspect(state, offset, limit), contacts=self.contacts.inspect(offset, limit))

    def _preview_mirror(self, motion):
        clip = self.clips["skeletal"]
        clip.set_displayed(motion)
        self.contacts.update(motion)
        # Recenter the reflected trajectory without seeking or moving the camera.
        if clip.visible:
            self._place_clips()
            clip.apply(self.sequencer.current_time(), self.sequencer.loop())

    def _place_clips(self):
        clips = [
            self.clips[key]
            for key in ("skeletal", "articulation")
            if key in self.clips and self.clips[key].visible
        ]
        up = 2 if self.up_axis == ke.UpAxis.Z else 1
        if len(clips) == 2:
            width = [float(clip.upper[0] - clip.lower[0]) for clip in clips]
            left = -(width[0] + width[1] + 0.8) * 0.5
            clips[0].place(left + 0.5 * width[0], up)
            clips[1].place(left + width[0] + 0.8 + 0.5 * width[1], up)
        elif clips:
            clips[0].place(0.0, up)
        return clips

    def _arrange(self) -> None:
        clips = self._place_clips()
        current_time = self.sequencer.current_time()
        if clips:
            self.playback_controller.add_target(self.sequencer, initial_playing=False)
            self.sequencer.set_motions(
                [clip.source.name for clip in clips],
                [clip.motion.num_frames() for clip in clips],
                [clip.motion.fps() for clip in clips],
            )
            self.sequencer.set_current_time(current_time)
        else:
            self.sequencer.clear_motions()
            self.playback_controller.remove_target(self.sequencer)
        self.applied_pose = None
        self._apply_pose()
        if clips or self.floor is not None:
            self.frame_subjects()

    def _clip_world_points(self, clip):
        state = clip.displayed.sample(time=self.sequencer.current_time(), loop=self.sequencer.loop())
        return (clip.points(state) + clip.translation) * self.preview_units_per_meter

    def _viewer_selection_bounds(self, pick):
        if not pick.hit:
            return None
        for clip in self.clips.values():
            if not clip.visible:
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
        points = [self._clip_world_points(clip) for clip in self.clips.values() if clip.visible]
        if not points:
            # An empty studio has a Y-up floor and no subject bounds yet.
            default = np.array([[-0.6, 0.0, -0.25], [0.6, 1.7, 0.25]])
            points.append(default * self.preview_units_per_meter)
        bounds = points[0] if len(points) == 1 else np.concatenate(points)
        center, size = frame_preview(
            self, bounds,
            side_offset=SINGLE_VIEW_OFFSET if len(points) == 1 else 0.0,
        )
        if self.floor is not None:
            self._light_studio(center, size)

    def _apply_pose(self) -> None:
        pose = (self.sequencer.current_time(), self.sequencer.loop())
        if pose != self.applied_pose:
            for clip in self.clips.values():
                if clip.visible:
                    clip.apply(*pose)
            self.applied_pose = pose

    def pre_render(self) -> None:
        panel = self.sequencer
        if panel is None:
            return
        panel._advance(self.get_delta_time())
        self._apply_pose()

    def _path_input(self, label: str, field_name: str, filters: str) -> None:
        value = getattr(self, field_name)
        imgui.text_wrapped(label)
        browse = f"Browse##{field_name}"
        imgui._set_width_before_button(browse)
        _, value = imgui.input_text(f"##{field_name}", value)
        ui.same_line_if_fits(browse)
        if ui.button(browse):
            self.dialogs.open_file(field_name, label, filters, value)
        selected = self.dialogs.selected(field_name)
        setattr(self, field_name, value if selected is None else selected)

    def _try_load(self, slot, *, imported=None):
        try:
            if slot == "skeletal":
                return self._open_skeletal(background=self.render_backend == "native", imported=imported)
            self._replace(slot)
        except Exception as error:
            if slot == "skeletal":
                self.loading.cancel()
            self.status = f"Load failed. {error}"
            self.status_tone = "danger"

    def _slot_controls(self, slot: str) -> None:
        clip = self.clips.get(slot)
        if clip is None:
            return
        motion = clip.motion
        ui.summary(
            clip.source.name, f"{motion.num_frames()} frames   /   {motion.fps():g} fps",
            badge="Visible" if clip.visible else "Hidden",
            tone="success" if clip.visible else "warning",
        )
        changed, visible = imgui.checkbox(f"Show##{slot}", clip.visible)
        if changed:
            clip.visible = visible
            if clip.parent is not None:
                clip.parent.set_visible(visible)
            else:
                clip.visual.set_visible(visible)
            self._arrange()
        ui.align_end(("Unload",))
        if ui.button(f"Unload##{slot}", "quiet", tooltip="Remove this preview from the viewer"):
            self._remove(slot)
            self._arrange()
            self.status = ""
            return

        if clip.visible and clip.parent is not None:
            mode = motion_display(clip.display)
            if mode != clip.display:
                # Plain FBX playback needs no skeleton buffers.
                if clip.overlay is None:
                    clip.overlay = self._create_skeleton(
                        f"{clip.parent.get_path()}/Rig", motion, self.rig_material()
                    )
                    clip.rotation = matrix_to_quat_wxyz(torch.from_numpy(clip.basis))
                clip.display = mode
                set_motion_display(clip.visual, clip.overlay, mode)
                clip.apply(self.sequencer.current_time(), self.sequencer.loop())

    def _draw_motion_overlay(self):
        if self.contacts and self.clips["skeletal"].visible:
            clip = self.clips["skeletal"]
            self.contacts.draw_overlay(self, lambda p: clip.stage_points(p) * self.preview_units_per_meter)
            if "articulation" in self.clips and self.clips["articulation"].visible:
                ui.viewport_pair(self, "Character", "Robot")

    def _draw_motion_tools(self) -> None:
        from .retarget_editor_common import coordinates

        ui.section("Character")
        loaded = "skeletal" in self.clips
        row = ui.ButtonRow(("Replace motion...",) if loaded else ("Open motion...", "Preview walk"))
        selected = self.dialogs.choose(
            "view_motion", "Replace motion" if loaded else "Open motion",
            "Motion files{.bvh,.fbx}", self.skeletal_path, primary=not loaded, row=row,
        )
        if selected:
            self.skeletal_path = selected
            self._try_load("skeletal")
        elif not loaded:
            if row.button("Preview walk", tooltip="Load the sample walk without editing"):
                self._install_clip("skeletal", self._walk)
            ui.hint("BVH or FBX   /   Space to play or pause")
        self._slot_controls("skeletal")
        clip = self.clips.get("skeletal")
        if clip and clip.imported:
            scale = clip.units.draw(clip.imported.scale)
            if scale is not None:
                self._try_load("skeletal", imported=replace(clip.imported, scale=scale))
        if imgui.collapsing_header("Import settings##character"):
            self._character_settings()

        if self.contacts:
            self.contacts.draw(self.commands.documents["Viewer"])
            joint = self.contacts.selected_joint
            if joint is not None and self.clips["skeletal"].visible:
                span = self.contacts.interval(joint, self.contacts.frame())
                if span:
                    name = self.contacts.labels[self.contacts.data.foot_indices.index(joint)]
                    ui.property_row("Contact", f"{name}    /    {span[0]} - {span[1] - 1}")

        if self.mirror:
            ui.section("Mirror Motion")
            self.mirror.draw(self.commands.documents["Viewer"])

        ui.section("Robot")
        self._slot_controls("articulation")
        self._path_input("Model   /   MJCF, URDF", "robot_path", "Robot models{.xml,.urdf}")
        self._path_input(
            "Motion   /   NPZ, BVH, FBX", "robot_motion_path", "Motion files{.npz,.bvh,.fbx}"
        )
        if imgui.collapsing_header("Import settings##robot"):
            if Path(self.robot_motion_path).suffix.lower() != ".npz":
                self._path_input(
                    "Angle config (optional)",
                    "angle_config_path",
                    "Angle config{.json}",
                )
                if not self.angle_config_path:
                    self.robot_input_coordinates = coordinates(
                        "Robot BVH axes", self.robot_input_coordinates
                    )
                    self.robot_bvh_scale = ui.text_input(
                        "Robot BVH scale (blank = 1)", self.robot_bvh_scale
                    )
                _, self.clamp_to_limits = imgui.checkbox(
                    "Clamp to joint limits", self.clamp_to_limits
                )
            _, self.free_root = imgui.checkbox("Free root", self.free_root)
        ready = bool(self.robot_path and self.robot_motion_path)
        imgui.begin_disabled(not ready)
        load = ui.button("Load robot", "primary" if ready else "neutral", wide=ready)
        imgui.end_disabled()
        if load:
            self._try_load("articulation")
        elif not ready:
            ui.same_line_if_fits("Choose a model and motion.")
            ui.hint("Choose a model and motion.")

        if self.status:
            ui.status(self.status, self.status_tone)
        if not self.clips and self.floor is None:
            return
        ui.section("View")
        if self.floor is not None:
            changed, visible = imgui.checkbox("Floor", self.floor.prim.is_visible())
            if changed:
                self.floor.prim.set_visible(visible)
        row = ui.ButtonRow(("Frame subjects", "Save PNG...") if self.clips else ("Save PNG...",))
        if self.clips and row.button("Frame subjects", tooltip="Fit visible subjects at the current frame"):
            self.frame_subjects()
        if row.button("Save PNG..."):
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

    def _character_settings(self):
        from .retarget_editor_common import coordinates

        self.skeletal_path = ui.text_input("Motion file", self.skeletal_path)
        self.skeletal_coordinates = coordinates("Motion axes", self.skeletal_coordinates)
        if Path(self.skeletal_path).suffix.lower() == ".fbx":
            self.fbx_clip = ui.text_input("FBX clip (-1 = auto)", self.fbx_clip)
        else:
            _, self.bvh_armature = imgui.checkbox("BVH has armature root", self.bvh_armature)
        if ui.button("Load character", wide=True, tooltip="Reload the file with these settings"):
            self._try_load("skeletal")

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
                self.contacts.sync_timeline(visible=self.clips["skeletal"].visible)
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
