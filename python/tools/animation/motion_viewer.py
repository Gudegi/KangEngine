"""Play skeletal and articulation motions on a shared PBR stage."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

import kangengine as ke
from kangengine import animation, asset, imgui, scene, visual
from kangengine.animation.retarget import load_retarget_motion
from kangengine.utils import CoordinateSystem, coordinate_conversion_matrix
from kangengine.utils._example_args import render_example_parser

from retarget_editor_common import RetargetFileDialogs, retarget_button


_STAGE_COORDINATES = CoordinateSystem.Y_UP_Z_FORWARD
_ROBOT_COORDINATES = CoordinateSystem.Z_UP_X_FORWARD
_COORDINATES = tuple(CoordinateSystem)
_COORDINATE_LABELS = ("Y up / +Z forward", "Y up / -Z forward", "Z up / +X forward")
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


def _coordinates(label: str, value: CoordinateSystem) -> CoordinateSystem:
    index = _COORDINATES.index(value)
    imgui.text(label)
    imgui.same_line()
    if imgui.button(f"{_COORDINATE_LABELS[index]}##{label}"):
        return _COORDINATES[(index + 1) % len(_COORDINATES)]
    return value


@dataclass
class Clip:
    label: str
    path: str
    motion: animation.SkeletonMotion
    visual: visual.SkeletalVisual | visual.SkinnedSurface | visual.ArticulatedSurface
    basis: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float32))
    parent: scene.Prim | None = None
    visible: bool = True
    translation: np.ndarray = field(init=False)
    lower: np.ndarray = field(init=False)
    upper: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        points = self.points(self.motion.frame(0))
        self.lower, self.upper = points.min(axis=0), points.max(axis=0)
        self.translation = np.zeros(3, dtype=np.float32)

    def points(self, state: animation.SkeletonState) -> np.ndarray:
        return np.asarray(state.compute_global_matrices())[:, :3, 3] @ self.basis.T

    def place(self, center_x: float) -> None:
        center = (self.lower + self.upper) * 0.5
        self.translation[:] = (center_x - center[0], 0.025 - self.lower[1], -center[2])
        if self.parent is not None:
            # Move the FBX surface as a whole so its vertices and bind pose stay aligned.
            transform = np.eye(4, dtype=np.float32)
            transform[:3, :3] = self.basis
            transform[:3, 3] = self.translation
            self.parent.set_local_matrix(transform)

    def apply(self, time: float, loop: bool) -> None:
        state = self.motion.sample(time=time, loop=loop)
        if self.parent is None:
            root = state.root_translation()
            state.set_root_translation(
                np.asarray((root.x, root.y, root.z)) + self.translation
            )
        self.visual.apply_state(state)


class MotionViewer(ke.App):
    """Compare one skeletal clip and one robot clip in a lit scene."""

    def __init__(self, args) -> None:
        super().__init__()
        self.clips: dict[str, Clip] = {}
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
        self.show_floor = True
        self.status = ""
        self.pending_png = args.screenshot
        self.screenshot_dir = _SCREENSHOT_DIR
        self.applied_pose = None
        self.docked = False
        self.dialogs = RetargetFileDialogs()

    def setup(self) -> None:
        self.set_ui_layout_mode(ke.UILayoutMode.EDITOR)
        self.set_interaction_mode(ke.InteractionMode.INSPECT)
        self.set_background_color(ke.Vec4(0.035, 0.046, 0.074, 1.0))
        self.get_camera().set_fov(34.0)
        self._create_stage()

        self.sequencer = ke.MotionSequencerPanel()
        self.sequencer.set_overlay(True)
        self.sequencer.set_overlay_width_ratio(1.0)
        self.sequencer.set_loop(True)
        self.add_playback_target(self.sequencer)
        self.sequencer.set_playing(False)

        if self.skeletal_path:
            self._replace("skeletal")
        if self.robot_motion_path:
            self._replace("articulation")
        if not self.clips:
            self.frame_subjects()

    def _create_stage(self) -> None:
        floor_material = self.create_pbr_material(
            base_color=(0.12, 0.145, 0.19, 1.0),
            roughness=0.83,
            metallic=0.0,
        )
        self.floor = self.scene.add_mesh(
            path="/Studio/Floor",
            mesh_data=ke.geometry.create_plane_data(100.0, ke.UpAxis.Y),
            material=floor_material,
        )
        self.floor.prim.set_pickable(False)
        self.floor.set_casts_shadow(False)
        self.skeleton_material = self.create_pbr_material(roughness=0.32, metallic=0.18)
        self.robot_material = self.create_pbr_material(
            base_color=(0.54, 0.71, 0.82, 1.0),
            metallic=0.24,
            roughness=0.38,
        )

        key = scene.DirectionalLight()
        key.direction = ke.Vec3(-0.5, -1.0, -0.65)
        key.color = ke.Vec3(1.0, 0.90, 0.79)
        key.ambient = ke.Vec3(0.09, 0.105, 0.135)
        key.intensity = 2.2
        self.scene.get_prim_at_path(
            "/lights/default_directional"
        ).set_directional_light(key)
        self.fill = self.scene.define_prim("/Studio/Fill", scene.PrimType.LIGHT)
        self.rim = self.scene.define_prim("/Studio/Rim", scene.PrimType.LIGHT)

    def _load_skeletal(self, path: str) -> tuple[Clip, str]:
        source = _file(self.skeletal_path, "BVH or FBX motion")
        suffix = source.suffix.lower()
        scale = _scale(self.skeletal_scale, 0.01 if suffix == ".fbx" else 1.0)
        if suffix == ".fbx":
            result = asset.FBXLoader.parse(
                fbx_path=str(source),
                clip_index=int(self.fbx_clip),
                scale=scale,
            )
            if result.skinned_meshes:
                parent = self.scene.define_prim(path, scene.PrimType.XFORM)
                surface = visual.SkinnedSurface.create_from_fbx_result(
                    app=self,
                    path=f"{path}/Skin",
                    result=result,
                )
                basis = coordinate_conversion_matrix(
                    self.skeletal_coordinates, _STAGE_COORDINATES
                )
                return Clip(
                    source.name, path, result.motion, surface, basis, parent
                ), ""
            motion = result.motion
        elif suffix == ".bvh":
            motion = asset.BVHLoader.load_motion(
                bvh_path=str(source),
                scale=scale,
                has_armature_joint=self.bvh_armature,
            )
        else:
            raise ValueError("Skeletal motion must be a BVH or FBX file")

        if self.skeletal_coordinates != _STAGE_COORDINATES:
            motion = animation.convert_motion_coordinates(
                motion,
                source=self.skeletal_coordinates,
                target=_STAGE_COORDINATES,
            )
        points = np.asarray(motion.frame(0).compute_global_matrices())[:, :3, 3]
        size = max(float(np.ptp(points, axis=0).max()), 0.1)
        skeleton = visual.SkeletalVisual.define(
            app=self,
            path=path,
            material=self.skeleton_material,
            motion=motion,
            config=visual.SkeletalVisualConfig(
                bone_color=(0.17, 0.62, 0.78, 1.0),
                joint_color=(0.72, 0.90, 0.96, 1.0),
                bone_radius=size * 0.008,
                joint_radius=size * 0.011,
                segments=12,
            ),
        )
        return Clip(source.name, path, motion, skeleton), ""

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
            detail = f" · Axis fit error ≤ {degrees:.1f}°"
        motion = animation.convert_motion_coordinates(
            mapper.to_skeleton_motion(articulation),
            source=_ROBOT_COORDINATES,
            target=_STAGE_COORDINATES,
        )
        surface_asset = load_surface(
            model, order="DFS", target_coordinate_system=_STAGE_COORDINATES
        )
        surface = surface_asset.create(
            app=self,
            path=path,
            material=self.robot_material,
            color=(1.0, 1.0, 1.0, 1.0),
        )
        return Clip(source.name, path, motion, surface), detail

    def _replace(self, slot: str) -> None:
        self.clip_id += 1
        path = f"/Subjects/{slot}_{self.clip_id}"
        try:
            load = (
                self._load_skeletal if slot == "skeletal" else self._load_articulation
            )
            clip, detail = load(path)
        except Exception:
            self.scene.remove_prim(path)
            raise
        self._remove(slot)
        self.clips[slot] = clip
        self._arrange()
        self.status = f"Loaded {clip.label}{detail}"

    def _remove(self, slot: str) -> None:
        clip = self.clips.pop(slot, None)
        if clip is not None:
            clip.visual.remove()
            self.scene.remove_prim(clip.path)

    def _arrange(self) -> None:
        clips = [
            self.clips[key]
            for key in ("skeletal", "articulation")
            if key in self.clips and self.clips[key].visible
        ]
        if len(clips) == 2:
            width = [float(clip.upper[0] - clip.lower[0]) for clip in clips]
            left = -(width[0] + width[1] + 0.8) * 0.5
            clips[0].place(left + 0.5 * width[0])
            clips[1].place(left + width[0] + 0.8 + 0.5 * width[1])
        elif clips:
            clips[0].place(0.0)
        current_time = self.sequencer.current_time()
        if clips:
            self.sequencer.set_motions(
                [clip.label for clip in clips],
                [clip.motion.num_frames() for clip in clips],
                [clip.motion.fps() for clip in clips],
            )
            self.sequencer.set_current_time(current_time)
        else:
            self.sequencer.clear_motions()
            self.sequencer.set_playing(False)
        self.applied_pose = None
        self._apply_pose()
        self.frame_subjects()

    def frame_subjects(self) -> None:
        points = [
            clip.points(
                clip.motion.sample(
                    time=self.sequencer.current_time(), loop=self.sequencer.loop()
                )
            )
            + clip.translation
            for clip in self.clips.values()
            if clip.visible
        ]
        lower = (
            np.min(np.concatenate(points), axis=0)
            if points
            else np.array([-0.6, 0.0, -0.25])
        )
        upper = (
            np.max(np.concatenate(points), axis=0)
            if points
            else np.array([0.6, 1.7, 0.25])
        )
        center = (lower + upper) * 0.5
        size = max(float(np.max(upper - lower)), 0.35)
        self.set_camera_view(
            position=center + size * np.array([0.40, 0.82, 1.98]), target=center
        )
        for prim, offset, color, intensity in (
            (self.fill, (-1.25, 0.75, 1.1), (0.52, 0.72, 1.0), 7.5),
            (self.rim, (0.85, 0.9, -1.1), (1.0, 0.69, 0.43), 10.0),
        ):
            light = scene.PointLight()
            light.position = ke.Vec3(*(center + size * np.asarray(offset)))
            light.color = ke.Vec3(*color)
            light.intensity = intensity * size**2
            light.range = size * 6.0
            prim.set_point_light(light)

    def _apply_pose(self) -> None:
        pose = (self.sequencer.current_time(), self.sequencer.loop())
        if pose != self.applied_pose:
            for clip in self.clips.values():
                if clip.visible:
                    clip.apply(*pose)
            self.applied_pose = pose

    def pre_render(self) -> None:
        panel = self.sequencer
        if panel.is_playing():
            time = panel.current_time() + self.get_delta_time() * panel.time_scale()
            panel.set_current_time(time)
            if not panel.loop() and time >= panel.duration():
                panel.set_playing(False)
        self._apply_pose()

    def _path_input(self, label: str, field_name: str, filters: str) -> None:
        value = getattr(self, field_name)
        imgui.text(label)
        imgui.set_next_item_width(-84.0)
        _, value = imgui.input_text(f"##{field_name}", value)
        imgui.same_line()
        if imgui.button(f"Browse##{field_name}"):
            self.dialogs.open_file(field_name, label, filters, value)
        selected = self.dialogs.selected(field_name)
        setattr(self, field_name, value if selected is None else selected)

    def _slot_controls(self, slot: str) -> None:
        if retarget_button(f"Load##{slot}", "primary"):
            try:
                self._replace(slot)
            except Exception as error:
                self.status = f"Load failed: {error}"
        clip = self.clips.get(slot)
        if clip is not None:
            imgui.same_line()
            changed, visible = imgui.checkbox(f"Show##{slot}", clip.visible)
            if changed:
                clip.visible = visible
                clip.visual.set_visible(visible)
                self._arrange()
            imgui.same_line()
            if imgui.button(f"Unload##{slot}"):
                self._remove(slot)
                self._arrange()
                self.status = ""
            else:
                imgui.text_wrapped(
                    f"{clip.label} · {clip.motion.num_frames()} frames · {clip.motion.fps():g} fps"
                )

    def render(self) -> None:
        if self.hide_ui:
            return
        if not self.docked:
            self.docked = imgui.dock_window(_WINDOW, "Inspector")
        if imgui.begin(_WINDOW):
            imgui.text_heading("BVH / FBX")
            self._path_input("Motion file", "skeletal_path", "Motion files{.bvh,.fbx}")
            self.skeletal_coordinates = _coordinates(
                "Motion axes", self.skeletal_coordinates
            )
            imgui.set_next_item_width(108.0)
            _, self.skeletal_scale = imgui.input_text(
                "Scale (blank = auto)", self.skeletal_scale
            )
            if Path(self.skeletal_path).suffix.lower() == ".fbx":
                imgui.set_next_item_width(108.0)
                _, self.fbx_clip = imgui.input_text(
                    "FBX clip (-1 = auto)", self.fbx_clip
                )
            else:
                _, self.bvh_armature = imgui.checkbox(
                    "BVH has armature root", self.bvh_armature
                )
            self._slot_controls("skeletal")

            imgui.separator()
            imgui.text_heading("Articulation")
            self._path_input("Robot model", "robot_path", "Robot models{.xml,.urdf}")
            self._path_input(
                "Robot motion", "robot_motion_path", "Motion files{.npz,.bvh,.fbx}"
            )
            if Path(self.robot_motion_path).suffix.lower() != ".npz":
                self._path_input(
                    "Angle config (optional)",
                    "angle_config_path",
                    "Angle config{.json}",
                )
                if not self.angle_config_path:
                    self.robot_input_coordinates = _coordinates(
                        "Robot BVH axes", self.robot_input_coordinates
                    )
                    imgui.set_next_item_width(108.0)
                    _, self.robot_bvh_scale = imgui.input_text(
                        "Robot BVH scale (blank = 1)", self.robot_bvh_scale
                    )
                _, self.clamp_to_limits = imgui.checkbox(
                    "Clamp to joint limits", self.clamp_to_limits
                )
            _, self.free_root = imgui.checkbox("Free root", self.free_root)
            self._slot_controls("articulation")

            imgui.separator()
            if imgui.button("Frame subjects"):
                self.frame_subjects()
            imgui.same_line()
            changed, self.show_floor = imgui.checkbox("Floor", self.show_floor)
            if changed:
                self.floor.set_visible(self.show_floor)
            imgui.same_line()
            if retarget_button("Save PNG…", "success"):
                self.sequencer.set_playing(False)
                day = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                default = str(self.screenshot_dir / f"motion-{day}.png")
                self.screenshot_dir.mkdir(parents=True, exist_ok=True)
                self.dialogs.open_save(
                    "capture", "Save Scene PNG", "PNG image{.png}", default
                )
            if self.status:
                imgui.text_wrapped(self.status)
        imgui.end()
        screenshot = self.dialogs.selected("capture")
        if screenshot is not None:
            self.pending_png = Path(screenshot)
        if any(clip.visible for clip in self.clips.values()):
            self.sequencer.build_panel()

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
            print(self.status)
        except (OSError, RuntimeError) as error:
            if self.hide_ui:
                raise
            self.status = f"Capture failed: {error}"
        if self.hide_ui:
            self.request_close()


def main() -> None:
    parser = render_example_parser(description=__doc__)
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
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Save one PNG without opening the viewer",
    )
    parser.add_argument(
        "--screenshot", type=Path, help="Save the startup frame to a PNG"
    )
    args = parser.parse_args()
    if args.headless and args.screenshot is None:
        parser.error("--headless requires --screenshot")

    app = MotionViewer(args)
    try:
        app.initialize(
            width=args.width,
            height=args.height,
            up_axis=ke.UpAxis.Y,
            renderer=args.renderer,
            hide_ui=args.headless,
            headless=args.headless,
        )
        app.start()
    finally:
        app.close()


if __name__ == "__main__":
    main()
