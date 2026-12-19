"""Play BVH, FBX, and SMPL/AMASS motions together with sequencers."""

from __future__ import annotations

from pathlib import Path

import kangengine as ke
from kangengine.utils._example_args import app_options, render_example_parser
from kangengine import asset, imgui, visual
from kangengine.asset.smpl import SMPLXModel, repository_smplx_model_path

BVH_OFFSET = (-2.5, 0.0, 0.0)
SMPL_OFFSET = (2.5, 0.0, 0.0)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_bvh_file() -> Path:
    return (
        repository_root() / "assets/external/SMPL_AMASS_T_HDM_bk_01-01_01_120_poses.bvh"
    )


def default_fbx_file() -> Path:
    return repository_root() / "assets/external/Capoeira (1).fbx"


def default_amass_file() -> Path:
    return Path.home() / "Dev/dataset/AMASS/TotalCapture/s3/walking2_poses.npz"


def _shift_root(state, offset: tuple[float, float, float]):
    root = state.root_translation()
    state.set_root_translation(
        [root.x + offset[0], root.y + offset[1], root.z + offset[2]]
    )
    return state


class MultiMotionViewer(ke.App):
    def __init__(
        self,
        bvh_file: Path,
        fbx_file: Path,
        smpl_motion_file: Path,
        fbx_clip_index: int,
        bvh_scale: float,
        fbx_scale: float,
        smpl_scale: float,
    ):
        super().__init__()
        self.bvh_file = bvh_file
        self.fbx_file = fbx_file
        self.smpl_motion_file = smpl_motion_file
        self.fbx_clip_index = fbx_clip_index
        self.bvh_scale = bvh_scale
        self.fbx_scale = fbx_scale
        self.smpl_scale = smpl_scale

    def setup(self):
        self._setup_scene(bake=False)
        timeline_motion = max(
            self.motions.values(),
            key=lambda motion: motion.num_frames() / motion.fps(),
        )
        self.editor: ke.motion_module.MotionEditor = ke.motion_module.MotionEditor(
            motion=timeline_motion,
            motion_name="BVH + FBX + SMPL/AMASS",
        )
        self.editor.panel.set_motions(
            list(self.motions),
            [motion.num_frames() for motion in self.motions.values()],
            [motion.fps() for motion in self.motions.values()],
        )
        self.playback_controller.add_target(self.editor)
        self._apply_all_motion_times()

    def _setup_scene(self, *, bake: bool):
        self.show_bvh = True
        self.show_fbx = True
        self.show_smpl = True

        materials = self.create_standard_materials()
        self.scene.add_ground(
            path="/ground",
            scale=30.0,
            material=materials.pbr if bake else materials.ground,
        )
        self.set_camera_view(
            position=[0.0, 1.8, 7.5],
            target=[0.0, 0.9, 0.0],
        )

        self._setup_bvh(materials, bake=bake)
        self._setup_fbx()
        self._setup_smpl(materials, bake=bake)

        self.motions = {
            "BVH": self.bvh_motion,
            "FBX": self.fbx_motion,
            "SMPL/AMASS": self.smpl_motion,
        }

        for label, motion in self.motions.items():
            print(
                f"{label} loaded: frames={motion.num_frames()} "
                f"joints={motion.num_joints()} fps={motion.fps():.3f}"
            )
        self.check_error()

    def export(self, path: Path):
        self._setup_scene(bake=True)
        duration = max(motion.duration() for motion in self.motions.values())
        self.bake_motion(
            "/bvh_motion",
            self.bvh_motion,
            config=self.bvh_config,
            duration=duration,
            loop=True,
        )
        self.bake_motion(
            "/fbx_motion",
            self.fbx_motion,
            surface=self.fbx_surface,
            duration=duration,
            loop=True,
        )
        self.bake_motion(
            "/smpl_motion",
            self.smpl_motion,
            surface=self.smpl_surface,
            duration=duration,
            loop=True,
        )
        self.scene.get_prim_at_path("/bvh_motion").set_local_translation(BVH_OFFSET)
        self.scene.get_prim_at_path("/smpl_motion").set_local_translation(SMPL_OFFSET)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.save_scene(path)
        print(f"Saved {self.scene_end_frame + 1} frames at 60 fps to {path}")

    def _setup_bvh(self, materials, *, bake: bool):
        self.bvh_motion: ke.animation.SkeletonMotion = asset.BVHLoader.load_motion(
            bvh_path=str(self.bvh_file),
            scale=self.bvh_scale,
        )
        self.bvh_config = visual.SkeletalVisualConfig(
            bone_color=ke.Vec4(0.35, 0.75, 1.0, 1.0),
            joint_color=ke.Vec4(1.0, 0.55, 0.3, 1.0),
            bone_radius=0.025,
            joint_radius=0.035,
            show_joints=True,
        )
        if bake:
            return
        state: ke.animation.SkeletonState = _shift_root(
            self.bvh_motion.sample(time=0.0, loop=True),
            BVH_OFFSET,
        )
        self.bvh_visual: ke.visual.SkeletalVisual = visual.SkeletalVisual.define(
            app=self,
            material=materials.common,
            path="/bvh_motion",
            state=state,
            config=self.bvh_config,
        )

    def _setup_fbx(self):
        result: ke.asset.FBXImportResult = asset.FBXLoader.parse(
            fbx_path=str(self.fbx_file),
            clip_index=self.fbx_clip_index,
            fps=-1.0,
            scale=self.fbx_scale,
        )
        self.fbx_motion: ke.animation.SkeletonMotion = result.motion
        self.fbx_surface: ke.visual.SkinnedSurface = (
            visual.SkinnedSurface.create_from_fbx_result(
                app=self,
                path="/fbx_motion",
                result=result,
            )
        )

    def _setup_smpl(self, materials, *, bake: bool):
        info: ke.asset.AMASSInfo = asset.AMASSLoader.inspect(
            path=self.smpl_motion_file,
        )
        model: ke.asset.SMPLXModel = SMPLXModel.load(
            path=repository_smplx_model_path(gender="neutral"),
        )
        self.smpl_body: ke.asset.SMPLXBody = model.create_body(betas=info.betas)
        self.smpl_surface: ke.visual.SkinnedSurface = self.smpl_body.create_visual(
            app=self,
            path="/smpl_motion/body" if bake else "/smpl_motion",
            material=materials.pbr,
            color=ke.Vec4(0.72, 0.82, 0.95, 1.0),
        )
        self.smpl_motion: ke.animation.SkeletonMotion = asset.AMASSLoader.load_motion(
            path=self.smpl_motion_file,
            skeleton_tree=self.smpl_body.skeleton_tree,
            model_type="smplx",
            up_axis=ke.UpAxis.Y,
            scale=self.smpl_scale,
        )

    def _apply_bvh_time(self):
        state = _shift_root(
            self.bvh_motion.sample(
                time=self.editor.player.time,
                loop=self.editor.player.loop,
            ),
            BVH_OFFSET,
        )
        self.bvh_visual.apply_state(state=state)

    def _apply_fbx_time(self):
        state = _shift_root(
            self.fbx_motion.sample(
                time=self.editor.player.time,
                loop=self.editor.player.loop,
            ),
            (0.0, 0.0, 0.0),
        )
        self.fbx_surface.apply_state(state=state)

    def _apply_smpl_time(self):
        state = self.smpl_motion.sample(
            time=self.editor.player.time,
            loop=self.editor.player.loop,
        )
        _shift_root(state, SMPL_OFFSET)
        self.smpl_surface.apply_state(state=state)

    def _apply_all_motion_times(self):
        self._apply_bvh_time()
        self._apply_fbx_time()
        self._apply_smpl_time()

    def pre_render(self):
        if self.editor.update(dt=self.get_delta_time()):
            self._apply_all_motion_times()

    def render(self):
        if self.hide_ui:
            return
        imgui.begin("BVH + FBX + SMPL Motion")
        imgui.text("BVH skeleton    FBX skinned mesh    SMPL-X / AMASS")
        changed, self.show_bvh = imgui.checkbox("show BVH", self.show_bvh)
        if changed:
            self.bvh_visual.set_visible(visible=self.show_bvh)
        changed, self.show_fbx = imgui.checkbox("show FBX", self.show_fbx)
        if changed:
            self.fbx_surface.set_visible(visible=self.show_fbx)
        changed, self.show_smpl = imgui.checkbox("show SMPL", self.show_smpl)
        if changed:
            self.smpl_surface.set_visible(visible=self.show_smpl)
        if changed:
            self._apply_smpl_time()
        imgui.end()

        if self.editor.render():
            self._apply_all_motion_times()


def parse_args():
    parser = render_example_parser(description=__doc__)
    parser.add_argument(
        "--export", type=Path, help="Save the three motions as a scene and exit."
    )
    parser.add_argument("--bvh-file", type=Path, default=default_bvh_file())
    parser.add_argument("--fbx-file", type=Path, default=default_fbx_file())
    parser.add_argument("--smpl-motion", type=Path, default=default_amass_file())
    parser.add_argument("--fbx-clip-index", type=int)
    parser.add_argument("--bvh-scale", type=float, default=1.0)
    parser.add_argument("--fbx-scale", type=float, default=0.01)
    parser.add_argument("--smpl-scale", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    return parser.parse_args()


def main():
    args = parse_args()
    paths = {
        "BVH": args.bvh_file.expanduser().resolve(),
        "FBX": args.fbx_file.expanduser().resolve(),
        "SMPL motion": args.smpl_motion.expanduser().resolve(),
    }
    for label, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"{label} file not found: {path}")

    # The example FBX starts with a static take before the Mixamo clip.
    clip_index = args.fbx_clip_index
    if clip_index is None:
        clip_index = 1 if paths["FBX"] == default_fbx_file().resolve() else 0
    app = MultiMotionViewer(
        paths["BVH"],
        paths["FBX"],
        paths["SMPL motion"],
        clip_index,
        args.bvh_scale,
        args.fbx_scale,
        args.smpl_scale,
    )
    if args.export:
        if args.renderer != "native" or args.viewer != "local":
            raise ValueError("--export requires the local Native renderer")
        app.initialize(headless=True, hide_ui=True, up_axis=ke.UpAxis.Y)
        try:
            app.export(args.export)
        finally:
            app.close()
        return

    app.initialize(
        width=args.width,
        height=args.height,
        hide_ui=False,
        up_axis=ke.UpAxis.Y,
        **app_options(args),
    )
    app.start()


if __name__ == "__main__":
    main()
