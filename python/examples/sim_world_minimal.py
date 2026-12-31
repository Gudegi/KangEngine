"""Minimal KangSimWorld example.

Inspired by Newton's basic shape examples: create a small simulation world,
spawn one rigid body, step the world, and sync it to the viewer.
Use --export-usd PATH to save the initial physics scene without opening a window.
"""

from __future__ import annotations

from pathlib import Path

import kangengine as ke
from kangengine.utils._example_args import app_options, render_example_parser
from kangengine import imgui, keys


BALL_XML = str(Path(ke.__file__).resolve().parent / "assets" / "objects" / "ball.xml")
BALL_DENSITY = 600.0
BALL_COLOR = [0.95, 0.2, 0.12, 1.0]
SPAWN_POS = [0.0, 0.0, 1.8]
GROUND_SIZE = 20.0
CAMERA_POSITION = [3.0, -4.0, 2.2]
CAMERA_TARGET = [0.0, 0.0, 0.7]


def export_usd(path: Path) -> None:
    # SimWorldVisualizer owns live instance buffers. Author the same initial
    # bodies on scene prims so USD carries both meshes and physics properties.
    app = ke.App()
    try:
        app.initialize(
            width=256, height=192, headless=True, hide_ui=True, up_axis=ke.UpAxis.Z
        )
        app.set_camera_view(CAMERA_POSITION, CAMERA_TARGET)
        data = ke.asset.RigidDesc.from_articulation(ke.asset.MJCFLoader.load(BALL_XML))
        radius = data.collision_geoms[0].size[0]
        ball = app.scene.add_mesh(
            path="/ball",
            mesh_data=ke.geometry.create_sphere_data(radius, 32, 16),
            material=app.create_pbr_material(base_color=BALL_COLOR),
        ).prim
        ball.set_local_translation(ke.Vec3(*SPAWN_POS))
        ball.set_rigid_body(data, dynamic=True)

        # Match the visible floor with a box whose top is at z = 0.
        ground = app.add_ground(
            scale=GROUND_SIZE, material=app.create_pbr_material()
        ).prim
        floor = ke.asset.CollisionGeomDesc(
            type=ke.asset.CollisionGeomDescType.BOX,
            size=(GROUND_SIZE / 2, GROUND_SIZE / 2, 0.05),
            position=(0, 0, -0.05),
            quat_xyzw=(0, 0, 0, 1),
        )
        ground.set_rigid_body(
            ke.asset.RigidDesc(name="ground", collision_geoms=[floor]), dynamic=False
        )
        app.save_scene(path)
        print(f"Saved {path.resolve()}")
    finally:
        app.close()


class MinimalSimWorldApp(ke.App):
    def setup(self):
        self.timing = self.configure_timing(
            ke.SimulationTimingConfig(
                render_hz=60.0,
                physics_hz=120.0,
                fixed_update_hz=60.0,
            )
        )
        self.set_simulation_hotkeys_enabled(True)

        self.standard_materials = self.create_standard_materials()
        self.add_ground(scale=GROUND_SIZE)
        self.set_camera_view(CAMERA_POSITION, CAMERA_TARGET)

        self.world = ke.sim.KangSimWorld(
            num_envs=1,
            sim_dt=self.timing.physics_dt,
            add_ground=True,
        )
        self.visual = ke.visual.sim.SimWorldVisualizer(self, self.world)

        ball_data = self.world.load_mjcf(BALL_XML)
        self.ball = self.world.add_rigid(
            ball_data,
            env_id=0,
            obj_id=0,
            name="ball",
            pos=SPAWN_POS,
            density=BALL_DENSITY,
        )
        self.ball_visual = self.visual.add(
            self.ball,
            BALL_XML,
            path="/ball",
            material=self.standard_materials.common,
            color=BALL_COLOR,
        )

        self._reset()
        print("Minimal KangSimWorld example: one dynamic rigid body")
        self.check_error()

    def _reset(self):
        self.ball.set_root_state(
            None,
            SPAWN_POS,
            [0.0, 0.0, 0.0, 1.0],
            linear_velocity=[0.0, 0.0, 0.0],
            angular_velocity=[0.0, 0.0, 0.0],
        )
        self.world.step(substeps=0, apply_commands=False)
        self.visual.sync()

    def pre_update(self):
        if self.was_key_pressed(keys.R):
            self._reset()

    def fixed_update(self, fixed_dt):
        self.world.advance(fixed_dt)

    def pre_render(self):
        self.visual.sync()
        self.check_error()

    def render(self):
        pos = self.ball.get_root_pos()

        imgui.begin("Minimal Sim World")
        imgui.text("KangSimWorld + SimWorldVisualizer")
        imgui.text("Enter: play/pause    Space: pause/step    R: reset")
        imgui.separator()
        state = "paused" if self.is_simulation_paused() else "running"
        imgui.text(f"State: {state}")
        imgui.text(f"Ball root: {pos[0]: .2f}, {pos[1]: .2f}, {pos[2]: .2f}")
        imgui.end()

    def cleanup(self):
        if hasattr(self, "visual"):
            self.visual.release()
        if hasattr(self, "world"):
            self.world.release()


def parse_args():
    parser = render_example_parser(description=__doc__)
    parser.add_argument(
        "--export-usd",
        type=Path,
        metavar="PATH",
        help="Save the initial physics scene and exit.",
    )
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()
    if args.export_usd and args.export_usd.suffix not in (".usd", ".usda", ".usdc"):
        parser.error("--export-usd expects a .usd, .usda or .usdc file")
    return args


def main():
    args = parse_args()
    if args.export_usd:
        export_usd(args.export_usd)
        return
    app = MinimalSimWorldApp()
    app.initialize(args.width, args.height, False, ke.UpAxis.Z, **app_options(args))
    app.start()


if __name__ == "__main__":
    main()
