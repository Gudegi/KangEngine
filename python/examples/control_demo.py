"""Direct KangEngine Python API control demo.
- KangSimWorld owns PhysX simulation and state cache.
- SimWorldVisualizer syncs simulation objects into the viewer.
- App owns rendering, camera, input, and UI.
"""

from __future__ import annotations

import math
import os

import torch

import kangengine as ke
from kangengine.utils._example_args import app_options, render_example_parser
from kangengine import imgui, keys


def asset_path(*parts: str) -> str:
    return os.path.join(os.path.dirname(ke.__file__), "assets", *parts)


class ControlDemo(ke.App):
    def setup(self):
        self.timing = self.configure_timing(
            ke.SimulationTimingConfig(
                render_hz=60.0,
                physics_hz=120.0,
                fixed_update_hz=60.0,
            )
        )
        self.set_simulation_hotkeys_enabled(True)
        self.elapsed = 0.0
        self.kp = 180.0
        self.kd = 12.0
        self.drive_amp = 0.45
        self.force_duration = 1.2
        self.force_time_left = 0.0
        self.force_vector = torch.tensor([-16.0, 2.0, 0.0], dtype=torch.float32)
        self.arrow_color = torch.tensor([[1.0, 0.9, 0.05, 1.0]], dtype=torch.float32)
        self.empty_vec3 = torch.empty((0, 3), dtype=torch.float32)
        self.empty_vec4 = torch.empty((0, 4), dtype=torch.float32)
        self.force_arrow_scale = 0.05
        self.force_arrow_view = None
        self.force_arrow_visible = False

        materials = self.create_standard_materials()
        self.robot_material = materials.common
        self.rigid_material = materials.common
        self.ground_material = materials.ground

        self.world = ke.sim.KangSimWorld(
            num_envs=1,
            sim_dt=self.timing.physics_dt,
            add_ground=True,
        )
        self.visual = ke.visual.sim.SimWorldVisualizer(self, self.world)

        self.scene.add_ground(scale=100.0, material=self.ground_material)

        self.robot_xml = asset_path("characters", "kw", "kw5.xml")
        self.ball_xml = asset_path("objects", "ball.xml")

        robot_data = self.world.load_mjcf(self.robot_xml, order="DFS")
        self.robot_obj_id = 0
        self.robot = self.world.add_articulation(
            robot_data,
            env_id=0,
            obj_id=self.robot_obj_id,
            name="kw5",
            config=ke.physics.ArticulationConfig.free_base(),
        ).articulation

        ball_data = self.world.load_mjcf(self.ball_xml)
        self.ball_obj_id = 1
        self.ball = self.world.add_rigid(
            ball_data,
            env_id=0,
            obj_id=self.ball_obj_id,
            name="ball",
            pos=torch.tensor([1.1, 0.0, 1.0], dtype=torch.float32),
            density=1000.0,  # approx 7kg
        ).rigid

        self.visual.add_articulation_scene_graph(
            0,
            0,
            self.robot_xml,
            path="/robot",
            order="DFS",
            material=self.robot_material,
            color=torch.tensor([0.25, 0.42, 0.95, 1.0], dtype=torch.float32),
        )
        self.visual.add_rigid_scene_graph(
            0,
            1,
            self.ball_xml,
            path="/ball",
            order="DFS",
            material=self.rigid_material,
            color=torch.tensor([0.95, 0.18, 0.12, 1.0], dtype=torch.float32),
        )

        self.num_dofs = self.robot.num_dofs()
        self.dof_names = self.world.state.get_obj_dof_names(0)
        self.driven_dofs = list(range(self.num_dofs))
        self._reset()

        print("Own control demo")
        print(f"Robot links={self.robot.num_links()} dofs={self.num_dofs}")
        print("First DOFs:", ", ".join(self.dof_names[:8]))

    def _reset(self):
        self.elapsed = 0.0
        zero3 = torch.zeros(3, dtype=torch.float32)
        ident_quat = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
        self.world.set_root_state(
            None,
            0,
            torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32),
            ident_quat,
            linear_velocity=zero3,
            angular_velocity=zero3,
        )
        self.world.set_dof_state(
            None, 0, torch.zeros(self.num_dofs, dtype=torch.float32)
        )
        self.world.set_root_state(
            None,
            1,
            torch.tensor([1.1, 0.0, 1.0], dtype=torch.float32),
            ident_quat,
            linear_velocity=zero3,
            angular_velocity=zero3,
        )
        self.world.clear_cmd()
        self.world.step(substeps=0, apply_commands=False)
        self.visual.sync()

    def _joint_targets(self):
        targets = torch.zeros(self.num_dofs, dtype=torch.float32)
        for local_idx, dof_id in enumerate(self.driven_dofs):
            phase = self.elapsed * 2.0 + local_idx * 0.65
            targets[dof_id] = self.drive_amp * math.sin(phase)
        return targets

    def pre_update(self):
        if self.was_key_pressed(keys.R):
            self._reset()
        if self.was_key_pressed(keys.F):
            self.force_time_left = self.force_duration

    def fixed_update(self, fixed_dt):
        self.elapsed += fixed_dt
        self.world.set_cmd(
            None,
            0,
            self._joint_targets(),
            mode=ke.sim.ControlMode.POS,
            kp=self.kp,
            kd=self.kd,
        )

        if self.force_time_left > 0.0:
            obj_id = self.ball_obj_id
            # obj_id = self.robot_obj_id
            self.world.set_body_force(None, obj_id, 0, self.force_vector)
            self.force_time_left = max(0.0, self.force_time_left - fixed_dt)

        self.world.advance(fixed_dt)

    def pre_render(self):
        self.visual.sync()
        if self.force_time_left > 0.0:
            self._log_force_arrow(self.force_vector, self.ball_obj_id)
        elif self.force_arrow_visible:
            self.force_arrow_view.update_arrows(
                self.empty_vec3,
                self.empty_vec3,
                self.empty_vec4,
            )
            self.force_arrow_visible = False
        self.check_error()

    def _log_force_arrow(self, force, obj_id):
        end = torch.as_tensor(
            self.world.state.get_body_pos(obj_id)[0, 0], dtype=torch.float32
        )
        start = end - force.to(dtype=torch.float32) * self.force_arrow_scale
        starts = start.reshape(1, 3)
        ends = end.reshape(1, 3)

        if self.force_arrow_view is None:
            self.force_arrow_view = self.scene.log_arrows(
                "/debug/force_arrow",
                self.rigid_material,
                starts,
                ends,
                self.arrow_color,
                0.035,
                12,
            )
        else:
            self.force_arrow_view.update_arrows(starts, ends, self.arrow_color)
        self.force_arrow_visible = True

    def render(self):
        if getattr(self, "_hideUI", False):
            return

        robot_root = self.world.state.get_root_pos(0)[0]
        ball_root = self.world.state.get_root_pos(1)[0]
        ball_contact = torch.linalg.vector_norm(
            torch.as_tensor(
                self.world.state.get_ground_contact_forces(1), dtype=torch.float32
            )
        ).item()

        imgui.begin("Control Demo")
        imgui.text("Native KangEngine Python API")
        state = "paused" if self.is_simulation_paused() else "running"
        imgui.text(f"State: {state}")
        imgui.text("Enter: play/pause    Space: pause/step    R: reset    F: kick ball")
        imgui.separator()
        _, self.kp = imgui.slider_float("kp", self.kp, 0.0, 600.0)
        _, self.kd = imgui.slider_float("kd", self.kd, 0.0, 80.0)
        _, self.drive_amp = imgui.slider_float(
            "drive amplitude", self.drive_amp, 0.0, 1.2
        )
        imgui.separator()
        imgui.text(
            f"robot root: {robot_root[0]: .2f}, {robot_root[1]: .2f}, {robot_root[2]: .2f}"
        )
        imgui.text(
            f"ball root:  {ball_root[0]: .2f}, {ball_root[1]: .2f}, {ball_root[2]: .2f}"
        )
        imgui.text(f"ball ground contact |F|: {ball_contact: .2f}")
        imgui.text(f"driven DOFs: {len(self.driven_dofs)} / {self.num_dofs}")
        imgui.end()

    def cleanup(self):
        if hasattr(self, "world"):
            self.world.release()


if __name__ == "__main__":
    args = render_example_parser(description=__doc__).parse_args()
    app = ControlDemo()
    app.initialize(1920, 1080, False, ke.UpAxis.Z, **app_options(args))
    app.start()
