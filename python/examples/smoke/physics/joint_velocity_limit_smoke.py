"""Exercise per-instance PhysX joint speed limits. Pass --gpu for CUDA."""

import argparse
import tempfile
from pathlib import Path
from functools import partial

import kangengine as ke
import numpy as np


def measure(path, limits, joint, axis, *, gpu):
    path.write_text(f"""<mujoco>
    <compiler angle="radian"/>
    <worldbody><body name="base">
        <geom type="sphere" size="0.04" mass="1"/>
        <body name="tip" pos="0 0 0.4">
            {joint}
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
    </body></worldbody></mujoco>""")
    world = ke.sim.KangSimWorld(num_envs=1, sim_dt=1 / 240, add_ground=False, sim_device="cuda:0" if gpu else "cpu")
    try:
        data = world.load_mjcf(str(path))
        robot = world.add_articulation(
            data, env_id=0, obj_id=0, name="test", config=ke.physics.ArticulationConfig.fixed_base()
        )
        if limits is not None:
            robot.set_velocity_limits(limits)
        if robot.num_dofs == 3 and limits is not None:
            for invalid in ([1, 2], [0.1, -1, 1], float("inf"), float("nan")):
                with np.testing.assert_raises(ValueError):
                    robot.set_velocity_limits(invalid)
        q = np.zeros(robot.num_dofs, dtype=np.float32)
        robot.set_dof_state(None, q, q)
        robot.articulation.set_kps([20.0] * robot.num_dofs)
        robot.articulation.set_kds([2.0] * robot.num_dofs)
        if gpu:
            world.init_gpu_system()
        world.step(substeps=0, apply_commands=False)
        target = q.copy()
        target[axis] = 0.7
        for _ in range(5):
            robot.set_cmd(None, target, mode="pos", kp=None, kd=None)
            world.step(substeps=2)
        return float(robot.get_dof_vel().reshape(-1)[axis])
    finally:
        world.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    run = partial(measure, gpu=parser.parse_args().gpu)
    ball = '<joint name="shoulder" type="ball"/>'
    hinge = '<joint name="knee" type="hinge" axis="1 0 0" range="-2 2"/>'
    limits = [2.0, 1.0, 2.0]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "robot.xml"
        assert run(path, None, ball, 1) > 2.5
        np.testing.assert_allclose(run(path, 2.0, hinge, 0), 2, atol=0.05)
        np.testing.assert_allclose(run(path, 1.5, ball, 2), 1.5, atol=0.05)
        rates = [run(path, limits, ball, axis) for axis in range(3)]
        np.testing.assert_allclose(rates, [2, 1, 2], atol=0.05)
        np.testing.assert_allclose(run(path, np.array(limits, dtype=np.float32), ball, 1), 1, atol=0.05)
    print("PASS: hinge and spherical joint velocity limits")


if __name__ == "__main__":
    main()
