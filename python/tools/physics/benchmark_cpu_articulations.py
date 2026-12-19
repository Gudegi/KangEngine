"""Measure direct CPU PhysX drive updates and stepping without a viewer on macOS or Linux."""

import gc
import json
import resource
import sys
from time import perf_counter_ns

import numpy as np

import kangengine as ke


ROBOTS = 128
DOFS = 6
WARMUP = 200
SAMPLES = 1000


def build_arm():
    builder = ke.physics.ArticulationBuilder()
    shape = builder.SphereShape(radius=0.06)
    inertia = (0.1, 0.1, 0.1)
    builder.add_link("0", inertia_diagonal=inertia, shapes=[shape])
    for i in range(1, DOFS + 1):
        builder.add_link(
            str(i),
            parent=str(i - 1),
            position=(0.25, 0, 0),
            joint=builder.RevoluteJoint(
                axis=(0, 1, 0), limits=(-1.5, 1.5), kp=30, kd=3
            ),
            inertia_diagonal=inertia,
            shapes=[shape],
        )
    return builder


def measure(world, robots):
    # Prepare identical targets before timing so the arms stay active throughout.
    phase = np.arange(WARMUP + SAMPLES)[:, None] * 0.05 + np.arange(DOFS)
    targets = np.ascontiguousarray(0.25 * np.sin(phase), dtype=np.float32)
    controls = [robot.set_drive_targets for robot in robots]
    step = world.step
    samples = []
    collect = gc.isenabled()
    gc.disable()
    try:
        for i, target in enumerate(targets):
            start = perf_counter_ns()
            for control in controls:
                control(target)
            step()
            if i >= WARMUP:
                samples.append(perf_counter_ns() - start)
    finally:
        if collect:
            gc.enable()

    p50, p95 = np.percentile(samples, [50, 95]) / 1000
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "robots": len(robots),
        "world_steps_per_second": 1e9 / np.mean(samples),
        "step_p50_us": p50,
        "step_p95_us": p95,
        "process_peak_mib": peak / (1024**2 if sys.platform == "darwin" else 1024),
    }


def main():
    config = ke.physics.PhysicsConfig.z_up()
    config.dt = 1 / 240
    config.cpu_dispatcher_threads = 4
    world = ke.physics.PhysicsWorld(config)
    fixed = ke.physics.ArticulationConfig.fixed_base()
    template = build_arm().build_template(config=fixed)
    robots = []
    try:
        for _ in range(ROBOTS):
            robots.append(
                ke.physics.Articulation.build_from_template(
                    world, template, config=fixed
                )
            )
        # Keep each arm outside its neighbors' reach.
        for i, robot in enumerate(robots):
            robot.reset_root(ke.Vec3(5 * (i % 16), 5 * (i // 16), 2))
        print(json.dumps(measure(world, robots)), flush=True)
    finally:
        for robot in robots:
            robot.release()


if __name__ == "__main__":
    main()
