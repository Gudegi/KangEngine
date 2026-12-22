"""Compare scene initial state and physical invariants on PhysX and Newton CPU."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

import kangengine as ke
from articulation_scene_smoke import author as author_robot
from rigid_scene_smoke import author as author_boxes
from scene_physics_system_smoke import box as box_body, reject

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from kangengine_editor.scene.scene_editor_newton import make_newton_solver


def author(app):
    author_boxes(app)
    author_robot(app)
    robot = app.scene.get_prim_at_path("/Robot")
    robot.set_local_translation(ke.Vec3(1, 0, 2))
    robot.get_articulation_component().set_initial_dof_state([-0.25, 0.1], [-0.5, 0.7])
    robot.get_child("base").get_rigid_body_component().set_initial_velocity(
        ke.Vec3(0, -0.1, 0), ke.Vec3(0, 0.2, 0)
    )
    box = app.scene.get_prim_at_path("/Group/Box")
    box.get_rigid_body_component().set_initial_velocity(
        ke.Vec3(-0.1, 0, 0.1), ke.Vec3(0, 0, -0.3)
    )


def roundtrip(app, folder):
    author(app)
    for name in ("source.kscene", "exchange.usda", "roundtrip.kscene"):
        path = folder / name
        app.save_scene(path)
        app.load_scene(path)
    return path


def check_state(runtime, robot, box):
    def check(prim, position, linear, angular, q=(), qd=()):
        state = runtime.get_state(prim)
        for name, expected in (
            ("position", position),
            ("quat_xyzw", (0, 0, 0, 1)),
            ("linear_velocity", linear),
            ("angular_velocity", angular),
            ("dof_positions", q),
            ("dof_velocities", qd),
        ):
            np.testing.assert_allclose(state[name], expected, atol=1e-5, err_msg=name)

    check(robot, (1, 0, 2), (0, -0.1, 0), (0, 0.2, 0), (-0.25, 0.1), (-0.5, 0.7))
    check(box, (0, 0, 2), (-0.1, 0, 0.1), (0, 0, -0.3))


def run(app, backend):
    robot = app.scene.get_prim_at_path("/Robot")
    box = app.scene.get_prim_at_path("/Group/Box")
    runtime = ke.physics.create_scene_runtime(
        app.scene.get_root_prim(), backend=backend
    )
    try:
        ground = runtime.get_state(app.scene.get_prim_at_path("/Ground"))
        np.testing.assert_allclose(ground["position"], (0, 0, -0.1))
        check_state(runtime, robot, box)
        runtime.sync_after_simulation()
        links = ("base", "arm", "tool", "rail")
        poses = np.stack(
            [np.asarray(robot.get_child(name).compute_world_matrix()) for name in links]
        )
        np.testing.assert_allclose(poses[3, :3, 3], (2, 0, 1.9), atol=1e-5)
        if backend == "newton":
            model = runtime.model
            assert [
                name for name in model.body_label if name.startswith("/Robot/")
            ] == [f"/Robot/{name}" for name in links]
            assert [
                name.split("/")[-2] for name in model.joint_label if name.endswith("/0")
            ] == ["arm", "rail"]
            np.testing.assert_allclose(
                model.joint_axis.numpy()[-2:], [[0, 1, 0], [0, 0, -1]], atol=1e-5
            )
        for _ in range(48):
            runtime.step()
        assert box.get_world_translation().z == 2
        runtime.sync_after_simulation()
        assert 1.7 < box.get_world_translation().z < 1.9
        assert 1.6 < robot.get_world_translation().z < 2
        # The slider travels toward its upper limit. Check it during impact,
        # before a solver can rebound back inside the interval.
        peak = 0
        for i in range(432):
            runtime.step()
            if i < 96:
                slide = runtime.get_state(robot)["dof_positions"][1]
                peak = max(peak, slide)
        assert 0.26 < peak <= 0.32, peak
        final = runtime.get_state(box)
        assert 0.09 < final["position"][2] < 0.4, final
        hinge, slide = runtime.get_state(robot)["dof_positions"]
        assert -np.pi / 2 - 0.02 <= hinge <= np.pi / 4 + 0.02, hinge
        assert -0.22 <= slide <= 0.32, slide
        runtime.reset()
        check_state(runtime, robot, box)
        return poses
    finally:
        runtime.release()


def check_custom_solver(app):
    import newton

    def make_solver(model):
        return newton.solvers.SolverFeatherstone(model, angular_damping=0)

    runtime = ke.physics.create_scene_runtime(
        app.scene.get_root_prim(), backend="newton", solver_factory=make_solver
    )
    try:
        current, target = runtime.state, runtime.next_state
        runtime.step()
        assert runtime.state is target and runtime.next_state is current
        # A caller running its own loop owns the collision pass and buffer swap.
        runtime.pipeline.collide(target, runtime.contacts)
        runtime.solver.step(
            target, current, runtime.control, runtime.contacts, runtime.dt
        )
        runtime.state, runtime.next_state = current, target
        runtime.reset()
        check_state(
            runtime,
            app.scene.get_prim_at_path("/Robot"),
            app.scene.get_prim_at_path("/Group/Box"),
        )
    finally:
        runtime.release()
    assert runtime.model is None and runtime.state is None


def check_xpbd(app):
    robot = app.scene.get_prim_at_path("/Robot")
    box = app.scene.get_prim_at_path("/Group/Box")
    runtime = ke.physics.create_scene_runtime(
        app.scene.get_root_prim(), backend="newton", solver_factory=make_newton_solver
    )
    try:
        check_state(runtime, robot, box)
        for _ in range(47):
            runtime.step()
        previous = runtime.get_state(robot)["dof_positions"][1]
        runtime.step()
        runtime.sync_after_simulation()

        # The rail slides along the base's local -Z axis.
        base = np.asarray(robot.get_child("base").compute_world_matrix())
        rail = np.asarray(robot.get_child("rail").compute_world_matrix())
        travel = -(np.linalg.inv(base) @ rail)[2, 3]
        raw = runtime.state.joint_q.numpy().copy()
        state = runtime.get_state(robot)
        assert travel > 0.2
        np.testing.assert_allclose(state["dof_positions"][1], travel, atol=1e-5)
        np.testing.assert_allclose(
            state["dof_velocities"][1], (travel - previous) / runtime.dt, atol=0.01
        )
        np.testing.assert_array_equal(runtime.state.joint_q.numpy(), raw)
        runtime.reset()
        check_state(runtime, robot, box)
    finally:
        runtime.release()


def check_large_scene():
    scene = ke.scene.create_backend(ke.scene.BackendType.NATIVE)
    floor = scene.define_prim("/Floor", ke.scene.PrimType.XFORM)
    floor.set_local_translation(ke.Vec3(0, 0, -0.1))
    floor.set_rigid_body(box_body((32, 32, 0.1)), dynamic=False)
    box = box_body((0.1, 0.1, 0.1))
    for i in range(384):
        prim = scene.define_prim(f"/Box_{i}", ke.scene.PrimType.XFORM)
        prim.set_local_translation(ke.Vec3(i % 16, i // 16, 0.099))
        prim.set_rigid_body(box, dynamic=True)
    runtime = ke.physics.create_scene_runtime(
        scene.get_root_prim(), backend="newton", solver_factory=make_newton_solver
    )
    try:
        assert runtime.pipeline.broad_phase_mode == "sap"
        contacts = runtime.contacts
        runtime.pipeline.collide(runtime.state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        pairs = np.stack(
            [
                contacts.rigid_contact_shape0.numpy()[:count],
                contacts.rigid_contact_shape1.numpy()[:count],
            ],
            axis=1,
        )
        # Each box should touch only the floor, regardless of shape ordering.
        pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        assert len(pairs) == 384
        unique, counts = np.unique(pairs, return_counts=True)
        assert len(unique) == 385 and counts.max() == 384
    finally:
        runtime.release()


def check_reopen(backend, path):
    app = ke.App()
    try:
        app.initialize(
            width=256, height=192, headless=True, hide_ui=True, up_axis=ke.UpAxis.Z
        )
        empty = path.with_name("empty.kscene")
        app.save_scene(empty)
        for steps in (48, 1):
            app.load_scene(path)
            box = app.scene.get_prim_at_path("/Group/Box")
            body = box.get_rigid_body_component()
            assert not body.registered
            runtime = ke.physics.create_scene_runtime(
                app.scene.get_root_prim(),
                backend=backend,
                solver_factory=make_newton_solver if backend == "newton" else None,
            )
            try:
                for _ in range(steps):
                    runtime.step()
                assert box.get_world_translation().z == 2
                runtime.sync_after_simulation()
                height = box.get_world_translation().z
                if steps == 1:
                    assert height > 2
                else:
                    assert 1.7 < height < 1.9
                app.load_scene(empty)
                assert not body.registered
            finally:
                runtime.release()
    finally:
        app.close()


def check_registration(app):
    root = app.scene.get_root_prim()
    robot = app.scene.get_prim_at_path("/Robot")
    arm = robot.get_child("arm")
    box = app.scene.get_prim_at_path("/Group/Box").get_rigid_body_component()
    for backend in ("physx", "newton"):
        reject(
            lambda: ke.physics.create_scene_runtime(arm, backend=backend),
            "articulation link",
        )
    extra = app.scene.define_prim("/Robot/arm/Extra", ke.scene.PrimType.XFORM)
    extra.set_rigid_body(box_body((0.1, 0.1, 0.1)), dynamic=True)
    for backend in ("physx", "newton"):
        reject(
            lambda: ke.physics.create_scene_runtime(root, backend=backend),
            "/Robot/arm/Extra",
        )
        assert not box.registered
    assert app.scene.remove_prim("/Robot/arm/Extra")

    def fail(model):
        raise ValueError("solver construction failed")

    reject(
        lambda: ke.physics.create_scene_runtime(
            root, backend="newton", solver_factory=fail
        ),
        "solver construction failed",
    )
    assert not box.registered and not robot.get_articulation_component().registered


def check_release(app, folder, backend):
    robot = app.scene.get_prim_at_path("/Robot")
    tree = robot.get_articulation_component()
    arm = robot.get_child("arm")
    rest = np.array(arm.compute_local_matrix())
    files = [folder / f"{backend}.{ext}" for ext in ("kscene", "usda")]
    for path in files:
        app.save_scene(path)
    runtime = ke.physics.create_scene_runtime(
        app.scene.get_root_prim(), backend=backend
    )
    try:
        assert tree.registered and arm.get_rigid_body_component().registered
        other = "newton" if backend == "physx" else "physx"
        reject(
            lambda: ke.physics.create_scene_runtime(robot, backend=other),
            "unregistered joint tree",
        )
        for _ in range(32):
            runtime.step()
        runtime.sync_after_simulation()
        assert not np.allclose(arm.compute_local_matrix(), rest)
        for path in files:
            original = path.read_bytes()
            reject(lambda: app.save_scene(path), "before saving")
            assert path.read_bytes() == original
    finally:
        runtime.release()
    assert not tree.registered and not arm.get_rigid_body_component().registered
    np.testing.assert_array_equal(arm.compute_local_matrix(), rest)
    for saved in files:
        app.save_scene(saved)
        app.load_scene(saved)
        robot = app.scene.get_prim_at_path("/Robot")
        runtime = ke.physics.create_scene_runtime(robot, backend=backend)
        try:
            np.testing.assert_allclose(runtime.get_state(robot)["position"], (1, 0, 2))
            runtime.reset()
        finally:
            runtime.release()
        tree = robot.get_articulation_component()
        initial = tree.initial_dof_state
        tree.set_initial_dof_state([0.3, 0.1], [0, 0])
        ke.physics.create_scene_runtime(robot, backend=backend).release()
        tree.set_initial_dof_state(*initial)


def check_posed_links(app, path):
    # External files may already place links at their nonzero coordinates.
    robot = app.scene.get_prim_at_path("/Robot")
    runtime = ke.physics.create_scene_runtime(robot)
    try:
        runtime.reset()
        poses = [(link, link.compute_local_matrix()) for link in robot.get_children()]
    finally:
        runtime.release()
    for link, pose in poses:
        link.set_local_matrix(pose)
    app.save_scene(path)
    app.load_scene(path)
    robot = app.scene.get_prim_at_path("/Robot")
    tree = robot.get_articulation_component()
    tree.set_initial_dof_state([0.35, -0.1], [0, 0])
    runtime = ke.physics.create_scene_runtime(robot, backend="newton")
    try:
        np.testing.assert_allclose(
            runtime.get_state(robot)["dof_positions"], [0.35, -0.1]
        )
        app.load_scene(path)
        assert not tree.registered
        reject(runtime.sync_after_simulation, "bindings changed")
    finally:
        runtime.release()


def main():
    with TemporaryDirectory() as tmp:
        app = ke.App()
        try:
            app.initialize(
                width=256, height=192, headless=True, hide_ui=True, up_axis=ke.UpAxis.Z
            )
            path = roundtrip(app, Path(tmp))
            reference = run(app, "physx")
            app.load_scene(path)
            np.testing.assert_allclose(run(app, "newton"), reference, atol=1e-5)
            check_custom_solver(app)
            check_xpbd(app)
            np.testing.assert_allclose(run(app, "physx"), reference, atol=1e-5)
            check_registration(app)
            for backend in ("physx", "newton"):
                check_release(app, Path(tmp), backend)
            check_posed_links(app, Path(tmp) / "posed.usda")
        finally:
            app.close()
        for backend in ("physx", "newton"):
            check_reopen(backend, Path(tmp) / "source.kscene")
        check_large_scene()
    print("PASS: scene state, contact, limits, reset, ownership and save after release")


if __name__ == "__main__":
    main()
