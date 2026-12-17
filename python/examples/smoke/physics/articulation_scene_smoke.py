"""Check articulated scene exchange against the asset reader and CPU PhysX."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import kangengine as ke


def author(app):
    builder = ke.physics.ArticulationBuilder()
    box = builder.BoxShape((0.1, 0.1, 0.1))
    sphere = builder.SphereShape(0.1)
    inertia = (0.1, 0.12, 0.15)
    builder.add_link("base", inertia_diagonal=inertia, shapes=[box])
    builder.add_link(
        "arm",
        parent="base",
        position=(0, 0, 1),
        quat_xyzw=(0, 0, 0.6, 0.8),
        joint=builder.RevoluteJoint(
            axis=(0, 1, 0),
            joint_offset=(0, 0, -0.25),
            limits=(-np.pi / 2, np.pi / 4),
            kp=8,
            kd=2,
        ),
        inertia_diagonal=inertia,
        shapes=[sphere],
    )
    builder.add_link(
        "tool",
        parent="arm",
        position=(0, 0, 0.5),
        inertia_diagonal=inertia,
        shapes=[box],
    )
    builder.add_link(
        "rail",
        parent="base",
        position=(1, 0, 0),
        joint=builder.PrismaticJoint(axis=(0, 0, -1), limits=(-0.2, 0.3)),
        inertia_diagonal=inertia,
        shapes=[box],
    )
    root = app.scene.define_prim("/Robot", ke.scene.PrimType.XFORM)
    root.set_local_translation(ke.Vec3(0, 0, 2))
    root.create_articulation(builder.build())
    app.scene.add_mesh(
        "/Robot/arm/Visual",
        ke.geometry.create_cube_data(0.2),
        app.create_pbr_material(),
    )


def xyz(v):
    return [v.x, v.y, v.z]


def check(data):
    tree = data.skeleton_tree
    assert data.traversal_order == "DFS"
    assert tree.node_names() == ["base", "arm", "tool", "rail"]
    assert tree.parent_indices() == [-1, 0, 1, 0]
    np.testing.assert_allclose(xyz(tree.local_translation(1)), (0, 0, 1), atol=1e-6)
    np.testing.assert_allclose(xyz(tree.local_translation(2)), (0, 0, 0.5), atol=1e-6)
    q = tree.local_rotation(1)
    np.testing.assert_allclose(abs(0.6 * q.z + 0.8 * q.w), 1, atol=1e-6)
    assert sorted(data.joints) == [1, 3]
    hinge, slider = data.joints[1][0], data.joints[3][0]
    assert hinge.type == ke.asset.JointDescType.REVOLUTE and hinge.name == "arm/0"
    assert slider.type == ke.asset.JointDescType.PRISMATIC and slider.name == "rail/0"
    np.testing.assert_allclose(xyz(hinge.axis), (0, 1, 0), atol=1e-6)
    np.testing.assert_allclose(xyz(slider.axis), (0, 0, -1), atol=1e-6)
    np.testing.assert_allclose(
        (hinge.lo_limit, hinge.hi_limit), (-np.pi / 2, np.pi / 4), atol=1e-6
    )
    np.testing.assert_allclose((slider.lo_limit, slider.hi_limit), (-0.2, 0.3))
    assert (hinge.kp, hinge.kd) == (8, 2)
    np.testing.assert_allclose(hinge.joint_offset, [0, 0, -0.25])
    assert data.collision_geoms[1][0].type == ke.asset.CollisionGeomDescType.SPHERE
    world = ke.physics.PhysicsWorld(ke.physics.PhysicsConfig.z_up())
    robot = ke.physics.Articulation.build(
        world, data, ke.physics.ArticulationConfig.free_base()
    )
    try:
        assert robot.get_dof_names() == ["arm/0", "rail/0"]
        np.testing.assert_allclose(
            robot.get_dof_limits(), [[-np.pi / 2, np.pi / 4], [-0.2, 0.3]], atol=1e-6
        )
        robot.set_dof_state([np.pi / 6, 0.1], [0, 0])
        positions = robot.get_link_positions().reshape(-1, 3)
        # The hinge rotates a 0.25 m lever about child-local Y before the base rotation.
        np.testing.assert_allclose(
            positions[1], [0.035, 0.12, 0.75 + 0.25 * np.cos(np.pi / 6)], atol=1e-5
        )
        np.testing.assert_allclose(positions[3], [1, 0, -0.1], atol=1e-5)
    finally:
        robot.release()


def check_scene(app):
    robot = app.scene.get_prim_at_path("/Robot")
    check(robot.get_articulation())
    assert robot.get_child("tool").get_world_translation().z == 3.5
    assert app.scene.get_prim_at_path("/Robot/arm/Visual").get_mesh_data()
    app.update_and_draw()


def check_registered_scene(app, path):
    world = ke.physics.PhysicsWorld(ke.physics.PhysicsConfig.z_up())
    system = world.get_scene_physics_system()
    root = app.scene.get_prim_at_path("/Robot")
    component = root.get_articulation_component()
    link = root.get_child("arm").get_rigid_body_component()
    system.register_subtree(root=root)
    assert system.registration_count == 1 and link.registered
    system.step()
    assert root.get_world_translation().z < 2
    assert root.get_child("tool").get_world_translation().z < 3.5
    app.update_and_draw()

    # Replacing the scene releases its actors even with Python references alive.
    app.load_scene(path)
    assert not component.registered and not link.registered
    assert system.registration_count == 0
    system.step()


def check_velocity_limits(app, path):
    # Set both a revolute (rad/s) and a prismatic (m/s) limit in the file.
    limited = path.with_name("limits.kscene")
    lines = []
    for line in path.read_text().splitlines():
        lines.append(line)
        if line.lstrip().startswith("upperLimit:"):
            indent = line[: line.index("upperLimit:")]
            lines.append(f"{indent}velocityLimit: 0.1")
    limited.write_text("\n".join(lines) + "\n")

    world = ke.physics.PhysicsWorld(ke.physics.PhysicsConfig.z_up())
    for source in (path, limited):
        app.load_scene(source)
        data = app.scene.get_prim_at_path("/Robot").get_articulation()
        robot = ke.physics.Articulation.build(
            world, data, ke.physics.ArticulationConfig.fixed_base()
        )
        try:
            robot.set_dof_state([0, 0], [2, 2])
            world.step()
            speeds = np.abs(robot.get_dof_velocities())
            if source == path:
                assert np.all(speeds > 1), speeds
            else:
                assert np.all((speeds > 0) & (speeds <= 0.101)), speeds
        finally:
            robot.release()


def check_rejected(app, path):
    original = path.read_text()
    robot = app.scene.get_prim_at_path("/Robot")
    world = ke.physics.PhysicsWorld(ke.physics.PhysicsConfig.z_up())
    system = world.get_scene_physics_system()
    system.register_articulation(robot)
    for old, new in (
        ("parent: arm", "parent: absent"),
        ("parent: arm", "parent: tool"),
        ("child: rail", "child: arm"),
        ("type: Revolute", "type: Spherical"),
        ("kp: 8", "velocityLimit: -1"),
        ("upAxis: Z", "upAxis: Y"),
    ):
        assert old in original
        bad = path.with_name("bad.kscene")
        bad.write_text(original.replace(old, new))
        try:
            app.load_scene(bad)
        except (ValueError, RuntimeError) as error:
            assert "/Robot" in str(error), error
        else:
            raise AssertionError(new)
        assert app.scene.get_prim_at_path("/Robot") is robot
        assert system.registration_count == 1
        np.testing.assert_allclose(system.get_state(robot)["position"], (0, 0, 2))
    system.clear()

    # A broken reference after editing must not overwrite a valid scene.
    robot.get_child("arm").remove_rigid_body_component()
    try:
        app.save_scene(path)
    except (ValueError, RuntimeError) as error:
        assert "/Robot" in str(error), error
    else:
        raise AssertionError("Missing link was accepted")
    assert path.read_text() == original


def check_frames(app, usd):
    # Use a separate USD process so Python and the engine can link different USD builds.
    edit = """
from pxr import Usd, UsdPhysics, Gf, Sdf
import sys
stage = Usd.Stage.Open(sys.argv[1])
root = stage.GetPrimAtPath('/World/Robot')
assert root.HasAPI(UsdPhysics.ArticulationRootAPI)
hinge = next(UsdPhysics.RevoluteJoint(p) for p in root.GetChildren() if p.IsA(UsdPhysics.RevoluteJoint))
assert abs(hinge.GetLowerLimitAttr().Get() + 90) < 1e-4
fixed = UsdPhysics.FixedJoint(root.GetChild('tool_fixed'))
assert fixed.GetBody0Rel().GetTargets()[0].name == 'arm'
fixed.GetLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0.75))
fixed.GetLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0.25))
hinge.GetUpperLimitAttr().Set(30)
base = UsdPhysics.RigidBodyAPI(root.GetChild("base"))
base.CreateVelocityAttr().Set(Gf.Vec3f(-0.5, 0, 0))
base.CreateAngularVelocityAttr().Set(Gf.Vec3f(0, -90, 0))
for key, number in (("position", -15.), ("velocity", -60.)):
    hinge.GetPrim().CreateAttribute("state:angular:physics:" + key, Sdf.ValueTypeNames.Float).Set(number)
hinge.GetPrim().CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float).Set(45)
stage.GetRootLayer().Save()
"""
    subprocess.run([sys.executable, "-c", edit, str(usd)], check=True)
    app.load_scene(usd)
    native = usd.with_name("frames.kscene")
    app.save_scene(native)
    app.load_scene(native)
    robot = app.scene.get_prim_at_path("/Robot")
    data = robot.get_articulation()
    np.testing.assert_allclose(data.joints[1][0].hi_limit, np.pi / 6)
    np.testing.assert_allclose(data.joints[1][0].velocity_limit, np.pi / 4)
    np.testing.assert_allclose(data.skeleton_tree.local_translation(2).z, 0.5)
    saved = usd.with_name("frames.usda")
    app.save_scene(saved)
    runtime = ke.physics.create_scene_runtime(root=robot)
    try:
        for _ in range(2):
            state = runtime.get_state(robot)
            np.testing.assert_allclose(state["linear_velocity"], [-0.5, 0, 0])
            np.testing.assert_allclose(state["angular_velocity"], [0, -np.pi / 2, 0])
            np.testing.assert_allclose(state["dof_positions"], [-np.pi / 12, 0])
            np.testing.assert_allclose(state["dof_velocities"], [-np.pi / 3, 0])
            runtime.step()
            runtime.reset()
    finally:
        runtime.release()
    verify = """
from pxr import Usd, UsdPhysics
import sys
stage = Usd.Stage.Open(sys.argv[1])
joint = UsdPhysics.FixedJoint.Get(stage, '/World/Robot/tool_fixed')
assert joint.GetLocalPos0Attr().Get()[2] == 0.75
assert joint.GetLocalPos1Attr().Get()[2] == 0.25
hinge = next(p for p in stage.GetPrimAtPath('/World/Robot').GetChildren() if p.IsA(UsdPhysics.RevoluteJoint))
assert abs(hinge.GetAttribute("physxJoint:maxJointVelocity").Get() - 45) < 1e-4
assert abs(hinge.GetAttribute("state:angular:physics:position").Get() + 15) < 1e-4
assert abs(hinge.GetAttribute("state:angular:physics:velocity").Get() + 60) < 1e-4
base = stage.GetPrimAtPath("/World/Robot/base")
assert abs(base.GetAttribute("physics:angularVelocity").Get()[1] + 90) < 1e-4
"""
    subprocess.run([sys.executable, "-c", verify, str(saved)], check=True)


def main():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "robot.kscene"
        app = ke.App()
        try:
            app.initialize(
                width=256, height=192, headless=True, hide_ui=True, up_axis=ke.UpAxis.Z
            )
            author(app)
            app.save_scene(path)
            check_velocity_limits(app, path)
            for suffix in (".usda", ".usdc"):
                app.load_scene(path)
                check_scene(app)
                usd = path.with_suffix(suffix)
                app.save_scene(usd)
                check(ke.asset.USDLoader.load_articulation(str(usd), "/World/Robot"))
                app.load_scene(usd)
                check_scene(app)
                native = path.with_name("restored.kscene")
                app.save_scene(native)
                check_registered_scene(app, native)
                check_scene(app)
                if find_spec("pxr"):
                    check_frames(app, usd)
            app.load_scene(path)
            check_rejected(app, path)
        finally:
            app.close()
    print("PASS: articulated scene frames, DFS order, joint limits and rejected edits")


if __name__ == "__main__":
    main()
