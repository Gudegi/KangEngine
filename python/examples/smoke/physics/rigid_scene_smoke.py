"""Round-trip a compound rigid body and load it into a fresh CPU world."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import kangengine as ke


def box(half_extents, position=(0, 0, 0)):
    shape = ke.asset.CollisionGeomDesc(
        type=ke.asset.CollisionGeomDescType.BOX,
        size=half_extents,
        position=position,
        quat_xyzw=(0, 0, 0, 1),
    )
    material = shape.physics_material
    material.static_friction = 0.8
    material.dynamic_friction = 0.55
    material.restitution = 0.1
    material.friction_combine_mode = ke.physics.MaterialCombineMode.MAX
    return shape


def author(app):
    ground = app.scene.define_prim("/Ground", ke.scene.PrimType.XFORM)
    ground.set_local_translation(ke.Vec3(0, 0, -0.1))
    ground.set_rigid_body(
        ke.asset.RigidDesc(name="floor", collision_geoms=[box((3, 3, 0.1))]),
        dynamic=False,
    )
    group = app.scene.define_prim("/Group", ke.scene.PrimType.XFORM)
    group.set_local_translation(ke.Vec3(0, 0, 1))
    # Visual size is deliberately different from both colliders.
    cube = app.scene.add_mesh(
        "/Group/Box", ke.geometry.create_cube_data(0.4), app.create_pbr_material()
    ).prim
    cube.set_local_translation(ke.Vec3(0, 0, 1))
    sphere = ke.asset.CollisionGeomDesc(
        type=ke.asset.CollisionGeomDescType.SPHERE,
        size=(0.1, 0, 0),
        position=(0, 0, 0.3),
        quat_xyzw=(0, 0, 0.6, 0.8),
    )
    body = ke.asset.RigidDesc(
        name="상자",
        collision_geoms=[box((0.3, 0.25, 0.15), (0, 0, -0.1)), sphere],
        inertial=ke.asset.InertialDesc(
            2.5,
            diag_inertia=(0.12, 0.14, 0.18),
            com=(0, 0, -0.05),
            quat_xyzw=(0, 0, 0.6, 0.8),
        ),
    )
    cube.set_rigid_body(body, dynamic=True)
    body.collision_geoms = []


def check_loaded(app):
    ground = app.scene.get_prim_at_path("/Ground")
    cube = app.scene.get_prim_at_path("/Group/Box")
    assert not ground.is_dynamic_rigid_body() and cube.is_dynamic_rigid_body()
    assert cube.get_mesh_data() and not cube.get_child("Collider_0")
    desc = cube.get_rigid_body()
    assert desc.name == "상자"
    assert desc.inertial.mass == 2.5
    np.testing.assert_allclose(desc.inertial.com.z, -0.05)
    np.testing.assert_allclose(desc.inertial.quat.z, 0.6)
    base, tip = desc.collision_geoms
    np.testing.assert_allclose(base.size, (0.3, 0.25, 0.15))
    np.testing.assert_allclose([base.pos.z, tip.pos.z, tip.quat.z], (-0.1, 0.3, 0.6))
    assert tip.type == ke.asset.CollisionGeomDescType.SPHERE
    np.testing.assert_allclose(tip.size[0], 0.1)
    assert (
        base.physics_material.friction_combine_mode
        == ke.physics.MaterialCombineMode.MAX
    )
    desc.name = "mutated copy"
    assert cube.get_rigid_body().name == "상자"
    app.update_and_draw()

    config = ke.physics.PhysicsConfig.z_up()
    config.dt = 1.0 / 120
    world = ke.sim.KangSimWorld(
        physics_config=config,
        sim_device="cpu",
        state_device="cpu",
        add_ground=False,
    )
    try:
        physics = world.physics
        physics.create_rigid_from_prim(ground)
        actor = physics.create_rigid_from_prim(cube)
        assert actor.get_mass() == 2.5
        np.testing.assert_allclose(actor.get_mass_space_inertia(), (0.12, 0.14, 0.18))
        material = actor.get_collision_materials()[0]
        np.testing.assert_allclose(
            (material.static_friction, material.dynamic_friction, material.restitution),
            (0.8, 0.55, 0.1),
        )
        np.testing.assert_allclose(actor.get_root_position()[2], 2)
        for _ in range(240):
            physics.step()
        # The local bottom of the collider is -0.25, independent of the visual mesh.
        np.testing.assert_allclose(actor.get_root_position()[2], 0.25, atol=0.02)
    finally:
        world.release()


def check_external_edit(app, path):
    # Keep Python USD and the engine's linked USD library in separate processes.
    edit = """
import sys
from pxr import Usd, UsdPhysics, UsdShade, UsdGeom
stage = Usd.Stage.Open(sys.argv[1])
ground = stage.GetPrimAtPath("/World/Ground")
box = stage.GetPrimAtPath("/World/Group/Box")
assert not ground.HasAPI(UsdPhysics.RigidBodyAPI)
assert box.HasAPI(UsdPhysics.RigidBodyAPI)
assert box.IsA(UsdGeom.Xform) and box.GetChild("Visual").IsA(UsdGeom.Mesh)
mass = UsdPhysics.MassAPI(box)
assert mass.GetMassAttr().Get() == 2.5
collider = box.GetChild("Collider_0")
assert collider.HasAPI(UsdPhysics.CollisionAPI)
assert UsdGeom.Imageable(collider).GetVisibilityAttr().Get() == "invisible"
material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
physics = UsdPhysics.MaterialAPI(material.GetPrim())
assert abs(physics.GetDynamicFrictionAttr().Get() - 0.55) < 1e-6
mass.GetMassAttr().Set(3.5)
physics.GetRestitutionAttr().Set(0.375)
stage.GetRootLayer().Save()
"""
    subprocess.run([sys.executable, "-c", edit, str(path)], check=True)
    app.load_scene(path)
    body = app.scene.get_prim_at_path("/Group/Box").get_rigid_body()
    assert body.inertial.mass == 3.5
    assert body.collision_geoms[0].physics_material.restitution == 0.375


def check_external_scene(app, directory):
    path = directory / "external.usda"
    source = """#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 1
)
def Xform "Crate" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {
    float physics:mass = 4
    float3 physics:diagonalInertia = (2, 3, 4)
    def Cube "Base" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {
        double size = 1
        double3 xformOp:translate = (0, 1, 0)
        float3 xformOp:scale = (1, 2, 3)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }
}
"""
    path.write_text(source)
    app.load_scene(path)
    assert app.scene.get_prim_at_path("/Crate/Base").get_mesh_data()
    crate = app.scene.get_prim_at_path("/Crate")
    body = crate.get_rigid_body()
    assert crate.is_dynamic_rigid_body() and body.inertial.mass == 4
    (shape,) = body.collision_geoms
    np.testing.assert_allclose(shape.size, [0.5, 1, 1.5])
    assert shape.pos.y == 1
    bad = directory / "kinematic.usda"
    bad.write_text(
        source.replace(
            "float physics:mass",
            "bool physics:kinematicEnabled = true\n    float physics:mass",
        )
    )
    try:
        app.load_scene(bad)
    except ValueError as error:
        assert "/Crate" in str(error), error
    else:
        raise AssertionError("An unsupported body was silently made dynamic")
    assert app.scene.get_prim_at_path("/Crate") is crate


def check_rejected(app, original):
    cube = app.scene.get_prim_at_path("/Group/Box")
    data = original.read_text()
    broken = original.with_name("invalid.kscene")
    for old, new in (("mass: 2.5", "mass: -1"), ("type: Sphere", "type: Capsule")):
        assert old in data
        broken.write_text(data.replace(old, new))
        try:
            app.load_scene(broken)
        except ValueError as error:
            assert "/Group/Box" in str(error), error
        else:
            raise AssertionError("Invalid rigid body replaced the live scene")
        assert app.scene.get_prim_at_path("/Group/Box") is cube

    previous = original.read_bytes()
    cube.set_local_scale(ke.Vec3(2, 1, 1))
    try:
        app.save_scene(original)
    except ValueError as error:
        assert "/Group/Box" in str(error), error
    else:
        raise AssertionError("Non-rigid body placement was accepted")
    assert original.read_bytes() == previous


def check_rotated_parent(app, directory):
    # A general rotation can round the affine row when converting world to local.
    group = app.scene.get_prim_at_path("/Group")
    group.set_local_rotation_axis_angle(ke.Vec3(0.6, 0, 0.8), 0.04)
    cube = app.scene.get_prim_at_path("/Group/Box")
    world = ke.physics.PhysicsWorld(ke.physics.PhysicsConfig.z_up())
    system = world.get_scene_physics_system()
    system.register_rigid_body(cube)
    system.step()
    system.clear()
    expected = np.asarray(cube.compute_world_matrix()).copy()
    system.register_rigid_body(cube)
    system.clear()

    paths = [directory / f"rotated.{ext}" for ext in ("kscene", "usda", "usdc")]
    for path in paths:
        app.save_scene(path)
    for path in paths:
        app.load_scene(path)
        restored = app.scene.get_prim_at_path("/Group/Box")
        np.testing.assert_allclose(restored.compute_world_matrix(), expected, atol=1e-5)
        system.register_rigid_body(restored)
        system.clear()


def check_scene_replacement(app, path):
    world = ke.physics.PhysicsWorld(ke.physics.PhysicsConfig.z_up())
    system = world.get_scene_physics_system()
    prim = app.scene.get_prim_at_path("/Group/Box")
    component = prim.get_rigid_body_component()
    system.register_rigid_body(prim)
    assert world.num_body_actors() == 1
    bad = path.with_name("bad.kscene")
    bad.write_text(path.read_text().replace("mass: 2.5", "mass: -1"))
    try:
        app.load_scene(bad)
    except ValueError:
        assert component.registered and world.num_body_actors() == 1
    else:
        raise AssertionError("Invalid replacement was accepted")
    prim.set_active(False)
    system.sync_before_simulation()
    app.load_scene(path)
    # The borrowed prim keeps the retired graph readable but not simulated.
    assert component.owner is prim and not component.registered
    assert prim.get_rigid_body().name == "상자"
    assert system.registration_count == world.num_body_actors() == 0
    restored = app.scene.get_prim_at_path("/Group/Box").get_rigid_body_component()
    assert restored.attached and not restored.registered


def main():
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        original = directory / "bodies.kscene"
        app = ke.App()
        try:
            app.initialize(
                width=256, height=192, headless=True, hide_ui=True, up_axis=ke.UpAxis.Z
            )
            author(app)
            app.save_scene(original)
        finally:
            app.close()

        app = ke.App()
        try:
            app.initialize(width=256, height=192, headless=True, hide_ui=True)
            app.load_scene(original)
            check_rotated_parent(app, directory)
            app.load_scene(original)
            check_scene_replacement(app, original)
            check_loaded(app)
            for suffix in ("usda", "usdc"):
                app.load_scene(original)
                usd = original.with_suffix("." + suffix)
                app.save_scene(usd)
                app.load_scene(usd)
                check_loaded(app)
                saved = directory / f"{suffix}.kscene"
                app.save_scene(saved)
                app.load_scene(saved)
                check_loaded(app)
                if find_spec("pxr"):
                    check_external_edit(app, usd)
            check_rejected(app, original)
            check_external_scene(app, directory)
        finally:
            app.close()
    print(
        "PASS: compound colliders, inertia, materials and CPU collision after scene exchange"
    )


if __name__ == "__main__":
    main()
