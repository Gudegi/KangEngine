"""Check CPU scene registration, transform ownership and component lifetimes."""

import gc

import numpy as np

import kangengine as ke


def box(size):
    shape = ke.asset.CollisionGeomDesc(
        type=ke.asset.CollisionGeomDescType.BOX,
        size=size,
        position=(0, 0, 0),
        quat_xyzw=(0, 0, 0, 1),
    )
    return ke.asset.RigidDesc(collision_geoms=[shape])


def reject(call, reason):
    try:
        call()
    except (ValueError, RuntimeError) as error:
        assert reason in str(error), error
    else:
        raise AssertionError(f"Expected rejection: {reason}")


def two_link_robot():
    builder = ke.physics.ArticulationBuilder()
    sphere = builder.SphereShape(0.1)
    builder.add_link("base", inertia_diagonal=(1, 1, 1), shapes=[sphere])
    builder.add_link(
        "tip",
        parent="base",
        position=(0.5, 0, 0),
        joint=builder.RevoluteJoint(axis=(0, 1, 0), limits=(-1, 1)),
        inertia_diagonal=(1, 1, 1),
        shapes=[sphere],
    )
    return builder.build()


def check_contact_lifetime(action):
    scene = ke.scene.create_backend(ke.scene.BackendType.NATIVE)
    world = ke.physics.PhysicsWorld(ke.physics.PhysicsConfig.z_up())
    system = world.get_scene_physics_system()
    if action == "reset":
        # A shared static floor stays in place when dynamic bodies reset.
        floor = scene.define_prim("/Floor", ke.scene.PrimType.XFORM)
        floor.set_local_translation(ke.Vec3(0, 0, -0.1))
        floor.set_rigid_body(box((3, 3, 0.1)), dynamic=False)
        system.register_rigid_body(floor)
    else:
        world.add_default_ground()

    independent = world.create_dynamic_box((0.1, 0.1, 0.1), (0, 0, 0.1))
    cube = scene.define_prim("/Cube", ke.scene.PrimType.XFORM)
    cube.set_local_translation(ke.Vec3(-1, 0, 0.1))
    cube.set_rigid_body(box((0.1, 0.1, 0.1)), dynamic=True)
    system.register_rigid_body(cube)
    robot = scene.define_prim("/Robot", ke.scene.PrimType.XFORM)
    robot.set_local_translation(ke.Vec3(1, 0, 0.1))
    robot.create_articulation(two_link_robot())
    system.register_articulation(robot)
    system.step()

    # The three actors contact the floor in disjoint X ranges.
    contacts = world.get_contacts()
    assert any(c.position.x < -0.5 for c in contacts)
    assert any(c.position.x > 0.5 for c in contacts)
    count = len(world.get_contacts(rigid=independent))
    force = world.get_rigid_contact_force(independent)
    assert count and force[2] > 0
    if action == "unregister":
        assert system.unregister(robot.get_articulation_component())
        assert all(c.position.x < 0.5 for c in world.get_contacts())
        assert world.num_contacts() > count
        assert system.unregister(cube.get_rigid_body_component())
    elif action == "reset":
        system.reset()
    else:
        system.clear()
    assert world.num_contacts() == count
    np.testing.assert_array_equal(world.get_rigid_contact_force(independent), force)


def check_articulations():
    scene = ke.scene.create_backend(ke.scene.BackendType.NATIVE)
    world = ke.physics.PhysicsWorld(ke.physics.PhysicsConfig.z_up())
    system = world.get_scene_physics_system()
    data = two_link_robot()
    group = scene.define_prim("/Group", ke.scene.PrimType.XFORM)
    group.set_local_translation(ke.Vec3(1, 0, 1))
    group.set_local_rotation_axis_angle(ke.Vec3(0, 0, 1), np.pi / 2)
    robot = scene.define_prim("/Group/Robot", ke.scene.PrimType.XFORM)
    robot.set_local_translation(ke.Vec3(0, 0, 2))
    robot.create_articulation(data)
    component = robot.get_articulation_component()
    tip = robot.get_child("tip")
    body = tip.get_rigid_body_component()
    reject(lambda: world.create_rigid_from_prim(tip), "articulation link")
    assert world.num_body_actors() == 0

    # No child of a registered tree may quietly become a second simulation.
    nested = scene.define_prim("/Group/Robot/Other", ke.scene.PrimType.XFORM)
    nested.create_articulation(data)
    reject(lambda: system.register_subtree(group), "/Group/Robot/Other")
    reject(lambda: system.register_articulation(nested), "nested articulation")
    assert scene.remove_prim("/Group/Robot/Other")
    extra = scene.define_prim("/Group/Robot/tip/Extra", ke.scene.PrimType.XFORM)
    extra.set_rigid_body(box((0.1, 0.1, 0.1)), dynamic=True)
    reject(lambda: system.register_articulation(robot), "/Group/Robot/tip/Extra")
    assert scene.remove_prim("/Group/Robot/tip/Extra")
    assert not component.registered and system.registration_count == 0

    rest = tip.compute_local_matrix()
    tip.set_local_translation(ke.Vec3(0.5, 0, 1))
    reject(lambda: system.register_articulation(robot), "/Group/Robot/tip")
    assert not body.registered and tip.get_local_translation().z == 1
    tip.set_local_matrix(rest)
    system.register_articulation(root=robot)
    assert component.registered and body.registered and system.registration_count == 1
    reject(lambda: system.register_articulation(robot), "unregistered")
    reject(lambda: body.set_data(body.data, dynamic=True), "unregister")
    assert robot.get_articulation().skeleton_tree.node_names() == ["base", "tip"]

    # Direct substeps do not touch the graph. Publish once in world space.
    system.sync_after_simulation()
    end = tip.get_world_translation()
    np.testing.assert_allclose([end.x, end.y, end.z], (1, 0.5, 3), atol=1e-6)
    for _ in range(8):
        world.step()
    assert robot.get_world_translation().z == 3
    system.sync_after_simulation()
    base = robot.get_world_translation()
    assert base.z < 3
    end = tip.get_world_translation()
    # Free-base and child damping differ slightly during the fall.
    np.testing.assert_allclose([end.x, end.y, end.z], (1, 0.5, base.z), atol=1e-4)
    np.testing.assert_allclose(robot.get_local_translation().z, base.z - 1, atol=1e-5)
    group.set_active(False)
    system.step()
    assert robot.get_world_translation().z == base.z
    group.set_active(True)
    robot.set_visible(False)
    system.step()
    assert robot.get_world_translation().z < base.z
    assert system.unregister(component) and not system.unregister(component)
    assert not component.registered and not body.registered
    tip.set_local_matrix(rest)

    # A late failure must roll back both types without disturbing previous actors.
    floor = scene.define_prim("/Floor", ke.scene.PrimType.XFORM)
    floor.set_rigid_body(box((3, 3, 0.1)), dynamic=False)
    system.register_rigid_body(floor)
    cube = scene.define_prim("/Group/Box", ke.scene.PrimType.XFORM)
    cube.set_rigid_body(box((0.1, 0.1, 0.1)), dynamic=True)
    other = scene.define_prim("/Group/Other", ke.scene.PrimType.XFORM)
    other.set_local_translation(ke.Vec3(0, 3, 2))
    other.create_articulation(data)
    other.get_child("tip").set_active(False)
    reject(lambda: system.register_subtree(group), "active dynamic link")
    assert (
        system.registration_count == 1 and floor.get_rigid_body_component().registered
    )
    assert not component.registered and not cube.get_rigid_body_component().registered
    other.get_child("tip").set_active(True)
    system.register_subtree(root=group)
    assert system.registration_count == 4
    assert scene.remove_prim("/Group/Robot/tip")
    assert not component.registered and not body.registered and not body.attached
    assert system.registration_count == 3
    system.step()
    assert other.remove_articulation()
    assert not other.get_child("base").get_rigid_body_component().registered
    assert system.registration_count == 2
    system.clear()
    assert system.registration_count == 0

    # Destroy the world first, while the scene still holds the link components.
    last = scene.define_prim("/Last", ke.scene.PrimType.XFORM)
    last.create_articulation(data)
    system.register_articulation(last)
    system = world = None
    gc.collect()
    assert not last.get_articulation_component().registered
    assert not last.get_child("base").get_rigid_body_component().registered


def main():
    check_articulations()
    for action in ("unregister", "reset", "clear"):
        check_contact_lifetime(action)
    scene = ke.scene.create_backend(ke.scene.BackendType.NATIVE)
    floor = scene.define_prim("/Floor", ke.scene.PrimType.XFORM)
    floor.set_local_translation(ke.Vec3(0, 0, -0.1))
    ground = floor.add_rigid_body_component(box((3, 3, 0.1)), dynamic=False)
    group = scene.define_prim("/Group", ke.scene.PrimType.XFORM)
    group.set_local_translation(ke.Vec3(1, 0, 1))
    prim = scene.define_prim("/Group/Box", ke.scene.PrimType.XFORM)
    prim.set_local_translation(ke.Vec3(0, 0, 1))
    desc = box((0.2, 0.2, 0.2))
    prim.set_rigid_body(desc, dynamic=True)
    body = prim.get_rigid_body_component()
    assert body.attached and body.owner is prim and body.dynamic
    version = body.version
    prim.set_rigid_body(desc, dynamic=True)
    assert body.version == version + 1 and prim.get_rigid_body_component() is body
    bad = body.data
    bad.collision_geoms = []
    reject(lambda: body.set_data(bad, dynamic=True), "missing rigid body colliders")
    # Reject unrepresentable material cache keys before replacing the live data.
    for field in ("static_friction", "dynamic_friction"):
        shape = desc.collision_geoms[0]
        setattr(shape.physics_material, field, 300_000)
        invalid = ke.asset.RigidDesc(collision_geoms=[shape])
        reject(lambda: body.set_data(invalid, dynamic=True), "/Group/Box: friction")
    assert body.version == version + 1
    assert len(body.data.collision_geoms) == 1

    world = ke.physics.PhysicsWorld(ke.physics.PhysicsConfig.z_up())
    system = world.get_scene_physics_system()
    assert system is world.get_scene_physics_system()
    system.register_rigid_body(floor)
    system.register_rigid_body(prim)
    assert body.registered and system.registration_count == 2
    reject(lambda: system.register_rigid_body(prim), "already registered")
    reject(lambda: world.create_rigid_from_prim(prim), "already registered")
    reject(lambda: prim.set_rigid_body(desc, dynamic=True), "unregister")

    # Manual stepping has no implicit scene traversal.
    world.step()
    assert prim.get_world_translation().z == 2
    system.sync_after_simulation()
    assert prim.get_world_translation().z < 2
    group.set_active(False)
    system.step()
    assert world.num_body_actors() == 0 and prim.is_visible()
    group.set_active(True)
    prim.set_visible(False)
    floor.set_local_translation(ke.Vec3(0, 0, 0.4))
    for _ in range(300):
        system.step()
    assert world.num_body_actors() == 1 and not prim.is_visible()
    np.testing.assert_allclose(prim.get_world_translation().z, 0.7, atol=0.015)
    np.testing.assert_allclose(prim.get_local_translation().z, -0.3, atol=0.015)

    # Moving the parent of a sleeping actor cannot move its world pose.
    group.set_local_translation(ke.Vec3(1, 0, 3))
    system.step()
    np.testing.assert_allclose(prim.get_local_translation().z, -2.3, atol=0.015)
    assert system.unregister(ground) and not system.unregister(ground)
    assert not ground.registered and system.registration_count == 1
    assert scene.remove_prim("/Group")
    assert not body.attached and body.owner is None and not body.registered
    assert world.num_body_actors() == system.registration_count == 0
    reject(lambda: body.set_data(desc, dynamic=True), "detached")

    system.register_rigid_body(floor)
    assert floor.remove_rigid_body_component() and not ground.attached
    assert system.registration_count == 0
    assert not world.get_static_collision_geometry()

    builder = ke.physics.ArticulationBuilder()
    for name, parent in (("base", None), ("tip", "base")):
        builder.add_link(
            name,
            parent=parent,
            inertia_diagonal=(1, 1, 1),
            shapes=[builder.SphereShape(0.1)],
        )
    robot = scene.define_prim("/Robot", ke.scene.PrimType.XFORM)
    data = builder.build()

    # Imported visual metadata shares the component but has no physical joints.
    visual = robot.add_articulation_component()
    visual.body_count = 7
    assert not visual.has_joint_tree and robot.get_articulation() is None
    assert not robot.remove_articulation()
    reject(lambda: robot.create_articulation(data), "empty root")
    assert visual.attached and visual.body_count == 7
    assert robot.remove_articulation_component() and not visual.attached

    robot.create_articulation(data)
    component = robot.get_articulation_component()
    assert component.has_joint_tree and component.body_count == 2
    assert component.root_path == "/Robot"
    reject(lambda: setattr(component, "body_count", 7), "visual metadata")
    tip = robot.get_child("tip")
    reject(lambda: system.register_rigid_body(tip), "articulation link")
    assert robot.remove_articulation() and not component.attached
    assert not robot.has_articulation_component()
    assert robot.get_articulation() is None and not robot.remove_articulation()
    system.register_rigid_body(tip)
    system.clear()
    assert world.num_body_actors() == 0

    # The Python system retains its world. World destruction clears callbacks
    # before the remaining prim and component are destroyed.
    system.register_rigid_body(tip)
    world = None
    reject(lambda: ke.physics.PhysicsWorld(), "previous PhysicsWorld")
    system.step()
    system = None
    gc.collect()
    assert not tip.get_rigid_body_component().registered
    assert scene.remove_prim("/Robot")
    ke.physics.PhysicsWorld().step()
    print("PASS: scene physics registration, world poses and teardown")


if __name__ == "__main__":
    main()
