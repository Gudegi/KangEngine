# Building an articulation in Python

**Related API** · {py:obj}`physics.ArticulationBuilder.add_link <kangengine.physics.ArticulationBuilder.add_link>`

Build a mechanism from boxes and spheres with `ArticulationBuilder`.
Connect links with hinge, slider, spherical, or fixed joints without
an MJCF or URDF file.

## Create a base and hinged arm

```python
import kangengine as ke

Builder = ke.physics.ArticulationBuilder
builder: ke.physics.ArticulationBuilder = Builder()
builder.add_link(
    "base", mass=2., inertia_diagonal=(.1, .1, .1),
    shapes=[Builder.BoxShape(half_extents=(.2, .2, .2))])
builder.add_link(
    "arm", parent="base", position=(0., 0., 1.),
    joint=Builder.RevoluteJoint(
        axis=(0., 1., 0.), joint_offset=(0., 0., -.5)),
    mass=1., inertia_diagonal=(.1, .1, .01),
    shapes=[Builder.BoxShape(half_extents=(.05, .05, .5))])

config: ke.physics.ArticulationConfig = ke.physics.ArticulationConfig.fixed_base()
template: ke.physics.ArticulationTemplate = builder.build_template(config=config)
world: ke.physics.PhysicsWorld = ke.physics.PhysicsWorld()
robot: ke.physics.Articulation = ke.physics.Articulation.build_from_template(
    physics=world, template=template, config=config
)
try:
    world.step()
    print(robot.num_dofs())  # 1
finally:
    robot.release()
    del robot, world
```

This runs one step without a viewer. Release the robot and its world before
creating another PhysX world in the same process.

Add the root first, then its children. Each parent must already exist, and link
names must be unique. Use `fixed_base()` to fix the root or `free_base()` to let
it move. Reuse the template to create multiple independent robots. You can also
pass `builder.build()` or its template to `KangSimWorld.add_articulation(...)`.

## Save a robot in a scene

Use the builder above in a Native App initialized with `up_axis=ke.UpAxis.Z`.
Use meters and place the robot by moving its root. Add visual meshes to
the links separately.

```python
root: ke.scene.Prim = app.scene.define_prim(
    path="/Robot", prim_type=ke.scene.PrimType.XFORM
)
root.set_local_translation(ke.Vec3(0, 0, 2))
root.create_articulation(data=builder.build())
root.get_articulation_component().set_initial_dof_state(
    positions=[0.25], velocities=[-0.5]
)
app.save_scene(path="robot.kscene")

app.load_scene(path="robot.kscene")
root = app.scene.get_prim_at_path(path="/Robot")
data: ke.asset.ArticulationDesc = root.get_articulation()
print(data.skeleton_tree.node_names())  # ['base', 'arm']
```

- Start with an empty Xform and an untransformed base link. Add links in
  depth-first order with mass, inertia and box or sphere colliders.
- Scene files support fixed, revolute and prismatic joints. With USD support,
  use `.usda` or `.usdc`. Angular values use radians in Python and degrees in USD.
- Initial positions and velocities default to zero. List movable joints in
  depth-first order. Use rad and rad/s for hinges, m and m/s for sliders.
  Set [base velocity](RIGID_BODIES.md#save-a-rigid-body-in-a-scene) on the base link.

## Simulate the loaded robot

Register the robot's root in a fresh Z-up CPU world. The base moves freely.

```python
physics: ke.physics.PhysicsWorld = ke.physics.PhysicsWorld(
    config=ke.physics.PhysicsConfig.z_up()
)
system: ke.physics.ScenePhysicsSystem = physics.get_scene_physics_system()
system.register_articulation(root=root)
try:
    system.step()
    system.reset()  # Restore the initial base pose and joint state.
finally:
    system.clear()
    del system, physics
```

Keep independent bodies outside the robot's subtree. To simulate a robot
and a floor together, [register their common parent](RIGID_BODIES.md#keep-scene-prims-in-sync).

## Choose a joint

Joint and shape specifications belong to `ArticulationBuilder` (aliased as
`Builder` above); they describe the model before runtime objects are created.

| Configuration | Movement | Limits |
| --- | --- | --- |
| `Builder.RevoluteJoint(axis=...)` | One rotation axis | Radians |
| `Builder.PrismaticJoint(axis=...)` | One translation axis | Meters |
| `Builder.SphericalJoint()` | Three angular degrees of freedom | Three pairs, in radians |
| `Builder.FixedJoint()` or `joint=None` on a child | Fixed to parent | None |

Use `limits=(lower, upper)` for a hinge or slider. `kp` and `kd` set joint drive
gains. A root has no parent joint; its fixed/free setting comes from the
articulation config.

## Understand the coordinates

- Link `position` and `quat_xyzw` place its origin relative to its parent
  when joint positions are zero.
- Joint `axis` and `joint_offset` are expressed in the child link's coordinates.
- Shape positions and `com` are also local to the link. Moving a shape or its
  center of mass does not move the link origin.
- `Builder.BoxShape.half_extents` are half the box dimensions, in meters.

`joint_offset` locates the joint relative to the child link origin. In the arm
example, the box is 1 m long and centered on its link origin. The hinge is at
its lower end, so `joint_offset=(0, 0, -.5)`. If you instead place the link
origin at the hinge and offset the shape from it, the joint offset can be zero.

Supply positive mass and diagonal inertia about `com`, with inertia axes aligned
to the link axes. The builder does not calculate mass or inertia from shapes.

## Try the scissor mechanism

```bash
python python/examples/procedural_articulation.py
```

Move the GUI slider to raise or lower the three-stage mechanism. It combines
one slider, six hinges, and three external D6 pivots.

An articulation's internal links form a tree: each child has one parent.
To close a loop, first build the articulation, then connect existing links with
[external D6 joints](D6_JOINTS.md).

## Current limits

- Define the topology before creating the articulation; the builder does not
  edit a running robot's topology.
- Authored collision shapes are boxes and spheres. Use asset importers for
  other supported geometry types.
- Automatic inertia calculation and rotated inertia frames are not exposed.
- Nonzero `joint_offset` is supported in physics, but `ArticulationMotionMapper`
  rejects it when converting to or from SkeletonState/SkeletonMotion. Those
  formats use fixed child translations and cannot represent these displaced
  pivots with the same body topology. Store joint motion as `ArticulationMotion`
  and read link positions from physics instead. External D6 frames do not
  impose this motion-conversion restriction.
