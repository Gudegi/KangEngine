# Rigid Bodies

**Related API** · {py:obj}`world.add_rigid <kangengine.sim.KangSimWorld.add_rigid>`

A rigid body moves without deforming. Reuse one description across environments.

- To draw an object at supplied poses, [render without physics](#render-without-physics).
- To simulate it, [register one body](#register-a-body) or
  [place bodies in multiple environments](#place-a-body-in-each-environment).
- For a runnable viewer with surface queries, see the
  [interactive stair raycast example](PROCEDURAL_TERRAIN.md#try-the-interactive-stair-raycast-example).

The basic example needs no asset files. Rendering requires an initialized
`app` (see [Hello App](../getting_started/HELLO_APP.md)).

```{note}
Simulation snippets use CPU PhysX with Z-up unless stated otherwise.
When attaching simulated visuals, initialize
the App with `up_axis=ke.UpAxis.Z` instead of the Y-up setting in Hello App.
```

## Drop a ball

Run `python python/examples/sim_world_minimal.py` to drop a ball from 1.8 m in a Z-up world.
The [ten-box reset script](../scene_rendering/BROWSER_SCENE.md#reset-the-ten-boxes)
uses a separate Y-up scene.

```{raw} html
<div data-ke-example></div>
```

## Prepare a rigid description

Use `ke.asset.RigidDesc` to prepare visual geometry, collision geometry, and
optional mass properties. One description can supply multiple visual or
simulated instances with independent poses.

Create a 1.0 × 0.6 × 0.8 meter box with separate visual and collision geometry:

```python
import kangengine as ke

mesh: ke.scene.MeshData = ke.geometry.create_box_data(
    x_scale=1.0, y_scale=0.6, z_scale=0.8
)
material: ke.material.PBRMaterial = ke.material.PBRMaterial()
material.base_color = ke.Vec4(0.8, 0.4, 0.2, 1.0)
material.roughness = 0.45

box_collider: ke.asset.CollisionGeomDesc = ke.asset.CollisionGeomDesc(
    type=ke.asset.CollisionGeomDescType.BOX,
    size=[0.5, 0.3, 0.4],  # Half extents in meters.
    position=[0.0, 0.0, 0.0],
    quat_xyzw=[0.0, 0.0, 0.0, 1.0],
)
box_asset: ke.asset.RigidDesc = ke.asset.RigidDesc(
    visual_geoms=[ke.asset.VisualGeomDesc(mesh_data=mesh, material=material)],
    collision_geoms=[box_collider],
)
```

`visual_geoms` holds `VisualGeomDesc` parts, each with its own mesh, local
position, rotation, scale, and material. `collision_geoms` independently
defines the physics shapes in the same body-local frame. They need not have the
same detail or number of parts. Articulations use the same visual part and
material types.

Without an `inertial` description, the instance density and its colliders
determine mass properties. Supply `ke.asset.InertialDesc` for authored mass,
center of mass, and diagonal inertia.

```{warning}
Finish editing descriptions, meshes, and source materials before creating
instances: later changes do not automatically update existing visuals or
collision/query caches. For changed geometry, create new mesh data and a new
description, then recreate the instances.
```

For imported geometry, see [Load Assets](../scene_rendering/LOAD_ASSETS.md#rigid-body-sources);
for textures and appearance, see
[storing texture paths in an asset](../scene_rendering/MATERIALS_TEXTURES.md#store-texture-paths-in-an-asset).

## Render without physics

Using `box_asset` from the preparation example and an initialized `app`:

```python
import kangengine as ke

box_visual: ke.visual.RigidVisual = ke.visual.RigidVisual(
    app=app, path="/props/box", data=box_asset
)
box_visual.apply_pose(position=(1.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0))
```

This creates scene objects without a physics world. `apply_pose()` takes a
world position `[3]` in meters and a unit XYZW quaternion `[4]`, including when
the visual has a transformed parent. Parts retain their authored local poses,
scales, and materials. Multiple visuals can share `box_asset` and use different
poses. Remove them with `box_visual.remove()` when finished.

## Save a rigid body in a scene

Use `mesh` and `box_asset` from the preparation example in a Z-up Native App.
Set `dynamic=False` for a fixed body such as a floor.

```python
box_prim: ke.scene.Prim = app.scene.add_mesh(
    path="/Box", mesh_data=mesh, material=app.create_pbr_material()
).prim
box_prim.set_local_translation(ke.Vec3(0, 0, 1.8))
box_prim.set_rigid_body(data=box_asset, dynamic=True)
box_prim.get_rigid_body_component().set_initial_velocity(
    linear=ke.Vec3(0.5, 0, 0), angular=ke.Vec3(0, 0, -1)
)
app.save_scene(path="box.kscene")

app.load_scene(path="box.kscene")
box_prim = app.scene.get_prim_at_path(path="/Box")
```

- Use box or sphere colliders on an Xform or Mesh. Keep the body and its
  parents free of scale and shear. Scale visual children separately.
- Set center-of-mass velocity (m/s) and angular velocity (rad/s) in world
  coordinates. Both default to zero.

## Preview scene physics

Run the ball drop or open your saved scene in the [Scene Editor](../tools/SCENE_EDITOR.md).

```bash
python python/examples/simulation/scene_editor_ball_drop.py
python python/tools/kangengine_editor box.kscene
```

- Select a body to edit its initial values in **Inspector**. Click the eye
  beside **Colliders** to see its shapes in orange. During playback, **Physics
  Inspection** shows current velocities separately from the initial values.
- For the whole scene, open **Physics Inspector** in the viewport eye menu.
  Choose static or dynamic colliders, with **(Simple)** for outlines.
  Use **Pick Colliders** to select by collision shape in Inspect mode.
  You can also show centers of mass, axes, and contacts during playback.
- **Enter** plays or pauses. **Space** pauses or steps (1/240 s).
  To pull a body during playback, select **Apply Force** and Shift + left drag.
- **Reset** returns to the initial state. **R** also pauses.
  **Stop** restores the original poses and lets you edit or save.

## Keep scene prims in sync

Register the loaded box in a fresh CPU world. Each `system.step()` advances
physics and updates the prim's pose.

```python
physics: ke.physics.PhysicsWorld = ke.physics.PhysicsWorld(
    config=ke.physics.PhysicsConfig.z_up()
)
system: ke.physics.ScenePhysicsSystem = physics.get_scene_physics_system()
system.register_rigid_body(prim=box_prim)
try:
    system.step()
    print(box_prim.get_world_translation().z)  # below 1.8 m after one step
finally:
    system.clear()
    del system, physics
```

- To simulate several bodies and [robots](ARTICULATION_BUILDER.md#simulate-the-loaded-robot)
  together, use `system.register_subtree(root=group)` on their common parent.
- For multiple steps per draw, call `system.sync_before_simulation()` once,
  run `physics.step()` for each substep, then call `system.sync_after_simulation()`.
- To simulate a separate copy without updating the prim, use
  `physics.create_rigid_from_prim(prim=box_prim)` instead of registering it.

## Register a body

For physics, use the same `box_asset` prepared above:

```python
import kangengine as ke

world: ke.sim.KangSimWorld = ke.sim.KangSimWorld(
    num_envs=1, sim_dt=1.0 / 120.0, add_ground=True
)
box: ke.sim.SimRigid = world.add_rigid(
    box_asset,
    env_id=0,
    obj_id=0,
    name="box",
    pos=[0.0, 0.0, 1.8],
    density=600.0,
)
world.step()
```

This registers and steps the physics body. To display it, attach a visualizer
as shown in [Attach and synchronize simulated visuals](#attach-and-synchronize-simulated-visuals).

`env_id` selects an environment. `obj_id` is an object slot within it, shared
by rigid bodies and articulations; each `(env_id, obj_id)` must be unused before
registration. Across environments, the same `obj_id` groups instances into a
batch. It does not identify a mesh or asset type. See
[Object identifiers](INDEX.md#object-identifiers) for the shared terminology.

`world.add_rigid()` creates a dynamic body by default. Use `kinematic=True`
for a body unaffected by gravity and contact forces, or
`world.add_static_rigid()` for fixed geometry. Reposition kinematic bodies
through pose resets; see [State and Reset](STATE_AND_RESET.md) for the
distinction from continuous kinematic motion.

The returned `box` supports the same pose reset API as the batch below;
`env_ids=None` selects its single environment. For a complete simulation loop,
see [First Simulation](../getting_started/FIRST_SIMULATION.md).

## Attach and synchronize simulated visuals

Using the single body's `world` and `box`, plus an initialized Z-up `app`:

```python
import kangengine as ke

viewer: ke.visual.sim.SimWorldVisualizer = ke.visual.sim.SimWorldVisualizer(
    app=app, world=world
)
rendered: ke.visual.sim.VisualBatch = viewer.add(sim_handle=box, path="/scenery")
viewer.sync()
```

The registered description supplies the visual geometry and materials, so no
`mjcf_path` is needed. Synchronize after simulation or applied resets and before
drawing. For CUDA simulation, initialize the GPU runtime before `viewer.add()`.
See [Simulation Visualization](VISUALIZATION.md) for the shared viewer workflow.

## Place a body in each environment

Reuse `box_asset` to place the same box in three environments. This replaces
the single-body world above; release its viewer first if you attached one:

```python
import kangengine as ke

world.release()
world: ke.sim.KangSimWorld = ke.sim.KangSimWorld(num_envs=3, add_ground=True)
cloner: ke.sim.GridCloner = ke.sim.GridCloner(world, spacing=10.0)
rigids: ke.sim.SimRigidBatch = cloner.add_rigid(
    box_asset, obj_id=0, initial_root_pos=(0.0, 0.0, 1.8), density=600.0
)
```

The source geometry is shared; each environment owns its physical actor and
collision shapes. Initial positions are relative to `cloner.env_origins`,
and environment collision groups isolate bodies from other environments.
For different sources per environment and batch layout constraints, see
[Multi-Environment Simulation](MULTI_ENV.md#different-rigid-sources-per-environment).

For the new `world`, create a new `SimWorldVisualizer` and call
`viewer.add()` with `sim_handle=rigids`.

## Reset selected poses

Reset positions use world coordinates. Add an environment origin to an
environment-local offset to move only that box:

```python
import torch

position = cloner.env_origins[1:2] + torch.tensor([[0.0, 0.0, 0.8]])
quat_xyzw = torch.tensor([[0.0, 0.0, 0.38268343, 0.92387953]])  # 45° yaw.
rigids.set_root_state(env_ids=[1], pos=position, quat_xyzw=quat_xyzw, immediate=True)
```

This CPU example changes environment 1 immediately. Read its new pose with
`rigids.get_root_pose(env_ids=[1])`. If you use `get_root_pos()`, call
`world.refresh()` first to update the cached positions.
Positions are in meters and rotations are unit XYZW quaternions.
`env_ids=None` selects every environment in the view. With the default
`immediate=False`, resets take effect when `world.apply_resets()` or
`world.step()` runs.

GPU resets use `immediate=False`; supported input devices, velocity changes,
and reset ordering are described in [State and Reset](STATE_AND_RESET.md).
To read collider poses rather than body poses, use
`rigids.get_collision_shape_pose()`:
[Collision Shapes](COLLISION_SHAPES.md).

## Clean up

| Objects created | Release when finished |
| --- | --- |
| Standalone `box_visual` | `box_visual.remove()` |
| Simulated visuals through `viewer` | `viewer.release()` |
| Physics `world` | `world.release()` |

Remove visuals and release the viewer before releasing the world and closing
the App. Put these calls in `App.cleanup()` when using `App.start()`; for a
manually stepped application, call `app.close()` last.

## Terminology

| Term | Meaning |
| --- | --- |
| Body | One physical actor for a rigid; one physical link for an articulation. |
| `collision_geom` | Authored collision geometry in `collision_geoms`. |
| Collision shape | A runtime collider attached to a body, with its own local pose and material. |
| `visual_geom` | Authored visual geometry and appearance in `visual_geoms`. |
| Visual instance | Scene prim/render component or an instance in a render batch. Its count need not match collision shapes. |
