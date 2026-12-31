# Multi-Environment Simulation

**Related API** · {py:obj}`sim.GridCloner <kangengine.sim.GridCloner>`

Run multiple independent simulations in one world and read or update their
state as batches. Objects with the same `obj_id` form a batch across environments.

## Share one rigid description

The boxes share one collider description. Each environment has its own actor.
For a box with a visible mesh, see [Rigid Bodies](RIGID_BODIES.md#prepare-a-rigid-description).

## Reset and read all 16 positions

Run this CPU example in a fresh Python process. Initial positions are relative
to each environment origin. Resets take world coordinates, so add the origins
to the desired offset.

```python
import kangengine as ke
import torch

collider: ke.asset.CollisionGeomDesc = ke.asset.CollisionGeomDesc(
    type=ke.asset.CollisionGeomDescType.BOX,
    size=[0.5, 0.3, 0.4],  # Half extents in meters.
    position=[0.0, 0.0, 0.0],
    quat_xyzw=[0.0, 0.0, 0.0, 1.0],
)
box_asset: ke.asset.RigidDesc = ke.asset.RigidDesc(collision_geoms=[collider])

world: ke.sim.KangSimWorld = ke.sim.KangSimWorld(
    num_envs=16, sim_dt=1.0 / 120.0, add_ground=True
)
cloner: ke.sim.GridCloner = ke.sim.GridCloner(world=world, spacing=3.0)
boxes: ke.sim.SimRigidBatch = cloner.add_rigid(
    box_asset, obj_id=0, initial_root_pos=(0.0, 0.0, 1.8), density=600.0
)

positions = cloner.env_origins + torch.tensor([0.0, 0.0, 0.8])
rotations = torch.zeros((16, 4), dtype=torch.float32)
rotations[:, 3] = 1.0  # Identity in XYZW order.
boxes.set_root_state(env_ids=None, pos=positions, quat_xyzw=rotations, immediate=True)

# Keep a copy of the old cache before refreshing it.
before = boxes.get_root_pos().clone()
root_pos, _ = boxes.get_root_pose()
world.refresh()
after = boxes.get_root_pos()

torch.testing.assert_close(root_pos, positions)
torch.testing.assert_close(after, positions)
print(f"Environment 1 Z (m)  {before[1, 2]:.1f}  {root_pos[1, 2]:.1f}  {after[1, 2]:.1f}")
world.release()
```

Both checks compare all 16 XYZ rows. Expect heights of
`1.8`, `0.8` and `0.8` meters for environment 1.

### Read through the state cache

On CPU, `immediate=True` moves the actors immediately. `get_root_pose()`
reads their positions and XYZW rotations directly. `get_root_pos()` reads
the cache, which keeps its previous values until `world.refresh()`.
Neither read advances the physics clock.

## Compare reset reads

Environment 1 starts at `(3, 0, 1.8)` m. Its target is `(3, 0, 0.8)` m.

| After the immediate reset | Target Z (m) | Expected Z (m) | Measured Z (m) |
| --- | --- | --- | --- |
| Read the cache before refreshing | 0.8 | 1.8 | 1.8 |
| Query the actor directly | 0.8 | 0.8 | 0.8 |
| Refresh, then read the cache | 0.8 | 0.8 | 0.8 |

See [State and Reset](STATE_AND_RESET.md#read-current-rigid-poses) for queued
resets, viewer updates and CUDA queries, or [check a reset that still looks wrong](../troubleshooting/RESET_POSITION.md).

## Different rigid sources per environment

This example creates a new three-environment world from procedural stairs.
Release any previous viewer and world before creating this world; the
[rigid guide](RIGID_BODIES.md#place-a-body-in-each-environment) shows the simpler
case of sharing one box description.

```python
import kangengine as ke

world: ke.sim.KangSimWorld = ke.sim.KangSimWorld(num_envs=3)
cloner: ke.sim.GridCloner = ke.sim.GridCloner(world, spacing=10.0)
sources: list[ke.asset.RigidDesc] = [
    ke.asset.rigid_from_terrain_mesh(ke.terrain.pyramid_stairs_mesh(step_height=0.1)),
    ke.asset.rigid_from_terrain_mesh(ke.terrain.pyramid_stairs_mesh(step_height=0.18)),
]
rigids: ke.sim.SimRigidBatch = cloner.add_rigid(
    [sources[0], sources[1], sources[0]], obj_id=0, kinematic=True
)
```

Pass one description to share it across every selected environment, or a
sequence in selected-environment order as above. The terrain conversion shares
the generated mesh. `kinematic=True` allows pose resets, `static=True` creates
fixed collision bodies, and leaving both false creates dynamic bodies.

The default collider from `rigid_from_terrain_mesh()` is a triangle mesh.
Triangle-mesh collision supports static and kinematic bodies; dynamic bodies
require primitive or convex colliders.

Sources sharing an `obj_id` must have the same physical body count and the same
collision shape count, checked separately. Every rigid has one body, even with
multiple colliders. Names, geometry, and visual part counts may differ between
environments. Shape arrays use fixed slots without padding or masks.
Create all actors before initializing a GPU simulation.
Environment collision groups isolate bodies from other environments.

Initial positions are relative to the cloner's environment origins.
`initial_root_pos` accepts `[3]` or `[N, 3]`, and
`initial_root_quat_xyzw` accepts `[4]` or `[N, 4]`, where `N` is the selected
environment count. Positions use meters; rotations are unit XYZW quaternions.

## Try the ramp example

After one second, the orange boxes switch to high friction. The blue boxes
keep sliding.

```{raw} html
<div data-ke-example></div>
```

```bash
python python/examples/sim_world_multi_env.py --num-envs 16
```

<details>
<summary>Complete source: <code>sim_world_multi_env.py</code></summary>

```{literalinclude} ../../../../python/examples/sim_world_multi_env.py
:language: python
:linenos:
```

</details>

![Batched ramp environments](../images/simulation/multi_env.png)
