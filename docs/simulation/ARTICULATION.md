# Articulations

**Related API** · {py:obj}`world.load_mjcf <kangengine.sim.KangSimWorld.load_mjcf>`

MJCF, URDF, and USD loaders produce a common `ArticulationDesc`.
Load a robot, then pass its data to `world.add_articulation()`.

Try the bundled [cartpole](DOF_CONTROL.md) to check the robot's response.

To create a robot without an asset file, use [ArticulationBuilder](ARTICULATION_BUILDER.md).

## Load a robot

Choose the loader for your file:

```python
# world is an existing KangSimWorld.
data: ke.asset.ArticulationDesc = world.load_mjcf("robot.xml", order="DFS")
# Or:
data = world.load_urdf("robot.urdf", order="DFS")
data = world.load_usd("robot.usd", order="DFS")
```

USD requires a native build with `USE_USD` enabled. It selects the default
prim; pass `prim_path="/Robot"` to select a different robot subtree.
For material support and limitations, see
[Static USD scenes](../scene_rendering/LOAD_ASSETS.md#static-usd-scenes).

| Format | Supported joints | 3-axis rotation |
| --- | --- | --- |
| MJCF | Fixed, Revolute (hinge), Spherical (ball) | Spherical or 3 orthogonal Revolute joints on one body |
| URDF | Fixed, Revolute, Prismatic | 3 Revolute joints with intermediate links |
| USD | Fixed, Revolute, Prismatic, rotational D6 | 3 angular axes on one link |

MJCF `ball` imports as a spherical joint with three free rotational DOFs;
rotation-angle limits are not supported. MJCF `slide` and USD Spherical
joint import are not supported.

For MJCF hinges and ball joints, `pos` locates the pivot in the child link
frame. Give hinges grouped on one link the same pivot. A nonzero pivot
affects both link motion and moments. Keep such motion in
`ArticulationMotion` because the skeleton mapper requires fixed translations.

## Create the articulation

```python
config = ke.physics.ArticulationConfig.free_base()

record = world.add_articulation(
    data,
    env_id=0,
    obj_id=0,
    name="robot",
    config=config,
)
robot = record.articulation
```

For all three formats, choose `ArticulationConfig.free_base()` for a floating
root or `ArticulationConfig.fixed_base()` for a fixed root.

For a floating root, `record.set_root_velocity(env_ids, linear_velocity,
angular_velocity)` changes world velocities without resetting pose, DOFs, or
control commands. The same API is available on articulation batches. See
[Change velocity without resetting](STATE_AND_RESET.md#change-velocity-without-resetting)
for CPU/CUDA inputs and application order.

The following visualization example uses an MJCF asset:

Use the same `order` for loading and visualization.

```python
robot_visual = visual.add_articulation_scene_graph(
    0,
    0,
    mjcf_path,
    path="/robot",
    order="DFS",
    material=robot_material,
)
```

## Read and set rotations

Physics and simulation quaternion arrays use **XYZW** and world coordinates:

| API | Shape |
| --- | --- |
| `robot.get_root_quat_xyzw()` | `(4,)` |
| `robot.get_link_quats_xyzw()` | Flat `(num_links * 4,)` |
| `world.state.get_root_quat_xyzw(obj_id=0)` | `(num_envs, 4)` |
| `world.state.get_body_quat_xyzw(obj_id=0)` | `(num_envs, num_bodies, 4)` |

State objects expose the same values as `root_quat_xyzw` and `body_quat_xyzw`.
Read after a completed step and refresh, as for the other state fields.
`set_root_state(..., quat_xyzw=...)` takes XYZW as well. The low-level
`robot.reset_root(pos=..., quat_xyzw=...)` accepts XYZW arrays or a `ke.Quat`
object; its default quaternion is the identity `(0, 0, 0, 1)`.

Animation and scene quaternion arrays use WXYZ; see
[Quaternion ordering](../getting_started/FIRST_SCENE.md#quaternion-ordering)
for conversion. Packed root/link buffers retain their names and
[13-column layout](../advanced/PHYSX_GPU.md#writing-root-and-dof-state).
MimicKit adapter methods such as `get_root_rot()` keep MimicKit's interface names
and XYZW convention.

## Attachment frames

Use frames for end-effectors, sensors, or tool mounts that need a named pose
without a separate physical body.

A frame is a named attachment point with a position and orientation fixed
relative to a body. MJCF sites are imported as fixed frames. Empty non-root
fixed links with no inertial, visual, or collision data are also imported as
frames instead of physical bodies. The original skeleton remains available
for animation and retargeting.

### Find and read

Read after a completed simulation step. On CPU, call `world.state.refresh()`
if you have stepped or reset physics without refreshing state.

```python
import torch

print(robot.body_names)  # Physical bodies, in body-state array order.
print(robot.frame_names)  # Named attachments, queried separately.

names = robot.frame_names[:1]  # Example: select the first available frame.
position: torch.Tensor = world.state.get_frame_pos(obj_id=0, frame_names=names)
rotation: torch.Tensor = world.state.get_frame_quat_xyzw(obj_id=0, frame_names=names)
```

Positions are in world coordinates; rotations are world-space xyzw quaternions.
Shapes are `(num_envs, len(names), 3)` and `(num_envs, len(names), 4)`, in the
requested name order. Body, contact, and joint-wrench arrays exclude frames.
A body and a site may share a name; frame queries select the site.

GPU frame queries return CUDA tensors without host readback. Use `fetch=False`
only when body poses have already been fetched for the current simulation state.

### Add

For a new robot with a custom frame, use this in place of the creation example
above. Add frames before creating the robot or template; changing `data` later
does not update an existing robot.

`FixedFrameDesc.body_index` refers to the source `data.skeleton_tree` index.
It is not an index into `robot.body_names`.

```python
frame: ke.asset.FixedFrameDesc = ke.asset.FixedFrameDesc(
    "tool_sensor",
    body_index=0,
    pos=[0.0, 0.0, 0.1],
)
data.add_fixed_frame(frame=frame)
record: ke.sim.SimArticulation = world.add_articulation(
    data,
    env_id=0,
    obj_id=0,
    config=ke.physics.ArticulationConfig.free_base(),
)
robot = record.articulation
```

This places `tool_sensor` 0.1 m along the source body's local Z axis.
Frames do not create collision shapes or contact sensors. To attach one to
the world with a constraint, use `D6Batch.create_world_frames()`; see
[D6 joints](D6_JOINTS.md).

### Visualize

Frame axes are off by default. Using the names selected above:

```python
visual.set_frames_visible(obj_id=0, visible=True, env_id=0, frame_names=names)
visual.set_frames_visible(obj_id=0, visible=False, env_id=0)  # Clear and stop queries.
```

Axes update during `visual.sync()`. While enabled, this debug display copies
selected CUDA poses to the host. The MJCF/URDF DOF examples provide a
**Show attachment frames** checkbox.

## Joint wrenches and efforts

### Read joint effort

Read the solver-computed effort transmitted through each articulation DOF after
a completed simulation step:

```python
import torch

# All environments, logical DOF order: (num_envs, num_dofs).
effort: torch.Tensor = world.state.get_dof_projected_joint_forces(obj_id=0)
```

The effort is computed by projecting the total parent-to-child incoming
joint wrench onto each joint's motion axes. Revolute and spherical DOFs report
torque in N·m; prismatic DOFs report force in N. This follows the semantics of Isaac's
`get_dof_projected_joint_forces`.

The incoming wrench is expressed at the child joint origin in the child joint
frame, including authored anchor offsets and axis rotations.

### Read link wrench

Read the full parent-to-child force and torque for each physical link, including
links connected by fixed joints with no DOFs. Empty links preserved only as
attachment frames have no separate wrench row:

```python
# All environments, logical body/link order: (num_envs, num_links, 6).
wrenches: torch.Tensor = world.state.get_link_incoming_joint_forces(obj_id=0)
# Last dimension: [Fx, Fy, Fz, Tx, Ty, Tz], in N and N·m.
```

Each wrench uses the child joint origin and axes described above, not the link
COM or world frame. The root row is zero because it has no incoming joint.

For example, when a hand pushes against a wall, this reports the force and
torque transmitted through the wrist to the hand. Contact and collision loads
affect this reading, as do loads induced by gravity and acceleration; it does
not isolate the wall's contact force.

### Joint wrench sensors

Register one child link by name on a single articulation or a batch. Use an
existing non-root body from `robot.body_names`. Fixed joints also transmit loads.

```python
robot: ke.sim.SimArticulationBatch = world.get_articulation_batch(obj_id=0)
wrist: ke.sim.JointWrenchSensor = robot.add_joint_wrench_sensor(body_name="wrist_link")
world.step(refresh=False)
sample: ke.sim.JointWrenchSensorData = wrist.data
force = sample.force    # [N, 3], N
torque = sample.torque  # [N, 3], N·m
```

The sensor reports the load from the parent on the child at the child joint
origin, expressed in **child link axes** (`frame == "body"`). This removes
the internal PhysX alignment of motion axes used by the raw query above.
The sensor shares the solver's incoming joint loads across measurements.
It works on CPU and CUDA without contact reporting.

Both fields are views of `sample.wrench`, a float32 tensor shaped `[N, 6]`
in batch order, with force first. The last completed substep overwrites
the sample even with `refresh=False`. Clone it to retain a snapshot.
For external attachments see [D6 wrench sensors](D6_JOINTS.md#d6-wrench-sensors).

### Choose a force API

| API | Returns | Typical use |
| --- | --- | --- |
| `robot.add_joint_wrench_sensor(body_name=...)` | Parent load at one joint in child link axes | Reading a wrist sensor every step |
| `world.state.get_link_incoming_joint_forces(obj_id=...)` | Force and torque transmitted from the parent joint to each link | Measuring wrist loads when a hand pushes against a wall, including through fixed joints |
| `world.state.get_dof_projected_joint_forces(obj_id=...)` | Solver-computed force/torque transmitted through each articulation DOF | Joint effort observation, load monitoring, reward/penalty calculation |
| `robot.get_dof_forces()` | Commanded force/torque buffer | Inspecting actuator commands sent to the articulation |
| `D6Joint.get_wrench()` | Constraint wrench of a specific external D6 joint | Measuring loads at hand/foot attachments or other external constraints |

Projected joint effort includes transmitted loads. It is neither a PD estimate
nor the isolated wrench of an attached D6 joint.

**Projected joint effort is not clamped to the actuator's effort limit.**

### CPU and GPU behavior

CPU scenes read a reusable PhysX articulation cache. For a standalone CPU
articulation, `robot.get_dof_projected_joint_forces()` returns a NumPy array of
shape `(D,)`; `robot.get_link_incoming_joint_forces()` returns `(B, 6)`.

GPU scenes fetch the existing incoming-wrench buffer and select logical links
or DOF components with Torch CUDA; there is no host readback. Both results reuse
storage, so use `.clone()` when retaining a sample. Advanced callers can use
`world.state.gpu.get_link_incoming_joint_forces(obj_id=0, fetch=False)` or
`world.state.gpu.get_dof_projected_joint_forces(obj_id=0, fetch=False)` to reuse
the last incoming-wrench fetch.

## Control

Call `robot.set_velocity_limits(20.0)` before stepping to set a speed limit
on all joint DOFs, or pass one value per DOF in `robot.joint_names` order.
Use rad/s for rotational axes and m/s for linear axes. The override applies
only to this PhysX articulation and leaves the source asset unchanged.

Run the complete control example with an MJCF file:

```bash
python python/examples/mjcf_dof_control.py /path/to/robot.xml
```

<details>
<summary>Complete source: <code>mjcf_dof_control.py</code></summary>

```{literalinclude} ../../../../python/examples/mjcf_dof_control.py
:language: python
:linenos:
```

</details>

| MJCF articulation | Collision debug |
|---|---|
| ![Loaded MJCF articulation](../images/simulation/mjcf_articulation.png) | ![MJCF collision debug geometry](../images/simulation/mjcf_articulation_collision.png) |

## USD import requirements

Prepare a USD robot with:

- Z-up, `metersPerUnit = 1`, and `kilogramsPerUnit = 1`.
- One connected body tree with a free base.
- For rotational D6 joints, lock all three translation axes.
- Box, sphere, uniformly scaled capsule, or `convexHull` mesh colliders.
  Mesh links require explicit mass and inertia.

Configure initial states, drives, simulation settings, and materials after
loading. These scene settings are not fully reproduced by the importer.
Unsupported joint or collider configurations raise errors; inspect warnings
for omitted properties:

```python
result: ke.asset.USDArticulationImportResult = ke.asset.USDLoader.parse_articulation(
    usd_path="robot.usd", prim_path="/Robot"
)
print(result.diagnostics.warnings)
```
