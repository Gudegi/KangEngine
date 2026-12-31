# Control DOFs

**Related API** · {py:obj}`world.set_cmd <kangengine.sim.KangSimWorld.set_cmd>`

## Drive the repository cartpole

Use a CPU PhysX build and run this script from the repository root.
The included `assets/characters/cartpole/cartpole.urdf` has a sliding cart
and a hinged pole. No viewer, GPU or downloaded model is required.

```python
import kangengine as ke
import numpy as np

world: ke.sim.KangSimWorld = ke.sim.KangSimWorld(
    num_envs=1, sim_dt=1.0 / 120.0, add_ground=False
)
try:
    obj_id = 0
    data: ke.asset.ArticulationDesc = world.load_urdf(
        urdf_path="assets/characters/cartpole/cartpole.urdf", order="DFS"
    )
    robot: ke.sim.SimArticulation = world.add_articulation(
        data=data, env_id=0, obj_id=obj_id,
        config=ke.physics.ArticulationConfig.fixed_base(),
    )
    world.refresh()
    print(robot.joint_names, robot.num_dofs)
    assert robot.joint_names == ["slider_to_cart", "cart_to_pole"]
    assert robot.num_dofs == 2
    before = robot.get_dof_pos().clone()
    targets = np.array([0.25, 0.0], dtype=np.float32)
    world.set_cmd(
        env_id=0, obj_id=obj_id, cmd=targets,
        mode=ke.sim.ControlMode.POS, kp=120.0, kd=12.0,
    )
    for _ in range(24):
        world.step()
    world.refresh()
    after = robot.get_dof_pos()
    print(before, after)
    assert 0.1 < float(after[0] - before[0]) < 0.3
finally:
    world.release()
```

The first entry is the cart in meters and the second is the pole angle
in radians. After 24 ticks (0.2 s), the cart should be moving toward
0.25 m. On macOS arm64 with CPU PhysX the first coordinate moved from
0 to about 0.213 m. This is a transient response, not a final accuracy bound.

If the cart stays still, confirm the asset loads with a fixed base,
read the joint names and step after writing the command. Use `clone()`
for the before value. The next refresh reuses the state buffer.
A native `record.articulation` uses `num_dofs()`. The high-level record
in this script exposes the `num_dofs` property.

## Drive the Unitree G1

Run the MJCF controller with a fixed base. The browser uses the same
240 Hz simulation and updates joint targets at 60 Hz.

```bash
python python/examples/mjcf_dof_control.py assets/characters/g1/g1_29dof.xml --fixed-base
```

```{raw} html
<div data-ke-example></div>
```

## Choose a command

Use `env_id=0` for one, `None` for all, or a sequence for selected environments.
Commands use simulation DOF order. Provide one vector `[D]` or a row per
selected environment `[N, D]`. CPU examples accept NumPy. For GPU PhysX,
initialize the GPU system after registering all objects and use contiguous
float32 CUDA tensors on the simulation device.

| Mode | Revolute / prismatic input | CPU PhysX | Experimental GPU PhysX |
| --- | --- | --- | --- |
| `POS` | Position in rad / m | Position drive with `kp` and `kd` | Drive position target |
| `VEL` | Velocity in rad/s / m/s | Velocity drive with `kd` | Drive velocity target |
| `TORQUE` | Effort in N·m / N | Force clipped to effort limits | Joint force buffer |
| `PD_EXPLICIT` | Position in rad / m | Explicit force from position error and velocity | Explicit clipped force with per-DOF `kp` and `kd` |

For explicit PD the effort is `kp * (target - position) - kd * velocity`
before clipping. Use gain arrays with one value per DOF for the GPU.
[Scalar GPU gains fail](../troubleshooting/RESET_POSITION.md#gpu-gains-have-the-wrong-shape).
See [GPU control](../advanced/PHYSX_GPU.md#articulation-control) for device rules.

## Inspect targets in a viewer

Use a desktop session with an MJCF file. Replace the path with your own.

```bash
python python/examples/mjcf_dof_control.py /path/to/robot.xml
```

The example exposes every DOF as an ImGui slider and also demonstrates animated
targets, reset, collision visualization, and force dragging.

The [articulation guide](ARTICULATION.md) includes the complete
`mjcf_dof_control.py` source.

![Robot with DOF control panel](../images/simulation/dof_control.png)
