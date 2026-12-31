# API Overview

## Common entry points

| Goal | Start here |
|---|---|
| Create a window or tool | {py:class}`ke.App <kangengine.App>` |
| Add authored scene objects | `app.scene` and `ke.geometry` |
| Load FBX, BVH, MJCF, OBJ, or optional USD | `ke.asset` |
| Configure appearance | `ke.material` |
| Run Python simulation | {py:class}`ke.sim.KangSimWorld <kangengine.sim.KangSimWorld>` |
| Configure render, physics, and fixed-update rates | `ke.SimulationTimingConfig` |
| Display simulation state | `ke.visual.sim.SimWorldVisualizer` |
| Inspect or edit motion | `ke.motion_module` |
| Use low-level renderer objects | `ke.render` |
| Use low-level PhysX objects | `ke.physics` |

## Quaternion ordering

`ke.Quat` uses `wxyz` for Python and NumPy inputs and `np.asarray(q)`.
For `quat_xyzw` inputs and XYZW physics or simulation state arrays,
convert with `ke.Quat.from_xyzw(...)` and `q.to_xyzw()`.

## Recommended reading

1. [Installation](getting_started/INSTALLATION.md)
2. [Hello App](getting_started/HELLO_APP.md)
3. [First Scene](getting_started/FIRST_SCENE.md)
4. [First Simulation](getting_started/FIRST_SIMULATION.md)
5. [Scene and Rendering](scene_rendering/INDEX.md) or
   [Simulation](simulation/INDEX.md)

[Advanced Topics](advanced/INDEX.md) covers architecture and backends.
