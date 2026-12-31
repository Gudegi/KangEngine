# ke.sim


High-level Python simulation helpers built on the low-level PhysX bindings.

## API overview

```{eval-rst}
.. currentmodule:: kangengine.sim

.. autosummary::
   :nosignatures:

   KangSimWorld
   GridCloner
   SimulationRuntime
   SimulationTimingConfig
   SimulationRunConfig
   SimArticulation
   SimRigid
```
## State return and lifetime rules

Cached state getters return Torch tensors on the configured state device.
Use `tensor.clone()` when a view must survive later `step()`, `refresh()`,
reset, or `release()` calls.
Shape labels use `N` for environments, `B` for bodies, and `D` for DOFs.

| API | Return and lifetime contract |
| --- | --- |
| `get_root_pos()` on records and batches | Reads the reusable state cache. After an immediate CPU reset, call `world.refresh()` before reading cached positions. |
| `SimRigid.get_root_pose()` and `SimRigidBatch.get_root_pose()` | Reads applied actor poses directly. Returns positions `[N, 3]` and XYZW rotations `[N, 4]`. CUDA dynamic bodies use the simulation GPU. |
| `KangSimWorld.get_gpu_*()` | Zero-copy CUDA views over PhysX GPU mirrors; fetching or stepping updates their contents. |
| `ContactSensor.data` / `refresh()` | Views over reused sensor output buffers; clone fields needed as snapshots. |
| `KangSimWorld.get_articulation()` / `get_rigid()` | Lightweight handles tied to the world; do not use them after `world.release()`. |

See [State and Reset](../guide/simulation/STATE_AND_RESET.md#reset-selected-poses)
for the order of reset, query, cache refresh, and viewer updates.

- `KeyError` — Invalid object ID or name
- `ValueError` — Incompatible shape or configuration value
- `RuntimeError` — Unavailable device, uninitialized GPU state, or use after release


```{eval-rst}
.. currentmodule:: kangengine.sim

.. autoclass:: GridCloner
   :members: add_rigid, add_articulation, create_articulation_template

   .. py:attribute:: env_origins

      Float32 tensor of shape ``[num_envs, 3]`` on the world's state device,
      in world meters. Row ``i`` starts at
      ``((i % columns) * dx, (i // columns) * dy, 0)``.
      The default column count is the square root of the environment count,
      rounded up. A scalar spacing sets both X and Y intervals.

      Creation adds these origins to local offsets. A reset takes world
      positions. For example, the second origin with spacing 3 and four
      columns is (3, 0, 0). Pass (3, 0, 0.8) to reset that box in its
      own cell. Passing (0, 0, 0.8) moves it to the first cell.

.. autoclass:: KangSimWorld

.. autoclass:: SimArticulation

.. autoclass:: SimArticulationBatch

.. autoclass:: SimRigid

.. automethod:: SimRigid.get_root_pose

.. automethod:: SimRigid.get_collision_shape_pose

.. automethod:: SimRigid.raycast

.. autoclass:: SimRigidBatch

.. automethod:: SimRigidBatch.get_root_pose

.. automethod:: SimRigidBatch.get_collision_shape_pose

.. automethod:: SimRigidBatch.raycast

.. autoclass:: SimulationRuntime

.. autoclass:: ArticulationStateView

.. autoclass:: SimulationTimingConfig
   :members:

.. autoclass:: SimulationRunMode
   :members:

.. autoclass:: SimulationRunConfig
   :members:

.. autoclass:: SimulationPacer
   :members:

.. autoclass:: ControlMode

.. autoclass:: SimDevice

.. currentmodule:: kangengine.state

.. autoclass:: ArticulationState

.. autoclass:: ArticulationStateCache

.. autoclass:: RigidStateCache

.. autoclass:: ArticulationRecord
```

```{include} sensor.md
:heading-offset: 1
```

## Task guides

- [PhysX GPU Simulation](../guide/advanced/PHYSX_GPU.md)
- [Articulations](../guide/simulation/ARTICULATION.md)
- [Collision Shapes](../guide/simulation/COLLISION_SHAPES.md)
- [Contact Sensors](../guide/simulation/CONTACT_SENSORS.md)
- [Control DOFs](../guide/simulation/DOF_CONTROL.md)
- [Multi-Environment Simulation](../guide/simulation/MULTI_ENV.md)
- [Rigid Bodies](../guide/simulation/RIGID_BODIES.md)
- [Simulation Run Modes](../guide/simulation/RUN_MODES.md)
- [State and Reset](../guide/simulation/STATE_AND_RESET.md)

## Contact and batch helpers

```{eval-rst}
.. autoclass:: kangengine.sim.ContactPointData
   :no-members:

.. automethod:: kangengine.sim.ContactPointData.normal_impulse_wrench_about

.. automethod:: kangengine.sim.SimArticulation.get_collision_shape_pose

.. automethod:: kangengine.sim.SimArticulationBatch.get_collision_shape_pose

.. automethod:: kangengine.sim.SimRigid.sample_height

.. automethod:: kangengine.sim.SimRigidBatch.sample_height
```
