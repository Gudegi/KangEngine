# Sensors

| Measurement | Read after stepping | Frame |
| --- | --- | --- |
| [Body contacts](../guide/simulation/CONTACT_SENSORS.md) | `sensor.net_force` in N, including friction by default | World |
| [Articulation joint](../guide/simulation/ARTICULATION.md#joint-wrench-sensors) | `sensor.data.force` in N and `sensor.data.torque` in N·m | Child link |
| [D6 attachment](../guide/simulation/D6_JOINTS.md#d6-wrench-sensors) | Force and torque on endpoint 1 at its attachment origin | World |

Contact sensors require CUDA. Joint wrench sensors work on CPU and CUDA.
Clone borrowed tensors to retain a sample across steps.

```{eval-rst}
.. currentmodule:: kangengine.sim

.. autoclass:: ContactSensorData

.. autoclass:: ContactSensor

.. autoclass:: JointWrenchSensorData

.. autoclass:: JointWrenchSensor
```
