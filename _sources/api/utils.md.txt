# ke.utils

Pure Python helpers for batch state machines, joint mapping, math, tensor
conversion, colors, and debug drawing.

## API overview

```{eval-rst}
.. currentmodule:: kangengine.utils

.. autosummary::
   :nosignatures:

   JointMapper
   normalize_joint_name
   as_tensor
   as_cpu_numpy
   as_sim_buffer
   preset_rgba
   BatchFSM
   FSMTransition
```

## Batch State Machines

See the [Batch FSM guide](../guide/utils/BATCH_FSM.md) for signals, priorities, and
handling state changes.

```{eval-rst}
.. currentmodule:: kangengine.utils

.. autoclass:: BatchFSM
   :members:

.. autoclass:: FSMTransition
```

## Joint Mapping

```{eval-rst}
.. currentmodule:: kangengine.utils

.. autoclass:: JointSemantic

.. autoclass:: JointMapper

.. autofunction:: normalize_joint_name
```

## Math Helpers

```{eval-rst}
.. currentmodule:: kangengine.utils.math

.. autofunction:: normalize_vector

.. autofunction:: quat_xyzw_normalize

.. autofunction:: quat_xyzw_multiply

.. autofunction:: quat_xyzw_conjugate

.. autofunction:: quat_xyzw_rotate

.. autofunction:: quat_xyzw_from_two_vectors

.. autofunction:: quat_wxyz_to_xyzw

.. autofunction:: quat_wxyz_to_matrix_numpy

.. autofunction:: quat_wxyz_twist_angle
```

## Batched Rotation Encodings

```{eval-rst}
.. currentmodule:: kangengine.utils.batched_rotations

.. autofunction:: quat_wxyz_to_rotation_6d

.. autofunction:: quat_xyzw_to_rotation_6d

.. autofunction:: matrix_to_rotation_6d

.. autofunction:: rotation_6d_to_matrix
```

## Tensor Helpers

```{eval-rst}
.. currentmodule:: kangengine.utils.tensor

.. autofunction:: resolve_device

.. autofunction:: as_tensor

.. autofunction:: as_cpu_numpy

.. currentmodule:: kangengine.utils

.. autofunction:: as_tensor

.. autofunction:: as_cpu_numpy

.. autofunction:: preset_rgba

.. autofunction:: as_sim_buffer

.. currentmodule:: kangengine.utils.warp

.. autofunction:: stream_from_torch
```

## Environment Helpers

```{eval-rst}
.. currentmodule:: kangengine.utils.env_utils

.. autofunction:: env_id_list

.. autofunction:: select_env_value

.. autofunction:: select_optional_env_value
```

## Color And Debug Helpers

```{eval-rst}
.. currentmodule:: kangengine.utils.color

.. autofunction:: preset_rgba

.. currentmodule:: kangengine.utils.debug_draw

.. autofunction:: log_debug_axes
```

## Coordinate conversion and device views

```{eval-rst}
.. autofunction:: kangengine.utils.quat_wxyz_to_xyzw

.. autofunction:: kangengine.utils.quat_xyzw_to_wxyz

.. autofunction:: kangengine.utils.to_gpu_array_view
```

## Task guides

- [Batch Finite State Machine](../guide/utils/BATCH_FSM.md)
