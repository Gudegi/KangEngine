# ke.visual

Python viewer-side bridges for scene objects, animated characters, and simulation
state visualization.

## Scene and asset visuals

```{eval-rst}
.. currentmodule:: kangengine.visual

.. autosummary::
   :nosignatures:

   ArticulationVisual
   ArticulationVisualAsset
   ArticulatedSurface
   ArticulatedSurfaceAsset
   DeformableSurface
   SkinVisual
   SkinnedSurface
   SkinnedSurfaceAsset
   SkeletalVisual
   SkeletalVisualConfig
```

```{eval-rst}
.. currentmodule:: kangengine.visual

.. autoclass:: ArticulationVisual

.. autoclass:: ArticulationVisualAsset

.. autoclass:: ArticulatedSurfaceAsset

.. autoclass:: ArticulatedSurface

.. autoclass:: SkinnedSurfaceAsset

.. autoclass:: SkinnedSurface

.. autoclass:: DeformableSurface

.. autoclass:: SkinVisual

.. autoclass:: SkeletalVisualConfig
   :special-members: __init__

.. autoclass:: SkeletalVisual
```

## Simulation visual sync

`ke.visual.sim` mirrors `KangSimWorld` objects into scene and render visuals.
These objects own visualization state only; simulation state remains owned by
the world and its simulation handles.

```{eval-rst}
.. currentmodule:: kangengine.visual.sim

.. autosummary::
   :nosignatures:

   SimWorldVisualizer
   VisualBatch
   VisualBodyPick
   VisualRigidSceneGraph
   VisualArticulationSceneGraph
```

```{eval-rst}
.. currentmodule:: kangengine.visual.sim

.. autoclass:: SimWorldVisualizer

.. autoclass:: VisualBatch

.. autoclass:: VisualBodyPick

.. autoclass:: VisualRigidSceneGraph

.. autoclass:: VisualArticulationSceneGraph
```

## Rigid poses

```{eval-rst}
.. autoclass:: kangengine.visual.RigidVisual
   :no-members:

.. automethod:: kangengine.visual.RigidVisual.apply_pose
```

## Task guides

- [Pose Visualization](../guide/animation/VISUALS.md)
- [Simulation Visualization](../guide/simulation/VISUALIZATION.md)

## Inspection and rigid visuals

```{eval-rst}
.. autoclass:: kangengine.visual.PhysicsInspectionSource
   :no-members:

.. autoclass:: kangengine.visual.PhysicsInspector
   :no-members:

.. automethod:: kangengine.visual.PhysicsInspectionSource.body_info

.. automethod:: kangengine.visual.PhysicsInspectionSource.body_poses

.. automethod:: kangengine.visual.PhysicsInspectionSource.body_reference

.. automethod:: kangengine.visual.PhysicsInspectionSource.dynamic_shapes

.. automethod:: kangengine.visual.PhysicsInspectionSource.pick

.. automethod:: kangengine.visual.PhysicsInspectionSource.resolve_selection

.. automethod:: kangengine.visual.PhysicsInspectionSource.static_shapes

.. automethod:: kangengine.visual.PhysicsInspector.add_display_toggle

.. automethod:: kangengine.visual.PhysicsInspector.bind_visual

.. automethod:: kangengine.visual.PhysicsInspector.refresh

.. automethod:: kangengine.visual.PhysicsInspector.release

.. automethod:: kangengine.visual.PhysicsInspector.remove_display_toggle

.. automethod:: kangengine.visual.PhysicsInspector.set_collider_picking_enabled

.. automethod:: kangengine.visual.PhysicsInspector.set_com_visible

.. automethod:: kangengine.visual.PhysicsInspector.set_contacts_visible

.. automethod:: kangengine.visual.PhysicsInspector.set_display_toggle

.. automethod:: kangengine.visual.PhysicsInspector.set_dynamic_visible

.. automethod:: kangengine.visual.PhysicsInspector.set_frames_visible

.. automethod:: kangengine.visual.PhysicsInspector.set_source

.. automethod:: kangengine.visual.PhysicsInspector.set_static_visible

.. automethod:: kangengine.visual.PhysicsInspector.sync

.. automethod:: kangengine.visual.RigidVisual.remove
```
