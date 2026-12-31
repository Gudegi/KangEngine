# ke.geometry

Create mesh data, query signed distances, or cast rays across simulation worlds.
Mesh factories return data without creating scene prims or physics actors.

## API overview

```{eval-rst}
.. currentmodule:: kangengine.geometry

.. autosummary::
   :nosignatures:

   create_box_data
   create_plane_data
   create_sphere_data
   create_capsule_data
   create_arrow_data
```

```{eval-rst}
.. currentmodule:: kangengine.geometry

.. autofunction:: create_cube_data

.. autofunction:: create_box_data

.. autofunction:: create_plane_data

.. autofunction:: create_sphere_data

.. autofunction:: create_cylinder_data

.. autofunction:: create_capsule_data

.. autofunction:: create_cone_data

.. autofunction:: create_arrow_data
```

## Distance queries

```{eval-rst}
.. autoclass:: kangengine.geometry.SignedDistanceMesh
   :no-members:

.. automethod:: kangengine.geometry.SignedDistanceMesh.query
```

## Batched ray queries

Choose a camera or lidar pattern and supply visual meshes or PhysX shapes as
targets. Copy any results you need to keep before the next cast.

```{eval-rst}
.. currentmodule:: kangengine.geometry

.. autoclass:: RayPattern
   :no-members:

.. automethod:: RayPattern.camera

.. automethod:: RayPattern.lidar

.. automethod:: RayPattern.lidar_rings

.. autoclass:: RayTarget
   :no-members:

.. automethod:: RayTarget.from_visual

.. automethod:: RayTarget.from_physx

.. automethod:: RayTarget.excluding

.. autoclass:: RayMotion
   :no-members:

.. autoclass:: RaycastBatch
   :no-members:

.. automethod:: RaycastBatch.cast

.. autoclass:: RaycastData
   :no-members:
```
