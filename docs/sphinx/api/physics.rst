ke.physics
==========

Low-level PhysX world, rigid body, articulation, and visual sync APIs.

.. currentmodule:: kangengine.physics

API overview
------------

.. autosummary::
   :nosignatures:

   PhysicsConfig
   PhysicsWorld
   D6JointConfig
   D6Joint
   D6Batch
   ArticulationConfig
   Articulation
   PhysicsBridge
   GpuPhysicsConfig
   PhysicsGpuSystem

Wrapper and lifetime policy
---------------------------

The Python low-level physics API is exposed through thin wrapper classes around
native pybind11 objects. The wrapper classes remain importable for stable IDE
completion and API documentation even when KangEngine is built without PhysX;
constructing or using a PhysX-backed object in such a build raises a runtime
error.

Use the ``.native`` property only when deliberately dropping to native parity.
Helper code that accepts either wrapper or native objects should normalize with
``unwrap_native(obj)``.

Contact queries and GPU state views expose backend-owned state. Treat
``PhysicsWorld.get_contacts()``, ``PhysicsWorld.get_contact_forces(...)``, and
``PhysicsGpuSystem.views()`` conservatively: later simulation, synchronization,
refresh, or clear operations may update or invalidate the underlying storage.
Copy returned array-like data explicitly when a stable snapshot is required.


Return and error contracts
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - API
     - Contract
   * - ``PhysicsGpuSystem.views()`` and GPU buffer accessors
     - Borrowed device storage owned by the GPU system. Fetch and apply methods
       update it; releasing or invalidating the system invalidates the view.
   * - ``PhysicsWorld.get_contacts()`` and ``get_contact_forces(...)``
     - Current-query data only. Copy values that must remain stable across later
       simulation or clear operations.
   * - Resource and actor wrappers
     - Native handles tied to their owning world. Using them after world release
       raises ``RuntimeError`` or results in an invalid native handle.

Invalid indices and names generally raise ``KeyError`` or ``IndexError``;
invalid shapes and configuration values raise ``ValueError``; unavailable
PhysX/CUDA features and invalid lifecycle state raise ``RuntimeError``.

.. autoclass:: PhysicsConfig
   :special-members: __init__

.. autoclass:: PhysicsGpuDynamicsConfig
   :special-members: __init__

.. autoclass:: PhysicsMaterialDesc

.. autoclass:: CollisionMaterialOverride

.. autoclass:: ContactPoint

.. autoclass:: RigidDynamic

.. autofunction:: unwrap_native

.. autofunction:: mjcf_friction_to_physx

.. autoclass:: PhysicsWorld

.. autoclass:: D6Axis

.. autoclass:: D6Motion

.. autoclass:: D6DriveAxis

.. autoclass:: D6DriveConfig
   :special-members: __init__

.. autoclass:: D6JointConfig
   :special-members: __init__

.. autoclass:: JointBody

.. autoclass:: D6Joint

.. autoclass:: D6Batch

.. autoclass:: ArticulationConfig
   :special-members: __init__

.. autoclass:: Articulation

.. autoclass:: PhysicsBridge

.. autoclass:: GpuPhysicsConfig
   :special-members: __init__

.. autoclass:: PhysicsGpuStateViews

.. autoclass:: PhysicsGpuSystem

.. py:function:: aggregate_contact_sensors_cuda(...)

   Aggregates contact sensor outputs on the GPU. The ``packed_impulses`` output
   stores all normal impulse rows followed by the requested friction impulse
   rows. Available only in CUDA-enabled builds.

Collision visual notes
----------------------

``PhysicsBridge.add_collision_visuals(...)`` creates optional SceneGraph debug
prims for articulation collision shapes. These prims mirror the existing PhysX
collision descriptors and carry scene-side ``CollisionShapeComponent`` metadata;
they do not create additional simulation shapes.

MJCF primitive collision geoms are imported directly. Collidable MJCF mesh geoms
are not cooked yet; bodies with unsupported collidable mesh geoms may receive
KangEngine fallback boxes. Visual-only mesh geoms remain render-only.

Build and synchronize a scene
-----------------------------

.. autoclass:: kangengine.physics.ArticulationBuilder
   :no-members:

.. automethod:: kangengine.physics.ArticulationBuilder.add_link

.. automethod:: kangengine.physics.ArticulationBuilder.build_template

.. autoclass:: kangengine.physics.ArticulationTemplate
   :no-members:

.. autoclass:: kangengine.physics.ConvexMeshPart
   :no-members:

.. autoclass:: kangengine.physics.MaterialCombineMode
   :no-members:

.. autoclass:: kangengine.physics.PhysXInspectionSource
   :no-members:

.. autoclass:: kangengine.physics.ScenePhysicsSystem
   :no-members:

.. automethod:: kangengine.physics.ScenePhysicsSystem.clear

.. automethod:: kangengine.physics.ScenePhysicsSystem.register_articulation

.. automethod:: kangengine.physics.ScenePhysicsSystem.register_rigid_body

.. automethod:: kangengine.physics.ScenePhysicsSystem.reset

.. automethod:: kangengine.physics.ScenePhysicsSystem.step

.. py:function:: create_scene_runtime(root, *, backend="physx", device="cpu", dt=1/240, solver_factory=None)

   Create a simulation for a Z-up subtree in meters. The default PhysX
   runtime uses CPU. For Newton, supply a device and optionally a factory
   that builds a solver from the model. The timestep is in seconds.
   Call ``step()`` per tick and ``sync_after_simulation()`` per displayed
   CPU frame. Call ``release()`` to restore the authored poses before editing
   or replacing the scene.

.. py:method:: PhysicsWorld.get_scene_physics_system()

   Return this world's :class:`kangengine.physics.ScenePhysicsSystem`.
   Clear its registrations before removing the corresponding scene objects.

Task guides
-----------

- :doc:`Newton Viewer <../guide/NEWTON>`
- :doc:`Building an articulation in Python <../guide/simulation/ARTICULATION_BUILDER>`
- :doc:`Attaching bodies with D6 joints <../guide/simulation/D6_JOINTS>`
- :doc:`Change Mass, Inertia, and Center of Mass <../guide/simulation/MASS_PROPERTIES>`
