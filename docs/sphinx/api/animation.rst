ke.animation
============

Skeleton hierarchies, motion clips, pose state, and skinning helpers.

Scene/render visual bridge classes are documented under
``kangengine.visual``. The native binding may still contain implementation
types for these bridges, but the public ``kangengine.animation`` module removes
them. Python code should use ``ke.visual.ArticulationVisual`` or
``ke.visual.SkeletalVisual`` for viewer-side objects.

.. currentmodule:: kangengine.animation

API overview
------------

.. autosummary::
   :nosignatures:

   SkeletonTree
   SkeletonMotion
   mirror_joint_pairs
   mirror_motion
   SkeletonState
   Transform
   cpu_skin

.. autofunction:: cpu_skin

.. autofunction:: compute_skinning_matrices

.. autofunction:: compute_skinning_matrices_into

.. autoclass:: SkeletonTree

.. autoclass:: SkeletonMotion
   :members:

``SkeletonMotion`` is the canonical public motion container. Importers such as
``BVHLoader`` and ``AMASSLoader`` return it directly; preprocessing code should
construct edited clips with ``SkeletonMotion.from_arrays()``. Batched FK,
linear/angular velocity, and acceleration arrays are computed through its
``global_*`` and ``root_*`` methods.

.. autofunction:: mirror_joint_pairs

.. autofunction:: mirror_motion

.. autoclass:: Transform

.. autoclass:: SkeletonState

.. _batch-motion-matching-api:

Batch motion matching
---------------------

Prepare shared data once, then search and advance independent references.
See the :doc:`motion matching guide <../guide/animation/MOTION_MATCHING>`
for a minimal example and runnable Newton viewers.

.. autoclass:: MotionMatchingBatchSearch
   :members:

.. autoclass:: MotionMatchBatch
   :members:

.. autoclass:: MotionMatchingBatchController
   :members:


Retarget files
--------------

Use the saved source profile to interpret file units and axes. Reuse a
configuration only with the source joint hierarchy it was calibrated on.
See :doc:`the retargeting guide <../guide/animation/RETARGETING>`.

.. autoclass:: AngleRetargetProcessor
   :members: process_motion, process_file, process_files
   :undoc-members:

.. autoclass:: IKRetargetProcessor
   :members: load_source, process_file, process_files
   :exclude-members: process_motion
   :undoc-members:

   .. method:: process_motion(motion, *, initial_state=None, contact_mask=None, detect_contacts=True, solver_config=None, progress_callback=None)

      Solve a trajectory in memory using the target model and its coordinate
      layout. The optional Pyroki adapter supplies the initial state and
      solver settings. The returned ``PyrokiOfflineRetargetResult`` includes
      the articulation motion and solver diagnostics. Use ``process_file``
      to write an NPZ.

Motion data, matching and contact detection
-------------------------------------------

.. autoclass:: kangengine.adapters.physx.PhysXMotionAdapter
   :no-members:

.. autoclass:: kangengine.adapters.physx.PhysXMotionState
   :no-members:

.. automethod:: kangengine.animation.ArticulationCoordinateLayout.from_data

.. autoclass:: kangengine.animation.ArticulationMotionMapper
   :no-members:

.. autoclass:: kangengine.animation.BodyMotionState
   :no-members:

.. autoclass:: kangengine.animation.CoordinateSystem
   :no-members:

.. autoclass:: kangengine.animation.FootContactDetector
   :no-members:

.. automethod:: kangengine.animation.FootContactDetector.update

.. autoclass:: kangengine.animation.FootContactModule
   :no-members:

.. automethod:: kangengine.animation.FootContactModule.reset

.. automethod:: kangengine.animation.FootContactModule.update

.. autoclass:: kangengine.animation.MotionLibrary
   :no-members:

.. automethod:: kangengine.animation.MotionLibrary.sample_robot_state

.. autoclass:: kangengine.animation.MotionLibraryBuffers
   :no-members:

.. autoclass:: kangengine.animation.MotionMatchingConfig
   :no-members:

.. autoclass:: kangengine.animation.MotionMatchingController
   :no-members:

.. automethod:: kangengine.animation.MotionMatchingController.step_with_query

.. autoclass:: kangengine.animation.MotionMatchingDatabase
   :no-members:

.. automethod:: kangengine.animation.MotionMatchingDatabase.from_motions

.. automethod:: kangengine.animation.MotionMatchingDatabase.from_npz

.. autoclass:: kangengine.animation.MotionView
   :no-members:

.. autoclass:: kangengine.animation.WalkingFeatures
   :no-members:

Task guides
-----------

- :doc:`Articulation Motion <../guide/animation/ARTICULATION_MOTION>`
- :doc:`Foot Contact <../guide/animation/FOOT_CONTACT>`
- :doc:`Motion Matching <../guide/animation/MOTION_MATCHING>`
- :doc:`Motion Retargeting <../guide/animation/RETARGETING>`
