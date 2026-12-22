ke.tasks
========

Use ``BackgroundTasks`` to load CPU data without an App. To display a model
or texture in a running App, use :doc:`asset` instead.

Load files in a script
----------------------

Pass a session before the usual loader arguments. In this example,
the second clip loads only if the first succeeds.

.. code-block:: python

   import kangengine as ke

   with ke.tasks.BackgroundTasks() as tasks:
       walk: ke.asset.MotionLoadTask = ke.asset.BVHLoader.load_motion_async(
           tasks=tasks, bvh_path="walk.bvh"
       )
       run: ke.asset.MotionLoadTask = ke.asset.FBXLoader.load_motion_async(
           tasks=tasks, fbx_path="run.fbx", after=[walk],
           priority=ke.tasks.TaskPriority.PREFETCH,
       )
       walk.wait()
       run.wait()
       first: ke.animation.SkeletonMotion | None = walk.result()
       second: ke.animation.SkeletonMotion | None = run.result()

Keep each handle until delivery. Dropping it requests cancellation.
Exiting the context cancels unfinished work and waits for it to stop.
Completed results remain available. In a viewer, poll ``done()`` each
frame and create visuals on the App thread.

Scheduling and results
----------------------

* A session accepts 1–8 workers (default 2) and up to eight waiting tasks.
  Submitting to a full or closed session raises ``RuntimeError``.
* ``INTERACTIVE``, ``NORMAL`` (default) and ``PREFETCH`` give preference to
  ready tasks in that order. Running tasks keep their workers.
* ``after`` accepts handles from the same session. All must succeed.
  Failure or cancellation cancels dependent tasks. Read the original
  error with ``error()`` on the failed handle.
* ``progress()`` returns ``(stage, completed, total)``. Units depend on the
  stage. A zero total means unknown. Use ``done()`` to detect completion.
* ``cancel()`` requests a stop. A file operation in progress may finish
  first. Cancelling after success discards the result for that handle
  without cancelling its dependents.
* Call ``result()`` once after completion. It returns the synchronous
  value, returns ``None`` on cancellation or raises the load error.
  Reading early or twice raises ``RuntimeError``.
* Optional ``on_ready()`` and ``on_error()`` callbacks run on the caller's
  thread during ``done()``, ``wait()`` or ``result()``, or immediately if
  already complete. Cancellation triggers neither. Register before
  consuming the result. Python success callbacks receive a copy.

Manual texture batches
----------------------

For one image, use ``app.load_texture_async()``. For a group, add files
to ``TextureBatch`` before the first ``advance()``. Call it once per frame
on the App thread. When it returns true, retrieve the cached images
with ``app.load_texture()`` using the same ``flip`` and ``srgb`` values.
Cancel unfinished batches before closing the session or App.

C++ loaders
-----------

Pass ``KE::BackgroundTasks`` first and optional ``KE::TaskOptions`` last.
Keep ``wait()`` outside worker functions and the render loop.

.. code-block:: cpp

   #include "asset/mesh_loader.hpp"
   #include "engine/core/tasks/background_tasks.hpp"

   void loadAssets() {
       KE::BackgroundTasks tasks;
       auto mesh = KE::Asset::loadObjAsync(tasks, "stage.obj");
       auto points = KE::Asset::loadPlyAsync(
           tasks, "points.ply", false,
           {KE::TaskPriority::Prefetch, {mesh->dependency()}});
       mesh->wait();
       points->wait();
       auto stage = mesh->result();
       auto cloud = points->result();
   }

``result()`` returns ``std::optional<T>`` or rethrows the load error.
Cancellation yields ``std::nullopt``. For custom CPU work, submit a callable
that owns its inputs and checks ``TaskContext::cancellationRequested()``.
``trySubmit()`` returns an empty handle when the queue is full.

Python reference
----------------

.. currentmodule:: kangengine.tasks

.. autoclass:: BackgroundTasks
   :members:

.. autoclass:: TextureBatch
   :members:

.. autoclass:: TaskHandle
   :members:

.. autoclass:: TaskPriority

.. autoclass:: TaskStatus
