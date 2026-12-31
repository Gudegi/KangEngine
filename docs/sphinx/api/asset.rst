ke.asset
========

Loaders, model assets, and result types for OBJ, STL, PLY, MJCF, BVH, FBX, USD, AMASS,
SMPL, SMPL-H, and SMPL-X.

.. currentmodule:: kangengine.asset

API overview
------------

.. autosummary::
   :nosignatures:

   AssetManager
   AssetJob
   SceneImport
   load_obj
   load_obj_async
   load_obj_with_materials
   load_obj_with_materials_async
   load_stl
   load_stl_async
   load_ply
   load_ply_async
   load_heightmap_terrain
   load_heightmap_terrain_async
   MJCFLoader
   BVHLoader
   FBXLoader
   USDLoader
   AMASSLoader
   AMASSInfo
   ArticulationDesc
   JointDesc
   SiteDesc
   InertialDesc
   VisualGeomDesc
   CollisionGeomDesc
   SMPLModel
   SMPLBody
   SMPLHModel
   SMPLHBody
   SMPLXModel
   SMPLXBody
   ImportDiagnostics


App imports
-----------

In a Native OpenGL or WebGPU App, append ``_async`` to a call below.
Pass the same arguments and optionally a ``priority``. The returned
``AssetJob`` delivers the synchronous result through ``result()`` or
``on_ready()``. See :doc:`../guide/scene_rendering/LOAD_ASSETS` for examples.

.. list-table::
   :header-rows: 1

   * - Call
     - Successful result
   * - ``app.assets.load()``
     - Root ``ke.scene.Prim`` for static FBX, USD, OBJ, STL or triangle PLY
   * - ``app.scene.add_obj()``
     - ``ke.app.ObjImportView`` with ``root``, ``views`` and ``info``
   * - ``app.scene.add_fbx_character()`` or ``app.assets.load_character()``
     - ``ke.visual.SkinVisual`` with the first pose applied
   * - ``app.load_texture()``
     - ``ke.render.Texture`` cached by path, ``flip`` and ``srgb``

Choose an unused absolute scene path under an existing parent. By default,
static imports convert FBX units to meters and use ``scale=1.0`` for other formats.
USD requires OpenUSD and the same up axis as the App. For separate FBX
animation and skin files, pass ``bind_fbx_path`` to a character loader.
Missing material textures leave their slots empty. An unreadable image
fails the import. Use a new path to reload a cached image after editing it.

* The App owns jobs and advances them when drawing frames. Calling
  ``process_events()`` alone is insufficient. Use jobs on the App thread.
* Check ``job.done()`` first. ``job.result()`` returns the same object while
  attached, returns ``None`` on cancellation and raises on failure.
  Replacing the scene invalidates pending imports and earlier results.
* ``on_ready()`` and ``on_error()`` each accept one callback. Registration
  after completion delivers immediately. Cancellation triggers neither.
* The model appears in queries and saved scenes only after success.
  Cancel before removing its parent. To retry, submit a new job.

C++ callers use ``app.assets().loadAsync()``, ``addObjAsync()``,
``loadCharacterAsync()`` or ``app.loadTextureAsync()``. Call
``job->onReady(...)`` or read ``job->result()`` after ``job->done()``.
Cancellation returns a null result.

.. autoclass:: AssetManager
   :members:

.. autoclass:: AssetJob
   :members:

Manual imports
^^^^^^^^^^^^^^

Use ``SceneImport`` to wait for :doc:`CPU tasks <tasks>` via ``after``. Keep the session
and request alive. Call ``advance()`` once per frame on the App thread.
It returns true on success or cancellation and raises on failure. After a
successful FBX character import, call ``take_character()`` once. Cancel
unfinished requests before closing the session.

.. autoclass:: SceneImport
   :members:

Loader return contracts
-----------------------

For CPU loaders with an ``_async`` variant, pass a :doc:`task session <tasks>`
first. The handle's ``result()`` returns the same data once on success.
CPU loaders leave scene creation and texture uploads to the caller.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - API
     - Return
   * - ``MJCFLoader.parse()`` / ``BVHLoader.parse()``
     - An import-result value containing the parsed payload and diagnostics.
   * - ``MJCFLoader.load()`` / ``BVHLoader.load_motion()``
     - The commonly used character or motion payload without the result wrapper.
   * - ``load_obj()``, ``load_stl()``, ``load_ply()``, ``load_heightmap_terrain()``
     - ``MeshData``. Use ``load_obj_with_materials()`` for an ``ObjMeshInfo``
       with subsets, materials and texture paths.
   * - ``FBXLoader.parse()`` / ``FBXLoader.parse_with_bind()``
     - ``FBXImportResult`` with the character, materials, clips and diagnostics.
   * - ``FBXLoader.load_motion()`` / ``FBXLoader.load_meshes()``
     - A ``SkeletonMotion`` or a list of static ``FBXMeshInfo`` objects.
   * - ``USDLoader.parse()``
     - ``USDImportResult`` with meshes, materials, cameras, lights, stage
       units, up axis and diagnostics.
   * - ``USDLoader.parse_articulation()`` / ``USDLoader.load_articulation()``
     - ``USDArticulationImportResult`` with diagnostics or ``ArticulationDesc`` alone.
   * - ``AMASSLoader.inspect()``
     - ``AMASSInfo`` containing gender, shape coefficients, frame rate, and
       frame count without constructing a motion.
   * - ``AMASSLoader.load_motion()``
     - A native ``SkeletonMotion`` mapped onto a supplied SMPL, SMPL-H, or SMPL-X
       ``SkeletonTree``. AMASS Z-up data can be returned as Z-up or converted
       to KangEngine's usual Y-up coordinates.

Unreadable or malformed files raise ``RuntimeError``. Invalid arguments
can raise ``ValueError``. STL files must contain
complete triangles and heightmaps must be at least 2 × 2 pixels.
Check ``ImportDiagnostics`` for non-fatal warnings.

Use ``USDImportResult.take_meshes()`` to transfer geometry without copying.
This empties ``meshes`` and preserves cameras, lights and diagnostics.

.. autofunction:: load_obj

.. autofunction:: load_obj_async

.. autofunction:: load_obj_with_materials

.. autofunction:: load_obj_with_materials_async

.. autofunction:: load_stl

.. autofunction:: load_stl_async

.. autofunction:: load_ply

.. autofunction:: load_ply_async

.. autofunction:: load_heightmap_terrain

.. autofunction:: load_heightmap_terrain_async

.. autoclass:: ImportDiagnostics

.. autoclass:: ArticulationDesc

.. autoclass:: JointDesc

.. autoclass:: SiteDesc

.. autoclass:: InertialDesc

.. autoclass:: VisualGeomDesc

.. autoclass:: CollisionGeomDesc

.. autoclass:: MJCFLoader

.. autoclass:: MJCFImportResult

.. autoclass:: MeshLoadTask

.. autoclass:: ObjLoadTask

.. autoclass:: MotionLoadTask

.. autoclass:: SkeletonLoadTask

.. autoclass:: BVHImportTask

.. autoclass:: FBXImportTask

.. autoclass:: FBXMeshLoadTask

.. autoclass:: FBXClipLoadTask

.. autoclass:: FBXSkinLoadTask

.. autoclass:: FBXCharacterLoadTask

.. autoclass:: USDImportTask

.. autoclass:: USDMeshLoadTask

.. autoclass:: USDArticulationImportTask

.. autoclass:: USDArticulationLoadTask

.. autoclass:: BVHLoader

.. autoclass:: BVHImportResult

.. autoclass:: FBXLoader

.. autoclass:: FBXImportResult

.. autoclass:: FBXAnimationClipInfo

.. autoclass:: FBXMaterialInfo

.. autoclass:: FBXMeshMetadata

.. autoclass:: FBXMeshInfo

.. autoclass:: FBXSkinnedMeshInfo

.. autoclass:: FBXCharacterData

.. autoclass:: USDLoader

.. autoclass:: USDArticulationImportResult
   :members:

.. autoclass:: USDImportResult

.. autoclass:: USDMeshInfo

.. autoclass:: AMASSInfo

.. autoclass:: AMASSLoader
   :members:

.. autoclass:: SMPLModel

.. autoclass:: SMPLBody

.. autoclass:: SMPLHModel

.. autoclass:: SMPLHBody

.. autoclass:: SMPLXModel

.. autoclass:: SMPLXBody

Rigid assets and body model paths
---------------------------------

.. autoclass:: kangengine.asset.CollisionGeomDescType
   :no-members:

.. autoclass:: kangengine.asset.FixedFrameDesc
   :no-members:

.. autoclass:: kangengine.asset.RigidDesc
   :no-members:

.. automethod:: kangengine.asset.RigidDesc.from_articulation

.. automethod:: kangengine.asset.SMPLHModel.load

.. automethod:: kangengine.asset.SMPLXBody.create_visual

.. automethod:: kangengine.asset.SMPLXBody.update_pose_correctives

.. automethod:: kangengine.asset.SMPLXModel.load

.. autofunction:: kangengine.asset.load_obj_rigid

.. autofunction:: kangengine.asset.rigid_from_terrain_mesh

.. autofunction:: kangengine.asset.smpl.repository_smpl_model_path

.. autofunction:: kangengine.asset.smpl.repository_smplh_model_path

.. autofunction:: kangengine.asset.smpl.repository_smplx_model_path

Task guides
-----------

- :doc:`Load and Play Motion <../guide/animation/LOAD_MOTION>`
- :doc:`SMPL Models <../guide/animation/SMPL>`
- :doc:`Set Collision Materials <../guide/simulation/COLLISION_MATERIALS>`
- :doc:`Convex Decomposition <../guide/tools/CONVEX_DECOMPOSITION>`
- :doc:`Editor add-ons <../guide/tools/EDITOR_ADDONS>`

Body models and importer metadata
---------------------------------

.. autoclass:: kangengine.asset.FBXSkinClusterInfo
   :no-members:

.. autoclass:: kangengine.asset.JointDescType
   :no-members:

.. autoclass:: kangengine.asset.ObjMaterialInfo
   :no-members:

.. autoclass:: kangengine.asset.ObjMeshInfo
   :no-members:

.. autoclass:: kangengine.asset.ObjMeshSubsetInfo
   :no-members:

.. autoclass:: kangengine.asset.SiteDescType
   :no-members:

.. autoclass:: kangengine.asset.URDFImportResult
   :no-members:

.. autoclass:: kangengine.asset.URDFLoader
   :no-members:

.. autoclass:: kangengine.asset.USDCameraInfo
   :no-members:

.. autoclass:: kangengine.asset.USDLightInfo
   :no-members:

.. autofunction:: kangengine.asset.height_field_to_mesh

.. py:data:: smpl.SMPLH_JOINT_NAMES

   Ordered joint names for the SMPLH body model.

.. py:data:: smpl.SMPLX_JOINT_NAMES

   Ordered joint names for the SMPLX body model.

.. py:data:: smpl.SMPL_JOINT_NAMES

   Ordered joint names for the SMPL body model.

.. automethod:: kangengine.asset.SMPLHBody.corrected_bind_vertices

.. automethod:: kangengine.asset.SMPLHBody.create_visual

.. automethod:: kangengine.asset.SMPLHBody.update_pose_correctives

.. automethod:: kangengine.asset.SMPLHBody.update_pose_correctives_from_rotations

.. automethod:: kangengine.asset.SMPLXBody.corrected_bind_vertices

.. automethod:: kangengine.asset.SMPLXBody.update_pose_correctives_from_rotations

.. automethod:: kangengine.asset.URDFLoader.load

.. automethod:: kangengine.asset.URDFLoader.parse
