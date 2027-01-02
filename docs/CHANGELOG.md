# Changelog

## Release 0.5.1

- The [Newton extra](NEWTON.md#install) now includes Newton 1.9.0, MuJoCo 4.1.0
  and MuJoCo Warp 4.1.0.
- The [Newton viewer](NEWTON.md#use-an-existing-app) now reads contact forces
  from solver observables and refreshes shapes and picking after body variant changes.
- The [scene format reference](scene_rendering/KSCENE.md) explains how to
  write `.kscene` transforms and share geometry.

## Release 0.5.0

**Editor and animation**

- Launch the [Scene Editor](tools/SCENE_EDITOR.md) included in the wheel with `python -m kangengine_editor`.
- Switch between [KE workspaces](tools/editor/SHORTCUTS.md#switch-workspaces)
  without losing the current scene or selection.
- Save a [project](tools/editor/PROJECTS.md) as `.kproj` to resume editing.
  Keep linked USD files available. A scene export omits editable motion keys.
- [Move a pose key](tools/editor/TIMELINE.md), undo the edit and reopen the saved project.
- [Retarget motion](animation/RETARGETING.md) with Angle for skeletons or Robot IK for robots.
- [Load assets in the background](scene_rendering/LOAD_ASSETS.md#load-assets-while-drawing)
  while the viewport keeps drawing.

**Simulation and rendering**

- Default to WebGPU on Linux and macOS when available at build time.
- Keep large CUDA transform batches on the GPU with WebGPU on Linux.
- Support rotational D6 joints and capsule colliders in USD articulations.
- Measure loads at [articulation joints](simulation/ARTICULATION.md#joint-wrench-sensors)
  and [D6 attachments](simulation/D6_JOINTS.md#d6-wrench-sensors) on CPU and CUDA.
- Use orthographic cameras, capture [transparent backgrounds](scene_rendering/CAMERA_VIEWER.md#capture-a-transparent-background)
  and [isolate environments per camera](scene_rendering/CAMERA_VIEWER.md#isolate-environments-and-their-shadows) on OpenGL and WebGPU.
- [Capture multiple camera views](scene_rendering/CAMERA_VIEWER.md#capture-several-cameras-at-once)
  with optional tiling, depth, normals and instance IDs. OpenGL 4.3+ and WebGPU can
  [cull off-screen instances](scene_rendering/CAMERA_VIEWER.md#frustum-culling-for-external-instances) on the GPU.
- [Cast depth and range rays](simulation/PROCEDURAL_TERRAIN.md#measure-depth-and-range-from-moving-poses)
  from moving sensors on CPU or CUDA.
- Run eight interactive examples in the WebGPU gallery or [edit a scene in the browser](scene_rendering/BROWSER_SCENE.md).
  Standalone viewer builds omit the examples. Use `make docs` for the guide and gallery.

**Contact sensor migration**

Replace `ForceSensor` with `ContactSensor` and `add_force_sensor()` with
[`add_contact_sensor()`](simulation/CONTACT_SENSORS.md).
For the previous normal-only measurements, read `sensor.data.normal_force`
and `sensor.normal_impulse`. The new `net_force` and `net_impulse` include
friction by default. With `include_friction=False`, both net properties raise
`RuntimeError`.

## Move from 0.3 to 0.4 or later

| Task | 0.3 code | Current code | Check the result |
| --- | --- | --- | --- |
| Import an FBX motion | `FBXLoader.load_motion(fbx_path=path)` | `FBXLoader.load_motion(fbx_path=path, scale=0.01, up_axis=None)` to reproduce the old defaults | Omitting both options now reads file units and converts to meters and right-handed Y-up. Check a known length and the vertical axis before adding another scale. |
| Create a vertex color material | `app.create_vertex_color_material()` | `app.create_color_material()` | Use `ColorMaterial` and `ColorStyle` where you used `VertexColorMaterial` and `VertexColorStyle`. Existing aliases still resolve. |
| Test a world ray | `app.ray_pick(origin, direction)` | `app.raycast(origin, direction)` | A ray through empty space inside a bounding box can miss the triangles. This query requires undeformed CPU-transformed geometry. The old name remains an alias. |

See [FBX troubleshooting](troubleshooting/FBX_SCALE.md) and [materials](scene_rendering/MATERIALS_TEXTURES.md).

## Previous versions

<details>
<summary><strong>0.4.0</strong></summary>

**WebGPU**

- Add an optional Native graphics backend using Dawn: Vulkan on Linux and Metal on macOS.
- Support scene rendering, editor panels, picking, debug drawing, and offscreen capture.
- Support windowless rendering and asynchronous image readback.
- Add compute pipelines and a CPU/GPU mesh deformation example.

**Web Viewer**

- Use `--viewer web` to stream server-rendered frames and ImGui panels.
  Adjust the resolution or enable keyboard input in the browser.
- Use `--viewer scene` to render live Python scenes in the browser with
  WebAssembly and WebGPU. Each viewer controls its own camera.
- Open, edit, and save supported Native App `.kscene` files in the browser.

**OVRTX**

- Enable Renderer Debug controls for background, ground, lighting, and exposure.
- Support `app.raycast()` for undeformed meshes with CPU transforms.
- Support world and screen text through the existing debug text API.
- Support shadow exclusion for scene meshes, instances, and skinned surfaces.
- Support mesh debug geometry and skeletal visuals, including visibility toggles.
- Add renderer selection to examples and the Newton/MimicKit adapters;
  Native-only features remain explicit limitations.
- Support CPU simulation visuals through SceneGraph and ExternalBuffer, with
  per-instance colors.
- Support GPU rigid-body and articulation visuals without CPU pose downloads.
- Support debug points, lines, axes, and arrows, including depth testing,
  visibility controls, and RGB capture.
- Add ambient, background color, and standard checker ground controls.
- Support fixed-topology CPU mesh deformation through `update_geometry()`.
- Support CPU/CUDA ExternalBuffer instance transforms and independent skinned
  poses while sharing source meshes.
- Support viewport picking and selection outlines.
- Support Color/Phong materials, unlit, alpha masking, normal maps, and textures
  from pixel arrays.
- Support PBR emissive textures, including color and strength updates.
- Support PBR metallic and roughness textures, including factor updates.
- Interpret lit PBR alpha blending as USD opacity on ovrtx.

**Added**

- Open and save editable `.kscene` files. Exchange scenes, transform animation
  and skinned meshes with `.usd`, `.usda`, and `.usdc` in USD-enabled builds.
- Save rigid bodies, joints, and initial velocities in `.kscene` and USD files.
  Preview the scene with PhysX or Newton in the desktop Scene Editor.
- Add `app.bake_motion()` to save skeletal motion with a scene.
- Add a Motion Editor with temporal IK and a Motion Viewer for skeletal
  and articulation motion.
- Add `pose_damping` to batched full-body IK.
- Support XY, XZ, and YZ axis pairs for 6D rotation conversions.
- Add `SignedDistanceMesh` for signed distance queries on closed meshes.
- Add `query_collisions()` to check link poses without stepping the simulation.
  Use `include_contacts=True` to get contact positions and normals.
- Embed Newton simulations in an existing App with `NewtonVisualizer`.
- Add `set_velocity_limits()` to set joint speed limits for an entire
  articulation or individual DOFs, including spherical joint axes.
- Add viewport physics inspection for CPU/GPU colliders, contacts, centers of mass,
  and coordinate axes, with body/shape selection on Native and OVRTX.
- Add viewport RGB, depth, world-normal, and instance-color inspection views.
- Add `App.load_ui_texture()` for ImGui images with either scene renderer.
- Support `DomeLight` on Native and OVRTX.
- Add `set_exposure()` for Native and ovrtx.
- Add base-color and normal textures to `ColorMaterial`.
- Add `Material.clone()` to copy parameters while sharing textures.
- Add `asset.load_ply()` for ASCII and binary PLY meshes and colored point clouds.
- Add optional normals and linear RGB vertex colors to `MeshData.from_arrays()`,
  with vertex colors supported on static and skinned meshes.
- Add `unlit` rendering to ColorMaterial, PhongMaterial, and PBRMaterial.
- Add `newton` and `remote-viewer` installation extras.

**Changed**

- Switch from OpenFBX to ufbx. FBX imports now default to meters and
  right-handed Y-up axes. Use `scale=0.01, up_axis=None` for the previous defaults.
- Apply imported FBX textures to material copies, preserving the supplied material.
- Unify playback controls and support looping over a timeline range.
- Speed up skeletal forward kinematics.
- Rename `set_texture()` to `set_batch_texture()` to clarify its batch-wide scope;
  keep the previous name as an alias.
- Change object selection from Shift + left click to left click. Clicking empty
  space clears selection; Shift + drag applies force in Force mode.
- Change viewport picking from AABB intersections to mesh surface picking at
  the current animated pose.
- Rename `app.ray_pick()` to `app.raycast()`, retaining the old name as an alias.
  World-space rays now intersect triangle surfaces for undeformed meshes with
  CPU transforms; skinned/deformed meshes and GPU-only transforms are excluded.
- Change ESC-triggered exit from immediate shutdown to a confirmation dialog.
  Choose Yes or press Enter to exit.
- Rename material APIs from `VertexColorMaterial`, `VertexColorStyle`, and
  `app.create_vertex_color_material()` to `ColorMaterial`, `ColorStyle`, and
  `app.create_color_material()`. Previous names remain available as aliases.

**Fixed**

- Fix a WebGPU shutdown crash when Python still holds a texture after
  the App window closes.
- Release retained OpenGL textures safely at device shutdown.
- Apply parent, node, and geometric transforms when loading FBX meshes.
- Reduce redundant bounds calculations and GPU uploads for unchanged SceneGraph
  instances in the Native renderer.
- Refresh world bounds after mesh deformation with unchanged, versioned CPU
  ExternalBuffer transforms.
- Use mipmap filtering for Native materials to reduce texture aliasing.
- Release skinned GPU buffers when their surfaces are removed.
- Improve registration time for large numbers of static objects.
- Disable gizmo editing for externally positioned debug geometry.
- Register source meshes consistently when creating renderable scene objects.
- Keep SceneGraph render options independent between objects sharing a mesh
  and material.
- Keep cloned skinned surfaces' poses and vertex updates independent.
- Preserve unset colors when cloning skinned surfaces and retain directly
  supplied materials when registering skinned meshes.
- Preserve vertex colors when merging articulation visual meshes.
- Apply instance alpha to alpha-masked shadows.
- Fix Python callbacks in `Prim.traverse()`.

</details>

<details id="id1">
<summary><strong>0.3.0</strong></summary>

<strong id="added">Added</strong>

- Generic CPU/CUDA `BatchFSM` with per-environment states and prioritized transitions.
  See [Batch State Machine](utils/BATCH_FSM.md).
- CPU/CUDA batch motion matching with per-environment playback, transitions,
  filtered reference-track placement, and future targets for PhysX, Newton, and MuJoCo.
  See [Motion Matching](animation/MOTION_MATCHING.md#batch-targets-for-imitation-learning).
- Batch playback hold/resume with zero velocities while held, plus Newton G1
  examples for authored start/stop clips and holding only after stopping.
- Typed motion-state queries, single-clip frame views, optional `torch.compile()`,
  and batched FK from supported PhysX joint states.
  See [Articulation Motion](animation/ARTICULATION_MOTION.md#reference-motion-library).
- Shared `app.debug` access to overlays, geometry, and text, with overlay
  visibility, removal, arrows, and depth controls. Previous entry points remain
  available. See [Debug Visualization](scene_rendering/DEBUG_VISUALIZATION.md).
- Convex decomposition caching and mesh-to-MJCF export tools.
  See [Convex Decomposition](tools/CONVEX_DECOMPOSITION.md).
- Contact snapshots and expanded collision comparison visualization.
  See [Contact Sensors](simulation/CONTACT_SENSORS.md).

<strong id="changed">Changed</strong>

- Motion adapters prepare engine coordinates once; sampling and FK use batched
  tensor operations. Body kinematics are now precomputed by default.
- With an adapter, body targets come from motion projected onto the robot's
  joints. Source skeleton tracks remain available separately. Interpolated body
  targets need not equal FK of interpolated joint values.
- Native scalar joint coordinates and velocities interpolate linearly;
  quaternion fields use SLERP. Scalar angles are not wrapped to the shortest path.
  See [Interpolation](animation/ARTICULATION_MOTION.md#interpolation).

<strong id="upgrade-notes">Upgrade notes</strong>

Update motion-library calls from the **0.2.0 API**:

| 0.2.0 | 0.3.0 |
| --- | --- |
| `sample()` / `MotionSample` | `sample_skel_state()` / `SkeletonMotionState`; use `sample_arti_state()` for the former `backend_state` |
| `sample_kinematics()` / `MotionKinematics` | `sample_body_state()` / `BodyMotionState` |
| Separate joint and body queries | `sample_robot_state()` returns `(arti, body)` with a shared frame lookup |
| `sample_frames(..., frame_indices=...)` | Pass `frame_ids=...` to the appropriate state query |
| `packed_buffers()` | `source_buffers()` for source data; `adapted_buffers()` for typed engine data; `body_buffers()` for body targets |
| `motion(id)` returning a source clip | `source_motion(id)` with `keep_source_motions=True`; `motion(id)[frame_idx]` now samples a clip view |
| `PhysXMotionTensorSample`, `NewtonMotionTensorSample`, `MuJoCoMotionTensorSample` | `PhysXMotionState`, `NewtonMotionState`, `MuJoCoMotionState` |

Motion fields use shorter names, such as `root_positions` -> `root_pos`,
`local_rotations_wxyz` -> `local_quat_wxyz`, and PhysX `joint_positions` ->
`joint_pos`. Source `global_positions` and sampled `body_positions` become
`body_pos_w`; the other body fields are `body_quat_wxyz_w`, `body_vel_w`, and
`body_ang_vel_w`. The final `_w` denotes world coordinates. Use `body_buffers()`
for robot targets and `source_buffers()` for original skeleton tracks.

`MotionMatchingIndex` is renamed to `MotionMatchingSearch`. C++ callers should
include `animation/motion_matching_search.hpp`.

</details>

<details id="id2">
<summary><strong>0.2.0</strong></summary>

<strong id="id3">Added</strong>

- Motion matching databases and playback controllers, pose-history queries,
  and kinematic foot-contact detection.
  See [Motion Matching](animation/MOTION_MATCHING.md) and [Foot Contact](animation/FOOT_CONTACT.md).
- Rigid assets with separate visual and collision geometry, material support,
  and batched terrain/rigid ray queries.
  See [Rigid Bodies](simulation/RIGID_BODIES.md).
- Runtime mass, center-of-mass, and collision-material updates for domain
  randomization, plus body/shape mapping APIs.
  See [Mass Properties](simulation/MASS_PROPERTIES.md) and [Collision Shapes](simulation/COLLISION_SHAPES.md).
- D6 joints, procedural articulations, and articulation joint wrench/effort
  readback. See [D6 Joints](simulation/D6_JOINTS.md) and [Articulation](simulation/ARTICULATION.md).
- USD material and texture loading, scene lighting and camera import, and
  opacity textures. See [Load Assets](scene_rendering/LOAD_ASSETS.md).
- Local MCP inspection, scene editing, frame capture, recording, and profiling.
- Motion conversion/viewing tools and isolated wheel validation for Linux and macOS.

<strong id="id4">Changed</strong>

- Improved MJCF/URDF import, fixed articulation frames, and visualization of
  attachments and links without meshes.
- Updated macOS ARM64 PhysX support to 5.8 and corrected lighting/selection guides.

(upgrade-notes-0-2-0)=
**Upgrade notes**

**Behavior changes (no error, different result)**

- Directional light `direction` now follows emitted rays. Negate existing
  source-facing vectors, including those passed to `App.set_light_direction()`.
  Spot direction is unchanged.
- Directional, Point, and Spot light getters now return local values. Remove
  world-to-local conversion applied to their results.
  See [Lighting](scene_rendering/LIGHTING.md).
- Compound rigid `body_*` arrays now contain one body per actor, rather than
  one slot per collider. Use `get_collision_shape_pose()` for collider poses;
  even a single offset collider differs from its body. Mass, force, and contact
  state refer to the actor. See [Collision Shapes](simulation/COLLISION_SHAPES.md).

**Removed or renamed APIs**

- `render_frame_once()` is removed. Use `update_and_draw()`, or
  `process_events()` + `draw_frame()` when an external loop steps simulation.
- Quaternion API names now specify their order, e.g. `set_local_rotation()` ->
  `set_local_quat_wxyz()`. Skeleton quaternion setters use WXYZ; update values
  previously supplied in XYZW order.
- MJCF import rejects unsupported joint types, including `slide`.
  Supported types are `hinge`, `ball`, and `free`.

</details>

<details id="id6">
<summary><strong>0.1.0</strong></summary>

Initial release.

</details>
