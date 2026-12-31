# Camera and Viewer

**Related API** · {py:obj}`app.set_camera_view <kangengine.App.set_camera_view>`

Set the camera position and target together.

```python
self.set_camera_view(
    [3.0, -4.0, 2.2],
    [0.0, 0.0, 0.7],
)
```

Adjust clipping planes, field of view, and pose directly on the camera.

```python
camera = self.get_camera()
camera.set_near_plane(distance=0.05)
camera.set_far_plane(distance=5000.0)
camera.set_fov(fov=58.0)
camera.set_camera_pos(position=ke.Vec3(0.0, 4.0, 14.0))
camera.set_target_pos(target=ke.Vec3(0.0, 1.0, 0.0))
```

Use `ke.keys` in lifecycle callbacks for keyboard interaction and `ke.imgui`
for small panels. See `python/examples/sim_world_minimal.py` for pause/reset
controls and a state panel.

Viewer capture shortcuts:

- `T`: save one screenshot.
- `Shift+T`: start or stop video recording.

![Viewer and ImGui panels](../images/scene_rendering/camera_viewer.png)

## Capture several cameras at once

Use {py:obj}`app.render_camera_batch <kangengine.App.render_camera_batch>` on the App thread between frames. The desktop
OpenGL and WebGPU renderers support this operation. Check
`app.get_renderer().capabilities["multi_view_rgb"]` before use. The current
OVRTX adapter exposes a single viewport and reports this capability as false.

The following example assumes an initialized App with objects near the origin.
Camera prims look along local −Z with +Y up.

```python
import numpy as np

paths = ["/front", "/right"]
for path, x in zip(paths, (0.0, 1.0)):
    camera: ke.scene.Prim = app.scene.define_prim(path=path, prim_type=ke.scene.PrimType.CAMERA)
    camera.set_local_translation(translation=ke.Vec3(x, 0, 4))
    camera.add_camera_component().set_perspective(
        vertical_fov_degrees=45, near_plane=0.1, far_plane=100,
    )

rgb = np.empty((len(paths), 120, 160, 3), dtype=np.uint8)
app.render_camera_batch(camera_paths=paths, out=rgb)
```

Each request reads the current poses and lenses of active perspective cameras
in path order. Reuse the writable, C-contiguous NumPy array on later calls.
The shape is `[views, height, width, channels]`. Use 3 channels for RGB
or 4 for RGBA. Rows start at the top.
By default, all cameras see the entire scene. NumPy outputs are ready when
the call returns. The call leaves the active camera and last viewport image
unchanged and runs no simulation or App frame callbacks.

### Capture moving sensors with a shared lens

Pass `optical_poses` to override the world pose for each image in one call.
Use a C-contiguous CPU NumPy `float32` array of shape `[views, 7]`. Each row
holds a world position in meters (XYZ) and a unit optical-to-world quaternion
(XYZW). The optical axes are +X right, +Y down and +Z forward. The camera prim
provides the lens and stays unchanged. Reuse its path for multiple views.

```python
# Both sensors look down the world −Z axis with +Y up.
poses = np.array([[0, 0, 4, 1, 0, 0, 0], [1, 0, 4, 1, 0, 0, 0]], dtype=np.float32)
app.render_camera_batch(
    camera_paths=["/front", "/front"], optical_poses=poses, out=rgb, tiled=True,
)
```

The poses stay on the CPU even when the image destinations are CUDA tensors.
Update the rows in place before each capture. Omit `optical_poses` to use the
camera prim transforms.

### Group cameras into tiles

On desktop OpenGL and WebGPU, try `tiled=True` for batches of cameras with
the same resolution. Use the same NumPy arrays or CUDA tensors and camera
paths as for an ordinary batch. The first dimension still follows path order,
including repeated views. No padding or rearrangement is needed.

```python
if app.get_renderer().capabilities["view_tiles"]:
    depth = np.empty(rgb.shape[:3], dtype=np.float32)
    app.render_camera_batch(camera_paths=paths, out=rgb, depth=depth, tiled=True)
```

- For surface observations alone, omit `out` to skip color, shadows and
  post-processing.
- For RGB observations without shadows, set `shadows=False`. This skips
  shadow maps and reduces GPU memory use.
- For faster RGB capture, try `msaa=False` to sample once per pixel and
  `postprocess=False` to write clamped linear RGB8 directly. Both default to
  `True`. Disabling post-processing skips tone mapping, exposure, bloom and
  gamma conversion. It changes pixel values and requires three-channel RGB.
  Custom scene draws require both defaults.
- Use consecutive `env_ids` when possible for better throughput. Large
  images and custom scene render hooks can limit the benefit of tiling.

The default is `tiled=False`. Use it for exact comparisons with standalone
captures. Changing the output set or the shadow setting can change the tile
layout. Rasterization can then differ slightly in depth, normals, edge
coverage and shadow filtering. Benchmark both modes at your training
resolution and camera count.

### Capture a transparent background

Use four channels for RGBA with straight (unpremultiplied) alpha, as in a
transparent camera PNG. Alpha ranges from 0 (transparent) to 255 (opaque).
Both formats support the same environment and shadow options.

```python
if app.get_renderer().capabilities["multi_view_rgba"]:
    rgba = np.empty((len(paths), 120, 160, 4), dtype=np.uint8)
    app.render_camera_batch(camera_paths=paths, out=rgba)
```

### Capture depth, normals and instance segmentation

On desktop OpenGL and WebGPU, check `view_surfaces` and pass any combination
of the following arrays. All arrays, including optional `out`, must have the
same first three dimensions, writable C-contiguous storage and no overlap.

| Argument | dtype | Shape | Value at a visible surface |
| --- | --- | --- | --- |
| `depth` | `float32` | `[views, height, width]` | Positive distance along the camera's forward axis in scene units (meters in a meter-scale scene) |
| `normals` | `float32` | `[views, height, width, 3]` | Camera-facing unit triangle normal in world XYZ, unaffected by normal maps |
| `segmentation` | `int32` | `[views, height, width]` | Positive render instance ID |

```python
if app.get_renderer().capabilities["view_surfaces"]:
    shape = rgb.shape[:3]
    depth = np.empty(shape, dtype=np.float32)
    normals = np.empty((*shape, 3), dtype=np.float32)
    ids = np.empty(shape, dtype=np.int32)
    app.render_camera_batch(
        camera_paths=paths, out=rgb, depth=depth, normals=normals, segmentation=ids,
    )
    hit = depth > 0

    # Reuse the same allocation for a depth-only update.
    app.render_camera_batch(camera_paths=paths, depth=depth)
```

All three outputs use zero for background. Each pixel describes the closest
surface that passes the alpha test. Transparent layers with nonzero opacity
can therefore give a single surface ID even when RGB blends several layers.
The same `env_ids` filter applies to all outputs.
Omit `out` to skip color, shadows and post-processing.

After capture, use `mesh.segmentation_id()` on the view returned by
`app.scene.add_mesh()`. For an ExternalBuffer batch, pass the original
transform row as `instance_idx`, even when filtering by environment. For
example, `ids == mesh.segmentation_id(instance_idx=2)` selects the third
instance. IDs identify render instances independently of semantic classes
and physics body IDs. Capture again and refresh the mapping after changing
scene registrations or visibility. IDs can change across runs.

### Write directly to Torch CUDA tensors

On Linux with an NVIDIA GPU and a build with `USE_CUDA_INTEROP=ON`, check
`view_cuda` for native camera output. OpenGL uses CUDA graphics interop.
WebGPU requires Dawn's Vulkan backend with opaque file descriptor sharing
for texture memory and semaphores. The CUDA device must match the graphics
adapter. WebGPU rejects ambiguous matches between identical Vulkan adapters.
Other configurations can use the NumPy path above.

Pass contiguous CUDA tensors for **every** requested output, using the
same shapes and dtypes as above. Use disjoint storage without gradients.
The engine writes into your tensors on the current Torch stream without a
CPU image transfer. You can pass them straight to a policy on that stream.

```python
import torch

if app.get_renderer().capabilities["view_cuda"]:
    shape = (len(paths), 120, 160)
    color = torch.empty((*shape, 3), dtype=torch.uint8, device="cuda")
    depth = torch.empty(shape, dtype=torch.float32, device="cuda")
    normals = torch.empty((*shape, 3), dtype=torch.float32, device="cuda")
    ids = torch.empty(shape, dtype=torch.int32, device="cuda")
    app.render_camera_batch(
        camera_paths=paths, out=color, depth=depth, normals=normals, segmentation=ids,
    )
    hit = depth > 0
```

The call can return with CUDA work pending. When crossing streams, record
`ready = torch.cuda.current_stream(depth.device).record_event()` after capture
and call `consumer.wait_event(ready)` before reading on the consumer stream.
Finish using each buffer before capturing into it again. For rollout history,
use separate buffers or clone a completed observation. Keep graphics calls
outside CUDA graph capture.

For DLPack exchange, pass a completed tensor to a consumer such as
`torch.from_dlpack(depth)`. The resulting view shares the same storage and
will see the next write. You can also wrap a writable external allocation
with `torch.from_dlpack(producer)` and pass that tensor as an output. Keep
the external allocation alive until the last operation on it finishes.

### Turn off shadows for a batch

On desktop OpenGL and WebGPU, pass `shadows=False` to skip shadow map
rendering for every camera in this call. The viewport keeps its settings.
The default `shadows=True` follows the renderer settings, including a
Shadow Distance of zero. You can combine this option with `env_ids`.

```python
if app.get_renderer().capabilities["view_shadows"]:
    app.render_camera_batch(camera_paths=paths, out=rgb, shadows=False)
```

An adapter without `view_shadows` rejects `shadows=False`. The current
OVRTX adapter does not support batch capture with either setting.

### Isolate environments and their shadows

Desktop OpenGL and WebGPU support `view_environments`. OVRTX currently
reports this capability as false and rejects filtered capture. Check the
capability before requesting isolated images.

`ke.visual.sim.SimWorldVisualizer` assigns the simulation environment IDs
to the rigid bodies and articulations it registers. After syncing the
visualizer, pass one nonnegative ID per camera. You can reuse a camera for
several environments, even when their objects overlap in world space.

```python
if app.get_renderer().capabilities["view_environments"]:
    app.render_camera_batch(camera_paths=["/front", "/front"], env_ids=[1, 0], out=rgb)
```

For Newton, call `visualizer.set_model(model, view_environments=True)` and
keep shared and world-local shapes in separate instance batches. For cameras
attached in physics coordinates, set `visualizer.set_world_offsets((0, 0, 0))`
before logging the state. Log the current state after each solver buffer swap.

For Newton CUDA models, pass `allow_cuda_readback=True` to `NewtonVisualizer`
if colors or opacities change during simulation. Small batches and devices
without GPU sharing stage display transforms on the CPU even with this option off.

Each image includes the selected environment and all shared objects.
With shadows enabled, only these objects cast shadows, including casters
outside the camera frustum.
IDs select objects without moving them or the cameras. Place each camera at
its intended world pose when environments occupy different grid cells.

For custom meshes, keep the `ke.RenderablePrimView` returned by
`app.scene.add_mesh()`. Leave the floor and background unassigned to share
them. Assign one ID to a SceneGraph prim or one ID per original transform
row to an ExternalBuffer batch. Here a prop belongs to environment 0 and
the first and last rows of a three-row batch belong to environment 1.

```python
prop.set_view_environments(env_ids=[0])
batch.set_view_environments(env_ids=[1, 0, 1])
app.render_camera_batch(camera_paths=paths, env_ids=[0, 1], out=rgb)
```

Update the IDs if the buffer changes row count or order. Pass
`batch.set_view_environments(env_ids=[])` to share the batch again.
Components that share one external buffer must use the same IDs. Assign
them together using `app.get_scene_render_system().set_view_environments(components, env_ids)`.
An ID with no matching objects shows only shared objects. Omitting
`env_ids` on capture preserves the full scene, as do viewport rendering
and picking.

### Frustum culling for external instances

With frustum culling enabled, the native renderer can skip opaque, rigid
instances outside each camera's view. Set
{py:obj}`app.get_renderer().gpu_frustum_culling <kangengine.render.Renderer.gpu_frustum_culling>`
to choose how to cull `ExternalBuffer` instances.

| Value | Behavior |
| --- | --- |
| `None` (default) | Use GPU culling for GPU-only transforms and CPU culling for host data. |
| `True` | Request GPU culling for both kinds of transforms. |
| `False` | Use only CPU culling where possible. |

GPU culling requires OpenGL 4.3 or WebGPU. If a batch exceeds the device
limit or GPU culling is unavailable, the renderer uses CPU culling when
possible and draws GPU-only instances without culling.

## World-space ray queries

Call `app.raycast(origin=..., direction=...)` with world-space `ke.Vec3` values.
It returns the nearest triangle hit without changing selection. Check `hit`
before reading `position`, `distance`, `handle`, or `instance_index`.
`prim` is available for scene-owned transforms; external instance batches return
`None`. The direction must be finite and nonzero; it is normalized internally.

Queries use the latest frame update or explicit transform upload, including
objects outside the camera view. They skip inactive, hidden, non-pickable,
skinned/deformed meshes, GPU-only transforms, and singular transforms. Both
triangle sides are tested; material alpha and texture cutouts are ignored.
Screen clicks still use GPU picking at the current animated pose.
`ray_pick()` remains an alias.
