# WebGPU

**Related API** · {py:obj}`app.initialize <kangengine.App.initialize>`

If initialization fails, [check for an available adapter](../troubleshooting/BLANK_VIEWPORT.md#no-webgpu-adapter).

The Native renderer defaults to WebGPU on macOS and Linux.
Builds without WebGPU use OpenGL on both platforms. WebGPU uses Dawn
with Metal on macOS and Vulkan on Linux.

## Requirements

- `USE_WEBGPU=ON` (default for source builds)
- Linux — Vulkan driver and X11 for local windows. XWayland works. Native Wayland windows are unsupported.
- macOS — Metal-capable GPU
- Windows — Unsupported

[Source builds](BUILD_FROM_SOURCE.md) require C++20 for Dawn.

## Select WebGPU

```python
import kangengine as ke

app: ke.App = ke.App()
app.initialize(graphics_backend_type=ke.render.BackendType.WEBGPU)
app.start()
```

To select OpenGL instead, use `graphics_backend_type=ke.render.BackendType.OPENGL`.
Existing scene, material, animation, and debug APIs work with either graphics
backend. Custom shaders use WGSL on WebGPU. GLSL is not translated automatically.

[Asynchronous asset loading](../scene_rendering/LOAD_ASSETS.md#load-assets-while-drawing)
uses the same API on both backends. Add `--webgpu` to the preview command.

```bash
python python/examples/asset/view_async_scene.py scene.fbx --webgpu
```

## Render without a window

Use `headless=True, hide_ui=True`. Linux windowless rendering requires Vulkan,
but does not require an X11 session.

```python
import kangengine as ke

app: ke.App = ke.App()
try:
    app.initialize(
        width=640, height=480, headless=True, hide_ui=True,
        graphics_backend_type=ke.render.BackendType.WEBGPU,
    )
    # Add scene objects before drawing.
    app.draw_frame()
    rgb = app.read_rgb_pixels()  # uint8 array, shape (height, width, 3)
finally:
    app.close()
```

The remote viewer streams Native rendering and ImGui panels from a Linux server.
From a source checkout:

```bash
uv pip install "kangengine[remote-viewer]"
python python/examples/view_pbr.py --viewer web
```

Open `http://localhost:8080` in a browser. Keyboard control is off until enabled
in the page. OVRTX is not supported by the remote viewer.

## Differences from OpenGL

- On Linux, large PhysX and Newton model batches use a shared Vulkan texture
  when CUDA and WebGPU share a compatible GPU. Smaller or unsupported batches
  use CPU staging. OpenGL maps vertex buffers directly.
- OVRTX uses OpenGL for presentation.
- Wireframe includes back-facing triangle edges and uses one-pixel lines.
- Built-in materials use a shared sampler; custom texture sampler settings
  require an explicit RHI pipeline.
- WebGPU GPU timestamp profiling is not implemented.

Compare identical scenes and settings on your hardware. Linux/Vulkan
window presentation added CPU overhead with the tested Dawn and driver
combination. Windowless rendering skips this step.
