# WebGPU

The Native renderer defaults to WebGPU on macOS and OpenGL on Linux.
Builds without WebGPU use OpenGL on both platforms. WebGPU uses Dawn
with Metal on macOS and Vulkan on Linux.

## Requirements

- A build with `USE_WEBGPU=ON` (the default source build).
- Linux: a working Vulkan GPU driver and an X11 session for local windows.
  XWayland can provide X11; native Wayland windows are not supported.
- macOS: a Metal-capable GPU. Windows is not supported.

Source builds require a C++20-capable compiler for Dawn integration. See the
[Build Guide](BUILD_FROM_SOURCE.md).

## Select WebGPU

```python
import kangengine as ke

app: ke.App = ke.App()
app.initialize(graphics_backend_type=ke.render.BackendType.WEBGPU)
app.start()
```

To select OpenGL instead, use `graphics_backend_type=ke.render.BackendType.OPENGL`.
Existing scene, material, animation, and debug APIs work with either graphics
backend. Custom shaders use WGSL on WebGPU; GLSL is not translated automatically.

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
pip install "kangengine[remote-viewer]"
python python/examples/view_pbr.py --viewer web
```

Open `http://localhost:8080` in a browser. Keyboard control is off until enabled
in the page. OVRTX is not supported by the remote viewer.

## Differences from OpenGL

- CUDA buffer interop and OVRTX image presentation still require OpenGL.
- Wireframe includes back-facing triangle edges and uses one-pixel lines.
- Built-in materials use a shared sampler; custom texture sampler settings
  require an explicit RHI pipeline.
- WebGPU GPU timestamp profiling is not implemented.

WebGPU is not necessarily faster. Linux/Vulkan window presentation has shown
additional CPU overhead in the tested Dawn/driver combination. Windowless
rendering avoids that surface presentation path. Compare the same scene and
output settings on your hardware before choosing a backend for performance.
