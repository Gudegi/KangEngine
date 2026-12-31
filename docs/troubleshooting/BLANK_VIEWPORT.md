# Blank viewport
Run [Hello App](../getting_started/HELLO_APP.md) with the same interpreter.
If the cube appears, select the missing model in **Scene Graph**, check
its parents, visibility and world position, then frame the selection.
A hidden parent or inactive prim suppresses a visible child. For a simulation,
call `visual.sync()` after each physics update. For imported meshes check
[file scale](FBX_SCALE.md). **Check the fix** by orbiting around the object
and confirming its position relative to the floor.

## No window opens

Run `python hello_app.py` and check for import errors.

- **Desktop** — Remove `headless=True`. If using OpenGL, check for OpenGL 4.1 support.
- **macOS** — Wake the display first. The 0.3.0 wheel may exit during window initialization without an active display.
- **Server without a display** — Follow the [WebGPU setup](../advanced/WEBGPU.md).

**Check the fix** by moving the camera or reading a headless frame.

## No WebGPU adapter

Check `USE_WEBGPU` in `CMakeCache.txt` and confirm that the device and
driver support Metal or Vulkan. Windowless rendering still needs an adapter.
Rebuild with WebGPU or select OpenGL on a desktop by passing
`graphics_backend_type=ke.render.BackendType.OPENGL` to `app.initialize()`.
**Check the fix** by reading back a frame in the [WebGPU example](../advanced/WEBGPU.md).
For a web page, check the [browser demo](BROWSER_DEMO.md) separately.

[All symptoms](INDEX.md)
