# kangengine

With `import kangengine as ke`, access app classes and helpers directly
as `ke.App`, `ke.DebugGeometry`, and other top-level names.

## Vectors and coordinate frames

Construct scene rotations in WXYZ order. Physics pose arrays end in XYZW.
See [First Scene](../guide/getting_started/FIRST_SCENE.md) for the same
rotation in both conventions.

```{eval-rst}
.. currentmodule:: kangengine

.. autoclass:: Vec3
   :no-members:

.. autoclass:: Vec4
   :no-members:

.. autoclass:: Quat
   :members: from_wxyz, from_xyzw, to_wxyz, to_xyzw
   :undoc-members:

.. autoclass:: UpAxis
   :no-members:
```

```{include} app.md
:heading-offset: 1
```

## Imported objects, recording and keyboard input

```{eval-rst}
.. autoclass:: kangengine.ObjImportView
   :no-members:

.. autoclass:: kangengine.Vec2
   :no-members:

.. currentmodule:: kangengine

.. py:class:: app.ObjImportView

   The same subset views and import metadata as :class:`kangengine.ObjImportView`.

.. autoclass:: kangengine.recording.VideoRecorder
   :no-members:

.. automethod:: kangengine.recording.VideoRecorder.write
```

## Task guides

- [OVRTX Renderer](../guide/OVRTX.md)
- [WebGPU](../guide/advanced/WEBGPU.md)
- [First Scene](../guide/getting_started/FIRST_SCENE.md)
- [First Simulation](../guide/getting_started/FIRST_SIMULATION.md)
- [Hello App](../guide/getting_started/HELLO_APP.md)
- [Render a Scene in the Browser](../guide/scene_rendering/BROWSER_SCENE.md)
- [Camera and Viewer](../guide/scene_rendering/CAMERA_VIEWER.md)
- [Debug Visualization and Text Rendering](../guide/scene_rendering/DEBUG_VISUALIZATION.md)
- [Load Assets](../guide/scene_rendering/LOAD_ASSETS.md)
- [Materials and Textures](../guide/scene_rendering/MATERIALS_TEXTURES.md)
- [Video Recording](../guide/scene_rendering/VIDEO_RECORDING.md)
- [Fixed Timestep and Rendering](../guide/simulation/FIXED_TIMESTEP.md)
- [MCP](../guide/integrations/MCP.md)
- [Scene editing, capture and recording](../guide/integrations/mcp/WORKFLOWS.md)
- [Save add-on data in an editor project](../guide/tools/EDITOR_PROJECT_DATA.md)
