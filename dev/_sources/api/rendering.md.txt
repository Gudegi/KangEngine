# ke.render

Graphics resources, renderer controls, and custom pipeline APIs.

## API overview

```{eval-rst}
.. currentmodule:: kangengine.render

.. autosummary::
   :nosignatures:

   Renderer
   GraphicsDevice
   Texture
   Buffer
   GraphicsPipeline
   ShaderDesc
   ShaderStage
   SceneHookPipelineDesc
   SamplerDesc
   ExternalBufferDesc
   export_scene
   export_scene_clip
```

```{eval-rst}
.. currentmodule:: kangengine.render

.. autofunction:: export_scene

.. autofunction:: export_scene_clip

.. autoclass:: GraphicsDevice

.. autoclass:: Texture

.. autoclass:: Buffer

.. autoclass:: GraphicsPipeline

.. autoclass:: Renderer

.. autoclass:: ShaderDesc

.. autoclass:: ShaderStage

.. autoclass:: SceneHookPipelineDesc

.. autoclass:: SamplerDesc
   :special-members: __init__

.. autoclass:: ExternalBufferDesc
   :special-members: __init__

.. autoclass:: TextureRole

.. autoclass:: AlphaMode

.. autoclass:: BufferUsage

.. autoclass:: ShaderType

.. autoclass:: RenderHookPhase

.. autoclass:: TextAlignment

.. autoclass:: TextDepthMode

.. autoclass:: ScreenAnchor

.. currentmodule:: kangengine

.. autoclass:: Color

.. autoclass:: ColorLibrary
```

## Renderer choices and vertex layout

```{eval-rst}
.. autoclass:: kangengine.render.BackendType
   :no-members:

.. autoclass:: kangengine.render.RenderViewMode
   :no-members:

.. autoclass:: kangengine.render.SceneRenderer
   :no-members:

.. autoclass:: kangengine.render.ToneMapMode
   :no-members:

.. autoclass:: kangengine.render.VertexAttributeDesc
   :no-members:

.. autoclass:: kangengine.render.VertexBufferLayout
   :no-members:

.. autoclass:: kangengine.render.VertexFormat
   :no-members:
```

## Task guides

- [Custom Graphics Pipelines](../guide/advanced/CUSTOM_GRAPHICS_PIPELINES.md)

## Render passes, formats and timing

```{eval-rst}
.. autoclass:: kangengine.render.CompareFunction
   :no-members:

.. autoclass:: kangengine.render.CullMode
   :no-members:

.. autoclass:: kangengine.render.ExternalBufferFormat
   :no-members:

.. autoclass:: kangengine.render.ExternalSyncPolicy
   :no-members:

.. autoclass:: kangengine.render.FrameProfile
   :no-members:

.. autoclass:: kangengine.render.IndexFormat
   :no-members:

.. autoclass:: kangengine.render.PrimitiveTopology
   :no-members:

.. autoclass:: kangengine.render.ProfileSample
   :no-members:

.. autoclass:: kangengine.render.ProfileSampleStatus
   :no-members:

.. autoclass:: kangengine.render.ProfileSummary
   :no-members:

.. autoclass:: kangengine.render.ProfileTimingDomain
   :no-members:

.. autoclass:: kangengine.render.ProfilerCapabilities
   :no-members:

.. autoclass:: kangengine.render.RenderCounters
   :no-members:

.. autoclass:: kangengine.render.RenderHookContext
   :no-members:

.. autoclass:: kangengine.render.RenderPassEncoder
   :no-members:

.. autoclass:: kangengine.render.SceneHookBlendMode
   :no-members:

.. autoclass:: kangengine.render.ScopeProfileSummary
   :no-members:

.. autoclass:: kangengine.render.TextureFilter
   :no-members:

.. autoclass:: kangengine.render.TextureSource
   :no-members:

.. autoclass:: kangengine.render.TextureWrap
   :no-members:

.. autoclass:: kangengine.render.TransformSource
   :no-members:

.. autoclass:: kangengine.render.VertexStepMode
   :no-members:

.. automethod:: kangengine.render.RenderHookContext.bind_scene_globals

.. automethod:: kangengine.render.RenderPassEncoder.draw

.. automethod:: kangengine.render.RenderPassEncoder.draw_indexed

.. automethod:: kangengine.render.RenderPassEncoder.set_index_buffer

.. automethod:: kangengine.render.RenderPassEncoder.set_pipeline

.. automethod:: kangengine.render.RenderPassEncoder.set_vertex_buffer

.. automethod:: kangengine.render.RenderPassEncoder.set_viewport

.. automethod:: kangengine.render.SceneRenderer.close

.. automethod:: kangengine.render.SceneRenderer.render
```
