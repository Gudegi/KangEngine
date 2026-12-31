# ke.scene

Scene graph, prim hierarchy, components, resource mirrors, and debug drawing.

## API overview

```{eval-rst}
.. currentmodule:: kangengine.scene

.. autosummary::
   :nosignatures:

   Prim
   Camera
   DirectionalLight
   PointLight
   SpotLight
   SceneBackend
   SceneResourceManager
   MeshData
   SkinnedMeshData
   DebugDraw
```

```{eval-rst}
.. currentmodule:: kangengine.scene

.. autoclass:: Token

.. autoclass:: Prim

.. autoclass:: Camera

.. autoclass:: DirectionalLight

.. autoclass:: PointLight

.. autoclass:: SpotLight

.. autoclass:: TransformComponent

.. autoclass:: MeshComponent

.. autoclass:: RenderComponent

.. autoclass:: MaterialBindingComponent

.. autoclass:: ArticulationComponent

.. autoclass:: ArticulationBindingComponent

.. autoclass:: CollisionShapeComponent

.. autoclass:: ResourceComponent

.. autoclass:: SceneResourceManager

.. autoclass:: MeshData

.. autoclass:: SkinnedMeshData

.. autoclass:: SceneBackend
```
## Return and ownership rules

| API | Return and lifetime contract |
| --- | --- |
| `register_mesh/material/texture()` | A runtime `ResourceHandle`; it is not a persistent asset identifier. |
| `register_shader_source/pipeline()` | A handle for copied authored metadata; compiled backend objects are not stored here. |
| `mesh()` | A shared mesh payload, or `None` for an unknown handle. |
| `material()`, `texture()` | Borrowed engine objects, or `None`; the manager does not own these payloads. |
| `shader_source()`, `pipeline()` | Authored metadata retained by the manager, or `None`. |
| `resource_prim()` | A scene-owned mirror prim, valid until removal, `clear()`, or scene teardown. |
| `usage_paths()` | A Python list converted from the current usage cache. |

`clear()` removes manager records and their `/.Resources` mirror prims. Keep a
separate owned reference when a non-owned material or texture must
outlive its resource registration.


## Debug geometry

Use `app.debug.geometry` for mesh-based debug lines, arrows, and axes.
These instanced debug meshes are registered in the scene and return
`DebugPrimitiveView` instances.

`ke.scene.DebugDraw` is the low-level native implementation used by that
facade:

```{eval-rst}
.. currentmodule:: kangengine.scene

.. autoclass:: DebugDraw
```

## Resource Prim lifecycle

`SceneResourceManager` is the source of truth for scene-local shared resources.
Registering a mesh/material/texture or authored shader-source/pipeline assigns
a runtime `ResourceHandle` and creates a metadata-only mirror prim under
`/.Resources/...`.

Registering the same mesh object again reuses its handle, name, and URI.
App scene registration also registers meshes supplied through `scene.add_renderable()`.

Resource prims are not renderable world objects:

- they are created, updated, and removed by `SceneResourceManager`;
- they carry `ResourceComponent` metadata: type, handle, display name, and URI;
- they do not own a `TransformComponent`;
- they do not own mesh/GPU payloads;
- they are not manipulation targets;
- renderable prims draw through their own `MeshComponent.mesh_data` cache and
  keep `MeshComponent.resource_handle` only as resource identity.

`ResourceHandle` is a runtime identifier. Use URI/path metadata for persistent
asset identity when saving or rebuilding a scene.

Resource usage counts are editor diagnostics. `SceneResourceManager` exposes
`usage_count(handle)` / `is_used(handle)` to report current scene bindings, and
keeps the result in a lazy cache. Normal engine paths invalidate the cache when
resources or renderable bindings change; direct material/component mutation can
call `invalidate_usage_cache()` explicitly.

## Articulation collision metadata

Articulation scene prims use components for metadata rather than a dedicated
`PrimType::Articulation`.

- `ArticulationComponent` belongs on the articulation root prim and stores
  source/root/mesh-asset metadata.
- `ArticulationBindingComponent` records whether a generated prim is a body
  frame, visual geom, or collision geom and which body it belongs to.
- `CollisionShapeComponent` is attached only to optional collision debug prims
  created by `PhysicsBridge.add_collision_visuals(...)`.

`CollisionShapeComponent` mirrors reference collision data for inspection. It
does not own PhysX shapes/materials. When collision debug prims are not created,
physics collision still runs normally but there is no scene component to inspect.

## Scene types and build features

```{eval-rst}
.. autoclass:: kangengine.scene.DomeLight
   :no-members:

.. autoclass:: kangengine.scene.LightType
   :no-members:

.. autoclass:: kangengine.scene.PrimType
   :no-members:

.. autoclass:: kangengine.scene.RectLight
   :no-members:

.. autofunction:: kangengine.scene.has_usd_support
```

## Task guides

- [Scene Lighting](../guide/scene_rendering/LIGHTING.md)

## Scene components and resources

```{eval-rst}
.. autoclass:: kangengine.scene.ArticulationPrimRole
   :no-members:

.. autoclass:: kangengine.scene.BackendType
   :no-members:

.. autoclass:: kangengine.scene.CameraComponent
   :no-members:

.. autoclass:: kangengine.scene.CameraProjectionType
   :no-members:

.. autoclass:: kangengine.scene.CollisionShapeType
   :no-members:

.. py:data:: InvalidResourceHandle

   Sentinel for a scene resource that has no valid registration.

.. autoclass:: kangengine.scene.LightComponent
   :no-members:

.. autoclass:: kangengine.scene.LightEmission
   :no-members:

.. autoclass:: kangengine.scene.ManipulationPolicy
   :no-members:

.. autoclass:: kangengine.scene.PipelineResource
   :no-members:

.. autoclass:: kangengine.scene.PipelineType
   :no-members:

.. autoclass:: kangengine.scene.ResourceType
   :no-members:

.. autoclass:: kangengine.scene.RigidBodyComponent
   :no-members:

.. autoclass:: kangengine.scene.SceneRenderSystem
   :no-members:

.. autoclass:: kangengine.scene.ShaderLanguage
   :no-members:

.. autoclass:: kangengine.scene.ShaderSourceResource
   :no-members:

.. autofunction:: kangengine.scene.create_backend

.. autofunction:: kangengine.scene.load_mesh_from_usd

.. automethod:: kangengine.scene.CameraComponent.far_plane

.. automethod:: kangengine.scene.CameraComponent.forward

.. automethod:: kangengine.scene.CameraComponent.near_plane

.. automethod:: kangengine.scene.CameraComponent.orthographic_size

.. automethod:: kangengine.scene.CameraComponent.position

.. automethod:: kangengine.scene.CameraComponent.projection_matrix

.. automethod:: kangengine.scene.CameraComponent.set_orthographic

.. automethod:: kangengine.scene.CameraComponent.set_perspective

.. automethod:: kangengine.scene.CameraComponent.up

.. automethod:: kangengine.scene.CameraComponent.vertical_fov_degrees

.. automethod:: kangengine.scene.CameraComponent.view_matrix

.. automethod:: kangengine.scene.CameraComponent.view_projection_matrix

.. automethod:: kangengine.scene.LightComponent.directional_light

.. automethod:: kangengine.scene.LightComponent.dome_light

.. automethod:: kangengine.scene.LightComponent.point_light

.. automethod:: kangengine.scene.LightComponent.rect_light

.. automethod:: kangengine.scene.LightComponent.set_directional_light

.. automethod:: kangengine.scene.LightComponent.set_dome_light

.. automethod:: kangengine.scene.LightComponent.set_point_light

.. automethod:: kangengine.scene.LightComponent.set_rect_light

.. automethod:: kangengine.scene.LightComponent.set_spot_light

.. automethod:: kangengine.scene.LightComponent.spot_light

.. automethod:: kangengine.scene.RigidBodyComponent.set_data

.. automethod:: kangengine.scene.RigidBodyComponent.set_initial_velocity

.. automethod:: kangengine.scene.SceneRenderSystem.is_registered

.. automethod:: kangengine.scene.SceneRenderSystem.set_alpha_mode

.. automethod:: kangengine.scene.SceneRenderSystem.set_batch_texture

.. automethod:: kangengine.scene.SceneRenderSystem.segmentation_id

.. automethod:: kangengine.scene.SceneRenderSystem.set_view_environments

.. automethod:: kangengine.scene.SceneRenderSystem.set_casts_shadow

.. automethod:: kangengine.scene.SceneRenderSystem.set_double_sided

.. automethod:: kangengine.scene.SceneRenderSystem.set_external_buffer

.. automethod:: kangengine.scene.SceneRenderSystem.set_instance_colors

.. automethod:: kangengine.scene.SceneRenderSystem.set_material

.. py:method:: SceneRenderSystem.set_texture(component, texture, slot=0)

   Compatibility alias for :meth:`kangengine.scene.SceneRenderSystem.set_batch_texture`. The override applies to the entire batch.

.. automethod:: kangengine.scene.SceneRenderSystem.shares_batch

.. automethod:: kangengine.scene.SceneRenderSystem.update_geometry

.. automethod:: kangengine.scene.SceneRenderSystem.update_instances

.. automethod:: kangengine.scene.SceneRenderSystem.update_skinning

```

## OpenUSD scene backend

These operations require a build with OpenUSD enabled. Check
{py:func}:`kangengine.scene.has_usd_support` before creating a USD scene.

```{eval-rst}
.. autoclass:: kangengine.scene.USDScene
   :no-members:

.. automethod:: kangengine.scene.USDScene.create_cube

.. automethod:: kangengine.scene.USDScene.create_mesh

.. automethod:: kangengine.scene.USDScene.create_new

.. automethod:: kangengine.scene.USDScene.create_sphere

.. automethod:: kangengine.scene.USDScene.create_xform

.. automethod:: kangengine.scene.USDScene.get_backend_type

.. automethod:: kangengine.scene.USDScene.list_meshes

.. automethod:: kangengine.scene.USDScene.load_mesh

.. automethod:: kangengine.scene.USDScene.load_scene

.. automethod:: kangengine.scene.USDScene.print_hierarchy

.. automethod:: kangengine.scene.USDScene.save_scene
```
