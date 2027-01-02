# API Reference

Examples use `import kangengine as ke`. Use the documented `ke.*` paths
for both native types and Python helpers.

Underscored modules are internal and may change without notice.

<span class="api-origin api-origin-native">[native]</span> marks compiled
pybind11 APIs. <span class="api-origin api-origin-python">[python]</span>
marks Python helpers. Only public base classes are shown.

Find app helpers under `ke` and specialized APIs under `ke.scene`,
`ke.physics`, `ke.material`, and other domain modules. For motion playback
and editing, use [ke.motion_module](motion.md). To write a BVH file, use
[ke.exports](exports.md).

```{toctree}
:caption: Namespaces
:maxdepth: 1
:hidden:

python
scene
geometry
asset
material
rendering
physics
simulation
terrain
visual
animation
motion
exports
tasks
utils
```

```{toctree}
:caption: Topics
:maxdepth: 1
:hidden:

app_controls
adapters
motion_data
native_physics
coordinates
```

## Application

```{eval-rst}
.. currentmodule:: kangengine

.. autosummary::
    :nosignatures:

    App
    DebugGeometry
    DebugOverlay
    WorldText
    ScreenText
```

## Rendering And Materials

### Rendering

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
    SceneHookPipelineDesc
```

### Materials

```{eval-rst}
.. currentmodule:: kangengine.material

.. autosummary::
    :nosignatures:

    Material
    ColorMaterial
    PhongMaterial
    PBRMaterial
```

## Scene And Assets

### Scene

```{eval-rst}
.. currentmodule:: kangengine.scene

.. autosummary::
    :nosignatures:

    Prim
    MeshData
    SkinnedMeshData
    SceneBackend
```

### Background tasks

Use [ke.tasks](tasks.rst) to schedule native CPU work, track progress and
cancel requests in a viewer or headless script.

### Assets

```{eval-rst}
.. currentmodule:: kangengine.asset

.. autosummary::
    :nosignatures:

    MJCFLoader
    BVHLoader
    FBXLoader
    USDLoader
```

## Animation And Visuals

### Animation

```{eval-rst}
.. currentmodule:: kangengine.animation

.. autosummary::
    :nosignatures:

    SkeletonTree
    SkeletonMotion
    SkeletonState
```

### Visual Bridges

```{eval-rst}
.. currentmodule:: kangengine.visual

.. autosummary::
    :nosignatures:

    ArticulationVisual
    ArticulatedSurface
    SkeletalVisual
```

### Deformable Surfaces

```{eval-rst}
.. currentmodule:: kangengine.visual

.. autosummary::
    :nosignatures:

    SkinnedSurfaceAsset
    SkinnedSurface
    ArticulatedSurfaceAsset
    DeformableSurface
```

### Exports

```{eval-rst}
.. currentmodule:: kangengine.exports

.. autosummary::
    :nosignatures:

    save_motion_bvh
```

## Physics And Simulation

### Physics

```{eval-rst}
.. currentmodule:: kangengine.physics

.. autosummary::
    :nosignatures:

    PhysicsWorld
    Articulation
    PhysicsBridge
    PhysicsGpuSystem
```

### Simulation

```{eval-rst}
.. currentmodule:: kangengine.sim

.. autosummary::
    :nosignatures:

    KangSimWorld
```

### Simulation Visualization

```{eval-rst}
.. currentmodule:: kangengine.visual.sim

.. autosummary::
    :nosignatures:

    SimWorldVisualizer
```

## Motion And Utilities

### Motion

```{eval-rst}
.. currentmodule:: kangengine.motion_module

.. autosummary::
    :nosignatures:

    MotionEditor
    MotionPlayer
    MotionModule
```

### Joint Mapping

```{eval-rst}
.. currentmodule:: kangengine.utils

.. autosummary::
    :nosignatures:

    JointMapper
```
