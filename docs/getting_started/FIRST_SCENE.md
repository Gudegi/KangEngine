# First Scene

**Related API** · {py:obj}`app.scene.add_mesh <kangengine.SceneContext.add_mesh>`

After [Hello App](HELLO_APP.md), save `hierarchy.py` in a writable directory.
This OpenGL desktop example renders one Y-up frame, checks the child's
position, and saves `hierarchy.png`.

```{literalinclude} ../../../../python/examples/web/gallery/hierarchy.py
:language: python
```

```bash
python hierarchy.py
```

The script closes the window after one frame. Open `hierarchy.png`.
The smaller cube should be above the orange cube. If a check fails,
confirm the second path is `/box/box2`. A sibling at `/box2` has no
parent translation to inherit.

## Parent and child transforms

```text
World
└── /box           (0, 2, 0) → (1, 2, 0)
    └── /box/box2  local (0, 1.5, 0) stays fixed
                   world (0, 3.5, 0) → (1, 3.5, 0)
```

Multiply the parent's world matrix by the child's local matrix. Here the
parent rotates about Y, so a child directly above it stays on the Y axis.
`create_cube_data()` supplies geometry. `add_mesh()` registers the prim and
returns a view. Use `box.prim` for lower-level scene operations. See the
[transform ownership diagram and measurements](../advanced/RUNTIME_ARCHITECTURE.md).

Use `set_world_translation(...)` when a value is already expressed in scene
coordinates. Otherwise, prefer local transforms so children follow their
parent naturally.

## Quaternion ordering

Insert the following snippets at the end of `setup()`, after the position checks and before `return box`.

`ke.Quat` and `set_local_quat_wxyz()` / `set_world_quat_wxyz()` inputs use WXYZ
ordering. Setters accept a four-element array or a `ke.Quat` object; getters
`get_local_quat()` / `get_world_quat()` return `ke.Quat` objects. Local means
relative to the parent; world means relative to the scene origin.

```python
# Approximately 45 degrees around Z, in wxyz order.
box2.set_local_quat_wxyz(
    quat_wxyz=np.array([0.924, 0.0, 0.0, 0.383], dtype=np.float32)
)

rotation: ke.Quat = box2.get_world_quat()
quat_wxyz = rotation.to_wxyz()
quat_xyzw = rotation.to_xyzw()
```

Physics and simulation state arrays use XYZW, for example
`get_root_quat_xyzw()` and `get_body_quat_xyzw()`. Convert at the scene boundary:

```python
box2.set_world_quat_wxyz(quat_wxyz=ke.Quat.from_xyzw(quat_xyzw))
```

For array conversion, use `ke.utils.quat_xyzw_to_wxyz()` and
`ke.utils.quat_wxyz_to_xyzw()` (NumPy), or the same functions in
`kangengine.utils.batched_rotations` (Torch, preserving device and dtype).

## Inspect transform axes

For a lightweight render overlay that does not create a scene prim:

```python
self.debug.overlay.axes(
    "/debug/world_axes",
    origin=np.array([0.0, 1.0, 0.0]),
    rotation=np.eye(3),
    length=1.0,
)
```

To create axes that appear in the SceneGraph, use the scene-backed helper:

```python
self.debug.geometry.add_axes(
    "/debug/box2_axes",
    box2.get_world_translation(),
    box2.get_world_quat(),
    length=0.8,
    radius=0.01,
)
```

`debug.overlay` draws directly through the graphics debug renderer and does not
create scene prims. `debug.geometry` creates mesh-based renderables that
appear in the SceneGraph and returns a `DebugPrimitiveView`.

## Run the complete scene

`render_prim_scene.py` adds a blue sphere, rotates the child and draws both
sets of axes. Run it from the repository root.

```{raw} html
<div data-ke-example></div>
```

```bash
python python/examples/render_prim_scene.py
```

<details>
<summary>Complete source: <code>render_prim_scene.py</code></summary>

```{literalinclude} ../../../../python/examples/render_prim_scene.py
:language: python
:linenos:
```

</details>

![Parent and child prims with transform axes](../images/getting_started/first_scene.png)

Next: [First Simulation](FIRST_SIMULATION.md) or
[Scene and Rendering](../scene_rendering/INDEX.md).
