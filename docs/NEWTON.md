# Newton Viewer

Run a saved KangEngine scene with Newton or use `NewtonViewer` to render
an existing Newton simulation.

![Newton mjcf-test](../../images/newton/mjcf_test.png)

## Install

```bash
uv pip install "kangengine[newton]"
```

From a source checkout, use `uv pip install -e "./python[newton]"` instead.

## Compare PhysX and Newton

Run the same ball drop on CPU with PhysX or Newton's XPBD solver.

```bash
python python/examples/simulation/scene_runtime.py --backend physx
python python/examples/simulation/scene_runtime.py --backend newton
```

The scene starts paused. **Enter** plays or pauses, **Space** pauses or steps
(1/240 s), and **R** resets and pauses. **File → Open** loads another Z-up
physics scene with the same backend.

Open the viewport eye menu → **Physics Inspector** → **Contacts** to see
contact normals. Force and contact mode require a solver that reports forces.
In the Newton visualizer on CUDA, enable the collider display to inspect shape
details. The Inspector skips live velocities on CUDA.

## Run a saved scene

Use an initialized Native App and a Z-up scene in meters. This example
loads [`robot.kscene`](simulation/ARTICULATION_BUILDER.md#save-a-robot-in-a-scene)
and displays the pose after four steps.

```python
import kangengine as ke

app.load_scene(path="robot.kscene")
root: ke.scene.Prim = app.scene.get_root_prim()
robot: ke.scene.Prim = app.scene.get_prim_at_path(path="/Robot")
runtime = ke.physics.create_scene_runtime(root=root, backend="newton", dt=1 / 240)
try:
    for _ in range(4):
        runtime.step()
    runtime.sync_after_simulation()
    app.update_and_draw()
    print(runtime.get_state(prim=robot)["dof_positions"])
finally:
    runtime.release()
```

- Call `sync_after_simulation()` once per displayed frame. Call `release()`
  before editing, saving, or replacing the scene to restore the original poses.
- The default Newton solver, Featherstone, ignores joint velocity and effort
  limits. Pass `solver_factory` to choose another solver.
- With XPBD on CPU, read joint positions and velocities with `get_state()`.
  If you use raw Newton buffers, read `runtime.state` again after each step.

## Basic example

```python
import newton

from kangengine.adapters.newton import NewtonViewer

builder = newton.ModelBuilder()
body = builder.add_body()
builder.add_shape_box(body, hx=0.5, hy=0.5, hz=0.5)

model = builder.finalize(device="cpu")  # or "cuda:0"
state = model.state()

viewer: NewtonViewer = NewtonViewer()
viewer.set_model(model=model)
try:
    while viewer.is_running():
        # Step Newton and update state here.
        viewer.begin_frame(0.0)
        viewer.log_state(state=state)
        viewer.end_frame()
finally:
    viewer.close()
```

## Use an existing App

Use `NewtonVisualizer` with an initialized App. Your application controls
simulation, drawing, and App cleanup.

```python
from kangengine.adapters.newton import NewtonVisualizer

visualizer: NewtonVisualizer = NewtonVisualizer(app)
visualizer.set_model(model=model)
try:
    # Repeat with the current state after each simulation step.
    visualizer.log_state(state=state)
    app.process_events()
    app.draw_frame()
finally:
    visualizer.release()  # The App remains open.
```

Keep the model and state alive until drawing finishes. On CUDA, log the state on
the solver's Warp stream. Use one visualizer per App.

Both classes support the viewport eye menu for colliders, centers of mass,
body/joint axes, and contacts.
After `log_state()`, call `log_contacts(contacts, state)` or
`log_mujoco_contacts(solver, state)` to display contacts. Forces and estimated
contact states require solver-provided forces; otherwise only normals are shown.

## Examples

Run from the repository root:

```bash
python python/examples/adapters/newton/newton_basic_shapes.py --device cpu
python python/examples/adapters/newton/newton_mjcf_articulation.py --device cpu
python python/examples/adapters/newton/newton_franka_ik.py --device cpu
```

Use `--device cpu` or `--device cuda` to select the simulation device.

<details>
<summary>Complete source: <code>newton_basic_shapes.py</code></summary>

```{literalinclude} ../../../python/examples/adapters/newton/newton_basic_shapes.py
:language: python
:linenos:
```

</details>

The basic-shapes example shows spheres, capsules, boxes, cylinders, cones, and
meshes. Shift + left drag applies a force.

![Newton rigid-body shapes](../../images/newton/basic_shapes.png)
