# Newton Viewer

**Related API** · {py:obj}`physics.create_scene_runtime <kangengine.physics.create_scene_runtime>`

Run a saved KangEngine scene with Newton or use `NewtonViewer` to render
an existing Newton simulation.

![Newton mjcf-test](../../images/newton/mjcf_test.png)

## Install

```bash
uv pip install "kangengine[newton]"
```

This installs Newton 1.9.0, MuJoCo 4.1.0 and MuJoCo Warp 4.1.0.
The `mujoco-core[rendering]` package provides the `mujoco` Python module.

From a source checkout, use `uv pip install -e "./python[newton]"` instead.

## Compare PhysX and Newton

Run the same ball drop with PhysX or Newton's XPBD solver on CPU.

```bash
python python/examples/simulation/scene_editor_ball_drop.py
python python/examples/simulation/scene_editor_ball_drop.py --backend newton
```

Press **Enter** to drop the ball. To preview your own Z-up scene, open it
in the [Scene Editor](tools/SCENE_EDITOR.md) with `--backend newton`.

Open the viewport eye menu → **Physics Inspector** → **Contacts** to see
contact normals. Force and contact mode require a solver that reports forces.
In the Newton visualizer on CUDA, enable the collider display to inspect shape
details. The Inspector skips live velocities on CUDA.

## Run a saved scene

Use an initialized Native App and a Z-up scene in meters. This CPU example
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

- For CUDA, pass `device="cuda:0"` to `create_scene_runtime()`.
  Read poses from `runtime.state` after each `step()` because the buffers swap.
- Call `release()` before editing, saving, or replacing the scene to restore poses.
- Featherstone (default) ignores joint velocity and effort limits.
  Use `solver_factory` to switch solvers.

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

If you switch body variants, pass the flags returned by `model.select_body_variants()`
to `notify_model_changed(flags)` before the next `log_state()`. This updates
the displayed shapes and mouse picking in both `NewtonViewer` and `NewtonVisualizer`.

Both classes support the viewport eye menu for colliders, centers of mass,
body/joint axes, and contacts.
After `log_state()`, call `log_mujoco_contacts(solver, state)` to display
MuJoCo contacts and forces on demand. For Newton collision buffers, use
`log_contacts(contacts, state)` to show normals. To show forces and estimated
contact states, request `solver.ObservableKind.CONTACT_F` and pass the same
contact buffer and solver outputs to `log_contacts(contacts, state, observables=observables)`.
Use the state in which the contact points were computed.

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
