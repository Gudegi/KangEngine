# Hello App

**Related API** · {py:obj}`app.scene.add_mesh <kangengine.SceneContext.add_mesh>`

[Install KangEngine](INSTALLATION.md), then save this script as `hello_app.py`.
In this Y-up scene, the center of the one-meter cube sits at Y = 0.5 m.

```python
import kangengine as ke


class HelloApp(ke.App):
    def setup(self):
        self.standard_materials = self.create_standard_materials()
        self.scene.add_ground(path="/ground", scale=10.0)
        box: ke.RenderablePrimView = self.scene.add_mesh(
            path="/box",
            mesh_data=ke.geometry.create_cube_data(scale=1.0),
            material=self.standard_materials.common,
            color=ke.Vec4(0.8, 0.3, 0.02, 1.0),
        )
        box.set_local_translation(translation=ke.Vec3(0.0, 0.5, 0.0))
        self.set_camera_view(position=[3.0, 2.5, 4.0], target=[0.0, 0.5, 0.0])


app = HelloApp()
app.initialize(width=1280, height=720, hide_ui=False, up_axis=ke.UpAxis.Y)
app.start()
```

```bash
python hello_app.py
```

Look for an orange cube touching the ground. Close the window to exit.
If the scene stays empty, check the [camera and object](../troubleshooting/BLANK_VIEWPORT.md).

## Lifecycle callbacks

Override only the callbacks your `ke.App` subclass needs.

| Callback | When it runs and what to put there |
| --- | --- |
| `setup()` | Once before the main loop; create scene objects and resources. |
| `pre_update()` | Once per frame, before fixed updates; handle input and per-frame state. |
| `fixed_update(fixed_dt)` | Zero or more times per frame; advance control and physics by the supplied duration in seconds. |
| `pre_render()` | Before scene rendering; synchronize visuals with the latest state. |
| `render()` | Each frame; add ImGui UI and custom per-frame drawing. |
| `post_render()` | After rendering; perform end-of-frame work. |
| `cleanup()` | When `start()` exits, including on exceptions; release resources owned by your application. |

For physics timing, see [Fixed Timestep and Rendering](../simulation/FIXED_TIMESTEP.md).

Next: [First Scene](FIRST_SCENE.md) or [First Simulation](FIRST_SIMULATION.md).
