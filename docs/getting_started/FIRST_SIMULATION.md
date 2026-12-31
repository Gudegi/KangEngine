# First Simulation

**Related API** · {py:obj}`app.set_simulation_hotkeys_enabled <kangengine.App.set_simulation_hotkeys_enabled>`

Use the [wheel](INSTALLATION.md) or a CPU PhysX build on a desktop.
[Hello App](HELLO_APP.md) uses Y-up. Here the viewer and simulation use
Z-up, with gravity along −Z and height in meters.

## Drop a ball

Save `drop_ball.py`. It loads the packaged ball in `setup()`, advances
physics at each fixed update, and syncs the viewer before drawing.
Release the viewer before the world.

```python
import kangengine as ke


class DropBall(ke.App):
    def setup(self):
        self.set_simulation_hotkeys_enabled(True)
        self.add_ground(scale=20.0)
        self.set_camera_view(position=[3.0, -4.0, 2.2], target=[0.0, 0.0, 0.7])
        self.world: ke.sim.KangSimWorld = ke.sim.KangSimWorld(
            num_envs=1, sim_dt=1.0 / 120.0, add_ground=True
        )
        self.visual: ke.visual.sim.SimWorldVisualizer = ke.visual.sim.SimWorldVisualizer(
            app=self, world=self.world
        )
        path = self.package_asset_path("objects", "ball.xml")
        data: ke.asset.ArticulationDesc = self.world.load_mjcf(mjcf_path=path)
        self.ball: ke.sim.SimRigid = self.world.add_rigid(
            data=data, env_id=0, obj_id=0, pos=[0.0, 0.0, 1.8], density=600.0
        )
        self.standard_materials = self.create_standard_materials()
        self.ball_visual = self.visual.add(
            sim_handle=self.ball, mjcf_path=path, material=self.standard_materials.common,
            color=[0.95, 0.2, 0.12, 1.0],
        )

    def pre_update(self):
        if self.was_key_pressed(ke.keys.R):
            self.ball.set_root_state(
                None, [0.0, 0.0, 1.8], [0.0, 0.0, 0.0, 1.0],
                linear_velocity=[0.0, 0.0, 0.0], angular_velocity=[0.0, 0.0, 0.0],
            )
            self.world.step(substeps=0, apply_commands=False)

    def fixed_update(self, fixed_dt):
        self.world.advance(fixed_dt)

    def pre_render(self):
        self.visual.sync()

    def cleanup(self):
        if hasattr(self, "visual"):
            self.visual.release()
        if hasattr(self, "world"):
            self.world.release()


app = DropBall()
app.initialize(width=1280, height=720, hide_ui=False, up_axis=ke.UpAxis.Z)
app.start()
```

```bash
python drop_ball.py
```

Press **Enter** to play. The ball falls from 1.8 m. After it settles,
its center is about 0.12 m above the floor, the sphere radius.
Pause and press **R** to return to 1.8 m. If the picture or printed height
lags behind a reset, check [the three update steps](../simulation/STATE_AND_RESET.md).

## Run the repository example

From a matching development checkout, run the full version with an
on-screen position display and explicit timing.

```bash
python python/examples/sim_world_minimal.py --width 1280 --height 720
```

<details>
<summary>Complete source: <code>sim_world_minimal.py</code></summary>

```{literalinclude} ../../../../python/examples/sim_world_minimal.py
:language: python
:linenos:
```

</details>

**Enter** plays or pauses, **Space** pauses or advances one fixed update,
and **R** resets the ball.

![A rigid-body ball](../images/getting_started/first_simulation.png)

## Export the initial scene

With USD support enabled, export the ball and floor, then open the file
in the [Scene Editor](../tools/SCENE_EDITOR.md).

```bash
python python/examples/sim_world_minimal.py --export-usd build/sim_world_minimal.usda
python python/tools/kangengine_editor build/sim_world_minimal.usda
```

The file stores the initial physics scene without animation. Press **Enter**
to simulate the drop.

Next: [Fixed Timestep and Rendering](../simulation/FIXED_TIMESTEP.md) or
[Simulation](../simulation/INDEX.md).
