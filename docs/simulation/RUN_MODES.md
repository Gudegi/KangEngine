# Simulation Run Modes

**Related API** · {py:obj}`sim.SimulationRunConfig <kangengine.sim.SimulationRunConfig>`

- **KangEngine App:** `app.start()` or `app.update_and_draw()` uses
  `FixedStepClock` to schedule `fixed_update()` callbacks from elapsed wall time.
- **KELab:** `env.step()` advances the simulation explicitly.
  `SimulationRunConfig` selects rendering and wall-clock waiting behavior.

External loops can display results with `process_events()` and `draw_frame()`.
For update rates, see [Fixed Timestep and Rendering](FIXED_TIMESTEP.md).

## Shared execution policies

The external loop must apply `SimulationRunConfig`. Creating the config
alone neither steps physics nor opens a viewer.

`mode` accepts these strings or the corresponding `ke.SimulationRunMode` values:

| Enum member | String value | Intended rendering | Wall-clock wait | Primary use |
| --- | --- | --- | --- | --- |
| `HEADLESS_FAST` | `"headless_fast"` | Disabled | No | RL training and benchmarks |
| `OFFSCREEN_FAST` | `"offscreen_fast"` | Offscreen, on request | No | Image capture, evaluation, and datasets |
| `PACED` | `"paced"` | Human window | Yes | Policy playback at real-time pace |

KELab creates a viewer according to the policy. In a manual App loop,
initialize rendering yourself (`headless=True` for offscreen). Changing
policy leaves the renderer intact. Even in `HEADLESS_FAST`, an explicit
`draw_frame()` still draws.

`SimulationPacer` waits only in `PACED` mode when ahead of wall time.
Slow steps slow playback. The pacer adds no catch-up steps.

The App's `FixedStepClock` can run multiple updates per frame to catch up,
subject to `max_catch_up_steps` and `max_frame_delta`.
See [Fixed Timestep and Rendering](FIXED_TIMESTEP.md).

## KangEngine App

### App-scheduled updates

Put physics in `fixed_update()`. `App.start()` repeats `update_and_draw()`,
running zero or more fixed updates per frame.

`FixedStepClock` handles scheduling regardless of `SimulationRunConfig`.
Keep `SimulationPacer` out of `fixed_update()`.

### Manually driven frames

| Method | Behavior |
| --- | --- |
| `update_and_draw()` | Process events, call `pre_update()`, run due `fixed_update()` calls, then draw and present. `start()` repeats this operation. |
| `process_events()` | Poll window events and handle camera input and simulation hotkeys. No update or render callbacks. |
| `draw_frame()` | Call `pre_render()`, `render()`, and `post_render()`, render the scene/UI, capture screenshots/video, and present. No event polling or fixed-step scheduling. |

For external stepping, sync visuals, call `process_events()`, then
`draw_frame()`. Keep calling both while paused so the viewer responds.
With simulation hotkeys enabled, `consume_simulation_step()` consumes
each paused step request once. It requires no fixed rate and leaves
the physics step to you.

Manual loops call `setup()` themselves if their App subclass needs it. Render
callbacks may change state if user code explicitly does so. Do not call frame
execution methods recursively from these callbacks or from `fixed_update()`.

Input timing is independent of drawing; draw-only calls do not reset the App
update clock. Use one scheduling owner consistently to avoid wall-time catch-up
when returning to App-driven updates.

### Paced playback without KELab

Assume `app` is an initialized windowed `ke.App`, `world` is a
`ke.sim.KangSimWorld` with `sim_dt=1.0 / 120.0`, and `visual` is its populated
`ke.visual.sim.SimWorldVisualizer`. This loop advances two physics steps per
frame and targets 60 frames per second:

```python
run_config: ke.SimulationRunConfig = ke.SimulationRunConfig(mode="paced")
pacer: ke.SimulationPacer = ke.SimulationPacer(run_config=run_config)
step_dt = 2 * world.sim_dt

while not app.should_close():
    app.process_events()
    if app.should_close():
        break
    world.step(substeps=2)
    visual.sync()
    app.draw_frame()
    pacer.wait(step_dt=step_dt)
```

Call `pacer.wait()` after stepping and drawing so the steady-state wait accounts
for both costs. This loop owns simulation updates and does not call
`update_and_draw()` or `fixed_update()`.

### App recording policy

`app.configure_run()` currently selects how App video recording handles frames:

| Mode | Recording behavior |
| --- | --- |
| `PACED` | Select or repeat frames to match elapsed wall time |
| `OFFSCREEN_FAST` | Record one video frame per rendered frame |
| `HEADLESS_FAST` | Raise `RuntimeError` when recording is started |

It does not change renderer initialization, schedule simulation updates, or
wait between frames. Without an explicit policy, App uses `PACED` for a visible
window and `OFFSCREEN_FAST` for `headless=True`. The windowed example above
therefore needs no `configure_run()` call. Use
`app.configure_run(config=run_config)` to override the recording policy. See
[Video Recording](../scene_rendering/VIDEO_RECORDING.md) for FPS and capture
settings.

## KELab

KELab owns simulation stepping through `env.step()` and applies the selected
run policy to its viewer. Its viewer calls `SimulationPacer` for paced playback;
do not add another pacer around `env.step()`.

### Defaults and environment stepping

`DirectRLEnv` chooses a mode from Gym's `render_mode` when no explicit
`run_config` is supplied:

```text
render_mode=None          -> HEADLESS_FAST
render_mode="human"       -> PACED
render_mode="rgb_array"   -> OFFSCREEN_FAST
```

Each mode has one rendering configuration. `HEADLESS_FAST` requires
`render_mode=None`, `OFFSCREEN_FAST` requires `render_mode="rgb_array"`, and
`PACED` requires `render_mode="human"`. Human rendering is performed
automatically after each reset and environment step. RGB array rendering
occurs without wall-clock waiting when the caller invokes `env.render()`.

PACED renders per environment step, not per physics substep:

```text
environment step
├─ apply action
├─ physics step x decimation
├─ observations, rewards, termination, and reset
├─ render latest state
└─ wait until step_dt has elapsed
```

### Timing settings and derived values

App-driven loops configure `SimulationTimingConfig.physics_hz` and
`fixed_update_hz` directly; `physics_dt`, `fixed_dt`, and their ratio
`decimation` are derived properties. See
[Fixed Timestep and Rendering](FIXED_TIMESTEP.md) for configuration examples.

KELab starts from environment configuration fields instead:

| Value | Defined by | Meaning |
| --- | --- | --- |
| `sim.dt` | `DirectRLEnvCfg.sim.dt` | Seconds per physics step |
| `decimation` | `DirectRLEnvCfg.decimation` | Integer physics steps per environment step |
| `physics_hz` | Derived as `1 / sim.dt` | Physics rate in the environment's timing config |
| `step_dt` | Derived as `sim.dt * decimation` | Seconds per environment step; exposed as `env.step_dt` |
| `step_hz`, `control_hz` | Derived as `1 / step_dt` | Environment/control rate; exposed on `env` |

KELab builds its `SimulationTimingConfig` from these fields, with
`fixed_update_hz = 1 / step_dt`. For example, `sim.dt = 1 / 120` and
`decimation = 2` give a 60 Hz environment step and paced playback target.

## Migration from `render_frame_once()`

`render_frame_once()` has been removed. Replace it with `update_and_draw()` to
retain App scheduling, or with `process_events()` and `draw_frame()` for external
stepping. Event polling now precedes input processing in `update_and_draw()`.
User callback names are unchanged.
