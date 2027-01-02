# Video Recording

**Related API** · {py:obj}`recording.VideoRecorder.write <kangengine.recording.VideoRecorder.write>`

Record the `App` framebuffer to MP4 with these defaults.

- Folder — `tmp/recordings`
- Codec — `libx264` via `imageio-ffmpeg`
- Size limit — `1920x1080`, no upscaling

KangEngine installs `imageio` and `imageio-ffmpeg` as dependencies.

## Viewer shortcuts

- `T` saves a PNG with a frame index and timestamp under `./tmp`.
- `Shift+T` starts or stops recording. The red `REC` indicator appears only in the viewer.

## Configure recording

```python
import kangengine as ke


app: ke.App = ke.App()
app.set_video_recording_dir("captures")
app.set_video_recording_fps(60)
app.set_video_recording_resolution(1920, 1080)
```

With a `1920x1080` cap, larger frames scale down proportionally before
capture. Each output dimension rounds down to an even number, including
on smaller frames. The framebuffer stays unchanged.

| Framebuffer | Video |
| --- | --- |
| `1280x720` | `1280x720` |
| `1281x721` | `1280x720` |
| `1920x1080` | `1920x1080` |
| `2560x1600` | `1728x1080` |

Pass `None` to record at the native framebuffer resolution:

```python
app.set_video_recording_resolution(None)
```

`None` also disables even-dimension adjustment. Use an even-sized framebuffer
with the default codec; odd dimensions may cause an encoding error.

App recording uses the first available FPS setting.

1. `app.start_video_recording(..., fps=...)` for this recording.
2. The value set by `app.set_video_recording_fps(...)`.
3. `SimulationTimingConfig.fixed_update_hz`, for offscreen recording with a
   timing configuration.
4. **60 FPS** otherwise.

Video FPS controls playback independently of `render_hz` and `physics_hz`.

## Programmatic recording

```python
app.start_video_recording("captures/run.mp4")

# Render frames normally.

path = app.stop_video_recording()
```

`stop_video_recording()` finalizes the encoder and returns the output path.
Closing the App also finalizes recording. Starting a second recording while
one is active raises `RuntimeError`.

An explicit output path is used as given, relative to the working directory
unless absolute. It is not appended to the configured recording directory.
Omitting the path creates a timestamped filename in that directory. Parent
directories are created automatically; an existing video at the chosen path is
overwritten. The recording directory does not affect screenshots.

Interactive recording follows wall-clock time. Frames are selected or repeated
as needed so that the video duration matches the elapsed recording time,
independently of the viewer render rate.

## Offscreen recording

`app.initialize(..., headless=True)` creates a renderer without a visible window.
Native WebGPU can record without a display on a compatible adapter. OpenGL
still requires a desktop session for its hidden window.
`SimulationRunConfig(mode="headless_fast")` is a separate run policy: applying
it with `app.configure_run()` makes video recording start raise `RuntimeError`;
it does not remove the renderer or block explicit drawing. See
[Run modes](../simulation/RUN_MODES.md).

### Record 600 rendered frames

Render and capture 600 frames:

```python
app: ke.App = ke.App()
app.initialize(1280, 720, hide_ui=True, headless=True)
app.configure_timing(
    ke.SimulationTimingConfig(
        render_hz=0,
        physics_hz=120,
        fixed_update_hz=60,
    )
)
app.start_video_recording("captures/offscreen.mp4")

for _ in range(600):
    app.update_and_draw()

app.stop_video_recording()
```

`render_hz=0` disables App render-rate limiting; it is unrelated to resolution.
This manual loop does not use the rate limiting provided by `app.start()`.

Each rendered frame produces one video frame.
**Duration = frame count / video FPS**, so 600 frames at 60 FPS last
10 seconds. Physics follows wall time. The simulation step count and
simulated duration can differ.

### Record 600 simulation steps

For 600 explicit steps, create a `ke.sim.KangSimWorld` named `world` with
`sim_dt=1.0 / 120.0`. [Register bodies](../simulation/RIGID_BODIES.md)
and attach a [`ke.visual.sim.SimWorldVisualizer`](../simulation/VISUALIZATION.md)
named `visual` to the headless App. Only `world.sim_dt` sets the step duration.

```python
app.set_video_recording_fps(120)
app.start_video_recording("captures/simulation_steps.mp4")

for _ in range(600):
    world.step(substeps=1)
    visual.sync()
    app.process_events()
    app.draw_frame()

app.stop_video_recording()
```

This records 600 physics steps and 600 frames: 5 seconds of simulation and
5 seconds of video, regardless of how long rendering takes. `process_events()`
handles window events and input. `draw_frame()` renders and records without
running App update callbacks.

## Record RGB frames directly

### Capture without waiting for the GPU

Native WebGPU supports asynchronous scene capture with post-processing (including tone mapping and gamma correction), excluding UI.
Check `renderer.capabilities["async_image_readback"]`;
unsupported backends raise `RuntimeError`.

```python
renderer: ke.render.Renderer = app.get_renderer()

app.draw_frame()
request_id = renderer.request_image(flip_y=True)

# In subsequent iterations of the application's loop:
capture = renderer.poll_image()
if capture is not None:
    completed_id, rgb_frame = capture
    # Encode or display rgb_frame.
```

`request_image()` returns an ID, or `None` when all three slots are occupied.
`poll_image()` returns results in request order, or `None` if not ready. Neither
waits for GPU completion. Keep polling while drawing is paused; it does not
advance simulation or render frames.

Call both methods on the App's creating thread. Results are owned `uint8` RGB
arrays shaped `[height, width, 3]`, with top-down rows when `flip_y=True`.
They retain their captured size and remain valid after resize or App closure;
closing cancels pending requests. Encoding can run on another thread.

For windowless Native WebGPU (`headless=True, hide_ui=True`), call
`app.resize_headless(width=640, height=480)` between frames to update size and
camera aspect.

For previews, skip captures when full and bound the encoding queue. To record
every simulation step, use the synchronous recording path above.

### Preview in a browser

Web viewing requires a WebGPU-enabled Linux server build. Install the browser
preview dependencies in the same Python environment:

```bash
uv pip install websockets pillow
python python/examples/view_fbx_character2.py --renderer native --viewer web
```

Open `http://<server>:8080` to use the existing panels. One browser controls the
app at a time.

Keyboard control is off by default. Enable `Keyboard control` in
the web header, then click the remote view. Leaving the view's focus releases
held keys. IME, clipboard sharing, and local file dialogs are unsupported.

Use `--port` to select another port. The default `--viewer local` keeps the desktop
window. Web viewing requires Native WebGPU; OVRTX is not supported. NewtonViewer
also accepts `viewer="web"`.
Rendering and updates wait while no client is connected.

- **App loop** — Call `initialize(viewer="web")` and `start()` to reuse setup, update, and panel callbacks. Set `web_host` and `web_port` to change the address.
- **External loop** — Call `process_events()`, then `draw_frame()`. The first event pump starts the server.

Call `close()` in `finally` to stop the server and release graphics resources.

### Encode RGB arrays

`VideoRecorder` can also encode `uint8` RGB arrays shaped
`[height, width, 3]` without an `App`. Its constructor's `fps` sets playback FPS
and defaults to **30 FPS**, independently of App settings:

```python
recorder: ke.recording.VideoRecorder = ke.recording.VideoRecorder(
    output_path="output.mp4",
    fps=60,
)

with recorder:
    recorder.write(frame=rgb_frame)
```

Pass an FFmpeg encoder name as `codec` to `VideoRecorder` (default: `libx264`).
Available encoders depend on the FFmpeg binary used by `imageio-ffmpeg`.
For MP4, the optional `quality` argument sets the imageio encoding quality
from 0 to 10. Leave it unset to use the encoder default.
`VideoRecorder` passes input dimensions to the encoder unchanged; the App's
resolution cap and even-dimension adjustment do not apply. Use even widths and
heights with the default codec; odd dimensions may cause an encoding error.
All frames in one recording must have the same resolution.
