# Render a Scene in the Browser

Use a WebGPU browser to open and edit models, replay a recording, or view a
live Python scene. Each browser controls its own camera.

<!-- Scene demo -->

## Run locally

From the repository root, run the following command with the
[web build tools](https://github.com/Gudegi/KangEngine/blob/main/web/README.md#try-it) installed.

```bash
make run2_web
```

Open the URL printed in the terminal. You should see two cubes. If port
8000 is busy, use the printed port in place of 8000 in the links below.

Keep the server running for local files and recordings. Restart it with
`make run_web` to reuse the build. Run the examples below from the repository
root in another terminal. A live Python scene uses its own server on port 8080.

## Navigate the viewport

Click inside the scene to focus the canvas. Open the **KE** logo at the top
left for the application menu. The available commands depend on the scene
and whether you have control of a live App.

Use the layout selector at the top right to choose **Viewer** for a full
canvas, **Editor** for a separate viewport tab, or **Overlay** for floating
panels. Reopen panels from **KE → View** or choose **Reset Dock Layout**
to restore their positions. On narrow screens, the **Controls** panel
starts folded. Use the left panel button next to the layout selector to
show playback, simulation, or live App controls.

| Input | Action |
| --- | --- |
| Left click | Select a surface or clear selection on empty space |
| Left drag | Orbit around the target |
| Right drag | Look around from the current camera position |
| W / S and A / D | Move up / down and left / right in the camera plane |
| Wheel | Move closer to or farther from the target |
| XYZ widget in Editor | Drag to orbit or click an axis to align the view |
| Esc | Close help or clear selection and cancel the current drag |
| H / ? | Toggle the panels / open keyboard and mouse help |
| T | Download the scene image as `viewport.png` without the panels |
| Space | Toggle playback for a recording, animated model or open timeline |

## Open and edit models

Drag a model and its companion files into the standalone viewer or choose
**File → Open files**. Use **File → Open folder** when a model refers to
subfolders. For example, open `assets/characters/g1` and choose `g1_29dof.xml`.
The browser reads your files locally. Opening a model replaces the current
scene, so save any edits first.

| Format | What to include |
| --- | --- |
| OBJ | Include the MTL file and diffuse images to see materials. |
| STL, PLY | Open a triangle mesh. PLY vertex colors are omitted. |
| FBX | Include textures. Animated characters need skin weights and motion in the same file. |
| MJCF, URDF | Include the referenced meshes. The standard viewer shows the initial pose. Use PhysX to move the joints. |
| USD, BVH | Load these in a native App and export a scene or recording first. |

For animated FBX files, choose **Controls → FBX animation → Play**. The
longest take opens paused. Use a recording for a specific take or separate
bind and motion files. FBX import uses a scale of 0.01 and supports up to
128 bones per animated mesh.

Open up to 1,024 files totaling about 67 MB. Each image can contain up to
16,777,216 pixels with at most 8,192 pixels per side.

### Edit a scene

Start with [the cube scene](http://localhost:8000/?editor=1), open a static
model, or choose **File → New scene**. To skip the recording in the
standalone demo, append `?editor=1` to its URL.

1. Use **Add** to create a shape, group, light, or camera.
2. Select an item in **Scene Graph**. Use the eye icon to toggle its visibility.
3. Choose **Edit** in the viewport or the move icon next to the **KE** logo.
   Drag an arrow to move, a ring to rotate, or choose **Scale** to resize.
   Switch between **World** and **Local** axes with the globe or cube.
   If the App assigned a manipulation group, dragging a member moves the
   group. The Inspector still shows the selected member.
4. In **Inspector**, edit **Translation**, **Rotation**, and **Scale** in
   **Local** coordinates, then click **Apply TRS**. Switch to **World** to
   inspect the result. Choose a group under **Parent** to move items together.
   Changing the parent keeps the item in place.
5. Choose **Inspect** to hide the handles. Right-click an item in **Scene Graph**
   and choose **Delete...** to remove it and its children.

**Reset local edits** restores property values. It keeps the hierarchy and
keys and cannot recover deleted items. Material changes affect every object
sharing that material.

### Preview and capture a scene camera

In **Editor** layout, choose **Add → Camera** to place a camera at the
current view. Open **View → Camera View** and select the camera. Moving the
viewport leaves the preview in place. Use **Inspector → Apply camera** to
change the field of view or clipping planes.

Set **Aspect** and **Capture**, then click the camera button to download
`camera.png`. Custom sizes allow up to 4,096 pixels per side and 8,294,400
pixels in total.

### Animate a transform

1. Select a mesh, group, light, or camera. Open **Timeline** and click
   **Set key** at frame 0.
2. Click the ruler or enter a **Frame** number, change the transform, and
   click **Set key** again.
3. Press **Play** to see the motion. Drag the ruler to pause and scrub.
   Use the left and right arrow keys to step, or **Home** and **End** to
   jump to the first and last frames.

The timeline runs at 60 Hz. Setting a key at the same frame replaces it.
Use **Keys** to jump to a key and **Remove key** to delete it. Remove an
item's keys before changing its parent.

### Save and reopen your work

Choose **File → Save scene** to download `scene.kscene`. This editable YAML
file includes the hierarchy, meshes, materials, lights, cameras, viewport,
and timeline keys.

Drop the file into the viewer or choose **File → Open files**. If the scene
references OBJ files or images, select them together or open their folder.
Browser downloads embed the assets. The editor accepts up to 200 items,
16 levels, and about 67 MB. Use opaque, lit PBR materials with a base-color
texture or solid color.

In the desktop [Scene Editor](../tools/SCENE_EDITOR.md), use **File → Open**,
**Save**, or **Save As**. In an initialized
Native App, load between frames and look up prims again after opening.

```python
app.load_scene(path="scene.kscene")
app.save_scene(path="copy.kscene")
```

The desktop App preserves browser keys. Edit and play them in the browser.

## Run a live Python scene

With `--viewer scene`, Python updates the scene and the browser renders it.
For an App that renders on the server and streams images, use `--viewer web`.

On the Python host, build the viewer and install the `remote-viewer` extra
in a Python 3.12 environment. The App serves the viewer itself, so you can
skip `make run_web` for this example.

```bash
make build_web
python -m pip install "kangengine[remote-viewer]"
python python/examples/web/browser_dynamic_scene.py --viewer scene --host 127.0.0.1 --web-root build/web/viewer
```

If Python runs on another machine, forward port 8080 before opening the
viewer. For example, to view a Linux server from a Mac, run this on the Mac
with your SSH login and leave it running. The viewer has no authentication.

```bash
ssh -N -L 8080:127.0.0.1:8080 user@server
```

Open [the live viewer](http://localhost:8080/?stream=ws). You should see
moving cubes and a deforming mesh.

1. Choose **Controls → Take control**.
2. In the top bar, click **Step Physics** to advance one step and pause.
   Click **Play Physics** to resume or **Stop Physics** to reset and pause.
3. Toggle visibility in **Scene Graph**. The App controls the two lower cubes.
   You can hide the pair but cannot move each cube independently.
   **Inspector → State → Visible** controls the same visibility. **Active**
   and **Manipulation** show the settings chosen by the App.
4. Choose **Release control** to let another viewer take over. Up to four
   viewers can connect, with one in control at a time.

### Enable controls in your App

Live scenes default to read-only. Call `enable_scene_controls()` after
initialization and before `app.start()` to allow a viewer to take control.

```python
app.initialize(
    viewer="scene", web_host="127.0.0.1", web_port=8080, web_root="build/web/viewer"
)
app.enable_scene_controls()
```

Pass `reset=reset_simulation` to `enable_scene_controls()` to enable **Reset Physics**
and **Stop Physics**. Both call your function without arguments. **Stop Physics**
pauses first.

Use `fixed_update` for animation that should pause with the simulation. Custom
loops must honor `app.is_simulation_paused()` and `app.consume_simulation_step()`.
For CUDA data, provide a synchronized CPU copy before drawing or recording.

## Export and replay

Keep the standard viewer running. You can close the Python App
after export.

### Export a static scene

With KangEngine installed, export a textured cube.

```bash
python python/examples/web/export_browser_scene.py --output build/web/viewer/scene.kscene
```

Open [the exported scene](http://localhost:8000/?scene=scene.kscene). For
your own scene, specify an existing perspective camera when exporting.

```python
ke.render.export_scene(scene, resources, "scene.kscene", camera_path="/camera")
```

`export_scene()` writes a binary render packet with the same `.kscene`
extension. Use it for display, `app.save_scene()` for editing, and a
recording for live instance transforms or animated poses.

Use triangle meshes with normals and opaque PBR materials. Supply UVs for
RGB or RGBA base-color textures. Transparency and other texture slots are
unsupported. Each scene or recorded sample can be up to about 67 MB.

### Record motion

Recording requires the same `kangengine[remote-viewer]` installation as
the live example. This command records four seconds of animation.

```bash
python python/examples/web/export_browser_motion.py --output build/web/viewer/demo.kclip
```

Open [the recording](http://localhost:8000/?clip=demo.kclip) and choose
**Play**. Drag the slider to seek. Playback pauses when you scroll past it.

For your own recording, initialize your App with `viewer="scene", web_port=None`
and run its setup. Supply a callback that sets the pose at each sample time
in seconds, starting at zero.

```python
ke.render.export_scene_clip(
    app, "motion.kclip", frame_count=600, fps=60, update=update_at_time
)
```

Advance physics in the callback if needed. The exporter samples the scene
at 1–240 Hz and does not step the simulation automatically. The browser loads
the entire recording into memory. The maximum file size is about 537 MB.

### Share the recording

To share the example, package the viewer and recording into an empty folder.

```bash
make pack_web WEB_CLIP=build/web/viewer/demo.kclip
```

Serve the contents of `build/web/dist` over HTTPS or localhost, including
the bundled licenses. The recording opens paused.

## Simulate locally with PhysX

Run the simulation on the browser's CPU without a Python App.

<!-- Physics demo -->

To run the demo locally, start the PhysX viewer and open the printed URL.

```bash
make run2_web_physx
```

### Preview a saved physics scene

1. Replace `?physics=1` with `?editor=1` in the printed URL.
2. Drop your editable `.kscene` into the viewer and switch to **Editor**.
3. Click **Play Physics** in the top bar. **Enter** plays or pauses and
   **Space** pauses or steps (1/240 s). **R** resets and pauses.
4. Click **Stop Physics** to restore the original poses before editing or saving.

### Control the built-in demo

- **Pull a body** with Shift + left drag. In **Editor**, select **Force**
  first. Plain dragging orbits the camera.
- **Enter** toggles pause. **Space** pauses or advances one step of 1/60 s.
  **Reset Physics** restores the starting scene. **Stop Physics** also pauses playback.
  Gravity, impulses, and new boxes take effect on the next step.
- In **Editor**, open the viewport eye menu → **Physics Inspector** to show
  collision meshes or **(Simple)** outlines, contacts, centers of mass, or axes.
  Blue contact markers show the last sample captured before sleep.
- While paused, select a box and use **Inspector → Rigid body → Apply body**
  to set its pose, velocity, or mass. Physics owns these transforms, so
  the usual transform handles are disabled.
- To try a robot, open the `assets/characters/g1` folder and select
  `g1_29dof.xml`. Choose a **DOF**, change its **PD target**, and click
  **Play Physics**. Use radians for revolute joints and meters for prismatic joints.
  **Apply joint pose** sets all targets immediately while paused.
  Expand **robot** in **Scene Graph** to select a link and see its physical
  properties in **Inspector**. The eye next to a link hides its subtree
  while the simulation continues.
- Changing **Fixed base** resets the robot. A free-base robot can fall.
  Reload to return to the boxes. If you scroll the demo out of view,
  click **Play Physics** when you return.
