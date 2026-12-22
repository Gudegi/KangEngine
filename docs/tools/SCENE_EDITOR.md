# Scene Editor

From the repository root, start with an empty scene or pass a file to open.
USD files require a build with USD support.

```bash
python python/tools/kangengine_editor
python python/tools/kangengine_editor robot.kscene
```

On the start screen, choose **New Scene** or press **Esc** for an empty grid.
Try **Edit a Walk** to pose a joint or **Ball Drop** to run a simulation.
The desktop editor keeps the last four scenes, motion files opened for editing,
and saved motion projects in **Recent files**. Hover over a name to see its
path. **Clear** removes the list and leaves the files on disk.
Passing a file or an explicit workspace skips the start screen.
In the editor, **Esc** opens the exit confirmation when no tool or dialog
is handling the key. Press **Esc** again to cancel.

Use **File → Open Scene** to switch scenes. Select an object in **Scene** to edit
its properties in **Inspector**. Use **File → Save Scene As** to save a copy.
The inspector shows world position, rotation in degrees, and scale by axis.
Use **Edit** in the viewport to move or rotate an editable selection.
Expand **Object details** or **Selection details** for scene metadata.

## Switch workspaces

**Layout** opens by default. Choose **Animation**, **Retarget**, **Simulation**,
or **Rendering** below the menu bar to change the panel arrangement. All five
workspaces share the scene, camera, selection, unsaved edits, and playback
state. Workspace tools appear on the left. **Scene** and **Inspector** stay
on the right, with **Performance** and **Renderer Debug** in adjacent tabs.
Use **View** to open a panel and drag its title bar to dock it.
Each workspace keeps its own arrangement for the session.

To start with a motion, run the following command with your BVH or FBX file.

```bash
python python/tools/kangengine_editor --workspace Animation --motion walk.bvh
```

In **Animation**, browse for a clip in **Motion Tools** and choose
**Load character** or **Load robot**. Expand **Import settings** to adjust scale.
Focus the viewport and press **Space** to play or pause. In **Timeline**,
enable **Loop** and open **Range** to limit playback to specific frames.
A loop includes both its start and end frames. Use **Fit clip** to show the
entire clip and **Presets** to select a playback speed.
With **Loop** off, playback pauses on the final frame. Closing **Timeline**
keeps the current time, speed, and loop settings.
The preview follows the scene's up axis. Saving the scene excludes preview
objects. Opening another scene clears the preview.

### Edit or retarget a motion

In **Motion Tools**, choose **Edit Motion** to start editing the loaded
skeletal clip at the current frame. You can also choose **Open for Editing...**
for a BVH, FBX, or saved NPZ project, or **Edit a Walk** to try a walking clip.
Select a joint to see its position and IK target in **Inspector**.
Expand **Solver** for IK settings. Use **Timeline** for Pose and Path keys,
Undo, Redo, **Save project**, and **Export BVH**.

Starting or resuming an edit opens **Timeline**. The initial edit range
covers frames 0–60 or the whole clip if shorter. For later starting frames,
the range shifts to include the current frame. After dragging a joint, use
**Apply** or **Cancel** in **Timeline**. With the viewport focused, **Enter**
applies the preview and **Backspace** cancels it even if **Timeline** is closed.

Choose **Back to Viewer** to pause editing and return to the viewer's frame.
**Resume Editing** restores the project, edits, and editing frame. To start a
different project, save any changes and choose **Close Project...**. If a
motion project is open or paused, **File → Open Scene** asks before replacing it.
Choose **Cancel** to keep editing or **Discard and Open** to switch scenes.
Use **File → Save Motion Project** to keep your edits in an NPZ file or
**File → Export BVH** to share the motion.

In **Retarget**, select **Angle** or **Robot IK** and load the source and target
or pair config. See [Motion Retargeting](../animation/RETARGETING.md) for
setup and output formats. You can also open these tools directly.

```bash
python python/tools/kangengine_editor --edit walk.bvh
python python/tools/kangengine_editor --retarget angle --motion walk.bvh --model target.bvh
python python/tools/kangengine_editor --retarget ik --motion walk.fbx --config pair.json
```

Choosing a tool pauses the previous preview. To return from retargeting,
choose **Motion Viewer** or **Resume Editing** in **Motion Tools**.
For live physics, choose **Switch to scene physics** in **Physics Inspector**.
This plays the scene's physics bodies. Stop the preview to restore the
authored poses.

### Preview in a Y-up studio

Use `--studio` to open **Animation** with a Y-up floor, studio lighting, and
a 1920 × 1080 window. Use `--width` and `--height` to change the size.

```bash
python python/tools/kangengine_editor --studio
python python/tools/kangengine_editor --studio --motion walk.bvh
python python/tools/kangengine_editor --studio --articulation walk.npz --model robot.xml
python python/tools/kangengine_editor --studio --motion walk.bvh --headless --screenshot preview.png
```

The studio creates a new scene. To preview motion in an existing scene with
its own up axis, use `python python/tools/kangengine_editor robot.kscene --workspace Animation`.

## Frame and save a render

Open **Rendering** and switch between **Render Output** and **Render Settings**
at the top left. The camera preview and saved results share the area below.
You can also open individual panels from **View**.

1. In **Render Output**, choose a folder, a base name without the extension,
   and an image size. **Custom** accepts 2 to 8192 pixels per dimension.
2. In **Camera View**, select **Viewport Camera** or a scene camera.
   **Match output** fits the preview to the chosen aspect ratio. **Lock view**
   holds the shot while you move around the scene. **Thirds** draws preview
   guides that stay out of the saved image.
3. To keep a viewpoint in the scene, use **New from View**. For an existing
   camera, use **Inspect** to edit the lens or **Apply Viewport Camera** in
   **Inspector** to copy the current viewport position, orientation, and lens.
4. In **Render Settings**, choose a shadow and bloom quality preset, then
   adjust exposure, tone mapping, gamma, shadows, and background. Edit lights
   and materials in **Inspector**. Use **View → Renderer Debug** for culling,
   bounding boxes, draw calls, and GPU statistics.
5. Return to **Render Output** and choose **Save PNG**. The camera image
   excludes debug drawing unless you enable **Include debug**. If the name is
   taken, the editor adds a number and shows the saved path.

The editor renders directly at the selected size, even when the viewport
is smaller. Enable **Transparent PNG** to remove the background and skybox
from stills and numbered PNGs. Scene geometry such as a floor stays visible.
This setting leaves the viewport and live recordings unchanged.

With a motion loaded, choose **PNG Sequence** and use **Save frame** to save
the current timeline frame, for example `walk_000045.png`. This saves one
frame per click. MP4 export requires even dimensions. If either dimension
is odd, the panel shows **PNG Sequence** until both are even again.

### Render a motion

1. Load a motion and optionally set a loop with **Timeline → Range**. In **Render Output**,
   choose **MP4** or **PNG Sequence** and set the output **FPS**.
2. Under **Frame range**, check **Range**. The default follows the loop
   range when one is set and uses **Full Motion** otherwise. Choose **Custom**
   to enter **Start** and **End** without changing the playback loop.
3. Set **Step** to the interval between source frames. With a range of 45–50
   and a step of 2, the editor saves frames 45, 47, and 49. Check the frame
   count, duration, and playback speed before choosing **Render Animation**
   at the top of **Render Output**.

The editor applies each pose and saves it before advancing. You can start
while paused. A low display FPS limit slows the export without dropping
frames. At 60 FPS, frames 0–300 with a step of 1 produce 301 frames and
about 5.02 seconds of video. PNG files keep the source frame numbers in
a separate folder, for example `walk/walk_000045.png`.

The editor reserves a name when the export starts. If a file or another
export already uses that name, the editor adds a number. Before marking
an MP4 complete, it reads the video back to check the frame count. This
last step can take time for long clips.

Use **Cancel** or **Esc** to stop. The editor returns to the original time
and playback state after completion, cancellation, or a save error. Incomplete
files and folders keep a `.partial` marker. When previewing an IK result,
choose only frames that have been solved. For live physics, use live recording.

### Compare saved renders

Select **Render Result** beside **Camera View** to inspect the last successful
camera export. A still shows the saved PNG. An animation shows the last frame
written to the sequence or encoded in the MP4. The frame number refers to the
source timeline. The editor loads the image when you view it.

Render the same frame of the same motion again and switch between **A Latest**
and **B Previous** to compare changes. You can also compare two stills.
Keep each file at its original path until you view it. If you move a file,
restore it and choose **Retry**.

Use the wheel or **+** and **−** to zoom, drag to pan, and choose **Fit** to
reset the view. Both results share the zoom and position, even when their
aspect ratios differ.
These controls leave the scene camera and timeline unchanged.

Use **Copy Path** or **Open Folder** for the selected file. Cancelled or
failed exports and live recordings leave the comparison intact. Opening a
different scene clears both previews.

### Record live video

Use **Live recording**, the **Recording** panel, or **Shift+T** to start or
stop the same MP4 recording. **T** still captures the current screen.
Live recording uses the viewport and scales down to fit the selected size
without enlarging smaller frames. Check the actual recording dimensions
above the start button. Select **MP4** to adjust encoding quality.

The output FPS sets video playback timing independently of **Settings →
Preferences → Display → FPS limit**. Neither setting changes the source
motion rate or physics time step.

## Set personal preferences

Open **Settings → Preferences** with **Ctrl+,**. Use **Interface** for the
theme, UI scale, font size, and tooltips. **Navigation** controls camera speed,
sensitivity, and mouse direction. **Display** controls VSync, the FPS counter,
and the **FPS limit** in `App.start()`. Choose 30, 60, 90, 120, or 144 FPS,
or select **Unlimit** to remove the cap. VSync still applies. The FPS limit
does not change the physics time step. **Viewport** controls selection
outlines, transform gizmo size, and the view axes.

Changes made in **Settings** are saved automatically. Application overrides
and adjustments in debug panels stay local to the session. **Restore Defaults**
asks for confirmation and leaves scene and motion data intact.

Preferences are stored in `$XDG_CONFIG_HOME/kangengine/preferences.yaml`
(default `~/.config/kangengine/preferences.yaml`) or
`%APPDATA%\KangEngine\preferences.yaml` on Windows.

## Preview physics

Hide or unload all motion clips to return the controls to scene physics.
For scenes with physics bodies, press **Enter** to play or pause and **Space**
to pause or step. **Stop** restores the original poses and unlocks editing
and saving. Try the [ball drop](../simulation/RIGID_BODIES.md#preview-scene-physics)
if you don't have a scene yet.

The editor uses PhysX by default. To run a Z-up scene with Newton XPBD on CPU,
[install Newton](../NEWTON.md#install) and select it at startup.

```bash
python python/tools/kangengine_editor robot.kscene --backend newton
```
