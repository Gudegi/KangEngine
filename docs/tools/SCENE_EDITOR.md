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

**Layout** opens by default. Choose **Animation**, **Retarget**, or **Simulation** below the menu bar to change the panel arrangement. All four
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
