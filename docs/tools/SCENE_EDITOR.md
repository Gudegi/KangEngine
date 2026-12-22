# Scene Editor

With an editor-enabled KangEngine wheel, run `python -m kangengine_editor`
from any directory. The same options work with the source command below.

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
For editable scene objects, drag the local position, rotation in degrees or scale
in **Inspector**. Read-only previews show world transforms.
Use **Edit** in the viewport to move or rotate an editable selection.
Expand **Object details** or **Selection details** for scene metadata.

### Undo and save status

Use **Edit → Undo** (Ctrl+Z) and **Edit → Redo** (Ctrl+Shift+Z or Ctrl+Y).
Check the document name in the menu bar. An asterisk marks changes since the
last save. Each scene, motion project, retarget configuration and participating
add-on has its own history. The Edit menu identifies the action and its origin,
including changes made through MCP. One drag creates one entry. Press **Esc**
to cancel a preview before applying it.

Scene history covers local transforms, visibility, active state, manipulation
policy and tint. Deleting a scene object permanently removes its subtree and
the corresponding changes from history. You can still undo edits to other
objects. Save a scene, motion project or retarget config to mark its
current contents saved. Exporting a motion leaves the project status unchanged.
Undo can return to the saved state. Editing after Undo clears Redo. Reopening
a document starts a fresh history. File writes cannot be undone.

## Switch workspaces

**Layout** opens by default. Choose **Animation**, **Retarget**, **Simulation**,
or **Rendering** below the menu bar to change the panel arrangement. All five
workspaces share the scene, camera, selection, unsaved edits, and playback
state. Workspace tools appear on the left. **Scene** and **Inspector** stay
on the right, with **Performance** and **Renderer Debug** in adjacent tabs.
Use **View** to open a panel and drag its title bar to dock it.
Each workspace remembers its open panels and last layout mode across projects
and restarts. **Editor**, **Viewer**, and **Overlay** each keep their own
panel positions and sizes. Opening **Camera View** keeps the other docks in
place. New add-on workspaces start with the layout defined by the add-on.
Disabling an add-on keeps its layout for the next time you enable it.

Choose **View → Reset Dock Layout** to return to **Editor** and restore the
current workspace's default panels and arrangements for all three modes.
Other workspaces keep their layouts.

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
different project, save any changes and choose **Close Project...**. **File → Open Scene**
asks before replacing a motion project with unsaved changes, even while paused.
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

### Register a source folder

Open **Settings → Add-ons → Add Folder** and select the add-on's project
directory. Registration reads the folder without running its Python code.
Review the path, check **Enable on next start** and restart the editor.
Only enable trusted projects. Their Python code runs with your permissions.

- For a small tool, save the module below as `review/addon.py` and choose
  `review`. The folder name is the ID. Use relative imports for adjacent files.
- For a package, choose the folder containing `pyproject.toml`. Use one
  `kangengine.editor_addons` entry as shown below. Put the module or package
  under `src/` or directly under the project folder. Packages need an
  `__init__.py` file.

Install any dependencies into the editor's Python environment. The add-on
itself needs no installation. Restart after editing the source. **Open Folder**
shows the files. **Remove** forgets the folder and its permission, leaving
the files and current session intact. To keep the registration while disabling
the tool, uncheck **Enable on next start**.

### Install an add-on

Use the same Python environment for KangEngine and the add-on. Install a
trusted wheel with `python -m pip install path/to/addon.whl`. Inspect the
distribution name, version and location in **Settings → Add-ons**. Enable it
there and restart, or pass `--enable-addon ID` for a single session.
Registering the same source folder as an editable installation keeps its
enabled setting. Different sources with the same ID block each other. Remove
the duplicate and explicitly enable a replacement from a different package.

To develop a panel, put this `pyproject.toml` in an empty project folder.

```toml
[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"

[project]
name = "timeline-monitor"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["kangengine"]

[project.entry-points."kangengine.editor_addons"]
monitor = "monitor"
```

Create `src/monitor.py` in the same project.

```python
from kangengine import imgui
from kangengine_editor import Editor, Registration


def draw(editor: Editor):
    frame = editor.timeline_frame()
    imgui.text("No active motion" if frame is None else f"Frame {frame}")


def register(editor: Registration):
    editor.register_panel("Monitor", draw)
    editor.register_workspace("Review", left=("Monitor",), bottom="Timeline")
```

From that folder, install the project and open **Review**.

```bash
python -m pip install -e .
python -m kangengine_editor --enable-addon monitor --workspace Review
```

The monitor reads the shared, zero-based frame. Close its panel to suspend
drawing. Restart to reload Python changes. Reinstall after changing entry
points. Registration is atomic per add-on. A failed panel offers **Retry**.
Optional module callbacks `on_scene_replaced(editor)` and `on_close(editor)`
release references. The replacement scene is already live during the first
callback, so never remove old paths there.

### Connect a preview or an editing tool

For a view-only clip, call
`visual = editor.preview_motion(source, motion, create_visual, slot="articulation")`.
Pass a source filename, a `SkeletonMotion` in the current scene coordinates
and a callable taking a scene path. It creates a `SkeletalVisual`,
`SkinnedSurface` or `ArticulatedSurface` at that path. Start in Motion
Viewer with an empty `skeletal` or `articulation` slot. Use
`editor.preview_frame(visual)` for the clip's local frame at its own FPS.
It returns `None` when hidden, inactive or removed. Use
`editor.has_preview(visual)` to check ownership and
`editor.release_preview(visual)` to remove only that clip.

For an editable document, derive from `kangengine_editor.EditorTool`.
Declare `editor.register_tool("Review", ReviewTool)` in `register`.
From a panel action call `editor.open_tool("Review", filename)`. The factory
receives the current editor, an exclusive scene path and your arguments.
Call `super().__init__(editor, path)`. Use `setup()` to create objects under
`self.path` and configure `self.sequencer.set_motion(name, count, fps)`.
The editor advances playback. Use `pre_render()` for poses,
`draw_timeline()` for extra tracks, `on_ray_picked(result)` for picks and
`draw_inspector(prim)` for properties. Keep workers in `poll()`, which runs
even while another tool is active. Clear transient overlays in `clear_debug()`.

Switch back with `editor.activate("Viewer")`. Calling
`editor.open_tool("Review")` resumes the existing document. Report pending
changes with `has_unsaved_edits()`. Call `editor.close_tool("Review")` to close
it. Unsaved work raises `RuntimeError` unless you pass `discard=True` after
confirmation. Stop physics and recording before changing documents.
Release workers in `close()`, including on failed setup or scene replacement.
The editor owns removal of the preview root.

### Add undoable commands

Register a command after its tool in the same add-on. Use the add-on ID as the
name prefix. The following example assumes the ID `review`.

```python
from kangengine_editor import EditorTool


class ReviewTool(EditorTool):
    def setup(self):
        self.score = 0
        self.bind_commands(self.score, install=self.show_score)

    def show_score(self, value):
        self.score = value


def set_score(previous, *, value):
    if type(value) is not int or not 0 <= value <= 5:
        raise ValueError("Score must be an integer from 0 to 5")
    return value


def register(editor):
    editor.register_tool("Review", ReviewTool)
    editor.register_command(
        "Review", "review.set_score", set_score,
        label="Set score", schema={"value": "integer from 0 to 5"},
    )
```

From a panel, use `tool = editor.open_tool("Review")` and
`tool.command_doc.ui("review.set_score", value=4)`. Scripts running on the
editor thread can call `editor.execute(tool.command_doc.id, "review.set_score", {"value": 4})`.
Return a new immutable value from the command. Perform any fallible work in
the optional `prepare` callback before `install` updates the display.
Call `tool.command_doc.saved()` after a successful save. Register change
listeners with `tool.on_change(callback)` so closing the tool detaches them.

Commands are local by default. Pass `remote=True` only for operations that
validate plain arguments and are safe to expose through the editor MCP group.
Remote history queries and navigation require all edits on that document to
be exposed. For mixed documents, only MCP requests appear in the remote change log.

### Enable a local add-on

Add-ons are disabled by default. Only enable trusted files because they run
with the editor's permissions. In `python/tools/kangengine_editor/addons/`,
save the example from `README.md` as `training.py`. Run it from the repository root.

```bash
python python/tools/kangengine_editor --enable-addon training --workspace Training
```

The **Training** tab opens with **Training Monitor** and the shared **Timeline**.
Open the same panel from **View** in other workspaces. Use **More** to
reach tabs that do not fit across the window.

To keep the add-on enabled, open **Settings → Add-ons** and check **Enable on
next start** for `training`. Restart the editor to apply changes. The panel
shows the current status and any loading errors. Uncheck an entry to stop
loading it. Use **Forget source** if its file has been removed.

The editor saves these choices in your personal preferences. The
`--enable-addon` flag adds a module for one session only. Repeat the flag
with each additional file's name without `.py`.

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
`%APPDATA%\KangEngine\preferences.yaml` on Windows. Workspace layouts are
stored in `layout.ini` in the same directory. **Restore Defaults** leaves
these layouts intact.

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
