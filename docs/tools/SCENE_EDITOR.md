# Scene Editor

With an editor-enabled KangEngine wheel, run `python -m kangengine_editor`
from any directory. The same options work with the source command below.

From the repository root, start with an empty scene or pass a file to open.
USD files require a build with USD support.

```bash
python python/tools/kangengine_editor
python python/tools/kangengine_editor robot.kscene
python python/tools/kangengine_editor layout.kproj
```

On the start screen, choose **New Project** or press **Esc** for an empty grid.
Choose **Open Project** to continue a `.kproj` or **Open Scene** to start
an untitled project from a `.kscene` or USD file. **Open Motion** previews
BVH and FBX files and imports older NPZ motion projects for editing.
Try **Edit a Walk** to pose a joint or **Ball Drop** to run a simulation.
The desktop editor keeps the last four scenes, motion files opened for editing,
and projects in **Recent files**. Hover over a name to see its
path. **Clear** removes the list and leaves the files on disk.
Passing a file or an explicit workspace skips the start screen.
In the editor, **Esc** opens the exit confirmation when no tool or dialog
is handling the key. Press **Esc** again to cancel.

This guide uses the default **KE** theme. Click the **KE** logo to open
**File**, **Edit**, **Add**, **Settings**, **View** and **Help**. Hover over
an icon to see its action. On macOS the toolbar shares the title bar
with the window controls. Drag an empty area of the toolbar to move the window.
Double-click that area to maximize the window or restore its previous size.
The green window button enters or exits full screen. The system menu also
offers common file, history, layout and help commands.

The desktop editor opens projects, native scenes and USD files in the
background. The current scene stays visible until the replacement is ready.
Choose **Cancel** or press **Esc** to keep the current scene. If you edit it
while another file is loading, the editor keeps your changes and stops the
replacement. Headless runs and scripted captures load before the first frame.

## Save a project or export a scene

**File → Save Project** saves the scene, viewport and one optional editable
motion in a `.kproj` file from any workspace. Use **Ctrl+S** or **Command+S**
on macOS. Choose **Save Project As** (add **Shift** to the shortcut) to work
in a new copy. Finish a drag or stop physics and recording before saving.
After the editor captures the current state, it writes the archive in the
background. You can continue editing. Later changes remain unsaved.

- **Native scenes** store the scene in the project. Keep linked meshes,
  textures and other external assets accessible.
- **USD scenes** keep a link to the source and a small edit layer. Keep the
  source and its dependencies with the project. If the source moves, choose
  **Relink...** when opening the project, locate the file and save again.
  Supported overrides include static local transforms, visibility, perspective
  camera field of view and clipping distances, and light color and intensity.
  The editor disables unsupported controls on linked objects.
- **File → Export USD Layer** writes a separate `.usda` file that composes
  the edits over the original USD source. It still needs the source files.
- **File → Export Scene** writes a snapshot as `.kscene` or a supported USD
  file. It includes the scene's animation tracks. To share the character
  motion with your edits applied, choose **Export... → Export BVH...** in
  **Motion Tools**.

Exports leave the project destination and save status unchanged. Retarget
configurations have their own save actions. When you switch projects or exit,
resolve each unsaved document separately. **Cancel** keeps the current work open.

## Select and edit objects

Select an object in **Scene Graph** to edit it in **Inspector**.
Expand a skeleton or articulation to select a joint or link. Hover over
a row for the full path and object type.
When the search field is empty, selecting an object in the KE viewport
expands its parents. You can collapse the branch again.

- Use the eye on a row to show or hide the object. Other themes use a
  checkbox. Hiding a parent preserves each child's visibility setting.
- Hover over a lock or right-click the row to learn why the object cannot
  be moved to another parent or deleted. To remove a motion preview,
  select its clip in **Motion Tools** and choose **Unload**.
- Expand **.Resources** to inspect the scene's shared resources. To change
  how an object looks, select the object that uses the resource.

In **Inspector**, expand **Appearance** for material settings, **Object details**
or **Selection details** for the path and mesh information, and **Attributes**
for stored values. Available sections depend on the selected object.

When you run a standalone app or Python example with the **KE** theme,
**Inspector** shows the object's read-only **World transform**. Expand
**Mesh**, **Material**, or **Physics** to see the corresponding details.
Use **Visible** to show or hide the object.

In the editor, drag **Translation**, **Rotation** (degrees) or **Scale** to
edit the local transform. In the **KE** Inspector, choose **World** to check the result
including parent transforms, then **Local** to edit again. Read-only previews
show world transforms.
In **Edit** mode, choose **World** or **Local** axes for moving and rotating.
Scaling always uses local axes.

Rigid bodies and their parent frames require unit scale. To resize only the
visual, scale a child mesh. This leaves the collider unchanged.

A zero scale disables the gizmo for the object and its children. Set the
affected axis to a nonzero value in **Inspector**.

In a native scene, drag an object in **Scene Graph** onto its new parent.
To move it to the top level, drop it on **Drop here for Root (/)**, which
appears in place of the search field. The object and its children keep
their world transforms at the current frame. The new parent controls
subsequent motion and inherited visibility. Stop physics first. Move rigs
as a unit. If an object has transform keys, move its parent. Rigid bodies
cannot be nested.

## Animate a scene object

In a native scene, hide any motion preview and open **View → Timeline**.
Select an object and click **Insert Key** to record its local transform.
Move the playhead and enable **Auto Key** to edit a keyed object with the
gizmo or **Inspector**. Turn it off when you finish.

If a parent's nonuniform scale blocks a rotation, use a colored ring in
**Local** mode. Linked USD animation is read-only.

## Build a physics test scene

Start a **New Project** and choose a shape from **Add**. Enter dimensions
in scene units. New projects use meters with Z up. Each shape gets a unique
name in **Scene Graph**. Stop physics before adding or editing objects. Linked USD
scenes keep their original hierarchy and disable **Add**.

1. Choose **Floor** and click **Create**. The top face is at height zero.
2. Choose **Stairs**. The base center positions the entire flight. Each
   step rises toward positive X. The default five steps rise 0.16 m each,
   so the top tread is 0.8 m above the floor.
3. Choose **Box** and set center X to -1.7 to place an obstacle beside the
   stairs. Box dimensions are full side lengths.
4. Choose **Sphere** and set center X to 0.64. Keep the default radius
   of 0.15 m and **Dynamic**. Click **Create**, then **Play Physics**.
   The sphere should land on the top tread with its center at Z = 0.95 m.
5. Use **Stop** to restore the starting poses. Save the layout with
   **File → Save Project**.

**Static** creates a fixed collider. **Dynamic** lets a box or sphere move
under gravity. **Visual only** creates geometry without collision. To move
all steps together, select the **Stairs** parent in **Scene Graph**. Each child
has its own box geometry.

### Resize a collider

1. Stop physics and select the rigid body in **Scene Graph**. For stairs, select
   an individual step. Choose **Inspector → Rigid body → Edit colliders...**.
2. If the body has several colliders, choose a **Shape**. Enter full side
   lengths for a box, a radius for a sphere, or a radius and cylinder
   length for a capsule. The center stays fixed. Changing the thickness
   of a floor moves both its top and bottom faces.
3. A matching box or sphere offers **Resize matching mesh**. Clear it to
   change only the collider. Imported meshes, separate child visuals and
   compound bodies keep their geometry.
4. Click **Apply** to change all dimensions together, or **Cancel** to
   discard them. Use the collider display beside **Colliders** to inspect
   the result. The rigid body keeps its transform and initial velocity.

## Frame a scene and preview lighting

Opening a scene restores its saved viewport. Without a saved view, the
editor fits the visible geometry. Zoom in for finer keyboard movement.

Open **View** (the eye icon inside the viewport). Choose **Frame Scene** to
fit the whole scene or **Focus on Selected** (**F**) to center the selected
object or joint. For an interior, choose a scene camera under **Camera**
to copy its view. Navigating from there leaves the scene camera in place.

Use **Lighting** in the same menu to choose a preview.

| Mode | What you see |
| --- | --- |
| **Auto** (default) | Scene lights when present, otherwise **Environment**. Hidden, disabled and zero-intensity lights still count. |
| **Scene** | Only the scene's lights. A scene without lights can appear dark. |
| **Environment** | A directional light and ambient fill aligned with the scene's up axis. |
| **Studio** | Key, fill and rim lights for inspecting a character. |

Saving a scene records the current viewport. The lighting mode stays in the
editor session. Framing and switching modes leave scene lights and undo
history unchanged.

## Undo and save status

Use **Edit → Undo** (Ctrl+Z) and **Edit → Redo** (Ctrl+Shift+Z or Ctrl+Y).
Check the project name at the top of the window. An asterisk marks changes to the
scene or editable motion since the last project save, even in another
workspace. Each scene, editable motion, retarget configuration and participating
add-on has its own history. The **Edit** menu shows which action you can
undo and where it came from. One drag creates one entry. Press **Esc**
to cancel a preview before applying it.

Native scene history covers objects created with **Add** or **New from View**,
deletion from the **Scene Graph** context menu, parent changes, collider
dimensions, local transforms, visibility, active state, editing restrictions,
tint and initial velocities. Undoing a deletion restores the object and all
its children, including inactive ones.
A flight of stairs is one creation step. In **Layout** and **Simulation** the
shortcuts control scene history. When another tool owns the shortcuts, use the
**Scene** section of **Edit** for scene changes.

Linked USD history includes supported camera and light overrides.
Saving a project preserves the current Undo and Redo entries.
Undo can return to the saved state. Editing after Undo clears Redo. Reopening
a document starts a fresh history. File writes cannot be undone.

If you save with a pending pose, **Review in Animation** returns to the
preview. **Apply and Save** applies the pose and continues saving.
**Discard Pose** drops the preview and **Cancel** leaves it open. Neither
of those two actions writes the project.

## Switch workspaces

**Layout** opens by default. Choose **Animation**, **Retarget**, **Simulation**,
or **Rendering** at the top of the window to change the panel arrangement.
In a narrow window, open the workspace selector to see the full list. All five
workspaces share the scene, camera, selection, unsaved edits, and playback
state. Workspace tools appear on the left. The default **KE** layout places
**Scene Graph** and **Profiler** above **Inspector** and **Renderer Debug**
on the right, just like a standalone app. Use **View** to open a panel
and drag its title bar to dock it. To reopen **Profiler**, choose
**View → Profiler**.
In **KE**, the three buttons by the layout selector temporarily hide or
restore the left, bottom and right docks. Floating panels stay visible.
Switching workspaces restores the open tabs in each dock.
Each workspace remembers its open panels and last layout mode across projects
and restarts. **Editor**, **Viewer**, and **Overlay** each keep their own
panel positions and sizes. Opening **Camera View** keeps the other docks in
place. New add-on workspaces start with the layout defined by the add-on.
Disabling an add-on keeps its layout for the next time you enable it.

Changing the theme keeps your dock positions. To use the new proportions
in an existing workspace, choose **View → Reset Dock Layout**. This returns
to **Editor** and replaces the current workspace's custom arrangements for
all three modes with their defaults. Other workspaces keep their layouts.

## Preview and compare motions

To start in **Animation**, pass a BVH or FBX file with `--motion`.

```bash
python python/tools/kangengine_editor --motion walk.bvh
```

In **Motion Tools**, choose **Open motion...** for a BVH or FBX file, or try
**Preview walk**. For a motion paired with an MJCF or URDF model, choose
**Motion with model...**, select both files and choose **Load motion**.
Previewing a clip leaves the source untouched and keeps it out of the saved project.

Use **+** next to **Motions** to add more clips in any combination.
To compare two motions on the same robot, select its row, choose **+**
and **Add with this model...**, then browse for the second motion and
choose **Load motion**. The two robots move independently. All visible
clips play together at their own frame rates.

Select a motion in **Motion Tools** or click its track name in **Timeline**
without interrupting playback. **Timeline** shows the shared playhead. When
you compare clips, **Inspector** also shows the selected clip's frame at its
own frame rate. Check the original axes and units under **Source**. Expand
**File paths** to see the motion, model and retarget configuration paths
when available.

Use **Placement** to adjust a clip's offset in meters along the scene axes.
**Reset offset** returns it to the automatic layout. **Frame subjects**
refocuses the camera on the visible motions.

- Use the eye in **Motion Tools** to hide a clip and its track temporarily.
  Showing the clip again restores the previous playhead and loop range.
  If you played or scrubbed in the meantime, the playhead stays at the new
  time. If you changed the loop, the new range stays in effect.
- Hiding a parent in **Scene Graph** hides the subjects and their contact
  markers. The tracks keep playing and the individual eyes stay unchanged.
  Showing or hiding a preview leaves the scene's undo history unchanged.
- Choose **Unload** to remove a preview. The timeline adjusts to the
  remaining clips and drops any loop that starts beyond their end.

Each skeletal clip keeps its own mirror and contact settings. Selecting
a skeletal clip also selects its contact tracks and its source for
retargeting.

Choose **Replace motion...** to change the selected clip. For a clip with
a model, you can also choose **Replace model...**. Check both paths and
choose **Load motion** to apply the change. Expand **Import settings** to
adjust the import options for the selected clip.

The desktop editor reads BVH and FBX character clips in the background in
Motion Viewer and Motion Editor, including Angle source and target files
and Robot IK source clips. Motion Editor also opens saved NPZ clips and
their linked FBX skins in the background. You can inspect the current preview
while the next file loads. Choose **Cancel** or press **Esc** to keep the
current clip. In Motion Viewer, you can select another row while a replacement
loads. The replacement stays in its original row and your selection stays
where you left it. Starting another load, editing the clip being replaced
or unloading it cancels the pending request.

For an FBX with a skinned character, choose **Mesh** for the character,
**Skeleton** for the joints and bones, or **Both** to see the joints through
the mesh. The viewer starts in **Mesh**. BVH and motion-only FBX clips
show the skeleton.

The viewer aligns the robot's lowest mesh point to the floor at the first frame.
The offset stays fixed throughout playback so jumps remain visible.

Drag the divider between **Tracks** and the frame ruler in the timeline
header to adjust the space for clip names.
Press **Space** in the viewport or **Timeline** to play or pause.
Shift-drag the ruler in either direction to preview a loop. Release to
enable **Loop** and pause on the first frame, or press **Esc** to cancel.
For exact bounds, enable **Loop** and open **Range**. Clear **Loop range**
there to loop the full clip again.
A loop includes both its start and end frames. **Range → Full Clip** clears
the playback range. **Focus → Fit clip** zooms out without changing the loop.

Click the speed readout (for example **1.00x**) for the
slider and presets. Other themes show **Fit clip** and **Presets** directly
when space permits. Hover over the frame count to check elapsed time,
duration and frame rate.
Drag the upper edge of **Timeline** to give tracks more room. In **Curves**,
choose **Maximize** to open the full graph editor and **Restore** to return.
With **Loop** off, playback pauses on the final frame. Closing **Timeline**
keeps the current time, speed, and loop settings.
The preview follows the scene's up axis. Saving the scene excludes preview
objects. Opening another scene clears the preview.

### Mirror a whole motion

1. Open a character BVH or FBX in **Motion Viewer**. In **Mirror Motion**,
   switch between **Original** and **Mirrored** at the same playhead position.
   Expand **joint pairs** to review the left and right joints. **Edit Original**
   adds the source clip to the current project even while the mirror is visible.
2. Choose **Export Mirrored** for a single BVH or **Export Both** for two.
   Selecting `walk.bvh` for both writes `walk.bvh` and `walk_mirrored.bvh`.
   Choose new names. The default folder is `output/motions`.
3. To include edits, choose **Export...** at the bottom of **Motion Tools**
   in the **KE** theme, or use **File** in any theme. These actions export
   your edits, including any IK changes you applied.
   The viewer continues to use the loaded source.

Both actions export the full character clip regardless of playback range,
preview choice or robot visibility. The mirror reflects root travel and
joint rotations, exchanges left and right, and keeps the original bone lengths.
Preview and export leave project history and the original file intact.

### Review foot contacts

1. Open a character clip in **Motion Viewer** and enable **Foot contacts**
   under **Motion Tools → Contacts**. A filled circle marks contact and a ring marks a
   free joint. Hover over a marker to identify it. Switching to **Mirrored**
   updates the markers and bars for the displayed motion.
2. Hover over a colored bar in **Timeline** to see its joint, frame range
   and duration. Click the bar to pause at a frame or double-click to zoom
   to the interval. Choose **Edit Motion**
   to carry the selection into the editor. **Edit Original** keeps the
   thresholds and starts from the source without a mirrored selection.
3. In **Motion Editor**, use **B Edited** and click a bar to select its
   joint and set the edit range. **Frame contact** zooms the timeline.
   **Frame character** centers the camera. **Loop contact** zooms and repeats
   the interval. Use **Range → Full Clip** to clear the loop and
   **Focus → Fit clip** to zoom out.
4. Choose a frame where the foot is well placed, then click **Pin contact**.
   This creates one IK position constraint for the entire interval. Use
   **Unpin contact** to remove it or **Save project** to keep it in the project.
   Contact estimates update after edits. The pin retains its original range.

The control appears for recognized foot, toe or heel joints. **Thresholds**
sets the maximum height above each joint's lowest point in the clip
(0.045 m) and the maximum 3D speed (0.35 m/s). Use meter-scale motion.
For example, load centimeter BVH data with `--motion-scale 0.01`.
These estimates can miss planted feet on stairs or raised surfaces.
Review bars and thresholds are temporary and leave edit history unchanged.

## Navigate the timeline

Click or drag the ruler to pause and seek. In the viewer you can also drag
on the clip itself. For an exact frame, enter its number in **Frame** and
press **Enter**. Scroll over the frame to zoom, drag with the middle mouse
button to pan, and select **Focus → Fit clip** to see the entire motion again.

The numbered playhead marks the current frame. In the editor, the shaded
area with a top bracket is the **Edit range** for new targets. The lower
bracket shows the active **Loop range**. Both ranges include their first
and last frames. Changing the loop leaves the edit range and keys intact.

| Track | Each marker represents |
| --- | --- |
| Pose | A diamond groups all keyed channels at one frame. |
| Path | A circle marks a target for the selected joint. A bar marks a pinned interval. |

Use the **Prev key** and **Next key** icons beside **Undo** and **Redo**
to jump between visible tracks. Hover over an icon to see its action.
Hover over a marker to see its frame or interval. Click to select it.
Drag from empty space to box-select keys across tracks or on a curve.
Hold Ctrl (Command on macOS) to extend a box selection or click individual
markers to toggle them. Click empty space to clear the selection.
Click a member of a group to select just that marker, or drag it to
move the whole group. Watch the pose in the viewport and check the source
frame, destination and offset below the tracks. Release to move the keys.
One **Undo** reverses the whole drag. Use **Focus → Frame Selected** to
zoom in on the selected keys or **Focus → Frame Range** to see the edit
range without selecting keys.
A conflicting destination shows the reason and leaves the keys in place.
Press **Esc** during a drag to restore the previous frame and selection.

Choose **Focus → Play Selected** to loop from the first selected marker through
the last, including the end of a contact bar. A single point key includes
about a quarter second on each side, clipped to the motion. This replaces
the current playback range and turns on **Loop**. Choose **Range → Full Clip** to
clear the range. The edit range stays unchanged.

Right-click empty space on **Pose** to key the pose or on **Path** to add
a target. Right-click a marker to delete it or select its entire track.
Press **Delete** with the timeline focused or right-click a selected marker
to delete the selection in one undoable step. Deleting a Pose marker removes
all keyed channels at its frame.

### Edit individual channels and curves

1. Switch from **Keys** to **Channels** in the timeline. Select a joint in
   **Motion Tools** to see its local rotation, IK targets and contact intervals
   alongside the root position. Click a track name to activate it. Box-select
   keys across rows to retime them together. Moving a rotation key alone
   leaves the root and other joints at that frame untouched.
2. Choose **Curves**, then **Rotation** or **Root** and an axis. Rotation
   activates the joint's FK handle. Root moves the handle to the character
   root. Switch back to Rotation to return to the previous joint. Enable
   **Pin curve** to keep editing that curve while selecting another joint.
   Check the joint and property next to the numeric field. The line
   shows the motion after your edits, including the frames between keys.
   Diamonds mark keys. Hover to read a value or click the ruler to seek.
3. Leave **Curve display → Axis** selected to key individual components.
   Choose **Set Key** to use the current value and the **New keys** mode.
   For an exact value, type it in the timeline or **Inspector** and press
   **Enter**. Use **Insert Key** to keep the current shape. Both actions are
   also available by right-clicking empty space on the curve.
4. Drag a diamond horizontally to retime the key and vertically to adjust
   the active value. Hold **Shift** to constrain the drag to one direction.
   A group drag applies the same offsets to every selected key. The colored
   curve and pose preview the result. The faint line shows the previous curve.
   Release to apply the change. The vertical scale stays fixed during the drag
   and through Undo and Redo. **Focus → Fit Values** adjusts the vertical scale
   to the visible frames. Choose **Focus → Fit clip** to see the entire motion
   on both axes.

#### Work in the Graph Editor

In **Curves**, choose **Maximize** to put the channel browser, graph and
Inspector side by side. Toggle **Channels** or **Inspector** for more space.
**Restore** or **Esc** returns to the docked timeline with the current
selection and zoom. During a drag, the first **Esc** cancels the preview.

To edit a wrist's X and Y rotations together, enable **XYZ** in **Axis**
mode. Drag a box around the diamonds on the active axis and the circles on
the other axis. Hold Ctrl (Command on macOS) to add a box or toggle keys.
Grab any selected key to move the group. **All visible** selects editable
keys on the displayed curves, including pinned joints. **Active** selects
the current curve alone. **Clear** deselects everything.

The Inspector shows the selected frame range for each curve. Change
interpolation, reset cubic tangents with **Auto** or **Flat**, or transform
the whole selection. Drag individual tangent handles on the active curve.
Click a line or its legend entry to activate another curve.

When the selection mixes meters and degrees, only time changes are available.
With matching units, vertical dragging applies the same value offset to all
selected keys, even in **Normalize**. The curve you grab determines the
offset per pixel. Undo reverses the whole gesture.

#### Reuse and align keys

Select keys in **Keys**, **Channels** or **Curves**. Open **Edit keys** on
the timeline or right-click a marker. In the **KE** theme, a wide **Keys**
view also shows shortcuts for copying, pasting, duplicating and snapping
keys. Hover over an icon to see its action. The maximized graph has its
own shortcut bar. Use Command in place of Ctrl on macOS. Shortcuts apply while the
timeline or Graph Editor has focus and no text field is active.

| Shortcut | Action |
| --- | --- |
| Ctrl+A / Ctrl+Shift+A | Select all visible editable markers / clear selection. |
| Ctrl+C | Copy the selected keys, including interpolation and manual tangents. |
| Ctrl+V | Paste on the original channels with the first marker at the playhead. |
| Ctrl+Shift+V | Paste mirrored across X = 0 and swap left and right joints. |
| Ctrl+D | Duplicate immediately after the selection, including the full duration of pins. |
| Ctrl+M | Mirror key times around the midpoint of the selection. |
| Ctrl+G | Snap each selected marker to the nearest grid frame. |

For example, select a wrist's X and Y keys, copy, seek to the next contact
and choose **Paste L/R**. The opposite wrist receives those two axes.
Unkeyed axes and the original clip remain available for further edits.
The clipboard belongs to the open document and survives Undo and Redo.
**Overwrite on paste** allows replacement at occupied destinations.
Locked channels, conflicting pins, merged keys and out-of-clip edits reject
the operation as a whole. Trajectory keys stay inside their solve window.

Left/right paste recognizes paired names such as `LeftHand` / `RightHand`,
`hand.L` / `hand.R` and `L_arm` / `R_arm`. It assumes symmetric local axes
in a Y-up rig. It reflects root and target X positions and negates Y and Z
rotation components. Center joints stay on their own channels. For a scalar
sign change on the same axis use **Mirror values around zero**.

**Mirror time** swaps incoming and outgoing tangents and reverses their
signs. Interpolation still runs forward from each new key, so **step**
holds the new left value. **Move start to** aligns a group with the playhead
without changing its spacing. Set **Grid (frames)** to change the interval
from the default five frames. Enable **Snap drag** to align the grabbed
marker to that grid while keeping the rest of the group together.

#### Find and compare channels

Use **Rig** to browse the skeleton or search by joint or property name.
Fold a joint to summarize its key times in one read-only row. Click the
summary label to expand it. **Focus** follows the current joint. **Keyed**
shows channels with keys. Click the pin icon to keep a channel in
both views. **Pinned** shows just those channels. Clear the search to resume the filter.

For example, pin the right hand's **IK Target** and the left foot's **Contact**,
switch to **Pinned**, then lock the contact before retiming the hand.
Click the padlock to exclude the row from timeline edits and box selection. These are
local view settings. They do not constrain the solver, viewport tools or
automation, and are not saved in a motion project.

In **Curves**, the thick line and diamonds identify the active component.
**XYZ** shows the other axes. Pin a rotation or position to keep its component
visible while switching joints. Click a comparison line or its legend entry
to edit that component. Hover over a legend entry for its value and unit.
**Solo** hides comparisons. **Source** overlays the original, read-only
motion for the active component. You can drag only the keys on the editable curve.

The vertical ruler measures the active component. Curves with the same unit
share its scale unless **Normalize** is on. Meters and degrees always use
separate scales. The source stays on the active scale for direct comparison.

#### Choose what to preserve

**Axis** gives X, Y and Z independent key times, values, interpolation and
tangents. The counts next to **Axis** show how many keys each component has.
For example, key a wrist's X rotation at frames 18 and 46. Only X changes
between those keys. Y and Z follow the underlying motion. **Remove X key**
affects just the active axis. **Channels** groups all keys for the property
at a frame, so moving that marker retimes them together.

Choose **Pose** for shared XYZ keys, including keys from older projects.
**Key rotation** stores a local unit quaternion and **Key root** stores a
translation in meters with Y up. Axis curves take precedence over pose keys
only at their keys and interpolated intervals. Removing all keys on an axis
reveals its original or pose-keyed motion. The viewport gizmo edits the full
pose and updates any overlapping axis curves at that frame.

Use **Insert Key** on an axis to split a span without changing the motion.
The editor preserves the slope at the split and fixes neighboring automatic
slopes when needed. An **ease** span becomes two equivalent **cubic** spans.
In an unkeyed region, insertion creates a **single** key. Inserting past the
last key also sets its outgoing mode to **single** to keep the gap untouched.
Use **Set Key** to connect new keys with the selected interpolation instead.

Rotation curves show local XYZ degrees. X and Z range from -180 to 180 and Y
from -90 to 90. The plot breaks at angle wraps. A Y tangent crossing the
allowed range is rejected. IK locks operate on whole joints. During an IK
solve, **Insert Key** rejects a new joint lock that could change the solution.
**Set Key** explicitly authors that constraint.

#### Shape a curve

Choose the default for **New keys** in Motion Tools. To change an existing
interval, select its first key in **Curves** and use **Interpolation to next
key** in the Inspector. Box-select several keys to change their outgoing
intervals together. Outside keyed intervals the source motion and any IK
constraints still apply.

| Mode | Between keys |
| --- | --- |
| **single** | Edit only the keyed frame. |
| **step** | Hold the first value until the next key. |
| **linear** | Interpolate the selected axis linearly. Shared pose rotations follow the shortest quaternion arc. |
| **ease** | Follow the same path as **linear**, slowing to a stop at both ends. |
| **cubic** | Shape each component with incoming and outgoing Hermite tangents. |

For **cubic**, select a diamond and drag a round handle up or down. Release
to apply or press **Esc** to cancel. To set an exact slope, go to the key,
enter **In** or **Out** in meters or degrees per frame and press **Enter**.
Each side is available only when its interval is cubic. **Linked** applies
the next change to both sides. Clear it to adjust one side independently.
**Flat** sets both slopes to zero. **Auto** recomputes them from neighboring
keys and flattens turns and the ends of a cubic run.

Manual slopes can overshoot. Cubic rotations interpolate unwrapped local XYZ
angles. Near a Y rotation of ±90 degrees, use **ease** or **linear** for a
predictable quaternion path.

#### Transform selected keys

Select keys and use **Transform** in the Inspector. **-1f** and
**+1f** nudge immediately. For a larger edit, choose **First** for the
earliest key, **Center** for the midpoint of the selected time and value
ranges, or **Playhead** for the current frame and its sampled value.

**Time scale** and **Value scale** scale around the pivot, then **Frame offset**
and **Offset** apply offsets. Set **Time scale** to 2 to double the spacing
or **Value scale** to -1 to mirror values around the pivot. Time scaling must be
positive. Key times round to whole frames. **Apply** creates one undo step.
A collision or an out-of-range key rejects the whole edit.

In **Axis**, a selection across curves shares one time pivot. Value scaling
uses each curve's own first selected key, value range midpoint or playhead
sample. In **Pose**, time changes move XYZ together. Manual slopes scale
with the value and time factors. Selections containing IK targets or
contacts support frame offsets only.

Save the project to keep editable keys and tangents. The editor imports
motion NPZ versions 1 through 5. BVH files contain the motion with your
edits applied.

## Edit or retarget a motion

In **Motion Tools**, select a visible skeletal clip and choose **Edit Motion**
to start editing at the current frame. Under **Editing**, choose **Open for
Editing...** for a BVH, FBX, or saved NPZ project. When no skeletal clip is
loaded, **Edit a Walk** starts a sample project.

Save motion edits before changing the BVH or FBX unit (**m**, **cm** or **mm**).
Changing units reloads the clip and clears undo history.

Skinned characters start in **Both**. You can switch views during a drag
preview without changing the pose. In **Mesh**, use the **Joint** list to
select a different joint. In **Skeleton** or **Both**, you can also click a
joint in the viewport.
Type part of a name in **Joint** and press **Enter** to select the first
match. **IK** moves a joint and
adjusts its chain, **FK** rotates the selected joint, and **Root** moves the
whole character. **Inspector** shows joint position, local rotation and constraints.
**Pose key** reports a complete rotation or root position key. **Axis keys**
highlights the independently keyed axes at the same frame. IK targets and pins
appear under **Constraints** and can exist without either kind of key.
Expand **Solver** for IK settings. Use **Timeline** for Pose and Path keys,
Undo and Redo. In a narrow **KE** timeline, open **Key tools...** beside
the view selector for key actions, history and curve settings.

At the bottom of **Motion Tools**, use **Save project** for the scene and
editable motion. Choose **Export... → Export BVH...** to save the motion
with your edits applied. Other themes show **Export BVH** directly. **Ctrl+S** asks
for a path on the first save and updates that project on subsequent saves.
Use **Ctrl+Shift+S** to save a separate copy and continue editing it.

Starting or resuming an edit opens **Timeline**. The initial edit range
covers frames 0–60 or the whole clip if shorter. For later starting frames,
the range shifts to include the current frame. Adjust the bounds under
**IK path** or choose **Full clip**. Choose **Include frame** to
extend the range when placing a new IK target outside it.

After dragging a joint, review the pose and choose **Apply** or **Cancel**
in the KE viewport or **Motion Tools**. If **Motion Tools** is closed, the
actions also appear in **Timeline**. With the viewport focused, **Enter**
applies the preview and **Backspace** cancels it even if **Timeline** is closed.

### Review a change

Select a joint and use the comparison controls above the viewport.
On narrow **KE** viewports, open **Compare** to see the same controls. Switch between
**A Original** and **B Edited** at the same frame or during playback. The
camera and playhead stay in place when you switch. A hides the edit handle.
The timeline still targets the edited clip and an edit returns the view to B.
**Overlay** draws the original skeleton over the result. Check the selected
joint's position and local rotation changes in **Inspector**.

- Turn on **Ghosts** and set **Frames** to see the preceding and following
  poses at that distance. The two labels show the actual frame numbers.
  Ghosts stop at the ends of the clip.
- **Trajectory** traces the selected joint up to one second before and
  after the playhead. Hover over a dot for its frame. Turn it off to
  pick editable **IK** path points again.
- In **IK** mode, **Show path** under **IK path** controls the selected joint's path
  during playback and while paused. Use **Full clip** to extend the edit
  range to the entire motion. The path is hidden in **A Original** and
  while **Trajectory** is on.
- **Clean playback** hides the handle, IK targets and comparison overlays
  while playing. Pause to restore them. **Show path** and **Foot contacts**
  stay visible when enabled.

### Save and resume

Choose **Back to Viewer** to pause editing and return to the viewer's frame
and camera. **Close Editing** releases the preview and keeps the motion,
edits and history in the project. Choose **Resume Editing** to continue.
**File → Remove Motion from Project** removes the editable clip.
**File → Import Motion for Editing** replaces it while keeping the scene.
If the clip has unsaved changes, choose **Save**, **Replace** or **Cancel**.

The project stores the original motion, rig and edits. It links to the FBX for
the mesh and materials. Keep the FBX and its textures with the project.
If the FBX is missing or its rig has changed, the project opens with the
skeleton. BVH exports contain motion and a skeleton only.

### Retarget a motion

In **Retarget**, select **Angle** or **Robot IK**. Load the source motion
and target, or open a saved pair configuration. Use **Fit to View** to
center the visible subjects. In a narrow viewport, open **Retarget view...**
to find it. See [Motion Retargeting](../animation/RETARGETING.md) for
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
poses from before the simulation.

### Preview in a Y-up studio

Use `--studio` to open **Animation** with a Y-up floor and studio lighting.
The editor starts maximized unless you specify `--width` or `--height`.

```bash
python python/tools/kangengine_editor --studio
python python/tools/kangengine_editor --studio --motion walk.bvh
python python/tools/kangengine_editor --studio --articulation walk.npz --model robot.xml
python python/tools/kangengine_editor --studio --motion walk.bvh --headless --screenshot preview.png
```

The studio creates a new scene. To preview motion in an existing scene with
its own up axis, use `python python/tools/kangengine_editor robot.kscene --workspace Animation`.

## Use editor add-ons

Open **Settings → Add-ons** to manage extra panels and workspaces. Only
enable add-ons you trust. They run with your permissions. Opening a project
never enables an add-on.

### Add a folder or install a package

- **Folder** — Choose **Add Folder** and select the project folder that
  contains `addon.py` or `pyproject.toml`. Registration reads the folder
  without running the code. Install any dependencies in the editor's Python
  environment. You can keep the add-on itself in its folder.
- **Wheel** — In the same Python environment as the editor, run
  `python -m pip install path/to/addon.whl`. Check the package name,
  version and location in **Settings → Add-ons**.

Review the source path, check **Enable on next start** and restart the
editor. Select the new workspace at the top of the window or open its
panels from **View**. In a narrow KE window, open the workspace selector
to see all workspaces. Other themes may show **More**.

To enable an add-on for one session, pass `--enable-addon ID` when
starting the editor. Repeat the option for each additional add-on.

### Disable or remove an add-on

Uncheck **Enable on next start** and restart the editor. **Open Folder**
shows the source files. **Remove** forgets a registered folder and its
permission without deleting files or interrupting the current session.
Use **Forget source** for a missing local file.

If two sources use the same ID, remove the duplicate and enable the one
you want. Registering the same folder as an editable installation keeps
its enabled setting.

See [Editor add-ons](EDITOR_ADDONS.md) to build your own tools or
[Add-on project data](EDITOR_PROJECT_DATA.md) to recover a project that
uses an unavailable add-on.

## Frame and save a render

Open **Rendering**. The **Output** and **Settings** tabs are at the top
left, with **Camera View** and **Result** below. To reopen these panels,
use **View**. The menu and older layouts use the full names **Render Output**,
**Render Settings** and **Render Result**.

1. In **Output**, choose a folder, a base name without the extension,
   and an image size. **Custom** accepts 2 to 8192 pixels per dimension.
2. In **Camera View**, select **Viewport Camera** or a scene camera.
   If the panel is short, open **Framing...** for the camera controls.
   **Match output** fits the preview to the chosen aspect ratio. **Lock view**
   holds the shot while you move around the scene. **Thirds** draws preview
   guides that stay out of the saved image.
3. To keep a viewpoint in the scene, use **New from View**. For an existing
   camera, use **Inspect** to edit the lens or **Apply Viewport Camera** in
   **Inspector** to copy the current viewport position, orientation, and lens.
4. In **Settings**, choose a shadow and bloom quality preset, then
   adjust exposure, tone mapping, gamma, shadows, and background. Edit lights
   and materials in **Inspector**. Use **View → Renderer Debug** for culling,
   bounding boxes, draw calls, and GPU statistics.
5. Return to **Output** and choose **Save PNG**. The camera image
   excludes debug drawing, IK handles and motion trails unless you enable
   **Include debug**. If the name is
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

1. Load a motion and optionally set a loop with **Timeline → Range**. In **Output**,
   choose **MP4** or **PNG Sequence** and set the output **FPS**.
2. Under **Frame range**, check **Range**. The default follows the loop
   range when one is set and uses **Full Motion** otherwise. Choose **Custom**
   to enter **Start** and **End** without changing the playback loop.
3. Set **Step** to the interval between source frames. With a range of 45–50
   and a step of 2, the editor saves frames 45, 47, and 49. Check the frame
   count, duration, and playback speed before choosing **Render Animation**
   at the top of **Output**.

If MP4 playback would be faster or slower than the source, choose
**Match source speed** below **Render Animation** to set the output FPS
to the source FPS divided by **Step**. For a 30 FPS clip with a step of 2,
this sets the output to 15 FPS. Live recording shares this FPS setting.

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

Select **Result** beside **Camera View** to inspect the last successful
camera export. A still shows the saved PNG. An animation shows the last frame
written to the sequence or encoded in the MP4. The frame number refers to the
source timeline. The editor loads the image when you view it.

Render the same frame of the same motion again and switch between **A Latest**
and **B Previous** to compare changes. A narrow panel shows **A** and **B**.
You can also compare two stills.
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

Open **Settings → Preferences** with **Ctrl+,** (**Cmd+,** on macOS).
Under **Interface**, choose **KE**, **Dracula**, **Dark**, or **Light** and
adjust UI scale, font size, and tooltips. The editor and standalone C++
and Python apps all default to **KE** at 14 px. A saved theme or font size
takes precedence. **Restore Defaults** returns the theme to **KE**.

**Navigation** controls camera speed, sensitivity and mouse direction.
**Display** controls VSync, the FPS counter and the **FPS limit** for
the editor window. Choose 30, 60, 90, 120, or 144 FPS,
or select **Unlimit** to remove the cap. VSync still applies. The FPS limit
does not change the physics time step. **Viewport** controls selection
outlines, transform gizmo size, and the view axes.

Changes made in **Settings** are saved automatically. Settings supplied
by a running app and changes in debug panels last only for that session.
**Restore Defaults** asks for confirmation and leaves scene and motion
data intact.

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
