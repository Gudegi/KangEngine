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
BVH and FBX files and imports legacy NPZ motion projects for editing.
Try **Edit a Walk** to pose a joint or **Ball Drop** to run a simulation.
The desktop editor keeps the last four scenes, motion files opened for editing,
and projects in **Recent files**. Hover over a name to see its
path. **Clear** removes the list and leaves the files on disk.
Passing a file or an explicit workspace skips the start screen.
In the editor, **Esc** opens the exit confirmation when no tool or dialog
is handling the key. Press **Esc** again to cancel.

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
  file. It includes authored playback tracks. To share the evaluated motion
  separately, use **Export BVH**.

Exports leave the project destination and save status unchanged. Retarget
configurations have their own save actions. When you switch projects or exit,
resolve each unsaved document separately. **Cancel** keeps the current work open.

Select an object in **Scene** to edit its properties in **Inspector**.
Drag **Translation**, **Rotation (degrees)** or **Scale** to edit the local
transform. Read-only previews show world transforms.
In **Edit** mode, choose **World** or **Local** axes for moving and rotating.
Scaling always uses local axes.

Rigid bodies and their parent frames require unit scale. To resize only the
visual, scale a child mesh. This leaves the collider unchanged.
Expand **Object details** or **Selection details** for scene metadata.

A zero scale disables the gizmo for the object and its children. Set the
affected axis to a nonzero value in **Inspector**.

In a native scene, drag an object name in **Scene** onto its new parent.
To move it to the top level, drop it on **Root (/)** in the filter bar
while dragging. The object and its children keep their world transforms
at the current frame. The new parent controls subsequent motion and inherited
visibility. Stop physics first. Move rigs as a unit and move the parent
of an object with transform keys. Rigid bodies cannot be nested.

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
name in **Scene**. Stop physics before adding or editing objects. Linked USD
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
all steps together, select the **Stairs** parent in **Scene**. Each child
has its own box geometry.

### Resize a collider

1. Stop physics and select the rigid body in **Scene**. For stairs, select
   an individual step. Choose **Inspector → Rigid body → Edit colliders...**.
2. If the body has several colliders, choose a **Shape**. Enter full side
   lengths for a box, a radius for a sphere, or a radius and cylinder
   length for a capsule. The center stays fixed. Changing the thickness
   of a floor moves both its top and bottom faces.
3. A matching box or sphere offers **Resize matching mesh**. Clear it to
   change only the collider. Imported meshes, separate child visuals and
   compound bodies keep their geometry.
4. Click **Apply** to commit all dimensions together, or **Cancel** to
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
Check the project name in the menu bar. An asterisk marks changes to the
scene or editable motion since the last project save, even in another
workspace. Each scene, editable motion, retarget configuration and participating
add-on has its own history. The Edit menu identifies the action and its origin,
including changes made through MCP. One drag creates one entry. Press **Esc**
to cancel a preview before applying it.

Native scene history covers objects created with **Add** or **New from View**,
deletion from the **Scene** context menu, parent changes, collider dimensions,
local transforms, visibility, active state, manipulation policy, tint and
initial velocities.
Undoing a deletion restores the entire subtree, including inactive children.
A flight of stairs is one creation step. In **Layout** and **Simulation** the
shortcuts control scene history. When another tool owns the shortcuts, use the
**Scene** section of **Edit** for scene changes.

Linked USD history includes supported camera and light overrides.
Saving a project preserves the current Undo and Redo entries.
Undo can return to the saved state. Editing after Undo clears Redo. Reopening
a document starts a fresh history. File writes cannot be undone.

If you save with a pending pose, **Review in Animation** returns to the
preview. **Apply and Save** commits the pose and continues saving.
**Discard Pose** drops the preview and **Cancel** leaves it open.
Neither action writes the project.

Use the checkbox beside a motion preview in **Scene** to hide or show it.
Preview visibility leaves the object's active state and scene history unchanged.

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

### Preview and compare motions

To start in **Animation**, pass a BVH or FBX file with `--motion`.

```bash
python python/tools/kangengine_editor --motion walk.bvh
```

In **Motion Tools**, choose **Open motion...** or try **Preview walk**.
Previewing a clip leaves the source untouched and keeps it out of the saved project.
For a different scale, axis convention or FBX clip, expand **Import settings**
and choose **Load character** after changing the settings.

The desktop editor reads BVH and FBX character clips in the background in
Motion Viewer and Motion Editor, including Angle source and target files
and Robot IK source clips. Motion Editor also opens saved NPZ clips and
their linked FBX skins in the background. You can inspect the current preview
while the next file loads. Choose **Cancel** or press **Esc** to keep the
current clip. Starting another load replaces the pending request. Editing
the document being replaced also cancels its pending load.

For an FBX with a skinned character, choose **Mesh** for the character,
**Skeleton** for the joints and bones, or **Both** to see the joints through
the mesh. The viewer starts in **Mesh**. BVH and motion-only FBX clips
show the skeleton.

For robot playback, choose a model and motion in **Robot**, then select
**Load robot**. A character and robot can play side by side. Use **Show**
to hide either one and **Frame subjects** to refocus the camera.
The viewer aligns the robot's lowest mesh point to the floor at the first frame.
The offset stays fixed throughout playback so jumps remain visible.
With no scene selection, **Inspector** shows the shared playback time and
each visible clip's own frame and joint count.

Press **Space** in the viewport or **Timeline** to play or pause.
Shift-drag the ruler in either direction to preview a loop. Release to
enable **Loop** and pause on the first frame, or press **Esc** to cancel.
For exact bounds, enable **Loop** and open **Range**. Clear **Loop range**
there to loop the full clip again.
A loop includes both its start and end frames. Use **Fit clip** to show the
entire clip and **Presets** to select a playback speed. In a narrower
timeline, click the speed readout (for example **1.00x**) for the slider
and presets. Hover over the frame count to check elapsed time, duration
and frame rate.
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
3. To include edits, use the same export actions under **Project** or **File**
   in Motion Editor. They use the evaluated motion, including applied IK.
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
   the interval. Use **Full Clip** to clear the loop and **Fit clip** to zoom out.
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

### Navigate the timeline

Click or drag the ruler to pause and seek. In the viewer you can also drag
on the clip itself. For an exact frame, enter its number in **Frame** and
press **Enter**. Scroll over the frame to zoom, drag with the middle mouse
button to pan, and select **Fit clip** to see the entire motion again.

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
frame, destination and offset below the tracks. Release to commit one
undoable move. Use **Frame Selected** to zoom in on the selected keys or
**Frame Range** to focus the edit range without selecting keys.
A conflicting destination shows the reason and leaves the keys in place.
Press **Esc** during a drag to restore the previous frame and selection.

Choose **Play Selected** to loop from the first selected marker through
the last, including the end of a contact bar. A single point key includes
about a quarter second on each side, clipped to the motion. This replaces
the current playback range and turns on **Loop**. Choose **Full Clip** to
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
   shows the evaluated motion, including unkeyed frames. Diamonds mark
   authored keys. Hover to read the value or click the ruler to seek.
3. Leave **Curve display → Axis** selected to key individual components.
   Choose **Set Key** to use the current value and the **New keys** mode.
   For an exact value, type it in the timeline or **Inspector** and press
   **Enter**. Use **Insert Key** to keep the current shape. Both actions are
   also available by right-clicking empty space on the curve.
4. Drag a diamond horizontally to retime the key and vertically to adjust
   the active value. Hold **Shift** to constrain the drag to one direction.
   A group drag applies the same offsets to every selected key. The colored
   curve and pose preview the result. The faint line shows the previous curve.
   Release to commit one edit. The vertical scale stays fixed during the drag
   and through Undo and Redo. **Fit Values** fits the vertical scale to the
   visible frames. Choose **Fit clip** to see the entire motion on both axes.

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
the timeline or right-click a marker. The maximized graph also has a shortcut
bar. Use Command in place of Ctrl on macOS. Shortcuts apply while the
timeline or Graph Editor has focus and no text field is active.

| Shortcut | Action |
| --- | --- |
| Ctrl+A / Ctrl+Shift+A | Select all visible editable markers / clear selection. |
| Ctrl+C | Copy the selected authored keys, including interpolation and manual tangents. |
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
shows channels with authored keys. Click the pin icon to keep a channel in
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
motion for the active component. Only authored keys can be dragged.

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
legacy motion NPZ versions 1 through 5. BVH export contains the evaluated motion.

### Edit or retarget a motion

In **Motion Tools**, choose **Edit Motion** to start editing the loaded
skeletal clip at the current frame. You can also choose **Open for Editing...**
for a BVH, FBX, or saved NPZ project, or **Edit a Walk** to try a walking clip.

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
lists the independently keyed axes at the same frame. IK targets and pins
appear under **Constraints** and can exist without either kind of key.
Expand **Solver** for IK settings. Use **Timeline** for Pose and Path keys,
Undo and Redo. In **Motion Tools → Project**, use **Save project** for the
scene and editable motion or **Export BVH** for the evaluated motion. **Ctrl+S** asks
for a path on the first save and updates that project on subsequent saves.
Use **Ctrl+Shift+S** to save a separate copy and continue editing it.

Starting or resuming an edit opens **Timeline**. The initial edit range
covers frames 0–60 or the whole clip if shorter. For later starting frames,
the range shifts to include the current frame. Adjust **Edit range** under
**IK path** or choose **Full clip**. Choose **Include frame** to
extend the range when placing a new IK target outside it. After dragging a
joint, review the change and use **Apply** or **Cancel** in **Motion Tools**.
If that panel is closed, the actions appear in **Timeline**. With the viewport
focused, **Enter** applies the preview and **Backspace** cancels it even if
**Timeline** is closed.

#### Review a change

Select a joint, then use **Compare** above the viewport. Switch between
**A Original** and **B Edited** at the same frame or during playback. The
camera and playback clock stay in place. A hides the edit handle. The
timeline still targets the edited clip and an edit returns the view to B.
**Overlay** draws the original skeleton over the result. Check the selected
joint's position and local rotation changes in **Inspector**.

- Turn on **Ghosts** and set **Frames** to see the preceding and following
  poses at that distance. The two labels show the actual frame numbers.
  Ghosts stop at the ends of the clip.
- **Trajectory** traces the selected joint up to one second before and
  after the playhead. Hover over a dot for its frame. Turn it off to
  pick editable **IK** path points again.
- **Clean playback** hides the handle, path, IK targets and comparison
  overlays while playing. Pause to restore them. **Foot contacts** stays
  visible when enabled so you can check a loop in motion.

#### Save and resume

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

### Reuse the Animation controls

Use `kangengine_editor.ui` for controls that follow the current theme.
Create a `SearchPicker` once per list of names. Recreate it when the names
change. Its `draw` method takes and returns a zero-based selection index.

```python
from kangengine_editor import ui

names = ["Pelvis", "LeftHand", "RightHand"]
picker = ui.SearchPicker(names)


def draw_joint(joint_idx: int) -> int:
    ui.summary("Walk", names[joint_idx], badge="Preview", tone="warning")
    ui.field_label("Joint")
    return picker.draw("Search joints", joint_idx)
```

Use a caption to align a choice with the value column of `ui.property_row`.
For an unlabeled group, pass `stretch=True` to fill the panel. The default
is a compact toolbar group. Build rows inside the draw callback so they
respond to docking, font size and UI scale.

```python
def draw_preview(mode: str, path: bool, ghosts: bool):
    ui.section("Preview")
    mode = ui.choice("mode", ("IK", "FK", "Root"), mode, caption="Mode")
    row = ui.ButtonRow(("Path", "Ghosts"))
    path = row.toggle("Path", path)
    ghosts = row.toggle("Ghosts", ghosts)
    action = ui.actions("Reset", "Apply", primary="Apply")
    return mode, path, ghosts, action
```

`ui.actions` returns the clicked label or `None`. For independent tooltips
or disabled states, call `row.button(...)` for each item in order.
Use `ui.toggle("Foot contacts", enabled, action="Thresholds")` for a checkbox
with a related action. It returns the new state and whether the action
was clicked.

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
`draw_timeline()` for extra controls, `on_ray_picked(result)` for picks and
`draw_inspector(prim)` for properties. Keep workers in `poll()`, which runs
even while another tool is active. Clear transient overlays in `clear_debug()`.

Switch back with `editor.activate("Viewer")`. Calling
`editor.open_tool("Review")` resumes the existing document. Report pending
changes with `has_unsaved_edits()`. Call `editor.close_tool("Review")` to close
it. Unsaved work raises `RuntimeError` unless you pass `discard=True` after
confirmation. Stop physics and recording before changing documents.
Release workers in `close()`, including on failed setup or scene replacement.
The editor owns removal of the preview root.

### Load a motion in an add-on

Call `editor.open_motion_async(path)` to open a BVH, FBX or saved NPZ clip in Motion Editor.
It returns a job ID. For scripts that need the document immediately, use
`editor.open_motion(path)`.

To load an add-on's own preview, yield a native task from a generator.
The editor resumes the generator on the App thread when the result is ready.

```python
from pathlib import Path

import kangengine as ke


def load_preview(editor, path: Path, install) -> str:
    def steps():
        motion: ke.animation.SkeletonMotion = yield ke.asset.BVHLoader.load_motion_async(
            tasks=editor.loading.tasks, bvh_path=str(path)
        )
        install(motion)

    return editor.loading.start(path.name, steps())
```

The editor owns the shared task session and runs one file request at a time.
Pass `document=self.command_doc` to `start` in an editable tool to discard
the result if the user closes or edits the document. Keep scene changes
after the last yield so cancellation leaves the previous preview intact.

### Use the shared timeline in an add-on

Every `EditorTool` has `self.key_tracks` connected to its sequencer. Set the
motion first, then install markers in `setup()` or when your document changes.
Use inclusive frame pairs with a unique start frame on each track.

```python
self.sequencer.set_motion("Take", 120, 30.0)
self.key_tracks.set_tracks({
    "Notes": [(12, 12), (60, 60)],
    "Contacts": [(24, 36), (72, 84)],
})
```

For editable tracks, pass callbacks to `set_tracks()`. Each selected marker
is a `(track_label, start_frame)` pair. The editor handles selection, zoom,
drag feedback and cancellation.

- `validate(selection, delta)` checks a proposed frame offset without changing
  the document. Raise `ValueError` with a short reason to block the move.
- Optional `preview(selection, delta)` displays a temporary result when the
  offset changes. Restore the committed display on zero offset. The widget
  sends zero on cancellation, a rejected move or a return to the start.
- `move(selection, delta)` runs once on release. Submit a command with
  `self.command_doc.ui(...)` and refresh the markers in your install callback
  so Undo and Redo also update the timeline.
- `remove(selection)` handles **Delete** while the timeline has focus.
  Use the same removal command in this callback and your context menu.
- `menu(track, frame, selection)` draws right-click actions with
  `ui.menu_item(label, enabled=True)`. Empty space gives an empty selection.

Use `self.key_tracks.set_edit_range(first, last)` to display an edit range.
Use `self.key_tracks.frame_range(first, last)` to zoom to an inclusive
range without changing the selection or playback. The tool owns the rules
for what can move inside it.

To display a scalar curve, supply one evaluated sample per frame and the
indices of the editable keys. Refresh the curve when the evaluation changes.
This example uses the same 120-frame clip and a constant starting value.

```python
self.key_tracks.set_curve(
    "Weight", [1.0] * 120, [12, 60, 90], unit="kg", min_span=0.5,
    move=self.move_weight, validate=self.validate_weight,
)
```

Curve callbacks for validation, preview and moving receive
`(selection, frame_delta, value_delta)`. A curve preview returns one finite
sample per frame for nonzero offsets. Keep committed data unchanged until
release. Reuse the same `view_id` when refreshing a curve to retain its
vertical scale. Change it when switching between sources with identical
labels, units and axes. For numeric entry, pass `reveal_frame` to refit
the scale if that frame's new value falls outside the visible range.
Validate the proposed change without modifying the document, then submit
both offsets together in the move callback. Omit the move callback for a
read-only plot. Use `axis=0`, `1` or `2` for the theme's X, Y or Z color.
The optional `unit="deg"` breaks the line at jumps over 180 degrees.
The track and curve views share box selection, cancellation, deletion and
context menus. For exact input, `ui.curve_value(label, value)` returns
`(committed, value)` when drawn. Apply the result only on **Enter**.

#### Add a channel browser and comparison curves

Create a `ui.ChannelTree` once in `setup()`. Map stable IDs to unique display
paths. The last name is the leaf. Supply a new counts mapping when keys change.

```python
self.channels = ui.ChannelTree({
    "weight": ("Body", "Weight"),
    "balance": ("Body", "Balance"),
})
self.active = "weight"
self.counts = {"weight": 3, "balance": 1}
```

Draw it in a panel. Use the returned ID to select the active channel.

```python
focus = (self.active,)
clicked = self.channels.draw("channels", self.active, focus, self.counts, height=220)
if clicked is not None:
    self.active = clicked
```

`leaves(focus, counts)` returns filtered IDs. To build summary tracks,
use `folded_groups()` after `leaves()` to group IDs by collapsed path.
When refreshing `set_tracks()`, pass `activate` for row clicks and `locked`
with the **track labels** to exclude from editing. Translate channel IDs to
labels if they differ. The tree exposes `pinned` and `locked` as sets of IDs.

For a curve, pass a mapping from legend labels to `ui.CurveOverlay` objects.
Each needs one sample per frame. In this example, `self.activate_curve(label)`
switches the active component and refreshes the plot.

```python
self.key_tracks.set_curve(
    "Weight", self.weight, [12, 60, 90], unit="kg", move=self.move_weight,
    overlays={
        "Balance": ui.CurveOverlay(self.balance, frames=[24], unit="m"),
        "Source": ui.CurveOverlay(self.original_weight, unit="kg", reference=True),
    },
    activate=self.activate_curve, locked="weight" in self.channels.locked,
)
```

Reference curves never trigger activation. Pass `normalized=True` for
independent comparison scales. During a drag, call
`self.key_tracks.preview_overlay("Balance", samples)` from your preview
callback if the comparison also changes. Committing still uses the active
curve's move callback.

#### Use the Graph Editor in an add-on

Call `self.key_tracks.graph.button()` in an add-on panel to offer **Maximize**.
An `EditorTool` can implement `draw_graph_channels()` and
`draw_graph_inspector()` for the side panels. The editor draws the same
timeline in the center and manages restoration. Draw widgets inside the
callbacks without opening another window.

To edit several curves, give each a unique label and mark the additional
editable curves with `editable=True`. Keep reference data read-only.

```python
self.key_tracks.set_curve(
    "Wrist X", self.x, self.x_keys, unit="deg", axis=0,
    overlays={
        "Wrist Y": ui.CurveOverlay(self.y, self.y_keys, unit="deg", axis=1, editable=True),
        "Reference": ui.CurveOverlay(self.original_x, unit="deg", reference=True),
    },
    move=self.move_keys, preview=self.preview_keys, remove=self.remove_keys,
)
```

Each callback receives one selection of `(label, frame)` pairs. Preview the
additional curve with `self.key_tracks.preview_overlay("Wrist Y", samples)`
and return the active curve's samples. Commit the group in one command.
Use `select_curves()` for all editable keys or `select_curves({"Wrist Y"})`
for one curve. Use `selection_unit()` for numeric transforms. It returns
`None` for a mixed-unit selection. Exclude locked channels from editing by
leaving their overlays at the default `editable=False`.

#### Edit sparse channels in an add-on

Use a separate `ui.ScalarCurve` for each component. Keep the source samples
and authored keys separate. This example splits a cubic span on a 120-frame
clip, then evaluates it over a copy of the source.

```python
keys = {
    18: ui.CurveKey(18, -5.0, "cubic"),
    46: ui.CurveKey(46, 23.0, "cubic"),
}
curve = ui.ScalarCurve(keys.values(), angular=True)
for key in curve.insert(27, source_value=float(self.source_x[27])):
    keys[key.frame] = key

curve = ui.ScalarCurve(keys.values(), angular=True)
samples = self.source_x.copy()
covered = curve.apply(samples)
self.key_tracks.set_curve(
    "Wrist X", samples, keys, unit="deg", tangents=curve.spline.tangents(),
    tangent=self.commit_slope, preview_tangent=self.preview_slope,
)
```

Use `angular=True` for angles that wrap at ±180 degrees. The default is
ordinary scalar interpolation. `apply` updates a floating-point array in
place. For a motion generator, use `curve.keys` as sparse conditions and
`covered` as a per-frame mask of keys and interpolated intervals. A
`single` key covers only its own frame. Keep unmarked samples available as
reference context. Use `curve.covers(frame)` to test an individual frame.

#### Use tangents and precise transforms in an add-on

Create `self.tangents = ui.TangentControls()` and
`self.transform = ui.KeyTransformEditor()` once. For a 120-frame scalar
track, supply the slope at either end in units per frame. Use `None` for
automatic slopes. Refresh the curve when its data or link setting changes.

```python
import numpy as np

curve = ui.CubicCurve(
    [0, 119], [0.0, 1.0], incoming=[None, 0.01], outgoing=[0.02, None],
)
self.key_tracks.set_curve(
    "Weight", curve.segment(0, np.arange(120)), curve.frames, unit="kg",
    tangents=curve.tangents(), linked=self.tangents.linked,
    tangent=self.commit_slope, preview_tangent=self.preview_slope,
)
```

Both callbacks receive `(frame, side, slope)`. Side 0 is incoming and 1 is
outgoing. Return the updated samples from the preview callback. Restore the
original when it receives `slope=None`. Commit once on release. When linked,
update both slopes in your data so the evaluation matches the handles.

Draw `self.tangents.draw(curve.tangents()[frame], "kg", apply_slope)` for
a keyed frame. The callback receives `(side, slope)` with `side=None` for
both sides and `slope=None` for **Auto**. Call
`self.transform.draw(self.key_tracks.selection, apply_transform, unit="kg")`
to receive a `ui.KeyTransform` and the pivot name. Resolve the pivot in your
track, then use `transform.frame(frame, pivot_frame)` and
`transform.value(value, pivot_value)` to compute the new keys.

#### Add clipboard and snapping to an add-on

Attach `ui.KeyTools` once per document. The editor supplies the menu,
shortcuts, drag snapping and maximized toolbar. For scalar curves with
stable labels, store frozen `ui.CurveKey` records by `(label, frame)`.

```python
def read_keys(self, selection):
    return {address: self.keys[address] for address in selection}

def commit_keys(self, action, before, after, overwrite):
    self.command_doc.ui(
        "weights.edit", remove=list(before),
        keys=[dict(track=name, **vars(key)) for (name, _), key in after.items()],
        overwrite=overwrite,
    )
    return after.keys()

# During setup, after binding the add-on's weights.edit command.
self.key_tracks.tools = ui.KeyTools(self.read_keys, self.commit_keys)
```

The command receives the original addresses to remove and the complete
destination records. Validate locks and collisions on the candidate state
and install refreshed tracks in one transaction. Return the visible
`(label, frame)` pairs to select after installation. For changing labels,
use stable channel IDs in the clipboard and translate back on return.
Pass `flip(channel, key)` to return a reflected channel and key for **Paste L/R**.
For interval records, supply `duration(key)` in frames and
`place(key, first, reverse)` to reposition the entire interval.

#### Automate motion key operations

For motion automation, pass `frame`, `channel` (-1 for root, otherwise a
joint index) and `axis` (0, 1 or 2) to `motion.insert_key` to preserve shape.
With `motion.put_keys`, include `axis` for a scalar value and scalar slopes,
or omit it for a full pose value and XYZ slopes. Use `null` for automatic
`in_slope` or `out_slope` components. An axis key reference contains
`kind="axis"`, `frame`, `channel` and `axis`.
`motion.transform_keys` takes key references, `pivot_frame`, an integer
`frame_offset` and a positive `time_scale`. For value changes, select one
pose channel and pass `axis` (0, 1 or 2), `pivot_value`, `value_offset`
and `value_scale`. Offsets default to zero and scales to one.

Use `motion.paste_keys` for one transaction containing `keys` in the
`motion.put_keys` format and `targets` in the `motion.put_target` format.
Supply destination frames explicitly. Set `overwrite=true` to replace
occupied keys. For swaps or a nonuniform retime, use `motion.remap_keys`
and include the original `from_frame` in each destination record. For pins
this is the original target's `frame` inside the interval. These commands
operate independently of the UI clipboard.

#### Mirror a motion in an add-on

Use `editor.preview_motion(..., slot="skeletal")` to get the viewer controls
for a clip in stage coordinates. For a custom tool, create
`self.mirror = ui.MotionMirror(motion, preview=self.show_motion)` during
setup. The callback receives the full clip to display. Omit it for export
only. Set `remote=True` on the component to expose the mirror commands to MCP.

Pass `mirror=self.mirror` to `self.bind_commands(...)`. Draw
`self.mirror.draw(self.command_doc)` in the panel and call
`self.mirror.process_dialog(self.command_doc)` each UI frame to handle saving.
After installing a committed change on the same rig, call
`self.mirror.update(motion)` to invalidate the cached mirror.

#### Show foot contacts in an add-on

Use `editor.preview_motion(..., slot="skeletal")` for the viewer controls.
For a custom tool, create the component on the same motion and clock as
the preview. Set `up_axis=2` for Z-up motion. Set `remote=True` only if
MCP clients should be able to inspect and configure contacts.

```python
self.contacts = ui.MotionContacts(motion, self.sequencer, up_axis=1, remote=True)
self.bind_commands(state, install=self.install, contacts=self.contacts)
```

Draw `self.contacts.draw(self.command_doc)` in your panel. The shared
timeline adds read-only rows automatically. Use
`self.contacts.clicked_joint()` in `draw_timeline()` to handle a bar click.
Call `self.contacts.draw_overlay(self.editor)` in `draw_viewport_overlay()`.
For a placed character, pass `to_world=` with a function that transforms
the array of joint positions from clip to scene coordinates.

Call `self.contacts.update(motion)` when replacing samples on the same rig,
including inside a mirror preview callback. An add-on can use
`self.contacts.interval(joint, frame)` to get a source range with an
exclusive end, or `None` when the joint is free.

#### Compare two motions in an add-on

Use `ui.MotionReview` with matching skeletons and frame rates. Supply
parent indices in joint order, with a negative index for the root. The
following methods assume the tool has loaded two arrays of world positions
shaped `[frames, joints, 3]` and a selected joint index.

```python
def setup(self):
    self.sequencer.set_motion("Take", len(self.edited), self.fps)
    self.review = ui.MotionReview(self.parents, self.fps)

def draw_viewport_header(self):
    self.review.draw_controls()

def pre_render(self):
    clip = self.source if self.review.original else self.edited
    self.display_pose(clip[self.sequencer.current_frame()])

def draw_viewport_overlay(self):
    self.review.draw_overlay(
        self.editor, self.sequencer.current_frame(), self.source, self.edited,
        self.joint_idx, playing=self.sequencer.is_playing(),
    )
```

Implement `display_pose` using your visual. If positions are in motion space,
pass `to_world` to `draw_overlay` to convert the displayed points. Use
`self.review.clean_playback` and `self.sequencer.is_playing()` to hide your
own edit handles. **Play Selected** is built into the shared key timeline.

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

1. Load a motion and optionally set a loop with **Timeline → Range**. In **Render Output**,
   choose **MP4** or **PNG Sequence** and set the output **FPS**.
2. Under **Frame range**, check **Range**. The default follows the loop
   range when one is set and uses **Full Motion** otherwise. Choose **Custom**
   to enter **Start** and **End** without changing the playback loop.
3. Set **Step** to the interval between source frames. With a range of 45–50
   and a step of 2, the editor saves frames 45, 47, and 49. Check the frame
   count, duration, and playback speed before choosing **Render Animation**
   at the top of **Render Output**.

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
