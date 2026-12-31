# Graph Editor

Open the [KW Walking project](TIMELINE.md) and select frame 40.

**1. Read the root position.** Choose **Curves → Root → X** and leave
**Curve display** on **Axis**. The **Hips** X value should read `0.1480` m.

![KW Walking root position curves with Hips X at 0.1480 m on frame 40](../../images/editor/curves.png)

**2. Key the X axis.** Enter `0.30` in the value field and press **Enter**.
Look for a diamond at frame 40. **Undo** restores the original value.

![KW Walking with a new X key at 0.3000 m on frame 40](../../images/editor/adjusted.png)

## Edit individual channels and curves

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

### Work in the Graph Editor

In **Curves**, choose **Maximize** to put the channel browser, graph and
Inspector side by side. Toggle **Channels** or **Inspector** for more space.
**Restore** or **Esc** returns to the docked timeline with the current
selection and zoom. During a drag, the first **Esc** cancels the preview.

To edit two rotation axes on `LeftShoulder`, enable **XYZ** in **Axis**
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

### Reuse and align keys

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

Copy the X and Y keys on `LeftShoulder`, seek to the next contact
and choose **Paste L/R**. The keys appear on `RightShoulder`.
Unkeyed axes and the original clip remain available for further edits.
The clipboard belongs to the open document and survives Undo and Redo.
**Overwrite on paste** allows replacement at occupied destinations.
Locked channels, conflicting pins, merged keys and out-of-clip edits reject
the operation as a whole. Trajectory keys stay inside their solve window.

Left/right paste recognizes paired names such as `LeftShoulder` / `RightShoulder`,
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

### Find and compare channels

Use **Rig** to browse the skeleton or search by joint or property name.
Fold a joint to summarize its key times in one read-only row. Click the
summary label to expand it. **Focus** follows the current joint. **Keyed**
shows channels with keys. Click the pin icon to keep a channel in
both views. **Pinned** shows just those channels. Clear the search to resume the filter.

Pin **IK Target** for `RightElbow` and **Contact** for `LeftAnkle`.
Switch to **Pinned** and lock the contact before retiming the elbow.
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

### Choose what to preserve

**Axis** gives X, Y and Z independent key times, values, interpolation and
tangents. The counts next to **Axis** show how many keys each component has.
For example, key the X rotation of `LeftShoulder` at frames 18 and 46. Only X changes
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

### Shape a curve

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

### Transform selected keys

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
