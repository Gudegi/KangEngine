# Timeline keys

## Move a pose key and reopen the project

Choose **Edit a Walk** on the [start screen](../SCENE_EDITOR.md). **KW Walking** opens in **Mesh** view.

**1. Key the pose.** In **Timeline**, enter `24` in the box before `/ 210` and press **Enter**.
Choose **Keys → Key pose**. On narrow windows, look in **Key tools...**.

![KW Walking with a diamond on the Pose track at frame 24](../../images/editor/key24.png)

**2. Move the key.** Drag the diamond on **Pose** from 24 to 29.
Check the +5 offset before releasing. **Undo** moves the diamond back to 24
while the playhead stays at 29. Hover over the diamond to verify its frame.
Choose **Redo** or repeat the drag.

![Pose marker moved five frames to frame 29 in the Keys timeline](../../images/editor/key29.png)

**3. Save and reopen.** Choose **KE → File → Save Project As**. In **File Name**,
select all (**Command+A** on macOS, **Ctrl+A** on Linux), replace
`untitled.kproj` with `KW.kproj`, and click **OK**.

Wait for **Saved**, then open `KW.kproj` via **KE → File → Open Project**.
Choose **Resume Editing** and seek to frame 29. The diamond should still be there.

![KW.kproj after resuming editing with the Pose key at frame 29](../../images/editor/reopened.png)

Continue to the [Graph Editor](GRAPH_EDITOR.md) to edit one axis.
An [exported BVH](MOTION_EDITING.md#export-bvh) stores sampled poses without editable keys.

## Navigate the timeline

Click or drag the ruler to pause and seek. In the viewer you can also drag
on the clip itself. For an exact frame, enter its number in **Current frame** and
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
