# Motion viewer

In **Animation**, choose **Preview walk** to load **KW Walking**.
Press **Space** to play or pause. Choose **Edit Motion** to [key the pose](TIMELINE.md).

![KW Walking in Mesh view at frame 35 with Edit Motion available](../../images/editor/kw-preview.png)

## Preview and compare motions

Choose **Open motion...** for your own BVH or FBX, or pass it with `--motion`.

```bash
python python/tools/kangengine_editor --motion walk.bvh
```

For a motion paired with an MJCF or URDF model, choose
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

Keep inspecting the current preview during background loads.

- **Motion Viewer and Motion Editor** load BVH and FBX character clips, including Angle sources and targets and Robot IK sources.
- **Motion Editor** also loads saved NPZ clips and linked FBX skins.
- **Motion Viewer** replaces the clip in its original row even if you select another row.

Choose **Cancel** or press **Esc** to keep the current clip.
Starting another load, editing the clip being replaced, or unloading it
also cancels the request.

For KW Walking or a skinned FBX, choose **Mesh** for the character,
**Skeleton** for the joints and bones, or **Both** to see the joints through
the mesh. The viewer starts in **Mesh**. BVH and motion-only FBX clips
show the skeleton.

The viewer aligns the robot's lowest mesh point to the floor at the first frame.
The offset stays fixed throughout playback so jumps remain visible.

- **Space** in the viewport or **Timeline** toggles playback. With **Loop** off, playback stops at the final frame.
- **Shift-drag** the ruler in either direction to preview a loop. Release to enable **Loop** and pause on the first frame, or press **Esc** to cancel.
- Enable **Loop** and open **Range** to set inclusive bounds. Clear **Loop range** or choose **Range → Full Clip** to loop the whole clip.
- **Focus → Fit clip** zooms out without changing the loop.

Click the speed readout (e.g., **1.00x**) for the slider and presets.
Other themes show **Fit clip** and **Presets** when space permits.
Hover over the frame count for elapsed time, duration, and frame rate.

Drag the **Tracks** divider to make room for clip names or the top of **Timeline**
to resize tracks. In **Curves**, use **Maximize** and **Restore** for the
full graph editor. Closing **Timeline** preserves time, speed, and loop settings.

Previews follow the scene's up axis. Saving excludes preview objects.
Opening another scene clears them.

### Compare a mirrored clip

**1. Inspect a pose.** Open a skinned FBX and seek to frame 35. This example
uses Mixamo `Capoeira.fbx`, supplied separately.

![Capoeira.fbx in Mesh view at frame 35 of a 104-frame clip](../../images/editor/preview.png)

**2. Compare two clips.** Enable **Foot contacts** and choose **Mirrored**
on the first clip. Use **+** to open the same file again.
At frame 35, compare the feet. Use **Placement** to line
up the characters if one is closer to the camera.

![Mirrored Capoeira with foot contact markers on the left and the original pose on the right at frame 35](../../images/editor/compare.png)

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
