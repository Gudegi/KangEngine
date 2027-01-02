# Motion editing

Start with [KW Walking](TIMELINE.md) or [open your own clip](MOTION_VIEWER.md).
For a skinned FBX, choose **Edit Motion** and switch to **Mesh**.

![Mixamo Capoeira in Mesh view with the right hand selected and its IK path visible](../../images/editor/mixamo-edit.png)

To transfer this clip to another character, see [Mixamo to KW5](#retarget-a-motion).

## Export BVH

Choose **Export... → Export BVH...** in Motion Tools. Reopen the file with **Open Motion** using the same length unit. Compare the first and last poses and the frame count. Save a [project](PROJECTS.md) too if you need the keys and rig later.

## Edit or retarget a motion

In **Motion Tools**, select a visible skeletal clip and choose **Edit Motion**
to start editing at the current frame. Under **Editing**, choose **Open for
Editing...** for a BVH, FBX, or saved NPZ project.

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

**Mixamo to KW5.** Open your own Mixamo FBX with
the included **Angle** mapping. Replace `Capoeira.fbx` with your file path.
Use an FBX with skin to see the character mesh. The wheel includes the
mapping under `kangengine/assets`.

```bash
assets=$(python -c 'from importlib.resources import files; print(files("kangengine") / "assets")')
python -m kangengine_editor --retarget angle --motion Capoeira.fbx \
    --config "$assets/retarget/angle/pairs/mixamo_to_kw5_angle_retarget.json"
```

![Mixamo and KW5 in the mapping view with 17 of 17 target joints paired](../../images/editor/mixamo-mapping.png)

**1. Check the mapping.** In **Joint map**, confirm that all 17 KW5 joints
are paired. For this clip the source unit is **cm**.

![Capoeira on the left and the KW5 result on the right at frame 35 with both tracks visible](../../images/editor/mixamo-kw5.png)

**2. Compare the motion.** Choose **Preview full motion → Side by side**.
At frame 35, compare the bent knee and the raised foot. This clip has
104 frames at 30 fps. Choose **Save motion...** to export the KW5 motion as BVH.

For a new mapping or a **Robot IK** solve, see [Motion Retargeting](../../animation/RETARGETING.md).

```bash
python -m kangengine_editor --edit walk.bvh
python -m kangengine_editor --retarget angle --motion walk.bvh --model target.bvh
python -m kangengine_editor --retarget ik --motion walk.fbx --config pair.json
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
python -m kangengine_editor --studio
python -m kangengine_editor --studio --motion walk.bvh
python -m kangengine_editor --studio --articulation walk.npz --model robot.xml
python -m kangengine_editor --studio --motion walk.bvh --headless --screenshot preview.png
```

The studio creates a new scene. To preview motion in an existing scene with
its own up axis, use `python -m kangengine_editor robot.kscene --workspace Animation`.
