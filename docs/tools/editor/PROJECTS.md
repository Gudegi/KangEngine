# Projects and exports

Use a `.kproj` to resume work. Export a scene to share geometry, or [export BVH](MOTION_EDITING.md#export-bvh) to play an edited motion elsewhere.

![Reopened KW.kproj with the KW model and the saved pose key at frame 29](../../images/editor/reopened.png)

**Reopen a motion project.** A blank viewport is normal while editing is paused.
Click **Resume Editing** and check the [Pose track](TIMELINE.md) before making another change.

If the project used USD, keep its source accessible. See [Recover a linked project](../../troubleshooting/EDITOR_RECOVERY.md).

## Save a project or export a scene

Finish any drag and stop physics and recording before saving.
From any workspace, **File → Save Project** writes the scene, viewport,
and one optional editable motion to `.kproj`.

- **Ctrl+S** (**Command+S** on macOS) saves the project.
- Add **Shift** for **Save Project As** to work in a copy.

You can keep editing during the background write. Changes made after
the snapshot remain unsaved.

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
- **File → Export Scene** writes a snapshot as [`.kscene`](../../scene_rendering/KSCENE.md) or a supported USD
  file. It includes the scene's animation tracks. To share the character
  motion with your edits applied, choose **Export... → Export BVH...** in
  **Motion Tools**.

Exports leave the project destination and save status unchanged. Retarget
configurations have their own save actions. When you switch projects or exit,
resolve each unsaved document separately. **Cancel** keeps the current work open.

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
