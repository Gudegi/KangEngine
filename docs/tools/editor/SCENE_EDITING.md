# Scene editing

Open **Layout** and create a sphere. Select its name on the right to inspect
its transform. If a padlock blocks a change, [check the editing mode and source](../../troubleshooting/EDITOR_RECOVERY.md).

![Selected sphere above stairs with Scene Graph and transform controls on the right](../../images/editor/stairs.png)

**1. Select Sphere.** Use the Inspector to check its height in world space before you start physics.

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
