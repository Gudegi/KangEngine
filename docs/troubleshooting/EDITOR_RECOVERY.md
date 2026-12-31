# Gizmo is disabled
Stop physics, select **Edit** and click an object in **Scene Graph**.
Inspect mode only picks. A physics buffer controls a simulated instance,
so edit its source pose or reset it in the simulation.
**Check the fix** by translating an authored cube and checking the local
values in **Inspector**. Undo to restore the starting pose. See
[scene editing](../tools/editor/SCENE_EDITING.md).

## Linked USD source moved

Keep the project and locate the original USD file and referenced assets.
Restore their relative paths or follow [project recovery](../tools/editor/PROJECTS.md).
Use a new project name until you have verified the restored scene.
**Check the fix** by reopening the saved project and checking the meshes,
materials and one edited transform.

[All symptoms](INDEX.md)
