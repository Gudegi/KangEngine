# Scene Editor

From the repository root, start with an empty scene or pass a file to open.
USD files require a build with USD support.

```bash
python python/tools/scene/scene_editor.py
python python/tools/scene/scene_editor.py robot.kscene
```

Use **File → Open** to switch scenes. Select an object in **Scene** to edit
its properties in **Inspector**. Use **File → Save As** to save a copy.

## Preview physics

For scenes with physics bodies, press **Enter** to play or pause and **Space**
to pause or step. **Stop** restores the original poses and unlocks editing
and saving. Try the [ball drop](../simulation/RIGID_BODIES.md#preview-scene-physics)
if you don't have a scene yet.

The editor uses PhysX by default. To run a Z-up scene with Newton XPBD on CPU,
[install Newton](../NEWTON.md#install) and select it at startup.

```bash
python python/tools/scene/scene_editor.py robot.kscene --backend newton
```
