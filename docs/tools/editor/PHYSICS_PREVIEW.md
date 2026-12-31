# Physics preview

## Run Ball Drop

1. On the [start screen](../SCENE_EDITOR.md), click **Ball Drop**. Select **Ball** in **Scene Graph**. The center starts at Z = 2.6 m.
2. Click **Play Physics** in the top bar. In **Simulation**, the ball falls and the inspector becomes read-only. Watch Z decrease.
3. Click the square **Stop** button. Verify Z returns to 2.6 m and the object is editable. Pause keeps the current state. If Play appears to do nothing, check that the simulation is running and inspect the Z value over several frames.

![Ball Drop with a yellow ball suspended over three stacked blocks](../../images/editor/ball.png)

**1. Before Play.** Locate the triangle on the top bar and the height under World transform.

![Physics Inspector shows Preview active as the falling ball hits the stack](../../images/editor/playing.png)

**2. During Play.** Use the square Stop button to restore the start pose.

## Build a physics test scene

Start a **New Project** and choose a shape from **Add**. Enter dimensions
in scene units. New projects use meters with Z up. Each shape gets a unique
name in **Scene Graph**. Stop physics before adding or editing objects. Linked USD
scenes keep their original hierarchy and disable **Add**.

1. Choose **Floor** and click **Create**. The top face is at height zero.
2. Choose **Stairs**. The base center positions the entire flight. Each
   step rises toward positive X. The default five steps rise 0.16 m each,
   so the top tread is 0.8 m above the floor.
3. Optionally, choose **Box** and set center X to -1.7 to place an obstacle beside the
   stairs. Box dimensions are full side lengths.
4. Choose **Sphere** and set center X to 0.64 and Z to 2.0. Keep the default radius
   of 0.15 m and **Dynamic**. Click **Create**, then **Play Physics**.
   The sphere should land on the top tread with its center at Z = 0.95 m.
5. Use **Stop** to restore the starting poses. Save the layout with
   **File → Save Project**.

**Static** creates a fixed collider. **Dynamic** lets a box or sphere move
under gravity. **Visual only** creates geometry without collision. To move
all steps together, select the **Stairs** parent in **Scene Graph**. Each child
has its own box geometry.

![Sphere above the highest tread at Z 2 meters](../../images/editor/stairs.png)

**3. Before the drop.** Check X = 0.64 and Z = 2.0 in the Inspector.

![Sphere resting on the top tread with center at Z 0.95 meters](../../images/editor/landed.png)

**4. Check contact.** The tread height plus radius is 0.8 + 0.15 = 0.95 m.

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

## Preview physics

Hide or unload all motion clips to return the controls to scene physics.
For scenes with physics bodies, press **Enter** to play or pause and **Space**
to pause or step. **Stop** restores the original poses and unlocks editing
and saving. Try the [ball drop](../../simulation/RIGID_BODIES.md#preview-scene-physics)
if you don't have a scene yet.

The editor uses PhysX by default. To run a Z-up scene with Newton XPBD on CPU,
[install Newton](../../NEWTON.md#install) and select it at startup.

```bash
python python/tools/kangengine_editor robot.kscene --backend newton
```
