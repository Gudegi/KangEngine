# Reset position
If the box moves but the cache still reports its old height, compare
`boxes.get_root_pose()[0]` with `boxes.get_root_pos()` before stepping.
The [16-environment example](../simulation/MULTI_ENV.md#reset-and-read-all-16-positions)
shows both readings.
If the reset was queued, call `world.apply_resets()`. After an immediate
CPU reset call `world.refresh()` before reading the cache. Use
`viewer.sync()` for drawing. Include the environment origins in world poses.
**Check the fix** by comparing both results to all 16 XYZ targets at
0.8 m. See the [update order](../simulation/STATE_AND_RESET.md).

## GPU gains have the wrong shape

For [explicit GPU PD](../advanced/PHYSX_GPU.md), check the DOF count and target shape.

- Supply one `kp` and one `kd` per DOF in simulation order. Scalars are invalid.
- Keep targets contiguous and float32 on the simulation GPU.
- Initialize GPU mirrors after creating the actors.

**Check the fix** with a small target in one environment. Step once and
compare its GPU row with the [DOF example](../simulation/DOF_CONTROL.md).

[All symptoms](INDEX.md)
