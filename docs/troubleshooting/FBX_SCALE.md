# FBX scale
Measure the distance between two known joints. If a character is a hundred
times too large or too small, check the file unit. From 0.4, the FBX
default converts file units to meters. Remove a second centimeter conversion
or use the [legacy settings](../CHANGELOG.md) for an older pipeline.
Reload the file. **Check the fix** by measuring a one-meter reference span
in the [asset viewer](../scene_rendering/LOAD_ASSETS.md).

## Axis or rotation is wrong

Check the source up and forward axes in [Retarget](../animation/RETARGETING.md).
Convert a Y-up skeleton to a Z-up target once. If even the rest pose rotates,
compare the array order with the [quaternion convention](../API_OVERVIEW.md).
The identity is `[1, 0, 0, 0]` for WXYZ and `[0, 0, 0, 1]` for XYZW.
**Check the fix** by inspecting the feet and forward direction in the
reference pose, then scrub to another frame.

## Export BVH

If a clip reopens with the wrong heading or duration, compare the hierarchy,
root translation and frame rate before and after [export](../animation/LOAD_MOTION.md).
Use Angle for a skeleton clip and Robot IK for articulation NPZ. Open the
output with the same file units and axes. **Check the fix** by comparing
frame count and world root position at the first and last frames.

[All symptoms](INDEX.md)
