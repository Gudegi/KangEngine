# Motion Retargeting

**Related API** · {py:obj}`animation.AngleRetargetProcessor <kangengine.animation.AngleRetargetProcessor>` and {py:obj}`animation.IKRetargetProcessor <kangengine.animation.IKRetargetProcessor>`

Use **Retarget** in the [Scene Editor](../tools/SCENE_EDITOR.md) to transfer
motion from a character to another skeleton or a robot.
See [Mixamo to KW5](../tools/editor/MOTION_EDITING.md#retarget-a-motion) for a worked example.

![Mixamo Capoeira and the retargeted KW5 pose at frame 35](../images/editor/mixamo-kw5.png)

| Method | How it transfers motion | Output |
| --- | --- | --- |
| **Angle** | Copies local joint rotations between the joints you match. | BVH |
| **Robot IK** | Finds robot poses that follow the motion using your link mappings and constraints. | NPZ |

## Check two conversions

Run the [two-clip example](LOAD_MOTION.md) with the repository G1 mapping.
It saves a separate source profile from `first.bvh` and converts both clips
with `sample_angle_retarget.json`.

Open `second_retargeted.bvh` in the [motion viewer](../tools/editor/MOTION_VIEWER.md)
in meters. Check for 12 frames at 30 fps, Y-up. Forward travel should be
about 0.0448 m for the first clip and 0.0896 m for the second.

For Robot IK, install the optional Pyroki dependency group in the source
environment. Run in a **new** directory. The first solve compiles JAX kernels.

```bash
uv sync --project python --inexact --group pyroki
python python/examples/animation/retarget_roundtrip.py motion-ik --ik
```

The script reuses `sample_ik_retarget.json` for `first.npz` and `second.npz`.
It loads each trajectory with the G1 layout. For this floating-base robot,
`q` is `[12, 36]` and `qd` is `[12, 35]`. Expect finite values, Z up
and forward travel along +X. The optimizer need not reproduce the source
distance exactly. Contact detection is off for this synthetic movement.

If a mapping rejects the second file, compare joint names and parent order
against `first.bvh`. A changed hierarchy needs its own configuration.
If the checkout moves, regenerate the example. Its saved pair points to
the absolute target profile in that checkout.

## Demos

| Angle retargeting | IK retargeting |
|---|---|
| [![Angle retargeting demo](https://img.youtube.com/vi/G91RUK9cr9I/hqdefault.jpg)](https://youtu.be/G91RUK9cr9I) | [![IK retargeting demo](https://img.youtube.com/vi/Lnh4u59aO7M/hqdefault.jpg)](https://youtu.be/Lnh4u59aO7M) |

## Create a config

Open **Retarget**, choose **Angle** or **Robot IK** and load a source motion.
Open a saved pair configuration to reuse a mapping, or choose a target to
start a new one. You can also select the method at launch.

```bash
python python/tools/kangengine_editor --retarget angle
python python/tools/kangengine_editor --retarget ik
```

Use `--motion` for the source clip and `--config` for an existing pair.
For a new Angle pair, use `--model` for the target skeleton.
Use `--output` to preset the motion export path in Angle or the pair configuration
path in IK. Save from the editor when ready.

### Check the source

Set the source axes to match the file. Robot IK expects a target with Z up
and X forward. The editor converts the source motion to the target axes.

If the source looks too large or too small, select its file unit (**m**, **cm**
or **mm**) before calibrating.
Reimporting clears the result and undo history. Angle saves the unit with
the source profile. In Robot IK, the change applies only to the current clip.

If a BVH has an extra parent above the skeleton root, enable **Source has
armature joint**. Its only child, such as `Hips`, becomes the motion root.
The source profile saves this choice for later conversions.

### Map and preview the motion

- **Angle** — Choose **Auto-map joints** and check the pairs. Under
  **Pose**, choose **T-Pose** or **A-Pose (30°)** to align the arms.
  This changes the retarget pose and preserves the original bind pose.
  The presets do not enforce robot joint limits. Choose **Preview full motion**.
- **Robot IK** — Match source joints to robot links. Choose **Preview frame**
  to check one pose, then **Solve full motion**. If you solve a range, the
  timeline marks the original frame numbers and jumps to the first solved
  frame. The loop range stays unchanged.

In **Result**, choose **Side by side** or **Overlay**. Use the eye beside
each subject to hide or show it. **Fit to View** centers the camera on the
visible subjects. In a narrow viewport, open **Retarget view...** for these
view controls. Enable **Show root paths** to compare travel.

Choose **Save motion...** to export the full result or **Save excerpt...**
for a partial result. In Angle, choose the coordinate system under **BVH
output** before saving. Robot IK saves an `ArticulationMotion` NPZ.

### Reuse a mapping

Choose **Save config...** to keep the mapping for other clips with the same
joint names and hierarchy. Loading another clip clears the previous IK
result and keeps the mapping. If the source reference is missing, open a
compatible clip and save the configuration again.

Keep the referenced files together when moving a configuration. The
included examples are under `assets/retarget/`.

| File | What it stores | Folder |
| --- | --- | --- |
| Source profile | File format, axes, units, reference skeleton and armature setting | `motions/` |
| Target profile | The target skeleton or robot and its settings | `angle/targets/` or `ik/targets/` |
| Pair configuration | Joint or link pairs, poses, scale, offsets, weights and constraints | `angle/pairs/` or `ik/pairs/` |

## Headless conversion

Use a saved configuration to convert one motion without opening a window.
Keep the reference motion and target files available.

```bash
python \
  python/tools/animation/angle_retarget_motion.py \
  --config character_angle_retarget.json \
  --input walk.bvh \
  --output walk_kw.bvh
```

To convert a folder, specify the input and output folders and a filename suffix.

```bash
python \
  python/tools/animation/angle_retarget_motion.py \
  --config character_angle_retarget.json \
  --input-dir motions \
  --output-dir retargeted \
  --suffix _kw
```

For Robot IK, use a robot pair configuration and an NPZ output file.

```bash
python python/tools/animation/ik_retarget_motion.py \
  --config character_ik_retarget.json \
  --input walk.bvh \
  --output walk_retargeted.npz
```

## Python API

Use the same configuration for a single clip or several clips. Angle writes
BVH files using the output coordinates saved in the configuration.

```python
from kangengine.animation import AngleRetargetProcessor

processor: AngleRetargetProcessor = AngleRetargetProcessor(
    config_path="character_angle_retarget.json"
)
processor.process_file(input_path="walk.bvh", output_path="walk_retargeted.bvh")
processor.process_files(input_paths=["run.bvh", "jump.bvh"], output_directory="retargeted")
```

Use `IKRetargetProcessor` for a robot motion.

```python
from kangengine.animation import IKRetargetProcessor

processor: IKRetargetProcessor = IKRetargetProcessor(config_path="character_ik_retarget.json")
processor.process_file(input_path="walk.bvh", output_path="walk_retargeted.npz")
```
