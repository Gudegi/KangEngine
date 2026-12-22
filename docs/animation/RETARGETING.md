# Motion Retargeting

KangEngine provides `angle (local-rotation transfer)` and `IK (trajectory optimization)` retargeting.
Both workflows use three configuration levels:

- `MotionSourceProfile`: source format, coordinate system, unit scale, and
  reference skeleton/motion shared by one motion family.
- Target profile: target skeleton or articulation structure and target-wide
  properties.
- Pair config: the concrete source-to-target mapping, bind calibration,
  scale/offset, weights, and constraints.

```text
assets/retarget/
├── motions/        shared source motion profiles
├── angle/
│   ├── targets/    angle target profiles
│   └── pairs/      angle source-target pair configs
└── ik/
    ├── targets/    IK articulation target profiles
    └── pairs/      IK source-target pair configs
```

## Demos

| Angle retargeting | IK retargeting |
|---|---|
| [![Angle retargeting demo](https://img.youtube.com/vi/G91RUK9cr9I/hqdefault.jpg)](https://youtu.be/G91RUK9cr9I) | [![IK retargeting demo](https://img.youtube.com/vi/Lnh4u59aO7M/hqdefault.jpg)](https://youtu.be/Lnh4u59aO7M) |

## Create a config

> TODO: Add a detailed visual guide for the angle and IK editor workflows.

Open the **Retarget** workspace and choose **Angle** or **IK**. To select
the mode at launch, use either command below.

```bash
python python/tools/kangengine_editor --retarget angle
python python/tools/kangengine_editor --retarget ik
```

Use `--motion` for the source clip. For Angle, pass the target skeleton with
`--model`. For IK, pass the pair configuration with `--config`.
Use `--output` to preset the motion export path in Angle or the pair configuration
path in IK. Save from the editor when ready.

The IK editor expects a Z-up, X-forward target profile (`z_up_x_forward`).
Set the source axes to match the input file. The editor converts the source
motion to the target axes on import.

A source clip can be replaced without changing its motion-family profile or
pair config. Loading another clip clears the previous IK result. When you solve
a range, the timeline marks it at its original frame numbers and jumps to the
first solved frame. The loop range stays unchanged.

For angle retargeting, load source and target references, adjust
their bind poses, map joints, preview the result, and export the config.

The reference source contains a skeleton and a reference pose used to calibrate
the source and target bind poses. Motions processed later may be different
clips from the same family, but must use the same joint names and hierarchy.

Enable **Source has armature joint** when a BVH has a top-level container above
the actual skeleton root. KangEngine removes that container and promotes its
only child (for example `Hips`) to the motion root. The choice is stored as
`has_armature_joint` in the shared motion source profile and is also used by
headless jobs.

## Headless conversion

Convert one motion without opening a window:

```bash
python \
  python/tools/animation/angle_retarget_motion.py \
  --config character_angle_retarget.json \
  --input walk.bvh \
  --output walk_kw.bvh
```

Convert a directory:

```bash
python \
  python/tools/animation/angle_retarget_motion.py \
  --config character_angle_retarget.json \
  --input-dir motions \
  --output-dir retargeted \
  --suffix _kw
```

## Python API

```python
from kangengine.animation import AngleRetargetProcessor

processor = AngleRetargetProcessor("character_angle_retarget.json")
processor.process_file("walk.bvh", "walk_retargeted.bvh")
processor.process_files(["run.bvh", "jump.bvh"], "retargeted")
```

IK uses the corresponding processor and CLI shape:

```python
from kangengine.animation import IKRetargetProcessor

processor = IKRetargetProcessor("character_ik_retarget.json")
processor.process_file("walk.bvh", "walk_retargeted.npz")
```

IK output is saved as an `ArticulationMotion` NPZ.

```bash
python python/tools/animation/ik_retarget_motion.py \
  --config character_ik_retarget.json \
  --input walk.bvh \
  --output walk_retargeted.npz
```

Input motions are converted to KangEngine's internal coordinate system before
retargeting and converted to the config's output coordinate system when saved.
