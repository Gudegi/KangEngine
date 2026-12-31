# Load and Play Motion

**Related API** · {py:obj}`asset.BVHLoader.load_motion <kangengine.asset.BVHLoader.load_motion>`

## Play the KW walk

Run `python python/examples/view_motion.py` from the repository root.
The viewer applies all 211 frames of `Walking.npy` to the KW skeleton.

```{raw} html
<div data-ke-example></div>
```

## Play two generated clips

Run from the matching checkout root with a new output directory.
The script generates a skeleton and motion with NumPy, then loads,
converts, and reopens each file. No body model or dataset is required.

```bash
python python/examples/animation/retarget_roundtrip.py motion-demo
python python/tools/kangengine_editor --workspace Animation --motion motion-demo/second.bvh --motion-scale 1 --studio
```

In **Motion Tools**, open `motion-demo/second.bvh` in meters. Press Play,
then compare frames 0 and 11 in the frame field. The right elbow turns and
the pelvis moves 0.12 m along +Z, versus 0.06 m in `first.bvh`.
Both clips use Y-up at 30 fps.

If the figure looks tiny, [check the import unit](../troubleshooting/FBX_SCALE.md).
Continue with [pose visualization](VISUALS.md) and
[check the two converted files](RETARGETING.md#check-two-conversions).

## Load motion

BVH, FBX, and AMASS produce `SkeletonMotion`. AMASS also requires a matching
body model. For robot trajectories, see [Articulation Motion](ARTICULATION_MOTION.md).

```python
from pathlib import Path

import kangengine as ke

# BVH hierarchy and animation
bvh_motion: ke.animation.SkeletonMotion = (
    ke.asset.BVHLoader.load_motion(bvh_path="walk.bvh", scale=1.0)
)

# One animation clip from an FBX character
fbx_motion: ke.animation.SkeletonMotion = ke.asset.FBXLoader.load_motion(
    fbx_path="character.fbx",
    clip_index=0,
    fps=60.0,
)

# AMASS poses mapped onto a selected body-model skeleton
model_path: Path = ke.asset.smpl.repository_smplx_model_path(gender="neutral")
smplx_model: ke.asset.SMPLXModel = ke.asset.SMPLXModel.load(path=model_path)
smplx_body: ke.asset.SMPLXBody = smplx_model.create_body()
amass_motion: ke.animation.SkeletonMotion = ke.asset.AMASSLoader.load_motion(
    path="walking_poses.npz",
    skeleton_tree=smplx_body.skeleton_tree,
)
```

For FBX, `clip_index=-1` selects the longest animated take, or the longest
take if all are empty. To choose a take, including an empty one, use
`ke.asset.FBXLoader.load_animation_clip_infos(fbx_path=...)`. Animated takes
come first.

Each sample combines animation layers into root translation and local joint
rotations. Match skeletons by joint name because sibling order can differ.

FBX motion, skeletons, and skin bindings use meters and right-handed Y-up
axes by default. Pass `up_axis=ke.UpAxis.Z` for Z-up or `up_axis=None` to
keep the source axes. A numeric `scale` overrides unit detection. With
separate motion and bind files, omit `scale` to read each file's units
independently. Use the same target axes for both files and any external skeleton.
See [FBX mesh](../scene_rendering/LOAD_ASSETS.md#fbx-mesh) for unit overrides
and missing metadata.

Use `load_skeleton()` for the hierarchy. For the FBX bind pose, pass
`bind_pose=True` to `load_skeleton()` or `load_skeleton_async()`.
Use `parse()` when import diagnostics or source metadata are also needed.

```python
result: ke.asset.BVHImportResult = ke.asset.BVHLoader.parse(
    bvh_path="walk.bvh"
)
print(result.motion.num_frames(), result.frame_rate)
for warning in result.diagnostics.warnings:
    print(warning)
```

## Mirror a motion

Use the motion's own axes. The default Y-up convention reflects X.
For Z-up with X forward, pass
`coordinates=ke.animation.CoordinateSystem.Z_UP_X_FORWARD` to reflect Y.

```python
pairs = ke.animation.mirror_joint_pairs(fbx_motion.skeleton_tree)
mirrored: ke.animation.SkeletonMotion = ke.animation.mirror_motion(fbx_motion)
ke.exports.save_motion_bvh(path="character_mirrored.bvh", motion=mirrored)
```

The mirror exchanges paired joints such as `LeftHand` and `RightHand`,
`Hand.L` and `Hand.R`, or `L_hand` and `R_hand`. Center joints keep their
names and their rotations are reflected. The source and its skeleton stay
unchanged. Importing BVH into `SkeletonMotion` keeps only the root's animated
translation. Other joints use their fixed offsets even if the file contains
per-frame position channels. This applies to both original and mirrored output.

## Load motion while drawing

Use `BVHLoader.load_motion_async()` or `FBXLoader.load_motion_async()` with
the same file options as `load_motion()`. Keep the task until it finishes
and check it once per frame. The FBX motion loader skips meshes and textures.

```python
import kangengine as ke

class Viewer(ke.App):
    def setup(self):
        self.tasks: ke.tasks.BackgroundTasks = ke.tasks.BackgroundTasks()
        self.request: ke.asset.MotionLoadTask | None = (
            ke.asset.BVHLoader.load_motion_async(tasks=self.tasks, bvh_path="walk.bvh")
        )

    def pre_render(self):
        request = self.request
        if request is not None and request.done():
            self.request = None
            self.motion: ke.animation.SkeletonMotion | None = request.result()

    def cleanup(self):
        self.tasks.close()
```

Call `self.request.cancel()` while the request is pending. Read `result()` once. It returns
`None` on cancellation and raises on failure. See {doc}`Background tasks <../../api/tasks>`
for priorities, dependencies and loading without a viewer.

## View BVH motion

```python
motion: ke.animation.SkeletonMotion = ke.asset.BVHLoader.load_motion(
    bvh_path=bvh_file,
    scale=scale,
)
editor: ke.motion_module.MotionEditor = ke.motion_module.MotionEditor(
    motion=motion,
    motion_name=motion.motion_name(),
)

config: ke.visual.SkeletalVisualConfig = ke.visual.SkeletalVisualConfig()
skeleton: ke.visual.SkeletalVisual = ke.visual.SkeletalVisual.define(
    app=app,
    material=material,
    path="/bvh_skeleton",
    motion=motion,
    time=0.0,
    loop=True,
    config=config,
)
```

Update playback in the application loop:

```python
if editor.update(dt=app.get_delta_time()):
    skeleton.apply_motion(
        motion=motion,
        time=editor.player.time,
        loop=editor.player.loop,
    )
```

Run:

```bash
python python/examples/view_bvh_character.py /path/to/motion.bvh
```

<details>
<summary>Complete source: <code>view_bvh_character.py</code></summary>

```{literalinclude} ../../../../python/examples/view_bvh_character.py
:language: python
:linenos:
```

</details>

![BVH skeleton and motion sequencer](../images/animation/bvh_motion.png)

## Save motion with a scene

In an initialized Native App, bake a `SkeletonMotion` at 60 fps before saving.
For a skinned character, use the parent path of the surface meshes. To show
bones and joints, omit `surface` and use a new path.

```python
app.bake_motion(path="/Character", motion=motion, surface=surface)
app.save_scene(path="character.kscene")
```

After loading, use `app.set_scene_frame(frame=0)` for the first frame or
`app.set_scene_frame(frame=app.scene_end_frame)` for the last.

## Play multiple motion formats together

`view_motion_party.py` loads BVH, FBX, and AMASS/SMPL-X motion into the same
scene. Each source becomes the common `SkeletonMotion` type, while its visual
uses the appropriate skeleton or skinned-surface representation. The motion
sequencer displays a separate duration bar for each clip and drives all three
from one playback time.

```bash
python python/examples/view_motion_party.py \
  --bvh-file /path/to/motion.bvh \
  --fbx-file /path/to/character.fbx \
  --smpl-motion /path/to/amass_motion.npz
```

The SMPL-X neutral model is resolved from KangEngine's repository model
location. Use the command-line path options when the example assets or AMASS
dataset are stored elsewhere.

With a USD-enabled build, add `--export output/motion_party.usdc` to save the
scene at 60 fps. Shorter clips repeat until the longest clip ends.
Keep the `textures/` folder beside the file.

```bash
python python/examples/view_usd_scene.py output/motion_party.usdc --timeline
```

<details>
<summary>Complete source: <code>view_motion_party.py</code></summary>

```{literalinclude} ../../../../python/examples/view_motion_party.py
:language: python
:linenos:
```

</details>

![BVH, FBX, and SMPL-X motion playing together](../images/animation/motion_party.gif)

Other examples:

- `python/examples/view_fbx_character.py`
- `python/examples/view_fbx_character2.py`
- `python/examples/view_fbx_character_apply_pose.py`
- `python/examples/view_smpl_motion.py`
- `python/examples/view_motion.py`
