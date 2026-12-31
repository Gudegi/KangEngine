# Pose Visualization

**Related API** · {py:obj}`visual.SkinVisual.from_fbx <kangengine.visual.SkinVisual.from_fbx>`

Choose a visual type by how its displayed pose is updated.

## How pose reaches geometry

### `ArticulationVisual`

**Simulation synchronization**

Body transforms are synchronized from a simulation articulation through
`ke.visual.sim.SimWorldVisualizer`. See
[Simulation Visualization](../simulation/VISUALIZATION.md) for registration
and synchronization.

### `ArticulatedSurface`

**Explicit `SkeletonState` application to rigid links**

`apply_state()` evaluates the supplied pose and writes transforms to rigid
link prims. It is not synchronized with a physics simulation.

### `SkinnedSurface`

**Explicit `SkeletonState` application to skinned vertices**

`apply_state()` converts the supplied pose to skinning matrices. The renderer
uses those matrices for GPU linear blend skinning.

```text
simulation articulation ──sync──────────────> ArticulationVisual
SkeletonState ──rigid-link transforms───────> ArticulatedSurface
SkeletonState ──skinning matrices / GPU LBS─> SkinnedSurface
```

## Visual types

| Type | Update mechanism | Typical use |
|---|---|---|
| `ArticulationVisual` | Simulation synchronization | PhysX robots and editor inspection |
| `ArticulatedSurface` | Explicit `apply_state()` to rigid links | Robot poses, comparison, and trails |
| `SkinnedSurface` | Explicit `apply_state()` to a skinned mesh | FBX, SMPL-family, and custom characters |
| `SkinVisual` | Integrated FBX skinning path | FBX loading and playback |
| `SkeletalVisual` | Explicit skeleton pose or motion sampling | Skeleton and motion inspection |

## Which FBX visual should I use?

Use `SkinVisual` for the shortest integrated FBX playback path. It loads the
motion and meshes together:

```python
character: ke.visual.SkinVisual = ke.visual.SkinVisual.from_fbx(
    app=self,
    material=material,
    fbx_path=fbx_path,
    path="/character",
)
character.apply_time(time=time, loop=True)
motion: ke.animation.SkeletonMotion = character.motion()
```

`SkinVisual.from_fbx()` uses the same [units and axes](../scene_rendering/LOAD_ASSETS.md#fbx-mesh)
as `FBXLoader`. Pass `up_axis=ke.UpAxis.Z` for Z-up. If you supply a
`skeleton_tree`, its units and axes must already match the imported skin.

Use `SkinnedSurface` when FBX must follow the same surface API as SMPL or custom
characters, or when instances, motion trails, bind-geometry updates, or direct
`SkeletonState` application are needed:

```python
result: ke.asset.FBXImportResult = ke.asset.FBXLoader.parse(fbx_path=fbx_path)
surface: ke.visual.SkinnedSurface = (
    ke.visual.SkinnedSurface.create_from_fbx_result(
        app=self,
        path="/character",
        result=result,
    )
)
state: ke.animation.SkeletonState = result.motion.sample(time=time)
surface.apply_state(state=state)
```

If you already have global joint transforms, call
`surface.apply_global_matrices(matrices)` to reuse them. Pass one frame of
shape `(J, 4, 4)` in the surface's local space, in skeleton joint order.
The surface applies each mesh's bone mapping and inverse bind matrices.

`SkinVisual` is a higher-level integrated FBX bridge. It is not an internal
part of `SkinnedSurface`, and neither type requires the other.

## Skinned surfaces and SMPL

Imported FBX materials become retained PBR materials. With `material=...`,
imported textures are applied to copies of the supplied material, leaving the
original unchanged. Use `use_imported_materials=False` to use only the supplied
material.

SMPL uses the same surface with an optional vertex-correction step before GPU
skinning:

```text
FBX:  fixed bind geometry ───────────────────────────────> GPU LBS
SMPL: shaped template + optional pose-dependent offsets ─> GPU LBS
```

The pose entry point remains `surface.apply_state()`. Pose correctives are an
optional geometry update immediately before it:

```python
model: ke.asset.SMPLXModel = ke.asset.SMPLXModel.load(path=model_path)
body: ke.asset.SMPLXBody = model.create_body(betas=betas)
surface: ke.visual.SkinnedSurface = body.create_visual(
    app=self,
    path="/smplx",
    material=material,
)

state: ke.animation.SkeletonState = motion.sample(time=time)
body.update_pose_correctives(
    surface=surface,
    state=state,
    enabled=pose_correctives,
)
surface.apply_state(state=state)
```

Without pose correctives, call only `surface.apply_state(state)`.

## Rigid-link surfaces

`ArticulatedSurface` loads an MJCF hierarchy without connecting it to a
simulation:

```python
robot: ke.visual.ArticulatedSurface = (
    ke.visual.ArticulatedSurface.create_from_mjcf(
        app=self,
        path="/robot",
        mjcf_path=mjcf_path,
        material=material,
    )
)
robot.apply_state(state=state)
```

Both surface types use the same explicit-pose pattern:

```python
surface.skeleton_tree
surface.apply_state(state=state)
surface.apply_pose(
    root_translation=root_translation,
    local_rotations_wxyz=local_rotations_wxyz,
)
```

Here `state` is `ke.animation.SkeletonState`. `SkeletonMotion.sample()` returns
a state. A standalone pose can be constructed directly:

```python
state: ke.animation.SkeletonState = (
    ke.animation.SkeletonState.from_rotation_and_root_translation(
        tree=surface.skeleton_tree,
        rotations_wxyz=local_rotations_wxyz,  # (num_joints, 4), WXYZ
        root_translation=root_translation,    # (3,)
        is_local=True,
    )
)
surface.apply_state(state=state)
```

Use `apply_pose(root_translation=..., local_rotations_wxyz=...)` when an
intermediate `SkeletonState` is not otherwise needed.

To edit one skeleton node, including the root, use its index and a WXYZ
quaternion:

```python
state.set_joint_quat_wxyz(index=0, quat_wxyz=(1.0, 0.0, 0.0, 0.0))
joint_quat: ke.Quat = state.get_joint_quat(index=0)
surface.apply_state(state=state)
```

The value uses the state's local or global convention (`state.is_local()`);
the setter does not convert between coordinate frames. `ke.Quat` objects are
also accepted. `ArticulationVisual.set_joint_quat_wxyz()` uses the same WXYZ
input convention; call `apply_pose()` afterward to update its scene prims.

## Instances and motion trails

`SkinnedSurface` and `ArticulatedSurface` create independently posed instances
while sharing mesh, texture, and material assets. Skinned surfaces also share
skin weights and bind data:

```python
ghosts: list[ke.visual.SkinnedSurface | ke.visual.ArticulatedSurface] = [
    surface.create_instance(
        path=f"/character/ghost_{index}",
        color=(0.3, 0.7, 1.0, alpha),
    )
    for index, alpha in enumerate((0.08, 0.12, 0.18, 0.28))
]

for ghost, offset in zip(ghosts, (0.4, 0.3, 0.2, 0.1)):
    state: ke.animation.SkeletonState = motion.sample(
        time=current_time - offset
    )
    ghost.apply_state(state=state)
    ghost.set_casts_shadow(enabled=False)
```

`color=` is a per-instance multiplier; `material=` replaces the instance
material. They can be used together:

```python
ghost: ke.visual.SkinnedSurface | ke.visual.ArticulatedSurface = (
    surface.create_instance(
        path="/character/ghost",
        material=ghost_material,
        color=(0.3, 0.7, 1.0, 0.2),
    )
)
ghost.remove()
```

Removing an instance does not remove its shared assets or other instances.

## Skeleton-only visualization

Use `SkeletalVisual` to display joints and bones without a character mesh:

```python
config: ke.visual.SkeletalVisualConfig = ke.visual.SkeletalVisualConfig(
    show_joints=True
)
skeleton: ke.visual.SkeletalVisual = ke.visual.SkeletalVisual.define(
    app=self,
    material=material,
    path="/skeleton",
    state=state,
    config=config,
)
skeleton.apply_state(state=next_state)
```
