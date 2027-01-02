# KangEngine scene format (.kscene)

A `.kscene` file is one editable YAML document. Use it to share a scene,
including its object hierarchy, resources, and animation tracks. To resume
an editing session with its workspace and motion settings, save a
[project](../tools/editor/PROJECTS.md) as `.kproj`. The binary `KSCN` packets
used by the browser viewer cannot be opened as editable YAML.

## Open a scene

Save this example as `box.kscene`. It defines one box with a shared mesh
and material. Its parent shifts the box one meter along X.

```yaml
version: 1
upAxis: Z
metersPerUnit: 1
resources:
  meshes:
    Block: {type: Box, size: [1, 0.5, 0.5]}
  materials:
    Orange: {type: PBR, baseColor: [1, 0.35, 0.05, 1], roughness: 0.6}
scene:
  Stand:
    type: Xform
    transform:
      translate: [1, 0, 0]
    children:
      Box:
        type: Mesh
        mesh: Block
        material: Orange
        transform:
          scale: [2, 1, 1]
          rotateQuaternion: [0, 0, 0.70710678, 0.70710678]
          translate: [0, 0, 0.25]
          order: [scale, rotateQuaternion, translate]
```

```bash
python -m kangengine_editor box.kscene
```

Select `/Stand/Box` in **Scene Graph**. Its center is at world position
`[1, 0, 0.25]` and its long side runs along Y. To load the same file
from Python, call `app.load_scene(path="box.kscene")` between frames.
After loading, [look up the prim again](LOAD_ASSETS.md#editable-scenes).

## Document fields

| Field | Meaning |
| --- | --- |
| `version` | Required integer. The reader accepts `1`. |
| `upAxis` | Required. Use `Y` or `Z`. |
| `metersPerUnit` | Required positive, finite number of meters per scene unit. Use `0.01` for centimeters. |
| `scene` | Required mapping of top-level prim names to objects. Use `{}` for an empty scene. |
| `root` | Optional state of the scene root, including its transform, visibility, and active flag. |
| `resources` | Optional named `meshes`, `materials`, and `textures` shared by objects. |
| `viewport` | Saved editor view. A camera prim is a separate scene object. |
| `timeline` | Frame, playback settings, and transform tracks keyed by absolute prim path. |
| `skeletonRoots`, `skeletons`, `skins` | Skeleton hierarchy, animation, and skin bindings saved with the scene. |

## Objects and resources

Every prim has a `type`. Use `Xform` for a group, `Mesh` for geometry,
`Light` for a light, or `Camera` for a perspective camera. Nest objects
under `children`. Names must be unique among siblings and cannot contain
`/`. The top-level name `.Resources` is reserved. Give each prim its own
mapping. To reuse geometry, reference the same mesh name from multiple prims.

A `Mesh` prim needs both a `mesh` and a `material`. Each name must resolve in
the corresponding resource map. Use `Cube` with a scalar `size`, `Box` with
three side lengths, or `Sphere` with `radius`, `longitudes`, and `latitudes`.
A mesh can also store vertex arrays and indices or reference an OBJ file
with `source` and an optional `subset`. Keep relative OBJ and texture paths
valid when moving the scene. Materials can be `PBR`, `Phong`, or `Color`.

Use `visible: false` to hide a branch while keeping it active. Use
`active: false` to disable the branch. To add physics, see
[Rigid Bodies](../simulation/RIGID_BODIES.md) and
[Articulation Builder](../simulation/ARTICULATION_BUILDER.md).

## Local transforms

`transform` maps a prim's coordinates into its parent's frame.
The world matrix is `parent_world × local`.

| Operation | Value |
| --- | --- |
| `scale` | Three scale factors along X, Y, and Z. |
| `rotateQuaternion` | Unit quaternion in **[x, y, z, w]** order. Identity is `[0, 0, 0, 1]`. |
| `rotateXYZ` | XYZ angles in degrees. The rotation matrix is `Rx × Ry × Rz`. |
| `translate` | XYZ offsets in scene units. |
| `matrix` | Four columns of four numbers each. Translation goes in the last column. |

`order` lists operations in the order they act on a point. YAML key order
has no effect. The default is `[scale, rotateQuaternion, translate]`, so
the example computes `T × R × S` for column vectors. An operation missing
its value is skipped. A value omitted from an explicit `order` is stored
but inactive. Specify `order` whenever you write `rotateXYZ` or `matrix`.

For example, replace the **parent** transform in the example with the
following equivalent translation. Each inner list is one column.

```yaml
transform:
  order: [matrix]
  matrix:
    - [1, 0, 0, 0]
    - [0, 1, 0, 0]
    - [0, 0, 1, 0]
    - [1, 0, 0, 1]
```
