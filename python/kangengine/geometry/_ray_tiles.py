"""Conservative 16 x 16 camera tiles for posed ray targets."""

import math

import numpy as np
import warp as wp

TILE = 16


def use_tiles(pattern, device, count, shape_count):
    height, width = pattern.directions.shape[:2]
    if height * width <= TILE * TILE:
        return False
    # For a small CUDA launch with very few targets, a second kernel costs more
    # than testing the shapes directly. Larger batches amortize that launch.
    if device.type == "cuda" and shape_count < 8 and count * height * width <= 65536:
        return False
    # Custom grids with both varying origins and oblique directions need a
    # different enclosure. Pinhole and parallel +Z rays each have one grid.
    return pattern.origins is None or not (pattern.directions[..., :2].any() or pattern.origins[..., 2].any())


@wp.kernel(enable_backward=False)
def _select(
    poses: wp.array2d[wp.transform], spheres: wp.array[wp.vec4],
    positions: wp.array[wp.vec3], orientations: wp.array[wp.quat],
    bounds: wp.array[wp.vec4], ortho: bool, fov_scale: wp.array[float],
    tiles: wp.array3d[wp.uint32], mask: wp.array[wp.bool],
):
    env, word, tile = wp.tid()
    if mask.shape[0] != 0 and not mask[env]:
        return

    # Side planes enclose the rays, including occluders before the near plane.
    rect = bounds[tile]
    if fov_scale.shape[0] != 0:
        scale = fov_scale[env]
        rect *= scale
        if scale < 0.0:
            rect = wp.vec4(rect[2], rect[3], rect[0], rect[1])
    lo = wp.vec2(rect[0], rect[1])
    hi = wp.vec2(rect[2], rect[3])
    left = wp.vec2(1.0)
    right = wp.vec2(1.0)
    if not ortho:
        left = wp.vec2(wp.sqrt(1.0 + lo[0] * lo[0]), wp.sqrt(1.0 + lo[1] * lo[1]))
        right = wp.vec2(wp.sqrt(1.0 + hi[0] * hi[0]), wp.sqrt(1.0 + hi[1] * hi[1]))

    # One writer per word. No atomics, sorting or clearing pass is needed.
    bits = wp.uint32(0)
    first = word * 32
    for idx in range(first, wp.min(first + 32, spheres.shape[0])):
        sphere = spheres[idx]
        pose = poses[env, idx]
        center = wp.transform_get_translation(pose) - positions[env]
        center += wp.transform_vector(pose, wp.vec3(sphere[0], sphere[1], sphere[2]))
        p = wp.quat_rotate_inv(orientations[env], center)
        # Retain tangent contacts despite float32 pose and projection roundoff.
        r = sphere[3] + 1.e-5 * wp.max(1.0, wp.length(p))
        z = wp.where(ortho, 1.0, p[2])
        if p[2] < -r or p[0] < lo[0] * z - r * left[0] or p[0] > hi[0] * z + r * right[0]:
            continue
        if p[1] < lo[1] * z - r * left[1] or p[1] > hi[1] * z + r * right[1]:
            continue
        bits |= wp.uint32(1) << wp.uint32(idx - first)
    tiles[env, word, tile] = bits


def _sphere(shape, meshes):
    if shape.kind == 2:
        return next(meshes).local_sphere
    # A capsule adds the cap radius to its half-length. Other primitives
    # fit inside the sphere through the corner of their bounding rectangle.
    radius = shape.size[0] + shape.size[1] if shape.kind == 1 else math.hypot(*shape.size)
    return (0., 0., 0., radius)


class RayTiles:
    def __init__(self, targets, shapes, meshes, pattern, positions, orientations, fov_scale):
        self.device = targets.poses.device
        height, width = pattern.directions.shape[:2]
        ortho = pattern.origins is not None
        if ortho:
            grid = pattern.origins[..., :2]
        else:
            grid = pattern.directions[..., :2] / pattern.directions[..., 2:]

        # Derive bounds from the actual samples, including partial edge tiles.
        def reduce(op):
            rows = op.reduceat(grid, np.arange(0, height, TILE), axis=0)
            return op.reduceat(rows, np.arange(0, width, TILE), axis=1)

        rects = np.concatenate((reduce(np.minimum), reduce(np.maximum)), axis=-1).reshape(-1, 4)
        bounds = wp.array(rects, dtype=wp.vec4, device=self.device)
        iterator = iter(meshes)
        local = np.empty((len(shapes), 4), dtype=np.float32)
        for idx, shape in enumerate(shapes):
            local[idx] = _sphere(shape, iterator)
        spheres = wp.array(local, dtype=wp.vec4, device=self.device)
        targets.width = width
        self.dim = (targets.poses.shape[0], (len(shapes) + 31) // 32, len(rects))
        targets.tiles = wp.empty(self.dim, dtype=wp.uint32, device=self.device)
        self.inputs = [targets.poses, spheres, positions, orientations, bounds, ortho, fov_scale, targets.tiles, None]

    def update(self, mask, stream):
        self.inputs[-1] = mask
        wp.launch(_select, dim=self.dim, inputs=self.inputs, device=self.device, stream=stream)
