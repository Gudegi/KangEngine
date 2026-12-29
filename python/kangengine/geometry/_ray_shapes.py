"""Pack replicated collision shapes once and compose only their current poses."""

import torch
import warp as wp

from ._ray_tiles import TILE, RayTiles


@wp.struct
class Shape:
    ids: wp.vec3i
    local: wp.transform
    kind: int
    size: wp.vec3
    mesh: wp.uint64


@wp.struct
class Targets:
    shapes: wp.array[Shape]
    poses: wp.array2d[wp.transform]
    tiles: wp.array3d[wp.uint32]
    width: int


@wp.kernel(enable_backward=False)
def _compose(
    pos: wp.array2d[wp.vec3],
    rot: wp.array2d[wp.quat],
    start: int,
    targets: Targets,
):
    env, index = wp.tid()
    idx = start + index
    shape = targets.shapes[idx]
    body = shape.ids[1]
    targets.poses[env, idx] = wp.transform_multiply(wp.transform(pos[env, body], rot[env, body]), shape.local)


@wp.func
def _box(p: wp.vec3, d: wp.vec3, size: wp.vec3):
    enter = -wp.inf
    leave = wp.inf
    face = wp.vec3()
    back = wp.vec3()
    for axis in range(3):
        if d[axis] == 0.0:
            if wp.abs(p[axis]) > size[axis]:
                return wp.inf, wp.vec3()
        else:
            sign = wp.sign(d[axis])
            lo = (-sign * size[axis] - p[axis]) / d[axis]
            hi = (sign * size[axis] - p[axis]) / d[axis]
            if lo > enter:
                enter = lo
                face = wp.vec3()
                face[axis] = -sign
            if hi < leave:
                leave = hi
                back = wp.vec3()
                back[axis] = sign
    if enter > leave or leave < 0.0:
        return wp.inf, wp.vec3()
    if enter < 0.0:
        return leave, back
    return enter, face


@wp.func
def _round(p: wp.vec3, d: wp.vec3, radius: float, half: float, flat: bool):
    # A sphere is the zero-length case of an X-aligned capsule.
    best = wp.inf
    normal = wp.vec3()
    if half > 0.0:
        a = d[1] * d[1] + d[2] * d[2]
        b = p[1] * d[1] + p[2] * d[2]
        c = p[1] * p[1] + p[2] * p[2] - radius * radius
        disc = b * b - a * c
        if a > 0.0 and disc >= 0.0:
            for j in range(2):
                t = (-b + float(2 * j - 1) * wp.sqrt(disc)) / a
                hit = p + t * d
                if t >= 0.0 and t < best and wp.abs(hit[0]) <= half:
                    best = t
                    normal = wp.normalize(wp.vec3(0.0, hit[1], hit[2]))
    for k in range(2):
        if k == 0 or half > 0.0:
            side = float(2 * k - 1)
            if flat:
                if d[0] != 0.0:
                    t = (side * half - p[0]) / d[0]
                    hit = p + t * d
                    if t >= 0.0 and t < best and hit[1] * hit[1] + hit[2] * hit[2] <= radius * radius:
                        best = t
                        normal = wp.vec3(side, 0.0, 0.0)
            else:
                delta = p - wp.vec3(side * half, 0.0, 0.0)
                b = wp.dot(delta, d)
                disc = b * b - wp.dot(delta, delta) + radius * radius
                if disc >= 0.0:
                    for j in range(2):
                        t = -b + float(2 * j - 1) * wp.sqrt(disc)
                        hit = delta + t * d
                        if t >= 0.0 and t < best and (half == 0.0 or side * hit[0] >= 0.0):
                            best = t
                            normal = wp.normalize(hit)
    return best, normal


@wp.func
def closest(targets: Targets, env: int, ray: int, start: wp.vec3, direction: wp.vec3, limit: float):
    best = limit
    ids = wp.vec3i(-1)
    normal = wp.vec3()
    tile = int(-1)
    if targets.width != 0:
        col = (ray % targets.width) // TILE
        row = (ray // targets.width) // TILE
        tile = row * ((targets.width + TILE - 1) // TILE) + col

    # Keep registration order for equal-distance hits. Skip empty groups of 32.
    idx = int(0)
    bits = wp.uint32(0)
    while idx < targets.shapes.shape[0]:
        if tile >= 0:
            if idx % 32 == 0:
                bits = targets.tiles[env, idx // 32, tile]
            if bits == wp.uint32(0):
                idx = (idx // 32 + 1) * 32
                continue
            active = bits & wp.uint32(1)
            bits = bits >> wp.uint32(1)
            if active == wp.uint32(0):
                idx += 1
                continue

        pose = targets.poses[env, idx]
        q = wp.transform_get_rotation(pose)
        p = wp.quat_rotate_inv(q, start - wp.transform_get_translation(pose))
        d = wp.quat_rotate_inv(q, direction)
        shape = targets.shapes[idx]
        t = wp.inf
        n = wp.vec3()
        if shape.kind == 0:
            t, n = _box(p, d, shape.size)
        elif shape.kind == 1 or shape.kind == 3:
            t, n = _round(p, d, shape.size[0], shape.size[1], shape.kind == 3)
        else:
            hit = wp.mesh_query_ray(shape.mesh, p, d, best)
            if hit.result:
                t = hit.t
                n = hit.normal
        if t < best:
            best = t
            normal = wp.quat_rotate(q, n)
            ids = shape.ids
        idx += 1
    return best, normal, ids


class TargetFrames:
    """Borrow persistent body frames, including alternating physics buffers."""

    def __init__(self, read, count, bodies, device, *args):
        self.read = read
        self.count = count
        self.bodies = bodies
        self.device = device
        self.args = args
        self.cache = {}

    def inputs(self):
        state = self.read()
        pos, rot = state[0], state[1]
        key = pos.data_ptr(), rot.data_ptr()
        inputs = self.cache.get(key)
        if inputs is None:
            if pos.ndim == 2:
                pos, rot = pos[:, None], rot[:, None]
            for tensor, width in ((pos, 3), (rot, 4)):
                if (tensor.ndim != 3 or len(tensor) != self.count or tensor.shape[1] < self.bodies
                        or tensor.shape[2] != width or tensor.dtype != torch.float32 or tensor.device != self.device):
                    raise ValueError("Target poses must match camera rows, device and shape body IDs")
            inputs = [wp.from_torch(pos, dtype=wp.vec3), wp.from_torch(rot, dtype=wp.quat), *self.args]
            # Retain at most the two alternating frames, even with a snapshot reader.
            if len(self.cache) == 2:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = inputs
        return inputs


class ShapeBatch:
    def __init__(self, targets, count, device, camera=None):
        self.device = device
        self.count = count
        self.meshes = []
        self.groups = []
        self.data = Targets()
        shapes = []
        for target in targets:
            first = len(shapes)
            bodies = 0
            for index, spec in enumerate(target.shapes):
                body = spec.get("body_idx", 0)
                if body < 0:
                    raise ValueError("Expected a nonnegative body index")
                bodies = max(bodies, body + 1)
                shape = Shape()
                shape.ids = wp.vec3i(target.obj_id, body, spec.get("shape_idx", index))
                local = spec.get("local_pose", (0, 0, 0, 0, 0, 0, 1))
                shape.local = wp.transform(wp.vec3(*local[:3]), wp.quat(*local[3:]))
                kind = spec["type"]
                if kind == "box":
                    shape.kind = 0
                    shape.size = wp.vec3(*spec["half_extents"])
                elif kind in ("sphere", "capsule", "cylinder"):
                    shape.kind = 3 if kind == "cylinder" else 1
                    shape.size = wp.vec3(spec["radius"], spec.get("half_height", 0.), 0.)
                    if spec.get("axis") == "z":
                        shape.local = wp.transform_multiply(
                            shape.local, wp.transform(wp.vec3(), wp.quat(0., -0.70710678, 0., 0.70710678)),
                        )
                elif kind in ("convex_mesh", "triangle_mesh", "heightfield"):
                    shape.kind = 2
                    mesh = target._mesh_query(index, device, tiled=camera is not None)
                    self.meshes.append(mesh)
                    if device.type == "cuda":
                        torch.cuda.current_stream(device).wait_event(mesh.ready)
                    shape.mesh = mesh.mesh.id
                else:
                    raise ValueError(f"Unsupported ray shape: {kind}")
                shapes.append(shape)
            frames = TargetFrames(target.poses, count, bodies, device, first, self.data)
            self.groups.append((frames, (count, len(target.shapes))))

        self.data.shapes = wp.array(shapes, dtype=Shape, device=str(device))
        self.data.poses = wp.empty((count, len(shapes)), dtype=wp.transform, device=str(device))
        self.tiles = RayTiles(self.data, shapes, self.meshes, *camera) if camera else None

    def update(self, stream, mask):
        for frames, dim in self.groups:
            wp.launch(_compose, dim=dim, inputs=frames.inputs(), device=str(self.device), stream=stream)
        if self.tiles is not None:
            self.tiles.update(mask, stream)
