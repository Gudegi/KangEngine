"""Warp kernels for posed ray patterns. Only imported when creating a batch."""

from contextlib import nullcontext
from functools import lru_cache

import numpy as np
import torch
import warp as wp

from ..terrain.terrain_mesh import TerrainInstance
from ..utils.warp import stream_from_torch
from ._ray_shapes import ShapeBatch, Targets, closest
from ._ray_tiles import use_tiles


@wp.struct
class _Outputs:
    distance: wp.array2d[float]
    depth: wp.array2d[float]
    valid: wp.array2d[wp.bool]
    points_w: wp.array2d[wp.vec3]
    normals_w: wp.array2d[wp.vec3]
    obj_id: wp.array2d[int]
    body_id: wp.array2d[int]
    shape_id: wp.array2d[int]
    directions_w: wp.array2d[wp.vec3]


@wp.struct
class _Motion:
    positions: wp.array[wp.vec3]
    orientations: wp.array[wp.quat]
    times: wp.array[float]
    order: wp.array[int]
    first: int
    start: float
    inverse_dt: float


@lru_cache(maxsize=12)
def _cast_kernel(has_terrain, dynamic, moving, calibrated):
    # Snapshot kernels avoid passing four unused pose and timing descriptors.
    motion_type = _Motion if moving else int

    @wp.kernel(enable_backward=False)
    def _cast(
        terrain: wp.uint64,
        offset: wp.vec3,
        directions: wp.array[wp.vec3],
        origins: wp.array[wp.vec3],
        axial: bool,
        positions: wp.array[wp.vec3],
        orientations: wp.array[wp.quat],
        near: float,
        far: float,
        targets: Targets,
        out: _Outputs,
        motion: motion_type,
        fov_scale: wp.array[float],
        mask: wp.array[wp.bool],
    ):
        env, ray = wp.tid()
        if mask.shape[0] != 0 and not mask[env]:
            return
        q = orientations[env]
        start = positions[env]
        if wp.static(moving):
            slot = motion.first + ray
            ray = motion.order[slot]
            t = wp.clamp((motion.times[slot] - motion.start) * motion.inverse_dt, 0.0, 1.0)
            start = wp.lerp(motion.positions[env], start, t)
            q = wp.quat_slerp(motion.orientations[env], q, t)

        local = directions[ray]
        if wp.static(calibrated):
            factor = fov_scale[env]
            if axial:
                local = wp.normalize(wp.vec3(local[0] * factor, local[1] * factor, local[2]))
            else:
                # Scale the vertical tangent without changing a full-turn azimuth.
                local = wp.normalize(wp.vec3(local[0], local[1], local[2] * factor))
        if origins.shape[0] != 0:
            origin = origins[ray]
            if wp.static(calibrated):
                origin *= fov_scale[env]
            start += wp.quat_rotate(q, origin)
        direction = wp.quat_rotate(q, local)
        scale = wp.where(axial, local[2], 1.0)

        # Clip only after selecting the closest surface, including a near occluder.
        distance = far / scale
        normal = wp.vec3()
        ids = wp.vec3i(-1)
        found = bool(False)
        if wp.static(has_terrain):
            hit = wp.mesh_query_ray(terrain, start - offset, direction, distance)
            if hit.result:
                found = True
                distance = hit.t
                normal = hit.normal
        if wp.static(dynamic):
            t, n, ids = closest(targets, env, ray, start, direction, distance)
            if t < distance:
                distance = t
                normal = n
                found = True
        depth = distance * scale
        valid = found and depth >= near and depth < far
        if out.directions_w.shape[0] != 0:
            out.directions_w[env, ray] = direction
        if out.valid.shape[0] != 0:
            out.valid[env, ray] = valid
        if out.distance.shape[0] != 0:
            out.distance[env, ray] = wp.where(valid, distance, wp.inf)
        if out.depth.shape[0] != 0:
            out.depth[env, ray] = wp.where(valid, depth, wp.inf)
        if out.points_w.shape[0] != 0:
            out.points_w[env, ray] = wp.where(valid, start + distance * direction, wp.vec3(wp.inf))
        if out.normals_w.shape[0] != 0:
            out.normals_w[env, ray] = wp.where(valid, normal, wp.vec3(0.0))
        if out.obj_id.shape[0] != 0:
            out.obj_id[env, ray] = wp.where(valid, ids[0], -1)
        if out.body_id.shape[0] != 0:
            out.body_id[env, ray] = wp.where(valid, ids[1], -1)
        if out.shape_id.shape[0] != 0:
            out.shape_id[env, ray] = wp.where(valid, ids[2], -1)

    return _cast


class RayQuery:
    def __init__(self, terrain, pattern, position, orientation, near, far, buffers, targets, motion, fov_scale):
        wp.init()
        self.device = position.device
        self.kernel = _cast_kernel(terrain is not None, bool(targets), motion is not None, fov_scale is not None)
        self.motion = None
        if motion is not None:
            times = motion.time_offset.reshape(-1)
            order = np.argsort(times, kind="stable").astype(np.int32)
            self.times = times[order]
            self.motion = _Motion()
            self.motion.positions = wp.from_torch(motion.previous_position_w, dtype=wp.vec3)
            self.motion.orientations = wp.from_torch(motion.previous_orientation_xyzw, dtype=wp.quat)
            self.motion.times = wp.from_torch(torch.tensor(self.times, device=self.device, dtype=torch.float32))
            self.motion.order = wp.from_torch(torch.tensor(order, device=self.device))
        offset = (0.0, 0.0, 0.0)
        if isinstance(terrain, TerrainInstance):
            terrain, offset = terrain.asset, terrain.position
        self.terrain = terrain._get_query(self.device) if terrain is not None else None
        positions = wp.from_torch(position, dtype=wp.vec3)
        orientations = wp.from_torch(orientation, dtype=wp.quat)
        scale = wp.from_torch(fov_scale) if fov_scale is not None else None
        self.dim = (len(position), pattern.directions.size // 3)
        self.targets = None
        if targets:
            camera = None
            # Timed scans move between rays. A single tile frustum only covers a snapshot.
            if pattern.axial and motion is None and use_tiles(
                pattern, self.device, len(position), sum(len(target.shapes) for target in targets)
            ):
                camera = (pattern, positions, orientations, scale)
            scope = nullcontext()
            if self.device.type == "cuda":
                scope = wp.ScopedStream(stream_from_torch(torch.cuda.current_stream(self.device)))
            with scope:
                self.targets = ShapeBatch(targets, len(position), self.device, camera)

        def vectors(grid):
            if grid is None:
                return None
            values = torch.tensor(grid, device=self.device, dtype=torch.float32).view(-1, 3)
            return wp.from_torch(values, dtype=wp.vec3)

        out = _Outputs()
        for name, tensor in buffers.items():
            if tensor.ndim == 4:
                array = wp.from_torch(tensor.view(*self.dim, 3), dtype=wp.vec3)
            else:
                array = wp.from_torch(tensor.view(self.dim))
            setattr(out, name, array)
        self.inputs = [
            self.terrain.mesh.id if self.terrain else 0, wp.vec3(*offset),
            vectors(pattern.directions), vectors(pattern.origins),
            pattern.axial, positions, orientations,
            near, far, self.targets.data if targets else Targets(), out, self.motion or 0,
            scale, None,
        ]
        self.ready = None
        self.stream = None
        if self.device.type == "cuda":
            current = torch.cuda.current_stream(self.device)
            if self.terrain is not None:
                current.wait_event(self.terrain.ready)
            self.ready = current.record_event()

    def cast(self, mask, interval):
        dim = self.dim
        if self.motion is not None:
            if interval is None or not -np.inf < interval[0] < interval[1] < np.inf:
                raise ValueError("RayMotion requires a finite increasing time interval")
            start, end = interval
            first = int(self.times.searchsorted(start))
            count = int(self.times.searchsorted(end)) - first
            if not count:
                return
            # Only launch the rays in this slice, in firing order.
            dim = (self.dim[0], count)
            self.motion.first = first
            self.motion.start = start
            self.motion.inverse_dt = 1. / (end - start)
        elif interval is not None:
            raise ValueError("Timed casts require RayMotion")
        if self.ready is not None:
            current = torch.cuda.current_stream(self.device)
            if not torch.cuda.is_current_stream_capturing():
                current.wait_event(self.ready)
            if mask is not None:
                mask.record_stream(current)
            self.stream = stream_from_torch(current)
        self.inputs[-1] = wp.from_torch(mask) if mask is not None else None
        if self.targets is not None:
            self.targets.update(self.stream, self.inputs[-1])
        wp.launch(self.kernel, dim=dim, inputs=self.inputs, device=str(self.device), stream=self.stream)
