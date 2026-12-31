"""Batched range images from one local ray pattern and persistent world poses."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch


@dataclass(frozen=True, slots=True)
class RayPattern:
    """A shared [rows, columns, XYZ] grid of unit rays with optional origins in meters."""

    directions: np.ndarray
    origins: np.ndarray | None = None
    # Cameras clip along optical +Z. LiDAR clips along the ray.
    axial: bool = False

    def __post_init__(self):
        # The kernel reads both grids with the same flattened ray index.
        grid = self.directions
        if grid.ndim != 3 or grid.shape[2] != 3 or grid.size == 0:
            raise ValueError("Expected a nonempty [H,W,3] direction grid")
        if self.origins is not None and self.origins.shape != grid.shape:
            raise ValueError("Ray origins must match the direction grid")
        if not np.allclose(np.linalg.norm(grid, axis=-1), 1.0, atol=1e-6):
            raise ValueError("Ray directions must be unit vectors")
        if self.axial and np.any(grid[..., 2] <= 0):
            raise ValueError("Optical rays must point along positive Z")

    @classmethod
    def camera(cls, width, height, *, horizontal_fov=70.0, ortho_width=None):
        """Use pixel centers, +X right, +Y down, +Z forward and square pixels.

        Pass a horizontal FOV in degrees or an orthographic span in meters.
        """
        if min(width, height) < 1:
            raise ValueError("Camera dimensions must be positive")
        x = np.arange(width, dtype=np.float32) + (0.5 - width / 2)
        y = np.arange(height, dtype=np.float32) + (0.5 - height / 2)
        rays = np.empty((height, width, 3), dtype=np.float32)
        if ortho_width is not None:
            if not ortho_width > 0:
                raise ValueError("Orthographic width must be positive")
            rays[:] = (0, 0, 1)
            origins = np.zeros_like(rays)
            origins[..., 0] = x * (ortho_width / width)
            origins[..., 1] = y[:, None] * (ortho_width / width)
            return cls(rays, origins, axial=True)

        if not 0 < horizontal_fov < 180:
            raise ValueError("Horizontal FOV must be between 0 and 180 degrees")
        rays[..., 0] = x
        rays[..., 1] = y[:, None]
        rays[..., 2] = width / (2 * np.tan(np.deg2rad(horizontal_fov) / 2))
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        return cls(rays, axial=True)

    @classmethod
    def lidar(cls, columns, channels, *, azimuth=(-180.0, 180.0), elevation=(-15.0, 15.0)):
        """Sample degrees about +Z from +X toward +Y, with elevation above XY.

        Full turns omit the duplicate endpoint. A single ray uses the midpoint.
        """
        if min(columns, channels) < 1:
            raise ValueError("LiDAR dimensions must be positive")
        if not -90 <= elevation[0] <= elevation[1] <= 90:
            raise ValueError("Expected increasing elevation within [-90, 90]")
        rings = np.linspace(*elevation, channels) if channels > 1 else [np.mean(elevation)]
        return cls.lidar_rings(columns, rings, azimuth=azimuth)

    @classmethod
    def lidar_rings(cls, columns, elevations, *, azimuth=(-180., 180.), azimuth_offsets=None):
        """Keep the supplied channel order and add per-ring azimuth corrections in degrees."""
        span = azimuth[1] - azimuth[0]
        if columns < 1 or not 0 < span <= 360:
            raise ValueError("Expected positive columns and an azimuth span in (0, 360]")
        pitch = np.asarray(elevations, dtype=float)
        if pitch.ndim != 1 or not pitch.size or not (np.abs(pitch) <= 90).all():
            raise ValueError("Provide one elevation in [-90, 90] per ring")
        yaw = np.deg2rad(np.linspace(*azimuth, columns, endpoint=span < 360) if columns > 1 else [np.mean(azimuth)])
        if azimuth_offsets is not None:
            offsets = np.asarray(azimuth_offsets, dtype=float)
            if offsets.shape != pitch.shape:
                raise ValueError("Provide one azimuth correction per ring")
            yaw = yaw + np.deg2rad(offsets)[:, None]
        pitch = np.deg2rad(pitch)[:, None]
        rays = np.empty((len(pitch), columns, 3), dtype=np.float32)
        rays[..., 0] = np.cos(pitch) * np.cos(yaw)
        rays[..., 1] = np.cos(pitch) * np.sin(yaw)
        rays[..., 2] = np.sin(pitch)
        return cls(rays)


def _mesh_key(shape):
    # Targets retain the source arrays. Only baked scale changes the local BVH.
    return (
        id(shape["vertices"]), id(shape["triangles"]),
        tuple(shape.get("mesh_scale", ())), tuple(shape.get("mesh_scale_rotation_xyzw", ())),
    )


@dataclass(frozen=True, slots=True)
class RayTarget:
    """One replicated object with fixed collider metadata and a live pose reader.

    Each shape uses the collision inspection dictionary format. Body and shape
    indices are local to the object and body respectively. The reader returns
    float32 world position and XYZW tensors [N,B,3/4] in camera row order.
    A single rigid body may omit B. Exclude objects by omitting their target.
    """

    obj_id: int
    shapes: tuple[dict, ...]
    poses: Callable
    _queries: dict = field(default_factory=lambda: defaultdict(dict), init=False, repr=False, compare=False)

    def _mesh_query(self, index, device, *, tiled=False):
        from ._collision_geometry import mesh_data, validate_triangle_mesh
        from ._raycast import MeshRaycaster

        shape = self.shapes[index]
        queries = self._queries[_mesh_key(shape)]
        query = queries.get(device)
        if query is None or (tiled and query.local_sphere is None):
            vertices, triangles = mesh_data(shape)
            if query is None:
                validate_triangle_mesh(vertices, triangles)
                query = MeshRaycaster(vertices, triangles, device)
                query.local_sphere = None
                queries[device] = query
            if tiled:
                # A LiDAR may already own this BVH. Enclose the same scaled
                # vertices for the first camera without reading back device data.
                lo, hi = vertices.min(axis=0), vertices.max(axis=0)
                query.local_sphere = (*((lo + hi) * 0.5), math.dist(lo, hi) * 0.5)
        return query

    @classmethod
    def from_visual(cls, obj_id, asset, poses, *, body_names=None):
        """Use authored mesh parts, with optional remapping to the runtime link order."""
        from ..asset.rigid_asset import _resolve_visual_mesh

        index = {name: i for i, name in enumerate(body_names)} if body_names is not None else None
        shapes = []
        part_counts = defaultdict(int)
        for geom in asset.visual_geoms:
            mesh = _resolve_visual_mesh(asset, geom)
            body = index[geom.body_name] if index is not None else max(0, geom.body_index)
            shapes.append(dict(
                type="triangle_mesh", body_idx=body, shape_idx=part_counts[body],
                local_pose=(geom.pos.x, geom.pos.y, geom.pos.z, *geom.quat_xyzw),
                mesh_scale=(geom.scale.x, geom.scale.y, geom.scale.z),
                mesh_scale_rotation_xyzw=(0., 0., 0., 1.),
                vertices=np.asarray(mesh.vertices, dtype=np.float32),
                triangles=np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3),
            ))
            part_counts[body] += 1
        if not shapes:
            raise ValueError("Expected an asset with authored visual meshes")
        return cls(obj_id, tuple(shapes), poses)

    @classmethod
    def from_physx(cls, batch, poses):
        """Read the first replica's simulation shapes once, including cooked meshes."""
        first = batch.world.get_object(batch.env_ids[0], batch.obj_id)
        physics = batch.world.physics
        if hasattr(first, "articulation"):
            bodies = (first.articulation.link(i) for i in range(first.num_bodies))
        else:
            bodies = (physics.joint_body(first.rigid),)
        shapes = []
        for body_id, body in enumerate(bodies):
            for shape in physics._get_collision_body_geometry(body)["shapes"]:
                shape["body_idx"] = body_id
                shapes.append(shape)
        return cls(batch.obj_id, tuple(shapes), poses)

    def excluding(self, body_ids):
        """Remove selected bodies before nearest-hit selection, preserving original IDs."""
        ignored = set(body_ids)
        if not ignored:
            return self
        shapes = tuple(
            shape if "shape_idx" in shape else dict(shape, shape_idx=i)
            for i, shape in enumerate(self.shapes) if shape.get("body_idx", 0) not in ignored
        )
        if len(shapes) == len(self.shapes):
            return self
        target = RayTarget(self.obj_id, shapes, self.poses)
        # Share the per-device cache even if a filtered sensor builds the BVH first.
        for shape in shapes:
            if "vertices" in shape:
                key = _mesh_key(shape)
                target._queries[key] = self._queries[key]
        return target


@dataclass(frozen=True, slots=True)
class RayMotion:
    """Pair a fixed [H,W] grid of firing times with borrowed start-of-step poses.

    Use finite, nonnegative seconds from the scan origin. Previous world XYZ
    positions and XYZW rotations must match the current pose shapes and device.
    """

    time_offset: np.ndarray
    previous_position_w: torch.Tensor
    previous_orientation_xyzw: torch.Tensor


@dataclass(frozen=True, slots=True)
class RaycastData:
    """Borrowed [N,H,W] results. Unrequested fields are None, XYZ fields add a final axis."""

    distance: torch.Tensor | None = None
    depth: torch.Tensor | None = None
    valid: torch.Tensor | None = None
    points_w: torch.Tensor | None = None
    normals_w: torch.Tensor | None = None
    obj_id: torch.Tensor | None = None
    body_id: torch.Tensor | None = None
    shape_id: torch.Tensor | None = None
    directions_w: torch.Tensor | None = None


def _scene_inputs(terrain, targets, position_w, orientation_xyzw):
    import torch

    count = len(position_w)
    for tensor, width in ((position_w, 3), (orientation_xyzw, 4)):
        if (tensor.shape != (count, width) or tensor.dtype != torch.float32
                or tensor.device != position_w.device or tensor.stride(-1) != 1):
            raise ValueError("Expected matching float32 [N,3] and [N,4] poses on one device")

    targets = tuple(t for t in targets if t.shapes)
    if terrain is None and not targets:
        raise ValueError("Provide terrain or at least one target shape")
    if len({t.obj_id for t in targets}) != len(targets) or any(t.obj_id < 0 for t in targets):
        raise ValueError("Target object IDs must be unique and nonnegative")
    return targets


def _check_mask(mask, count, device):
    if mask is not None:
        import torch

        if mask.shape != (count,) or mask.device != device or mask.dtype != torch.bool:
            raise ValueError("Mask must be a boolean [N] tensor on the pose device")


class RaycastBatch:
    """Cast one pattern per world on the current Torch stream without a viewer.

    Position [N,3] and unit quaternion [N,4] XYZW are borrowed float32 buffers.
    Update them in place before each cast. Use finite distances in meters with
    ``0 <= near < far``. Only optical patterns support ``depth``. Keep the batch
    alive until GPU reads finish and order concurrent reads and writes with
    Torch events.
    """

    def __init__(
        self, terrain, pattern, position_w, orientation_xyzw, *,
        near=0.0, far=25.0, fields=("distance", "valid"), targets=(), motion=None, fov_scale=None,
    ):
        import torch

        from ._ray_batch import RayQuery

        if not 0 <= near < far or not np.isfinite(far):
            raise ValueError("Expected 0 <= near < far with finite far in meters")
        outputs = frozenset(fields)
        if not outputs or not outputs.issubset(RaycastData.__slots__):
            raise ValueError(f"Choose fields from {RaycastData.__slots__}")
        if "depth" in outputs and not pattern.axial:
            raise ValueError("Depth requires an optical axis")
        targets = _scene_inputs(terrain, targets, position_w, orientation_xyzw)
        self.device = position_w.device
        self.num_envs = count = len(position_w)
        shape = (count, *pattern.directions.shape[:2])
        if motion is not None:
            times = motion.time_offset
            if times.shape != shape[1:] or not np.isfinite(times).all() or np.any(times < 0.):
                raise ValueError("Expected finite nonnegative firing times matching the ray grid")
            for prev, current in ((motion.previous_position_w, position_w),
                                  (motion.previous_orientation_xyzw, orientation_xyzw)):
                if (prev.shape != current.shape or prev.device != self.device or prev.dtype != torch.float32
                        or prev.stride(-1) != 1):
                    raise ValueError("Start and end poses must use matching float32 buffers")
        if fov_scale is not None and (fov_scale.shape != (count,) or fov_scale.device != self.device
                                      or fov_scale.dtype != torch.float32):
            raise ValueError("Expected one float32 FOV scale per environment on the pose device")
        buffers = {}
        for name in outputs:
            vector = name in ("points_w", "normals_w", "directions_w")
            identifier = name.endswith("_id")
            buffers[name] = torch.full(
                (*shape, 3) if vector else shape,
                -1 if identifier else 0 if name in ("valid", "normals_w", "directions_w") else torch.inf,
                dtype=torch.int32 if identifier else torch.bool if name == "valid" else torch.float32,
                device=self.device,
            )
        self.data = RaycastData(**buffers)
        self._query = RayQuery(terrain, pattern, position_w, orientation_xyzw, near, far, buffers,
                               targets, motion, fov_scale)

    def cast(self, *, mask=None, interval=None) -> RaycastData:
        """Update selected rows in place, preserving other rows and unfired rays.

        With RayMotion, pass the interval [start, end) in seconds relative to the
        scan origin. Poses span the whole interval. Firing times do not wrap
        automatically at the end of a scan.
        A boolean [N] mask can restrict either mode to selected environments.
        """
        _check_mask(mask, self.num_envs, self.device)
        self._query.cast(mask, interval)
        return self.data
