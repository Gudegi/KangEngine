"""Sensors bound to the high-level simulation world."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


def _contact_sensor_aggregator():
    """Return the optional native CUDA contact aggregator."""
    from .._core import _ke

    aggregator = getattr(
        getattr(_ke, "physics", None),
        "aggregate_contact_sensors_cuda",
        None,
    )
    if aggregator is None:
        raise RuntimeError("KangEngine was built without CUDA contact aggregation")
    return aggregator


@dataclass(frozen=True, slots=True)
class _ContactSensorDescriptor:
    body_kind: int
    row_map_offset: int
    row_map_count: int
    body_map_offset: int
    body_map_count: int
    output_offset: int
    environment_count: int
    body_count: int

    def packed(self):
        return (
            self.body_kind,
            self.row_map_offset,
            self.row_map_count,
            self.body_map_offset,
            self.body_map_count,
            self.output_offset,
            self.environment_count,
            self.body_count,
        )

    @property
    def output_end(self):
        return self.output_offset + self.environment_count * self.body_count


@dataclass(slots=True)
class ContactPointData:
    """Packed PhysX contact points selected by one contact sensor.

    All Cartesian values retain the PhysX world-space convention.  ``normal_w``
    and ``normal_impulse_w`` point toward the sensor body, so the two endpoints
    of the same contact receive opposite vectors.

    ``body_slot`` indexes the sensor's public ``body_ids`` selection, after
    translating PhysX link indices. ``other_body`` retains the raw PhysX
    internal link index for an articulation on the opposite endpoint.
    """

    environment: torch.Tensor
    body_slot: torch.Tensor
    other_body_kind: torch.Tensor
    other_row: torch.Tensor
    other_body: torch.Tensor
    position_w: torch.Tensor
    normal_w: torch.Tensor
    normal_impulse_w: torch.Tensor
    separation: torch.Tensor

    @property
    def count(self) -> int:
        return int(self.position_w.shape[0])

    def normal_impulse_wrench_about(self, reference_position_w) -> torch.Tensor:
        """Return ``[linear, angular]`` impulse about world-space points.

        ``reference_position_w`` may be one ``(3,)`` point or one point per
        packed contact. The angular part is
        ``(position_w - reference_position_w) x normal_impulse_w``. This is not
        a complete frictional wrench because PhysX's packed report exposes only
        the normal solver impulse.
        """
        reference = torch.as_tensor(
            reference_position_w,
            dtype=self.position_w.dtype,
            device=self.position_w.device,
        )
        lever_arm_w = self.position_w - reference
        angular_impulse_w = torch.linalg.cross(
            lever_arm_w, self.normal_impulse_w, dim=-1
        )
        return torch.cat((self.normal_impulse_w, angular_impulse_w), dim=-1)


@dataclass(slots=True)
class ContactSensorData:
    """Per-environment, per-body Torch contact state.

    Clone individual tensors such as ``data.normal_impulse.clone()`` to
    retain values across steps and resets. The sensor reuses its buffers.

    The first two axes follow the sensor's environment and body selections.
    Impulses and forces have shape ``(N, B, 3)`` in world axes.
    """

    #: Number of reported contacts for each selected body, shape ``(N, B)``.
    contact_count: torch.Tensor
    #: Boolean contact mask, shape ``(N, B)``.
    in_contact: torch.Tensor
    #: World-space normal impulse in N·s, shape ``(N, B, 3)``.
    normal_impulse: torch.Tensor
    #: Physics step duration in seconds used to convert impulse to force.
    sim_dt: float
    #: World-space tangential impulse in N·s, shape ``(N, B, 3)``, or ``None`` when friction reporting is off.
    friction_impulse: torch.Tensor | None = None
    _net_impulse: torch.Tensor | None = field(default=None, init=False, repr=False)
    _net_force: torch.Tensor | None = field(default=None, init=False, repr=False)

    def _sum_impulses(self, out):
        return torch.add(self.normal_impulse, self.friction_impulse, out=out)

    def _compute_force(self):
        if self._net_impulse is None:
            # Force-only readers can use the force output itself as scratch.
            return self._sum_impulses(self._net_force).div_(self.sim_dt)
        return torch.div(self._net_impulse, self.sim_dt, out=self._net_force)

    def _refresh_totals(self):
        # Component-only consumers do their own conversion into policy buffers.
        if self._net_impulse is not None:
            self._sum_impulses(self._net_impulse)
        if self._net_force is not None:
            self._compute_force()

    @property
    def net_impulse(self) -> torch.Tensor:
        """Return normal plus friction impulse in N·s. Raises RuntimeError without friction data."""
        impulse = self.total_impulse
        if impulse is None:
            raise RuntimeError("net_impulse requires friction reporting. Use normal_impulse for normal-only sensors.")
        return impulse

    @property
    def net_force(self) -> torch.Tensor:
        """Return normal plus friction force in newtons. Raises RuntimeError without friction data."""
        force = self.total_force
        if force is None:
            raise RuntimeError("net_force requires friction reporting. Use normal_force for normal-only sensors.")
        return force

    @property
    def normal_force(self) -> torch.Tensor:
        """World-space normal force in N, (N, B, 3)."""
        return self.normal_impulse / self.sim_dt

    @property
    def friction_force(self) -> torch.Tensor | None:
        """World-space tangential force in N, or ``None`` if friction reporting is off."""
        return None if self.friction_impulse is None else self.friction_impulse / self.sim_dt

    @property
    def total_impulse(self) -> torch.Tensor | None:
        """World-space normal plus friction impulse in N s when available."""
        if self._net_impulse is None and self.friction_impulse is not None:
            # Later physics steps may write outside the caller's inference mode.
            with torch.inference_mode(False):
                self._net_impulse = self._sum_impulses(None)
        return self._net_impulse

    @property
    def total_force(self) -> torch.Tensor | None:
        """World-space normal plus friction force in N when available."""
        if self._net_force is None and self.friction_impulse is not None:
            with torch.inference_mode(False):
                self._net_force = self._compute_force()
        return self._net_force


class ContactSensor:
    """Read contacts for a rigid body or articulation in a CUDA simulation.

    Omit ``body_ids`` to monitor all bodies. Read ``data`` after the first
    sensor refresh. Earlier access raises ``RuntimeError``.
    """

    requires_contact_data = True

    def __init__(self, world, target, body_ids=None, *, name: str = "", include_friction: bool = True):
        if not getattr(world, "_uses_gpu_sim", False):
            raise RuntimeError("ContactSensor currently requires sim_device='cuda'")
        self.world = world
        self.target = target
        self.name = str(name)
        self.env_ids = tuple(int(value) for value in target.env_ids)
        self.obj_id = int(target.obj_id)
        self.body_ids = self._normalize_body_ids(body_ids)
        self._kind = self._resolve_kind()
        self._include_friction = include_friction
        self._data: ContactSensorData | None = None

    @property
    def data(self) -> ContactSensorData:
        if self._data is None:
            raise RuntimeError(
                f"contact sensor {self.name!r} has not been refreshed yet"
            )
        return self._data

    @property
    def contact_count(self) -> torch.Tensor:
        """Count reported contacts ``(N, B)`` by environment and body."""
        return self.data.contact_count

    @property
    def in_contact(self) -> torch.Tensor:
        """Return a Boolean contact mask ``(N, B)`` by environment and body."""
        return self.data.in_contact

    @property
    def normal_impulse(self) -> torch.Tensor:
        """Borrow the world-space normal impulse in N s, (N, B, 3)."""
        return self.data.normal_impulse

    @property
    def friction_impulse(self) -> torch.Tensor | None:
        """Borrow the optional (N, B, 3) world friction impulse buffer in N s."""
        return self.data.friction_impulse

    @property
    def net_impulse(self) -> torch.Tensor:
        """Borrow world-space normal plus friction impulses ``(N, B, 3)`` in N·s."""
        return self.data.net_impulse

    @property
    def net_force(self) -> torch.Tensor:
        """Read world-space normal plus friction forces ``(N, B, 3)`` in newtons."""
        return self.data.net_force

    def contact_points(self, *, refresh: bool = False) -> ContactPointData:
        """Return this sensor's current packed PhysX contact points on CUDA.

        The returned tensors are intended as raw inputs for Python-side contact
        filtering, frame conversion, friction-cone construction, and wrench
        metrics. Boolean compaction allocates output tensors but does not copy
        contact data to the host.
        """
        if refresh:
            self.world.refresh_sensors()
        elif self._data is None:
            raise RuntimeError(
                f"contact sensor {self.name!r} has not been refreshed yet"
            )
        return self.world._contact_sensor_batch.contact_points(self)

    def refresh(self) -> ContactSensorData:
        """Refresh the world sensor batch and return this sensor's CUDA data."""
        self.world.refresh_sensors()
        return self.data

    def release(self):
        """Detach this sensor during world shutdown.

        Let the world release registered sensors. Calling this method alone
        leaves the sensor in its batch. Clone any samples needed after shutdown.
        """
        self.world = None
        self.target = None
        self._data = None

    def _bind_outputs(self, contact_count, in_contact, normal_impulse, friction_impulse):
        shape = (len(self.env_ids), len(self.body_ids))
        self._data = ContactSensorData(
            contact_count.reshape(shape),
            in_contact.reshape(shape),
            normal_impulse.reshape(*shape, 3),
            self.world.sim_dt,
            friction_impulse.reshape(*shape, 3) if friction_impulse is not None else None,
        )

    def _gpu_rows(self):
        if self._kind == 0:
            return tuple(
                self.world.rigid_gpu_row(env_id, self.obj_id) for env_id in self.env_ids
            )
        return tuple(
            self.world.articulation_gpu_row(env_id, self.obj_id)
            for env_id in self.env_ids
        )

    def _normalize_body_ids(self, body_ids):
        if body_ids is None:
            values = tuple(range(int(self.target.num_bodies)))
        else:
            values = tuple(int(value) for value in body_ids)
        if not values:
            raise ValueError("ContactSensor requires at least one body id")
        if len(set(values)) != len(values):
            raise ValueError("ContactSensor body ids must be unique")
        num_bodies = int(self.target.num_bodies)
        if any(value < 0 or value >= num_bodies for value in values):
            raise IndexError(
                f"ContactSensor body ids must be in [0, {num_bodies}), got {values}"
            )
        return values

    def _gpu_body_ids(self):
        """Map public skeleton body IDs to PhysX's internal link indices."""
        if self._kind == 0:
            return self.body_ids
        mappings = [
            tuple(
                self.world.articulations[
                    (env_id, self.obj_id)
                ].articulation.get_link_indices()
            )
            for env_id in self.env_ids
        ]
        if any(mapping != mappings[0] for mapping in mappings[1:]):
            raise RuntimeError(
                "contact sensor articulation link index maps differ between environments"
            )
        return tuple(mappings[0][body] for body in self.body_ids)

    def _resolve_kind(self) -> int:
        keys = {(env_id, self.obj_id) for env_id in self.env_ids}
        if keys.issubset(self.world.rigids):
            return 0
        if keys.issubset(self.world.articulations):
            return 1
        raise KeyError("ContactSensor target is not registered in its KangSimWorld")


class _ContactSensorBatch:
    """World-owned packed storage and one-pass CUDA contact aggregation."""

    def __init__(self, world):
        self.world = world
        self._sensors = []
        self._dirty = True
        self._torch = None
        self._native_views = None
        self._storage = None
        self._descriptors = None

    def add(self, sensor):
        self._sensors.append(sensor)
        self._dirty = True

    def refresh(self) -> None:
        if self._dirty:
            self._prepare(self._sensors)

        stream = int(
            self._torch.cuda.current_stream(self._storage[3].device).cuda_stream
        )
        for view in self._native_views:
            view.stream_handle = stream
        _contact_sensor_aggregator()(
            self.world.gpu_system.contact_pair_body_refs(),
            self.world.gpu_system.contact_pair_count(),
            self.world.gpu_system.contact_points(),
            self.world.gpu_system.contact_point_count(),
            self.world.gpu_system.contact_point_pair_indices(),
            *self._native_views,
            self._friction_source,
        )
        for sensor in self._sensors:
            sensor.data._refresh_totals()

    def clear_outputs(self) -> None:
        if self._dirty:
            self._prepare(self._sensors)
        self._storage[3].zero_()
        self._storage[4].zero_()
        self._storage[5].zero_()
        for sensor in self._sensors:
            sensor.data._refresh_totals()

    def release(self):
        self.world = None
        self._sensors.clear()
        self._torch = None
        self._friction_source = None
        self._native_views = None
        self._storage = None
        self._descriptors = None
        self._dirty = True

    def contact_points(self, sensor) -> ContactPointData:
        """Select raw packed contacts for one sensor entirely on CUDA."""
        if self._dirty:
            raise RuntimeError("contact sensor batch has not been prepared")
        descriptor = self._descriptors[id(sensor)]
        pair_refs = (
            self.world.gpu_system.contact_pair_body_refs().torch().reshape(-1, 2, 3)
        )
        pair_count = self.world.gpu_system.contact_pair_count().torch().reshape(-1)
        points = self.world.gpu_system.contact_points().torch().reshape(-1, 10)
        point_count = self.world.gpu_system.contact_point_count().torch().reshape(-1)
        point_pairs = (
            self.world.gpu_system.contact_point_pair_indices().torch().reshape(-1)
        )

        device = points.device
        point_indices = torch.arange(points.shape[0], device=device)
        valid_point = point_indices < point_count[0]
        safe_pair = point_pairs.to(torch.int64).clamp_(0, pair_refs.shape[0] - 1)
        valid_point &= safe_pair < pair_count[0]
        refs = pair_refs[safe_pair]

        row_map = self._storage[1][
            descriptor.row_map_offset : descriptor.row_map_offset
            + descriptor.row_map_count
        ]
        body_map = self._storage[2][
            descriptor.body_map_offset : descriptor.body_map_offset
            + descriptor.body_map_count
        ]

        outputs = []
        for endpoint, sign in ((0, 1.0), (1, -1.0)):
            ref = refs[:, endpoint]
            row = ref[:, 1]
            body = ref[:, 2]
            in_bounds = (
                (ref[:, 0] == descriptor.body_kind)
                & (row >= 0)
                & (row < descriptor.row_map_count)
                & (body >= 0)
                & (body < descriptor.body_map_count)
            )
            safe_row = row.clamp(0, descriptor.row_map_count - 1).to(torch.int64)
            safe_body = body.clamp(0, descriptor.body_map_count - 1).to(torch.int64)
            environment = row_map[safe_row]
            body_slot = body_map[safe_body]
            selected = valid_point & in_bounds & (environment >= 0) & (body_slot >= 0)
            other = refs[:, 1 - endpoint]
            outputs.append(
                (
                    environment[selected],
                    body_slot[selected],
                    other[selected],
                    points[selected],
                    sign,
                )
            )

        environment = torch.cat([output[0] for output in outputs])
        body_slot = torch.cat([output[1] for output in outputs])
        other = torch.cat([output[2] for output in outputs])
        selected_points = torch.cat([output[3] for output in outputs])
        signs = torch.cat(
            [
                torch.full(
                    (output[3].shape[0], 1),
                    output[4],
                    dtype=points.dtype,
                    device=device,
                )
                for output in outputs
            ]
        )
        return ContactPointData(
            environment=environment,
            body_slot=body_slot,
            other_body_kind=other[:, 0],
            other_row=other[:, 1],
            other_body=other[:, 2],
            position_w=selected_points[:, 0:3],
            normal_w=selected_points[:, 3:6] * signs,
            normal_impulse_w=selected_points[:, 6:9] * signs,
            separation=selected_points[:, 9],
        )

    def _prepare(self, sensors):
        import torch

        from ..utils import to_gpu_array_view

        if not sensors:
            raise RuntimeError("contact sensor batch requires at least one sensor")
        _contact_sensor_aggregator()

        device_id = int(self.world.gpu_system.contact_pair_body_refs().device_id)
        device = torch.device(f"cuda:{device_id}")
        descriptors = []
        row_maps = []
        body_maps = []
        output_offset = 0
        # Pack the enabled sensors first so normal and friction share body maps.
        sensors = sorted(sensors, key=lambda sensor: not sensor._include_friction)
        friction_count = 0
        for sensor in sensors:
            rows = sensor._gpu_rows()
            row_map = [-1] * (max(rows) + 1)
            for environment, row in enumerate(rows):
                row_map[row] = environment
            gpu_body_ids = sensor._gpu_body_ids()
            body_map = [-1] * (max(gpu_body_ids) + 1)
            for slot, body in enumerate(gpu_body_ids):
                body_map[body] = slot

            descriptors.append(
                _ContactSensorDescriptor(
                    body_kind=sensor._kind,
                    row_map_offset=len(row_maps),
                    row_map_count=len(row_map),
                    body_map_offset=len(body_maps),
                    body_map_count=len(body_map),
                    output_offset=output_offset,
                    environment_count=len(rows),
                    body_count=len(sensor.body_ids),
                )
            )
            row_maps.extend(row_map)
            body_maps.extend(body_map)
            output_offset += len(rows) * len(sensor.body_ids)
            if sensor._include_friction:
                friction_count = output_offset

        descriptor_tensor = torch.tensor(
            [descriptor.packed() for descriptor in descriptors],
            dtype=torch.int32,
            device=device,
        )
        row_map_tensor = torch.tensor(row_maps, dtype=torch.int32, device=device)
        body_map_tensor = torch.tensor(body_maps, dtype=torch.int32, device=device)
        contact_count = torch.zeros(output_offset, dtype=torch.int32, device=device)
        in_contact = torch.zeros(output_offset, dtype=torch.bool, device=device)
        impulses = torch.zeros(
            (output_offset + friction_count, 3), dtype=torch.float32, device=device
        )
        self._friction_source = self.world.gpu_system if friction_count else None

        for sensor, descriptor in zip(sensors, descriptors):
            begin = descriptor.output_offset
            end = descriptor.output_end
            sensor._bind_outputs(
                contact_count[begin:end],
                in_contact[begin:end],
                impulses[begin:end],
                impulses[output_offset + begin : output_offset + end]
                if sensor._include_friction else None,
            )

        self._torch = torch
        self._storage = (
            descriptor_tensor,
            row_map_tensor,
            body_map_tensor,
            contact_count,
            in_contact,
            impulses,
        )
        self._descriptors = {
            id(sensor): descriptor for sensor, descriptor in zip(sensors, descriptors)
        }
        self._native_views = tuple(
            to_gpu_array_view(tensor, dtype=tensor.dtype, name=name)
            for tensor, name in zip(
                self._storage,
                (
                    "contact_sensor_descriptors",
                    "contact_sensor_row_maps",
                    "contact_sensor_body_maps",
                    "contact_sensor_counts",
                    "contact_sensor_masks",
                    "contact_sensor_packed_impulses",
                ),
            )
        )
        self._dirty = False
