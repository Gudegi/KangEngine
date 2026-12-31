"""Six-axis loads carried by articulation joints and D6 attachments."""

from dataclasses import dataclass, field
from functools import partial

import torch

from .._core import _ke


@dataclass(frozen=True, slots=True)
class JointWrenchSensorData:
    """Borrowed joint loads in child body axes for articulations and world axes for D6.

    Use ``data.wrench.clone()`` to keep both force and torque across refreshes.
    """

    #: Float32 ``(N, 6)`` buffer in batch order, with force followed by torque.
    wrench: torch.Tensor
    #: Force in newtons, a ``(N, 3)`` view of ``wrench[:, :3]``.
    force: torch.Tensor = field(init=False)
    #: Torque in N·m, a ``(N, 3)`` view of ``wrench[:, 3:]``.
    torque: torch.Tensor = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "force", self.wrench[:, :3])
        object.__setattr__(self, "torque", self.wrench[:, 3:])


class JointWrenchSensor:
    """Measure parent-on-child loads at the child joint origin in child body axes.

    Standalone PhysX D6 handles report the load on endpoint 1 about frame1
    in world axes. Check ``frame`` before comparing different joint types.
    """

    requires_contact_data = False

    def __init__(self, name, wrench, read, *, frame="body"):
        self.name = name
        self.frame = frame
        self.data = JointWrenchSensorData(wrench)
        self._read = read

    def refresh(self) -> JointWrenchSensorData:
        """Read after a completed physics step. World registrations refresh automatically."""
        self._read()
        return self.data

    def release(self):
        """Detach a standalone reader after its final refresh.

        Let the world release registered sensors. This method alone leaves
        the sensor registered without a reader.
        """
        self._read = None


def _articulation_reader(target, body, output):
    """Bind one logical link per environment without materializing all link wrenches."""
    from .world import SimArticulation

    records = (target,) if isinstance(target, SimArticulation) else target.records
    # PhysX aligns its internal joint axes to the motion axes of the asset.
    # Keep the direct write path for fixed and already aligned joints.
    rotations = [r.articulation._joint_wrench_rotation(body) for r in records]
    if all(q[0] == q[1] == q[2] == 0. for q in rotations):
        return _bind_link_reader(target.world, records, body, output)

    from ..utils.batched_rotations import quat_xyzw_to_matrix

    matrices = quat_xyzw_to_matrix(torch.tensor(rotations, dtype=torch.float32, device="cpu")).to(output.device)
    source = torch.empty_like(output)
    read = _bind_link_reader(target.world, records, body, source)
    vectors = source.view(-1, 2, 3)
    axes = matrices.transpose(1, 2)
    dest = output.view(-1, 2, 3)

    def rotate():
        read()
        torch.bmm(vectors, axes, out=dest)

    return rotate


def _bind_link_reader(world, records, body, output):
    if world.sim_device.type == "cpu":
        actors = tuple(record.articulation for record in records)
        host = output if output.device.type == "cpu" else torch.empty_like(output, device="cpu")
        read = partial(_ke.physics.Articulation._read_joint_wrenches, actors, body, host.numpy())
        if host is output:
            return read

        def copy_to_device():
            read()
            output.copy_(host)

        return copy_to_device

    # PhysX assigns GPU rows at initialization, after sensor registration.
    indices = None

    def gather():
        nonlocal indices
        fetch = world._joint_wrench_time != world.sim_time
        raw = world.state.gpu.articulation_link_incoming_joint_forces_tensor(fetch=fetch)
        world._joint_wrench_time = world.sim_time
        if indices is None:
            indices = torch.tensor([
                world.articulation_gpu_row(r.env_id, r.obj_id) * raw.shape[1]
                + r.articulation.get_link_indices()[body] for r in records
            ], dtype=torch.long, device=raw.device)
        torch.index_select(raw.view(-1, 6), 0, indices, out=output)

    return gather
