"""Build a Newton model once from authored CPU scene data."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..._core import _ke
from ._dependency import load_newton
from .buffers import to_numpy
from .conventions import xyzw_to_rotation_matrix

if TYPE_CHECKING:
    from ...scene import Prim

# JointDesc uses FLT_MAX for an unspecified speed or effort limit.
_UNLIMITED = float(np.finfo(np.float32).max)

# On Apple Silicon with separated boxes, sweep and prune was close to explicit
# at 32,640 pairs and cut median collision time from 507 to 387 us at 73,536.
# Use a conservative CPU threshold between those samples to cover sorting cost.
_CPU_SAP_MIN_PAIRS = 65_536


def _xyz(v):
    return (v.x, v.y, v.z)


def _xyzw(q):
    return (q.x, q.y, q.z, q.w)


@dataclass(frozen=True, slots=True)
class _Root:
    body_idx: int
    articulation_idx: int
    q_slice: slice
    qd_slice: slice


class _SceneBuilder:
    def __init__(self, newton, wp):
        self.wp = wp
        self.builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        self.roots = {}
        self.static_poses = {}
        self.transforms = []
        self.has_velocity_or_effort_limits = False

    def _pose(self, position, rotation):
        return self.wp.transform(
            self.wp.vec3(*_xyz(position)), self.wp.quat(*_xyzw(rotation))
        )

    def _body(self, prim):
        wp = self.wp
        component = prim.get_rigid_body_component()
        path = prim.get_path()
        data = component.data
        world = self._pose(*prim.compute_rigid_body_pose())
        body = -1
        if component.dynamic:
            # The principal inertia axes are local to the center of mass.
            props = {}
            inertia = data.inertial
            if inertia is not None:
                axes = xyzw_to_rotation_matrix(_xyzw(inertia.quat))[0]
                tensor = (axes * _xyz(inertia.diag_inertia)) @ axes.T
                props = dict(
                    mass=inertia.mass,
                    com=wp.vec3(*_xyz(inertia.com)),
                    inertia=wp.mat33(*tensor.flat),
                    lock_inertia=True,
                )
            body = self.builder.add_link(xform=world, label=path, **props)
        else:
            self.static_poses[prim.get_transform_component()] = tuple(world)

        for shape in data.collision_geoms:
            local = self._pose(shape.pos, shape.quat)
            pose = local if component.dynamic else world * local
            material = shape.physics_material
            if (
                material.static_friction != material.dynamic_friction
                or material.friction_combine_mode.name != "MIN"
                or material.restitution_combine_mode.name != "AVERAGE"
            ):
                warnings.warn(
                    f"{path}: Newton uses dynamic friction and solver-specific material mixing",
                    stacklevel=3,
                )
            cfg = self.builder.ShapeConfig(
                density=1.0,
                mu=material.dynamic_friction,
                restitution=material.restitution,
            )
            if shape.type == _ke.asset.CollisionGeomDescType.BOX:
                x, y, z = shape.size
                self.builder.add_shape_box(body, xform=pose, hx=x, hy=y, hz=z, cfg=cfg)
            else:
                self.builder.add_shape_sphere(
                    body, xform=pose, radius=shape.size[0], cfg=cfg
                )
        return body

    def _joint(self, tree, idx, parent, child, joint, path):
        wp = self.wp
        rest = self._pose(tree.local_translation(idx), tree.local_rotation(idx))
        if joint is None:
            return self.builder.add_joint_fixed(
                parent, child, parent_xform=rest, label=path
            )
        if joint.velocity_limit < _UNLIMITED or joint.effort_limit < _UNLIMITED:
            self.has_velocity_or_effort_limits = True

        # Both anchors share the child axes at zero. The offset is in child space.
        anchor = wp.transform(wp.vec3(*joint.joint_offset), wp.quat_identity())
        revolute = joint.type == _ke.asset.JointDescType.REVOLUTE
        add = (
            self.builder.add_joint_revolute
            if revolute
            else self.builder.add_joint_prismatic
        )
        return add(
            parent,
            child,
            parent_xform=rest * anchor,
            child_xform=anchor,
            axis=wp.vec3(*_xyz(joint.axis)),
            label=f"{path}/{joint.name}",
            limit_lower=joint.lo_limit,
            limit_upper=joint.hi_limit,
            target_ke=joint.kp,
            target_kd=joint.kd,
            armature=joint.armature,
            effort_limit=joint.effort_limit,
            velocity_limit=joint.velocity_limit,
        )

    def _initial_state(self, prim, base, body_idx, free, positions=(), velocities=()):
        builder = self.builder
        # The free base occupies seven coordinates and six velocities before
        # the movable joints in DFS order.
        q = builder.joint_q_start[free]
        qd = builder.joint_qd_start[free]
        root = _Root(
            body_idx,
            builder.joint_articulation[free],
            slice(q + 7, q + 7 + len(positions)),
            slice(qd + 6, qd + 6 + len(velocities)),
        )
        self.roots[prim.get_transform_component()] = root
        builder.joint_q[root.q_slice] = positions
        builder.joint_qd[qd : qd + 6] = (
            *_xyz(base.linear_velocity),
            *_xyz(base.angular_velocity),
        )
        builder.joint_qd[root.qd_slice] = velocities

    def add(self, prim):
        path = prim.get_path()
        component = prim.get_articulation_component()
        if component is None:
            body_idx = self._body(prim)
            if prim.is_dynamic_rigid_body():
                self.transforms.append((prim.get_transform_component(), body_idx))
                free = self.builder.add_joint_free(body_idx, label=path + "/free")
                self.builder.add_articulation([free], label=path)
                self._initial_state(
                    prim, prim.get_rigid_body_component(), body_idx, free
                )
            return

        data = prim.get_articulation()
        tree = data.skeleton_tree
        links = [prim.get_child(name) for name in tree.node_names()]
        body_ids = [self._body(link) for link in links]
        # Publish the placement first so sibling links use its current inverse.
        self.transforms.append((prim.get_transform_component(), body_ids[0]))
        for link, body_idx in zip(links, body_ids, strict=True):
            self.transforms.append((link.get_transform_component(), body_idx))

        free = self.builder.add_joint_free(body_ids[0], label=path + "/free")
        joint_ids = [free]
        parents = tree.parent_indices()
        joints = data.joints
        for idx in range(1, len(links)):
            joint_ids.append(
                self._joint(
                    tree,
                    idx,
                    body_ids[parents[idx]],
                    body_ids[idx],
                    joints[idx][0] if idx in joints else None,
                    links[idx].get_path(),
                )
            )
        self.builder.add_articulation(joint_ids, label=path)
        base = links[0].get_rigid_body_component()
        self._initial_state(prim, base, body_ids[0], free, *component.initial_dof_state)


class NewtonSceneRuntime:
    """Expose raw Newton buffers. Each successful step swaps state and next_state."""

    def __init__(
        self, root: Prim, dt: float, device: str, solver_factory: Callable | None
    ):
        newton, wp = load_newton()
        self._session = _ke.scene._ScenePhysicsSession()
        self.dt = dt
        try:
            self._initialize(root, device, solver_factory, newton, wp)
        except Exception:
            self._session.release()
            raise

    def _initialize(self, root, device, solver_factory, newton, wp):
        scene = _SceneBuilder(newton, wp)
        for prim in self._session.bind_external(root):
            scene.add(prim)
        if not scene.roots:
            raise ValueError(f"{root.get_path()}: expected at least one dynamic body")
        self._roots = scene.roots
        self._static_poses = scene.static_poses
        self.model = scene.builder.finalize(device=device)
        self._pose_writer = (
            _ke.scene._ScenePoseWriter(scene.transforms)
            if self.model.device.is_cpu
            else None
        )
        self.solver = (solver_factory or newton.solvers.SolverFeatherstone)(self.model)
        if scene.has_velocity_or_effort_limits and isinstance(
            self.solver, newton.solvers.SolverFeatherstone
        ):
            warnings.warn(
                f"{root.get_path()}: Newton SolverFeatherstone does not enforce "
                "joint velocity or effort (force/torque) limits.",
                stacklevel=3,
            )
        use_sap = (
            self.model.device.is_cpu
            and len(self.model.shape_contact_pairs) >= _CPU_SAP_MIN_PAIRS
        )
        self.pipeline = newton.CollisionPipeline(
            self.model, broad_phase="sap" if use_sap else "explicit"
        )
        self.contacts = self.pipeline.contacts()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.model)
        self.state = self.model.state()
        self.next_state = self.model.state()
        self.control = self.model.control()
        # XPBD evolves body poses and twists. Recover only the queried robot's
        # joint state, without changing solver buffers or the stepping loop.
        self._eval_ik = (
            newton.eval_ik
            if isinstance(self.solver, newton.solvers.SolverXPBD)
            else None
        )
        self._ik_buffers = None
        self._contact_buffers = None

    def step(self) -> None:
        self.pipeline.collide(self.state, self.contacts)
        self.solver.step(
            self.state, self.next_state, self.control, self.contacts, self.dt
        )
        self.state, self.next_state = self.next_state, self.state
        self.state.clear_forces()

    def sync_after_simulation(self) -> None:
        """Publish CPU world poses. Device-resident simulations use NewtonViewer."""
        if not self._session.valid:
            raise RuntimeError("Scene physics bindings changed. Recreate the runtime.")
        poses = to_numpy(self.state.body_q, name="body_q")
        self._pose_writer.write(poses)

    def _inspection_motion(self, prim):
        if self._pose_writer is None or not self._session.valid:
            return None
        idx = self._pose_writer.body_index(prim.get_transform_component())
        if idx is None:
            return None
        velocity = to_numpy(self.state.body_qd, name="body_qd")[idx]
        mass = to_numpy(self.model.body_mass, name="body_mass")[idx]
        return _ke._BodyMotion(mass, velocity[:3], velocity[3:])

    def _inspection_contacts(self, velocities):
        """Return CPU contact rows only while the editor overlay is visible."""
        from .inspection import _write_contact_rows

        _, wp = load_newton()
        contacts = self.contacts
        count = min(
            int(to_numpy(contacts.rigid_contact_count, name="count")[0]),
            contacts.rigid_contact_max,
        )
        if self._contact_buffers is None:
            capacity = contacts.rigid_contact_max
            self._contact_buffers = (
                wp.empty((capacity, 13), dtype=float, device="cpu"),
                wp.empty(capacity, dtype=wp.vec3, device="cpu"),
                wp.empty(capacity, dtype=float, device="cpu"),
            )
        if count:
            _write_contact_rows(
                self.model, self.state, contacts, count, self._contact_buffers, velocities
            )
        return self._contact_buffers[0].numpy()[:count], 0.0

    def _joint_state(self, root):
        if root.q_slice.start == root.q_slice.stop:
            return [], []
        if self._eval_ik is None:
            q, qd = self.state.joint_q, self.state.joint_qd
        else:
            if self._ik_buffers is None:
                _, wp = load_newton()
                self._ik_buffers = (
                    wp.empty_like(self.state.joint_q),
                    wp.empty_like(self.state.joint_qd),
                    wp.empty(1, dtype=wp.int32, device="cpu"),
                )
            q, qd, selected = self._ik_buffers
            selected.numpy()[0] = root.articulation_idx
            self._eval_ik(self.model, self.state, q, qd, indices=selected)
        return (
            to_numpy(q, name="joint_q")[root.q_slice].tolist(),
            to_numpy(qd, name="joint_qd")[root.qd_slice].tolist(),
        )

    def get_state(self, prim: Prim) -> dict:
        """Read a CPU body or free base, with its DFS-ordered coordinates."""
        transform = prim.get_transform_component()
        if transform in self._static_poses:
            pose = self._static_poses[transform]
            return dict(
                position=pose[:3],
                quat_xyzw=pose[3:],
                linear_velocity=(0.0, 0.0, 0.0),
                angular_velocity=(0.0, 0.0, 0.0),
                dof_positions=[],
                dof_velocities=[],
            )
        root = self._roots[transform]
        pose = to_numpy(self.state.body_q, name="body_q")[root.body_idx]
        velocity = to_numpy(self.state.body_qd, name="body_qd")[root.body_idx]
        positions, velocities = self._joint_state(root)
        return dict(
            position=tuple(pose[:3]),
            quat_xyzw=tuple(pose[3:]),
            linear_velocity=tuple(velocity[:3]),
            angular_velocity=tuple(velocity[3:]),
            dof_positions=positions,
            dof_velocities=velocities,
        )

    def reset(self) -> None:
        self.state.assign(self.model.state())
        self.next_state.assign(self.state)
        self.control.clear(self.model)
        self.contacts.clear()
        self.solver.reset(self.state)
        if self.model.device.is_cpu:
            self.sync_after_simulation()

    def release(self) -> None:
        self._session.release()
        self._pose_writer = self._ik_buffers = self._contact_buffers = None
        self._roots.clear()
        self._static_poses.clear()
        self.control = self.contacts = self.state = self.next_state = None
        self.pipeline = self.solver = self.model = None
