"""Low-level physics world and articulation APIs.

This module is a thin public Python layer over the pybind11 ``_ke.physics``
module.  Public wrapper classes are always defined so IDEs and import sites see
a stable API surface even when KangEngine is built without PhysX.  Backend
availability is checked when native objects are actually constructed or used.

Performance rule: wrappers may validate, unwrap, and forward; they must not add
per-body/per-step Python loops around native bulk calls.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from .._core import _ke
from .._public import set_public_module

if TYPE_CHECKING:
    from . import GpuArrayView

_native = getattr(_ke, "physics", None)


def _require_native():
    if _native is None:
        raise RuntimeError("KangEngine was built without PhysX bindings.")
    return _native


def _native_attr(name: str) -> Any:
    native_module = _require_native()
    try:
        return getattr(native_module, name)
    except AttributeError as exc:
        raise RuntimeError(f"KangEngine PhysX binding is missing {name!r}.") from exc


def unwrap_native(obj: Any) -> Any:
    """Return ``obj._native`` when ``obj`` is a KangEngine Python wrapper."""
    return getattr(obj, "_native", obj)


def _missing_native_type(native_name: str, public_name: str | None = None):
    public_name = public_name or native_name

    class _MissingNativeType:
        def __init__(self, *args, **kwargs):
            _native_attr(native_name)

        def __repr__(self) -> str:
            return f"<unavailable KangEngine physics type {public_name}>"

    _MissingNativeType.__name__ = public_name
    _MissingNativeType.__qualname__ = public_name
    _MissingNativeType.__module__ = __name__
    return _MissingNativeType


def _export_native_type(native_name: str, public_name: str | None = None):
    public_name = public_name or native_name
    if _native is None or not hasattr(_native, native_name):
        value = _missing_native_type(native_name, public_name)
    else:
        value = set_public_module(getattr(_native, native_name), __name__)
    globals()[public_name] = value
    return value


def _export_native_function(native_name: str, public_name: str | None = None):
    public_name = public_name or native_name
    if _native is None or not hasattr(_native, native_name):

        def _missing(*args, **kwargs):
            _native_attr(native_name)

        _missing.__name__ = public_name
        _missing.__qualname__ = public_name
        _missing.__module__ = __name__
        globals()[public_name] = _missing
        return _missing

    value = set_public_module(getattr(_native, native_name), __name__)
    globals()[public_name] = value
    return value


class _NativeWrapper:
    """Small forwarding base for wrapper objects around pybind11 instances."""

    _native: Any

    @property
    def native(self) -> Any:
        """Native pybind11 object for advanced interop and hot paths."""
        return self._native

    def __getattr__(self, name: str) -> Any:
        return getattr(self._native, name)

    def __repr__(self) -> str:
        return repr(self._native)


# Value/config/data types stay native for now.  They are cheap payloads that
# pybind11 already handles well, and keeping them native avoids accidental
# conversion churn when passing them into C++.  If PhysX is unavailable, the
# placeholder class still makes imports/IDE discovery stable and raises at
# construction time.
PhysicsGpuDynamicsConfig = _export_native_type("PhysicsGpuDynamicsConfig")
PhysicsConfig = _export_native_type("PhysicsConfig")
PhysicsMaterialDesc = _export_native_type("PhysicsMaterialDesc")
MaterialCombineMode = _export_native_type("MaterialCombineMode")
CollisionMaterialOverride = _export_native_type("CollisionMaterialOverride")
ContactPoint = _export_native_type("ContactPoint")
ConvexMeshPart = _export_native_type("ConvexMeshPart")
ConvexCookingOptions = _export_native_type("ConvexCookingOptions")
RigidDynamic = _export_native_type("RigidDynamic")
RigidStatic = _export_native_type("RigidStatic")
ScenePhysicsSystem = _export_native_type("ScenePhysicsSystem")
ArticulationConfig = _export_native_type("ArticulationConfig")
ArticulationTemplate = _export_native_type("ArticulationTemplate")
D6JointConfig = _export_native_type("D6JointConfig")
D6Axis = _export_native_type("D6Axis")
D6Motion = _export_native_type("D6Motion")
D6DriveAxis = _export_native_type("D6DriveAxis")
D6DriveConfig = _export_native_type("D6DriveConfig")
D6Joint = _export_native_type("D6Joint")
JointBody = _export_native_type("JointBody")
GpuPhysicsConfig = _export_native_type("GpuPhysicsConfig")
PhysicsGpuStateViews = _export_native_type("PhysicsGpuStateViews")

mjcf_friction_to_physx = _export_native_function("mjcf_friction_to_physx")

NativePhysicsWorld = _export_native_type("PhysicsWorld", "NativePhysicsWorld")
NativeArticulation = _export_native_type("Articulation", "NativeArticulation")
NativePhysicsBridge = _export_native_type("PhysicsBridge", "NativePhysicsBridge")
NativePhysicsGpuSystem = _export_native_type(
    "PhysicsGpuSystem", "NativePhysicsGpuSystem"
)


class PhysicsWorld(_NativeWrapper):
    """PhysX simulation world.

    The class is always importable.  Constructing it requires a KangEngine build
    with PhysX bindings.  The wrapper owns a native
    ``_ke.physics.PhysicsWorld`` and forwards calls directly.
    """

    def __init__(self, config: PhysicsConfig | None = None):
        native_module = _require_native()
        if config is None:
            config = native_module.PhysicsConfig()
        self._native = native_module.PhysicsWorld(config)

    def step(self) -> None:
        """Advance simulation by one configured timestep."""
        self._native.step()

    def get_static_collision_geometry(self) -> list[dict]:
        """Copy static simulation shapes after physics has finished fetching.

        Poses use xyz/xyzw in scene units. Mesh vertices are unscaled cooked
        geometry; heightfield vertices include its grid scales.
        Environment/shape indices identify this snapshot only.
        """
        return self._native.get_static_collision_geometry()

    def joint_body(self, body):
        """Get a checked endpoint for a rigid body in this world."""
        return self._native.joint_body(unwrap_native(body))

    def create_d6_joint(self, body0, body1, *, config=None):
        """Connect rigid bodies/link handles; None denotes the world.

        Frames are local xyz/xyzw poses (world poses for None endpoints).
        Call only between completed physics steps.
        """
        def endpoint(body):
            body = unwrap_native(body)
            return body if body is None or isinstance(body, JointBody) else self.joint_body(body)
        return self._native.create_d6_joint(
            endpoint(body0), endpoint(body1), D6JointConfig() if config is None else config)

    def add_default_ground(self) -> None:
        """Add a static ground plane using the configured up axis.

        This creates collision geometry only.
        """
        self._native.add_default_ground()

    def clear_ground_actors(self) -> None:
        """Clear the ground classification used for contact filtering.

        The actors remain in the simulation.
        """
        self._native.clear_ground_actors()

    def num_ground_actors(self) -> int:
        """Return the number of actors registered for ground-contact queries."""
        return self._native.num_ground_actors()

    def num_cached_materials(self) -> int:
        """Return the number of distinct materials cached by surface friction and restitution."""
        return self._native.num_cached_materials()

    def num_body_actors(self) -> int:
        """Return the number of body actors tracked separately from ground actors."""
        return self._native.num_body_actors()

    def num_contacts(self) -> int:
        """Return the number of contact records currently available for inspection."""
        return self._native.num_contacts()

    def get_contacts(self, rigid: RigidDynamic | None = None) -> Sequence[ContactPoint]:
        """Return contact snapshots from the latest CPU simulation step.

        Args:
            rigid: Select one body and orient normals and impulses onto it.
                None returns all pairs, oriented onto each pair's first actor.

        Returns:
            World-space positions in meters and impulses in N*s. Divide impulse
            by the simulation dt to obtain average force in N. Sleeping pairs
            may report no contacts; this is not a persistent overlap query.
        """
        return self._native.get_contacts(unwrap_native(rigid))

    def clear_contacts(self) -> None:
        """Discard recorded contacts without moving the actors or advancing simulation."""
        self._native.clear_contacts()

    def get_collision_geometry(self, articulation, *, environment=(), include_mesh_data=False):
        """Copy actual robot/static collider metadata without advancing physics.

        Poses use meters and xyzw quaternions. Capsules use local X as their axis.
        Mesh vertices are unscaled; apply the returned mesh scale and local pose.
        Environment IDs index the supplied sequence, not the scene actor order.
        """
        return self._native.get_collision_geometry(
            unwrap_native(articulation), environment=environment,
            include_mesh_data=include_mesh_data)

    def query_collisions(self, articulation, link_poses, *, environment=(),
                         self_collision=True, exclude_adjacent=True, body_pairs=None,
                         excluded_body_pairs=(), excluded_environment_pairs=(), include_contacts=False):
        """Check prescribed world link poses without moving actors or stepping.

        Args:
            articulation: Robot whose actual collider geometry is queried.
            link_poses: CPU array (B, 7) or (F, B, 7), logical link order,
                position xyz in meters followed by a unit quaternion xyzw.
            environment: Explicit static actors; empty means no environment checks.
            self_collision: Enable robot/robot checks, independent of simulation filters.
            exclude_adjacent: Exclude parent/child links unless body_pairs is explicit.
            body_pairs: Optional self-collision allowlist of body-index pairs.
                None selects all eligible pairs; an empty list selects none.
            excluded_body_pairs: Body-index pairs excluded even from the allowlist.
            excluded_environment_pairs: Excluded (body index, environment index) pairs.
            include_contacts: Generate geometric contacts at the supplied poses,
                without stepping. Additional CPU work; default false.

        Returns:
            Sparse dictionaries for overlapping or unsupported pairs. frame_idx is
            relative to the input batch. direction * depth moves shape A out of B.
            Unavailable depths/directions are NaN; triangle mesh/heightfield MTDs
            are labeled approximate. These are surface overlap queries, not closed
            mesh inside/outside tests or separated-shape distance queries.
            With include_contacts, contacts contains world-space position/normal,
            signed separation (negative for penetration), and face_index_b (-1 if
            unavailable; otherwise shape B's cooked mesh index). Normals point in
            the direction A must move. contact_status is generated or unavailable;
            an empty list does not establish separation or freedom from containment.

        Calls are synchronous CPU queries. Do not step or mutate this world
        concurrently. No CUDA tensors are downloaded implicitly.
        """
        return self._native.query_collisions(
            unwrap_native(articulation), link_poses, environment=environment,
            self_collision=self_collision, exclude_adjacent=exclude_adjacent,
            body_pairs=body_pairs, excluded_body_pairs=excluded_body_pairs,
            excluded_environment_pairs=excluded_environment_pairs, include_contacts=include_contacts)

    def add_static_box(
        self,
        half_extents: Sequence[float],
        pos: Sequence[float],
        quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        register_as_ground: bool = True,
    ) -> RigidStatic:
        """Create immovable box collision geometry at the requested world pose.

        Box dimensions are half extents in meters.
        """
        return self._native.add_static_box(
            half_extents, pos, quat_xyzw, register_as_ground
        )

    def add_triangle_mesh(
        self, mesh, *, position=(0.0, 0.0, 0.0),
        quat_xyzw=(0.0, 0.0, 0.0, 1.0), material=None,
        gpu_compatible=True, contact_offset=0.02, rest_offset=0.0,
        register_as_ground=True, num_prims_per_leaf=4, weld_tolerance=0.0,
    ) -> RigidStatic:
        """Cook/cache an immutable source mesh and create an exclusive static shape."""
        options = dict(position=position, quat_xyzw=quat_xyzw,
                       gpu_compatible=gpu_compatible, contact_offset=contact_offset,
                       rest_offset=rest_offset, register_as_ground=register_as_ground,
                       num_prims_per_leaf=num_prims_per_leaf, weld_tolerance=weld_tolerance)
        if material is not None:
            options["material"] = material
        return self._native.add_triangle_mesh(mesh, **options)

    def get_simulation_statistics(self):
        """Return contact counts and SDK-supported GPU memory demand statistics."""
        return self._native.get_simulation_statistics()

    # TODO: Add remove_dynamic_actor() with simulation/GPU registration cleanup.
    def remove_static_actor(self, actor):
        """Remove a static actor and its ground registration; invalidates actor."""
        return self._native.remove_static_actor(unwrap_native(actor))

    def add_heightfield(
        self,
        heights: Any,
        rows: int,
        cols: int,
        horizontal_scale: float = 1.0,
        up_axis: Any = None,
        center: bool = True,
        register_as_ground: bool = True,
        material: PhysicsMaterialDesc | None = None,
    ) -> bool:
        """Build a static collider from a row-major grid of heights.

        Match spacing, origin and up axis to the render mesh.
        """
        if up_axis is None:
            up_axis = _ke.UpAxis.Y
        if material is None:
            material = _native_attr("PhysicsMaterialDesc")()
        return self._native.add_heightfield(
            heights,
            rows,
            cols,
            horizontal_scale,
            up_axis,
            center,
            register_as_ground,
            material,
        )

    def add_heightmap_collision(
        self,
        path: str,
        up_axis: Any = None,
        horizontal_scale: float = 1.0,
        height_scale: float = 64.0,
        height_offset: float = -16.0,
        sample_stride: int = 1,
        center: bool = True,
        register_as_ground: bool = True,
        material: PhysicsMaterialDesc | None = None,
    ) -> bool:
        """Load an image as terrain collision and apply the same height scale and horizontal spacing used by the visual terrain."""
        if up_axis is None:
            up_axis = _ke.UpAxis.Y
        if material is None:
            material = _native_attr("PhysicsMaterialDesc")()
        return self._native.add_heightmap_collision(
            path,
            up_axis,
            horizontal_scale,
            height_scale,
            height_offset,
            sample_stride,
            center,
            register_as_ground,
            material,
        )

    def create_dynamic_box(
        self,
        half_extents: Sequence[float],
        pos: Sequence[float],
        quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        density: float = 1.0,
    ) -> RigidDynamic:
        """Create a movable box with the specified half extents and density.

        Return the world-managed rigid actor.
        """
        return self._native.create_dynamic_box(half_extents, pos, quat_xyzw, density)

    def create_dynamic_sphere(
        self,
        radius: float,
        pos: Sequence[float],
        quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        density: float = 1.0,
    ) -> RigidDynamic:
        """Create a movable sphere from a radius in meters and density in kg/m³.

        Return the world-managed actor.
        """
        return self._native.create_dynamic_sphere(radius, pos, quat_xyzw, density)

    def create_dynamic_convex_compound(
        self,
        parts: Sequence[ConvexMeshPart],
        pos: Any,
        quat_xyzw: Any = (0.0, 0.0, 0.0, 1.0),
        density: float = 1.0,
        cooking: ConvexCookingOptions | None = None,
        material: PhysicsMaterialDesc | None = None,
        collision_group: int = 0,
        contact_offset: float = 0.02,
        rest_offset: float = 0.0,
    ) -> RigidDynamic:
        """Cook convex parts as shapes on one dynamic rigid body."""
        if cooking is None:
            cooking = _native_attr("ConvexCookingOptions")()
        if material is None:
            material = _native_attr("PhysicsMaterialDesc")()
        return self._native.create_dynamic_convex_compound(
            parts,
            pos,
            quat_xyzw,
            density,
            cooking,
            material,
            collision_group,
            contact_offset,
            rest_offset,
        )

    def create_static_convex_compound(
        self,
        parts: Sequence[ConvexMeshPart],
        pos: Any = (0.0, 0.0, 0.0),
        quat_xyzw: Any = (0.0, 0.0, 0.0, 1.0),
        cooking: ConvexCookingOptions | None = None,
        material: PhysicsMaterialDesc | None = None,
        collision_group: int = 0,
        contact_offset: float = 0.02,
        rest_offset: float = 0.0,
        register_as_ground: bool = False,
    ) -> Any:
        """Cook convex parts as shapes on one static rigid body."""
        if cooking is None:
            cooking = _native_attr("ConvexCookingOptions")()
        if material is None:
            material = _native_attr("PhysicsMaterialDesc")()
        return self._native.create_static_convex_compound(
            parts,
            pos,
            quat_xyzw,
            cooking,
            material,
            collision_group,
            contact_offset,
            rest_offset,
            register_as_ground,
        )

    def get_contact_forces(
        self, articulation: Articulation | NativeArticulation, ground_only: bool = False
    ) -> Any:
        """Return summed world-space normal and friction forces in N per link.

        The concrete return type is backend-dependent. Treat array-like results
        as borrowed or refreshable data unless you explicitly copy them; later
        simulation steps or synchronization calls may update the underlying
        storage.
        """
        return self._native.get_contact_forces(unwrap_native(articulation), ground_only)

    def get_ground_contact_forces(
        self, articulation: Articulation | NativeArticulation
    ) -> Any:
        """Return contact forces in newtons for the articulation's links against registered ground actors."""
        return self._native.get_ground_contact_forces(unwrap_native(articulation))

    def get_rigid_contact_force(
        self, rigid: RigidDynamic, ground_only: bool = False
    ) -> Any:
        """Return the net recorded contact force on this rigid actor in newtons."""
        return self._native.get_rigid_contact_force(unwrap_native(rigid), ground_only)

    def get_rigid_ground_contact_force(self, rigid: RigidDynamic) -> Any:
        """Return the net force in newtons from contacts between this actor and the ground."""
        return self._native.get_rigid_ground_contact_force(unwrap_native(rigid))

    def set_rigid_collision_material(
        self, rigid: RigidDynamic | RigidStatic, material: PhysicsMaterialDesc
    ) -> int:
        """Change friction and restitution for a rigid actor's collision shapes.

        Rendering is unaffected.
        """
        return self._native.set_rigid_collision_material(unwrap_native(rigid), material)

    def set_rigid_collision_material_overrides(
        self,
        rigid: RigidDynamic | RigidStatic,
        data: Any,
        material_overrides: Sequence[CollisionMaterialOverride],
    ) -> int:
        """Apply individual surface material overrides in the actor's collision shape order."""
        return self._native.set_rigid_collision_material_overrides(
            unwrap_native(rigid), data, material_overrides
        )

    def create_dynamic_rigid(
        self,
        data: Any,
        pos: Any,
        quat_xyzw: Any = (0.0, 0.0, 0.0, 1.0),
        density: float = 1.0,
        collision_group: int = 0,
        contact_offset: float = 0.02,
        rest_offset: float = 0.0,
        material_overrides: Sequence[CollisionMaterialOverride] = (),
        kinematic: bool = False,
    ) -> RigidDynamic:
        """Create a rigid body; triangle collision meshes require kinematic mode."""
        return self._native.create_dynamic_rigid(
            data,
            pos,
            quat_xyzw,
            density,
            collision_group,
            contact_offset,
            rest_offset,
            material_overrides,
            kinematic,
        )

    def set_dt(self, dt: float) -> None:
        """Set the duration of subsequent physics steps in seconds."""
        self._native.set_dt(float(dt))


class Articulation(_NativeWrapper):
    """PhysX articulation wrapper."""

    def __init__(self, native_articulation: Any | None = None):
        native_module = _require_native()
        self._native = (
            native_module.Articulation()
            if native_articulation is None
            else unwrap_native(native_articulation)
        )

    @staticmethod
    def build(
        physics: PhysicsWorld | NativePhysicsWorld,
        data: Any,
        config: ArticulationConfig | None = None,
    ) -> "Articulation":
        """Create physics links and joints from an articulation description using the supplied world and configuration."""
        native_module = _require_native()
        if config is None:
            config = native_module.ArticulationConfig()
        return Articulation(
            native_module.Articulation.build(unwrap_native(physics), data, config)
        )

    @staticmethod
    def build_from_template(physics, template, *, config=None) -> "Articulation":
        """Instantiate physics links and joints from reusable template data in the specified world."""
        native_module = _require_native()
        return Articulation(native_module.Articulation.build_from_template(
            unwrap_native(physics), template, ArticulationConfig() if config is None else config))

    def link(self, name_or_index):
        """Access a native link by name or index while the articulation is alive."""
        return self._native.link(name_or_index)

    def num_links(self) -> int:
        """Return the number of bodies in the articulation, including the root link."""
        return self._native.num_links()

    def get_link_shape_counts(self) -> list[int]:
        """Return the collision shape count for each link in link order.

        Use these counts to size per-shape overrides.
        """
        return self._native.get_link_shape_counts()

    def num_dofs(self) -> int:
        """Return the number of scalar joint coordinates.

        A fixed joint adds no coordinates.
        """
        return self._native.num_dofs()

    def get_link_masses(self):
        """Masses in logical link order, shape ``(B,)``, kg."""
        return self._native.get_link_masses()

    def set_root_velocity(self, linear_velocity, angular_velocity) -> None:
        """Set world linear (m/s) and angular (rad/s) velocities, each shape (3,)."""
        self._native.set_root_velocity(linear_velocity, angular_velocity)

    def get_link_mass_space_inertias(self):
        """Principal inertia in each COM frame, shape ``(B, 3)``, kg*m²."""
        return self._native.get_link_mass_space_inertias()

    def get_link_local_com_poses(self):
        """Link-local ``[position xyz, rotation xyzw]``, shape ``(B, 7)``."""
        return self._native.get_link_local_com_poses()

    def set_link_masses(self, link_indices: Sequence[int], masses) -> None:
        """Set selected masses in kg; inertia remains unchanged."""
        self._native.set_link_masses(link_indices, masses)

    def set_link_mass_space_inertias(self, link_indices: Sequence[int], inertias) -> None:
        """Set the three principal moments per selected link in kg·m² in its mass frame.

        Mass is unchanged.
        """
        self._native.set_link_mass_space_inertias(link_indices, inertias)

    def set_link_local_com_poses(self, link_indices: Sequence[int], poses) -> None:
        """Set each selected link's local center-of-mass pose with XYZ meters and an XYZW unit quaternion.

        The actor pose stays fixed.
        """
        self._native.set_link_local_com_poses(link_indices, poses)

    def release(self) -> None:
        """Release the native articulation and invalidate any borrowed link objects."""
        self._native.release()

    def get_collision_materials(self) -> list[list[PhysicsMaterialDesc]]:
        """Return copies of the collision materials, indexed by link then shape."""
        return self._native.get_collision_materials()

    def set_collision_material(
        self, physics: PhysicsWorld | NativePhysicsWorld, material: PhysicsMaterialDesc
    ) -> int:
        """Assign surface friction and restitution to the selected collision shapes without changing the visual material."""
        return self._native.set_collision_material(unwrap_native(physics), material)

    def set_collision_material_overrides(
        self,
        physics: PhysicsWorld | NativePhysicsWorld,
        material_overrides: Sequence[CollisionMaterialOverride],
    ) -> int:
        """Apply per-shape material changes in link and shape order.

        Match the layout from get_link_shape_counts.
        """
        return self._native.set_collision_material_overrides(
            unwrap_native(physics), material_overrides
        )


class PhysicsBridge(_NativeWrapper):
    """Sync PhysX articulation state into scene/render visuals."""

    def __init__(self):
        self._native = _native_attr("PhysicsBridge")()

    def add(self, artic: Articulation | NativeArticulation, skel_bridge: Any) -> None:
        """Associate an articulation with its skeletal bridge so sync can update the visual pose."""
        self._native.add(unwrap_native(artic), unwrap_native(skel_bridge))

    def sync(self) -> None:
        """Transfer the current simulated poses to visuals.

        Call after stepping and before drawing.
        """
        self._native.sync()

    def set_collision_visible(self, visible: bool) -> None:
        """Show or hide collision overlays independently of rendered object visibility."""
        self._native.set_collision_visible(bool(visible))

    def add_collision_visuals(
        self,
        artic: Articulation | NativeArticulation,
        scene: Any,
        path: str = "/collision",
        visible_by_default: bool = False,
    ):
        """Create debug geometry for the actor's collision shapes without changing the simulation."""
        return self._native.add_collision_visuals(
            unwrap_native(artic), unwrap_native(scene), path, visible_by_default
        )


class PhysicsGpuSystem(_NativeWrapper):
    """Explicit GPU physics synchronization wrapper."""

    def __init__(
        self,
        world: PhysicsWorld | NativePhysicsWorld,
        config: GpuPhysicsConfig | None = None,
    ):
        native_module = _require_native()
        if config is None:
            config = native_module.GpuPhysicsConfig()
        self._native = native_module.PhysicsGpuSystem(unwrap_native(world), config)

    def articulation_row(self, articulation: Articulation | NativeArticulation) -> int:
        """Return the GPU mirror row assigned to this registered articulation.

        Recompute the mapping after rebuilding the GPU system.
        """
        return self._native.articulation_row(unwrap_native(articulation))

    def rigid_row(self, rigid: RigidDynamic) -> int:
        """Return the registered rigid actor's GPU row for indexing state and command buffers."""
        return self._native.rigid_row(unwrap_native(rigid))

    def fetch_d6_wrenches(self, joints: Sequence[D6Joint], output: GpuArrayView) -> None:
        """Write joint wrenches into caller-owned CUDA float32 [N,6] storage.

        The output view supplies the CUDA stream and must remain valid until
        that stream completes. D6Batch.fetch_wrenches manages Torch storage.
        """
        self._native.fetch_d6_wrenches(joints, output)

    def views(self) -> PhysicsGpuStateViews:
        """Return borrowed GPU state views owned by this PhysicsGpuSystem.

        The returned object may reference buffers managed by the native GPU
        physics system. Keep this PhysicsGpuSystem alive while using the views,
        and do not assume values remain unchanged after later simulation,
        synchronization, or refresh operations.
        """
        return self._native.views()


aggregate_contact_sensors_cuda: Callable[..., Any] | None
aggregate_contact_sensors_cuda = (
    _export_native_function("aggregate_contact_sensors_cuda")
    if _native is not None and hasattr(_native, "aggregate_contact_sensors_cuda")
    else None
)


# Sim buffer / visual batch helpers are still registered at the extension
# top-level.  Keep exporting them here as compatibility names until the sim
# namespace is cleaned up separately.
for _name in (
    "SimMemoryType",
    "SimDType",
    "SimLifetimePolicy",
    "GpuArrayView",
    "SimModel",
    "SimState",
    "SimVisualBatch",
):
    if hasattr(_ke, _name):
        globals()[_name] = set_public_module(getattr(_ke, _name), __name__)


__all__ = [
    name
    for name in (
        "unwrap_native",
        "PhysicsGpuDynamicsConfig",
        "PhysicsConfig",
        "PhysicsMaterialDesc",
        "MaterialCombineMode",
        "CollisionMaterialOverride",
        "mjcf_friction_to_physx",
        "ContactPoint",
        "ConvexMeshPart",
        "ConvexCookingOptions",
        "RigidDynamic",
        "RigidStatic",
        "ScenePhysicsSystem",
        "PhysicsWorld",
        "ArticulationConfig",
        "ArticulationTemplate",
        "D6JointConfig",
        "D6Axis",
        "D6Motion",
        "D6DriveAxis",
        "D6DriveConfig",
        "D6Joint",
        "JointBody",
        "Articulation",
        "PhysicsBridge",
        "GpuPhysicsConfig",
        "PhysicsGpuStateViews",
        "PhysicsGpuSystem",
        "NativePhysicsWorld",
        "NativeArticulation",
        "NativePhysicsBridge",
        "NativePhysicsGpuSystem",
        "aggregate_contact_sensors_cuda",
        "SimMemoryType",
        "SimDType",
        "SimLifetimePolicy",
        "GpuArrayView",
        "SimModel",
        "SimState",
        "SimVisualBatch",
    )
    if name in globals() and globals()[name] is not None
]
