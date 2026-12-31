from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ClassVar, overload
import numpy as np
from numpy.typing import ArrayLike, NDArray
from torch import Tensor
from .. import Quat, Vec3
from ..asset import ArticulationDesc, RigidDesc
from ..scene import ArticulationComponent, Prim, RigidBodyComponent
from ..sim import JointWrenchSensor as _JointWrenchSensor
from .articulation_builder import ArticulationBuilder as ArticulationBuilder
from .inspection import PhysXInspectionSource as PhysXInspectionSource
from .scene_runtime import create_scene_runtime as create_scene_runtime

class PhysicsGpuDynamicsConfig:
    temp_buffer_capacity: int
    max_rigid_contact_count: int
    max_rigid_patch_count: int
    heap_capacity: int
    found_lost_pairs_capacity: int
    found_lost_aggregate_pairs_capacity: int
    total_aggregate_pairs_capacity: int
    collision_stack_size: int
    max_num_partitions: int
    def __init__(
        self,
        *,
        temp_buffer_capacity: int = 67108864,
        max_rigid_contact_count: int = 4194304,
        max_rigid_patch_count: int = 524288,
        heap_capacity: int = 268435456,
        found_lost_pairs_capacity: int = 4194304,
        found_lost_aggregate_pairs_capacity: int = 33554432,
        total_aggregate_pairs_capacity: int = 2097152,
        collision_stack_size: int = 268435456,
        max_num_partitions: int = 8,
    ) -> None: ...
    def __repr__(self) -> str: ...

class MaterialCombineMode:
    AVERAGE: ClassVar[MaterialCombineMode]
    MIN: ClassVar[MaterialCombineMode]
    MULTIPLY: ClassVar[MaterialCombineMode]
    MAX: ClassVar[MaterialCombineMode]

class PhysicsConfig:
    friction_combine_mode: MaterialCombineMode
    restitution_combine_mode: MaterialCombineMode
    dt: float
    solver_type: int
    static_friction: float
    dynamic_friction: float
    restitution: float
    enable_gpu: bool
    gpu_dynamics: PhysicsGpuDynamicsConfig
    enable_contact_reports: bool
    enable_body_accelerations: bool
    cpu_dispatcher_threads: int
    bounce_threshold_velocity: float
    friction_offset_threshold: float
    friction_correlation_distance: float
    enable_stabilization: bool
    def __init__(
        self,
        *,
        dt: float = 0.0166666667,
        solver_type: int = 1,
        static_friction: float = 1.0,
        dynamic_friction: float = 1.0,
        restitution: float = 0.0,
        enable_gpu: bool = False,
        gpu_dynamics: PhysicsGpuDynamicsConfig = ...,
        enable_contact_reports: bool = True,
        enable_body_accelerations: bool = False,
        cpu_dispatcher_threads: int = 4,
        bounce_threshold_velocity: float = 2.0,
        friction_offset_threshold: float = 0.04,
        friction_correlation_distance: float = 0.025,
        enable_stabilization: bool = False,
        friction_combine_mode: MaterialCombineMode = ...,
        restitution_combine_mode: MaterialCombineMode = ...,
    ) -> None: ...
    def __repr__(self) -> str: ...
    @staticmethod
    def y_up() -> PhysicsConfig: ...
    @staticmethod
    def z_up() -> PhysicsConfig: ...

class PhysicsMaterialDesc:
    friction_combine_mode: MaterialCombineMode
    restitution_combine_mode: MaterialCombineMode
    static_friction: float
    dynamic_friction: float
    restitution: float
    def __init__(
        self,
        static_friction: float | Sequence[float] = 1.0,
        dynamic_friction: float = 1.0,
        restitution: float = 0.0,
        *,
        friction_combine_mode: MaterialCombineMode = ...,
        restitution_combine_mode: MaterialCombineMode = ...,
    ) -> None: ...
    def as_tuple(self) -> tuple[float, float, float]: ...

class CollisionMaterialOverride:
    body_index: int
    body_name: str
    geom_index: int
    geom_name: str
    material: PhysicsMaterialDesc
    def __init__(
        self, material: PhysicsMaterialDesc | Sequence[float] | None = None
    ) -> None: ...
    @staticmethod
    def all_geoms(
        material: PhysicsMaterialDesc | Sequence[float],
    ) -> CollisionMaterialOverride: ...
    @staticmethod
    def for_body(
        body_name: str, material: PhysicsMaterialDesc | Sequence[float]
    ) -> CollisionMaterialOverride: ...
    @staticmethod
    def for_geom(
        body_name: str,
        geom_name: str,
        material: PhysicsMaterialDesc | Sequence[float],
    ) -> CollisionMaterialOverride: ...
    @staticmethod
    def for_indices(
        body_index: int,
        geom_index: int,
        material: PhysicsMaterialDesc | Sequence[float],
    ) -> CollisionMaterialOverride: ...

def mjcf_friction_to_physx(friction: Sequence[float]) -> PhysicsMaterialDesc: ...

class ContactPoint:
    position: Vec3
    normal: Vec3
    impulse: Vec3
    separation: float

class ConvexMeshPart:
    vertices: Any
    indices: Any
    local_position: tuple[float, float, float]
    local_quat_xyzw: tuple[float, float, float, float]
    vertex_count: int
    triangle_count: int
    def __init__(
        self,
        vertices: Any,
        indices: Any | None = None,
        local_position: Sequence[float] = (0.0, 0.0, 0.0),
        local_quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
    ) -> None: ...
    @staticmethod
    def from_mesh_data(mesh: Any) -> ConvexMeshPart: ...

class ConvexCookingOptions:
    vertex_limit: int
    gpu_compatible: bool
    def __init__(self) -> None: ...

class RigidStatic:
    def get_collision_materials(self) -> list[PhysicsMaterialDesc]: ...
    def get_root_position(self) -> Any: ...
    def get_root_quat_xyzw(self) -> Any: ...
    def set_root_pose(self, pos: Sequence[float], quat_xyzw: Sequence[float]) -> None: ...
    def num_shapes(self) -> int: ...
    def get_convex_collision_meshes(self) -> Any: ...
    def release(self) -> None: ...

class RigidDynamic:
    def get_collision_materials(self) -> list[PhysicsMaterialDesc]: ...
    def get_root_position(self) -> Any: ...
    def get_root_quat_xyzw(self) -> Any: ...
    def get_root_linear_velocity(self) -> Any: ...
    def get_root_angular_velocity(self) -> Any: ...
    def get_mass(self) -> float: ...
    def is_sleeping(self) -> bool: ...
    def set_mass(self, mass: float) -> None: ...
    def set_mass_space_inertia(self, inertia: ArrayLike) -> None: ...
    def get_local_com_pose(self) -> NDArray[np.float32]: ...
    def set_local_com_pose(self, pose: ArrayLike) -> None: ...
    def num_shapes(self) -> int: ...
    def get_convex_collision_meshes(self) -> list[Any]: ...
    def get_inverse_mass(self) -> float: ...
    def get_local_com_position(self) -> Any: ...
    def get_local_com_quat_xyzw(self) -> Any: ...
    def get_mass_space_inertia(self) -> Any: ...
    def get_mass_space_inverse_inertia(self) -> Any: ...
    def set_kinematic(self, enabled: bool = True) -> None: ...
    def release(self) -> None: ...
    def set_root_state(
        self,
        pos: Any,
        quat_xyzw: Any,
        linear_velocity: Any = ...,
        angular_velocity: Any = ...,
    ) -> None: ...
    def add_force(self, force: Any) -> None: ...
    def set_root_velocity(self, linear_velocity: ArrayLike, angular_velocity: ArrayLike) -> None:
        """Set world linear velocity in m/s and angular velocity in rad/s without changing the pose."""
    def add_force_at_position(self, force: Any, position: Any) -> None: ...

class NativePhysicsWorld: ...
class NativeArticulation: ...
class NativePhysicsBridge: ...
class NativePhysicsGpuSystem: ...

def unwrap_native(obj: Any) -> Any: ...

class D6Axis:
    X: ClassVar[D6Axis]
    Y: ClassVar[D6Axis]
    Z: ClassVar[D6Axis]
    TWIST: ClassVar[D6Axis]
    SWING1: ClassVar[D6Axis]
    SWING2: ClassVar[D6Axis]
    def __int__(self) -> int: ...

class D6Motion:
    LOCKED: ClassVar[D6Motion]
    LIMITED: ClassVar[D6Motion]
    FREE: ClassVar[D6Motion]

class D6DriveAxis:
    X: ClassVar[D6DriveAxis]
    Y: ClassVar[D6DriveAxis]
    Z: ClassVar[D6DriveAxis]
    TWIST: ClassVar[D6DriveAxis]
    SWING: ClassVar[D6DriveAxis]
    SLERP: ClassVar[D6DriveAxis]

class D6DriveConfig:
    stiffness: float
    damping: float
    force_limit: float
    acceleration: bool
    def __init__(self, *, stiffness: float = 0, damping: float = 0,
                 force_limit: float = ..., acceleration: bool = False) -> None:
        """Configure stiffness, damping and the effort limit for a drive.

        Zero gains disable the corresponding response.
        """

class D6JointConfig:
    locked_axes: Sequence[bool]
    motions: Sequence[D6Motion]
    linear_limits: Sequence[Sequence[float]]
    twist_limits: Sequence[float]
    swing_limits: Sequence[float]
    drives: dict[D6DriveAxis, D6DriveConfig]
    drive_target: Sequence[float]
    drive_linear_velocity: Sequence[float]
    drive_angular_velocity: Sequence[float]
    break_force: float
    break_torque: float
    enabled: bool
    frame0: Sequence[float]
    frame1: Sequence[float]
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(self, config: D6JointConfig) -> None: ...
    def validate(self) -> None: ...

class JointBody:
    @property
    def valid(self) -> bool: ...

class D6Joint:
    @property
    def valid(self) -> bool: ...
    @property
    def enabled(self) -> bool: ...
    @property
    def frame0(self) -> list[float]: ...
    @property
    def frame1(self) -> list[float]: ...
    @property
    def broken(self) -> bool: ...
    @property
    def config(self) -> D6JointConfig: ...
    def set_motion(self, axis: D6Axis, motion: D6Motion) -> None:
        """Choose whether an axis is locked, limited or free.

        Set bounds separately for a limited axis.
        """
    def set_linear_limit(self, axis: D6Axis, lower: float, upper: float) -> None:
        """Set lower and upper travel bounds in meters for a linear axis with limited motion."""
    def set_twist_limit(self, lower: float, upper: float) -> None:
        """Set the lower and upper twist angles about the joint X axis in radians."""
    def set_swing_limit(self, y_angle: float, z_angle: float) -> None:
        """Bound the swing cone with angular limits in radians about the two swing axes."""
    def set_drive(self, axis: D6DriveAxis, config: D6DriveConfig) -> None:
        """Apply spring, damping and effort settings to the specified drive axis.

        Configure the target separately.
        """
    def set_drive_target(self, pose: Sequence[float]) -> None:
        """Set the target pose relative to the joint frames using XYZ meters followed by an XYZW unit quaternion."""
    def set_drive_velocity(self, linear: Sequence[float], angular: Sequence[float]) -> None:
        """Set relative linear and angular target velocities in the joint frame, in m/s and rad/s."""
    def set_break_force(self, force: float, torque: float) -> None:
        """Set force and torque thresholds for joint failure in newtons and newton-meters."""
    def get_wrench(self) -> list[float]: ...
    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable constraint solving while retaining the joint configuration."""
    def set_frame0(self, frame0: Sequence[float]) -> None:
        """Set the first attachment frame relative to its actor.

        An endpoint without an actor uses world coordinates.
        """
    def set_frame1(self, frame1: Sequence[float]) -> None:
        """Set the second attachment frame relative to its actor.

        Use meters and an XYZW unit quaternion.
        """
    def set_frames(self, frame0: Sequence[float], frame1: Sequence[float]) -> None:
        """Update both attachment frames together.

        Each pose belongs to its own endpoint.
        """
    def release(self) -> None:
        """Free the native constraint without releasing the attached actors."""

class D6Batch:
    joints: tuple[D6Joint, ...]
    def __init__(self, joints: Sequence[D6Joint]) -> None: ...
    @classmethod
    def create_world_frames(
        cls, world: PhysicsWorld | NativePhysicsWorld, articulations: Sequence[Articulation],
        frame_names: Sequence[str], *, world_frames: ArrayLike | Tensor,
        config: D6JointConfig | None = None,
    ) -> D6Batch: ...
    @classmethod
    def create(
        cls, world: PhysicsWorld | NativePhysicsWorld,
        bodies0: Sequence[JointBody | RigidDynamic | RigidStatic | None],
        bodies1: Sequence[JointBody | RigidDynamic | RigidStatic | None], *,
        frames0: ArrayLike | Tensor, frames1: ArrayLike | Tensor,
        config: D6JointConfig | None = None,
    ) -> D6Batch: ...
    def set_frames0(self, indices: Sequence[int], frames: ArrayLike | Tensor) -> None: ...
    def set_frames1(self, indices: Sequence[int], frames: ArrayLike | Tensor) -> None: ...
    @classmethod
    def create_world_links(
        cls, world: PhysicsWorld | NativePhysicsWorld, articulations: Sequence[Articulation],
        link_indices: Sequence[int], *, world_frames: ArrayLike | Tensor,
        link_frames: ArrayLike | Tensor, config: D6JointConfig | None = None,
    ) -> D6Batch: ...
    @property
    def size(self) -> int: ...
    @property
    def enabled(self) -> list[bool]: ...
    def set_enabled(self, indices: Sequence[int], enabled: bool) -> None: ...
    def set_world_frames(self, indices: Sequence[int], frames: ArrayLike | Tensor) -> None: ...
    def set_link_frames(self, indices: Sequence[int], frames: ArrayLike | Tensor) -> None: ...
    @property
    def broken(self) -> list[bool]: ...
    def set_motion(self, indices: Sequence[int], axis: D6Axis, motion: D6Motion) -> None: ...
    def set_linear_limit(self, indices: Sequence[int], axis: D6Axis, lower: float, upper: float) -> None: ...
    def set_twist_limit(self, indices: Sequence[int], lower: float, upper: float) -> None: ...
    def set_swing_limit(self, indices: Sequence[int], y_angle: float, z_angle: float) -> None: ...
    def set_drive(self, indices: Sequence[int], axis: D6DriveAxis, config: D6DriveConfig) -> None: ...
    def set_drive_targets(self, indices: Sequence[int], poses: ArrayLike | Tensor) -> None: ...
    def set_drive_velocity(self, indices: Sequence[int], linear: Sequence[float], angular: Sequence[float]) -> None: ...
    def set_break_force(self, indices: Sequence[int], force: float, torque: float) -> None: ...
    def get_wrenches(self, indices: Sequence[int] | None = None) -> NDArray[np.float32]: ...
    def add_joint_wrench_sensor(self, *, name: str = "d6_wrench", gpu_system: PhysicsGpuSystem | NativePhysicsGpuSystem | None = None) -> _JointWrenchSensor: ...
    def fetch_wrenches(self, *, gpu_system: PhysicsGpuSystem | NativePhysicsGpuSystem | None = None) -> None: ...
    @property
    def wrenches(self) -> Tensor: ...
    def release(self) -> None: ...

class ScenePhysicsSystem:
    @property
    def registration_count(self) -> int: ...
    def register_rigid_body(self, prim: Prim) -> None: ...
    def register_articulation(self, root: Prim) -> None: ...
    def register_subtree(self, root: Prim) -> None: ...
    def unregister(self, component: RigidBodyComponent | ArticulationComponent) -> bool: ...
    def clear(self) -> None: ...
    def reset(self) -> None: ...
    def get_state(self, prim: Prim) -> dict[str, Any]: ...
    def sync_before_simulation(self) -> None: ...
    def sync_after_simulation(self) -> None: ...
    def step(self) -> None: ...

class PhysicsWorld:
    native: NativePhysicsWorld
    def get_static_collision_geometry(self) -> list[dict[str, Any]]:
        """Copy static simulation geometry with xyz/xyzw poses and snapshot-local indices."""
        ...
    def get_collision_geometry(self, articulation: Articulation, *,
                               environment: Sequence[RigidStatic] = (),
                               include_mesh_data: bool = False) -> dict[str, Any]:
        """Copy actual collider metadata, with optional unscaled cooked mesh data."""
        ...
    def query_collisions(self, articulation: Articulation, link_poses: ArrayLike | Tensor, *,
                         environment: Sequence[RigidStatic] = (), self_collision: bool = True,
                         exclude_adjacent: bool = True,
                         body_pairs: Sequence[Sequence[int]] | None = None,
                         excluded_body_pairs: Sequence[Sequence[int]] = (),
                         excluded_environment_pairs: Sequence[Sequence[int]] = (),
                         include_contacts: bool = False) -> list[dict[str, Any]]:
        """Query single/batched world xyz/xyzw link poses without stepping or mutation."""
        ...
    def __init__(self, config: PhysicsConfig | None = None) -> None: ...
    def step(self) -> None: ...
    def joint_body(self, body: RigidDynamic | RigidStatic) -> JointBody: ...
    def create_d6_joint(
        self, body0: JointBody | RigidDynamic | RigidStatic | None,
        body1: JointBody | RigidDynamic | RigidStatic | None, *,
        config: D6JointConfig | None = None,
    ) -> D6Joint: ...
    def add_default_ground(self) -> None: ...
    def clear_ground_actors(self) -> None: ...
    def num_ground_actors(self) -> int: ...
    def num_cached_materials(self) -> int: ...
    def num_cached_triangle_meshes(self) -> int: ...
    def get_simulation_statistics(self) -> dict[str, int]: ...
    def remove_static_actor(self, actor: RigidStatic) -> None: ...
    def add_triangle_mesh(
        self, mesh: Any, *, position: Sequence[float] = ...,
        quat_xyzw: Sequence[float] = ..., material: PhysicsMaterialDesc | None = None,
        gpu_compatible: bool = True, contact_offset: float = 0.02,
        rest_offset: float = 0.0, register_as_ground: bool = True,
        num_prims_per_leaf: int = 4, weld_tolerance: float = 0.0,
    ) -> RigidStatic: ...
    def num_body_actors(self) -> int: ...
    def num_contacts(self) -> int: ...
    def get_contacts(self, rigid: RigidDynamic | None = None) -> Sequence[ContactPoint]:
        """Return last-step snapshots; select rigid to orient impulses onto it.

        Positions are world-space meters; impulses are N*s. Sleeping pairs may
        report no contacts. Divide impulse by simulation dt for force in N.
        """
        ...
    def clear_contacts(self) -> None: ...
    def add_static_box(
        self,
        half_extents: Sequence[float],
        pos: Sequence[float],
        quat_xyzw: Sequence[float] = ...,
        register_as_ground: bool = True,
    ) -> RigidStatic: ...
    def add_heightfield(
        self,
        heights: Any,
        rows: int,
        cols: int,
        horizontal_scale: float = 1.0,
        up_axis: Any = ...,
        center: bool = True,
        register_as_ground: bool = True,
        material: PhysicsMaterialDesc | None = None,
    ) -> bool: ...
    def add_heightmap_collision(
        self,
        path: str,
        up_axis: Any = ...,
        horizontal_scale: float = 1.0,
        height_scale: float = 64.0,
        height_offset: float = -16.0,
        sample_stride: int = 1,
        center: bool = True,
        register_as_ground: bool = True,
        material: PhysicsMaterialDesc | None = None,
    ) -> bool: ...
    def create_dynamic_box(
        self,
        half_extents: Sequence[float],
        pos: Sequence[float],
        quat_xyzw: Sequence[float] = ...,
        density: float = 1.0,
    ) -> RigidDynamic: ...
    def create_dynamic_sphere(
        self,
        radius: float,
        pos: Sequence[float],
        quat_xyzw: Sequence[float] = ...,
        density: float = 1.0,
    ) -> RigidDynamic: ...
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
    ) -> RigidDynamic: ...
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
    ) -> Any: ...
    def get_contact_forces(
        self, articulation: Articulation | NativeArticulation, ground_only: bool = False
    ) -> Any:
        """Return contact-force data for an articulation.

        The concrete return type is backend-dependent. Treat array-like results
        as borrowed or refreshable data unless you explicitly copy them; later
        simulation steps or synchronization calls may update the underlying
        storage.
        """
        ...
    def get_ground_contact_forces(
        self, articulation: Articulation | NativeArticulation
    ) -> Any: ...
    def get_rigid_contact_force(
        self, rigid: RigidDynamic, ground_only: bool = False
    ) -> Any: ...
    def get_rigid_ground_contact_force(self, rigid: RigidDynamic) -> Any: ...
    def set_rigid_collision_material(
        self, rigid: RigidDynamic | RigidStatic, material: PhysicsMaterialDesc
    ) -> int: ...
    def set_rigid_collision_material_overrides(
        self,
        rigid: RigidDynamic | RigidStatic,
        data: RigidDesc,
        material_overrides: Sequence[CollisionMaterialOverride],
    ) -> int: ...
    def create_rigid_from_prim(self, prim: Prim) -> RigidDynamic | RigidStatic: ...
    def get_scene_physics_system(self) -> ScenePhysicsSystem: ...
    def create_dynamic_rigid(
        self,
        data: RigidDesc,
        pos: Any,
        quat_xyzw: Any = ...,
        density: float = 1.0,
        collision_group: int = 0,
        contact_offset: float = 0.02,
        rest_offset: float = 0.0,
        material_overrides: Sequence[CollisionMaterialOverride] = ...,
        kinematic: bool = False,
    ) -> RigidDynamic: ...
    def create_static_rigid(
        self, data: RigidDesc, pos: Any, quat_xyzw: Any = ...,
        collision_group: int = 0, contact_offset: float = 0.02,
        rest_offset: float = 0.0,
        material_overrides: Sequence[CollisionMaterialOverride] = ...,
    ) -> Any: ...
    def set_dt(self, dt: float) -> None: ...

class ArticulationConfig:
    fix_base: bool
    disable_self_collision: bool
    use_aggregate: bool
    solver_iterations: int
    solver_position_iteration_count: int
    solver_velocity_iteration_count: int
    collision_group: int
    root_linear_damping: float
    root_angular_damping: float
    link_linear_damping: float
    link_angular_damping: float
    max_angular_velocity: float
    max_depenetration_velocity: float
    sleep_threshold: float
    stabilization_threshold: float
    enable_gyroscopic_forces: bool
    contact_offset: float
    rest_offset: float
    enable_ccd: bool
    material_overrides: list[CollisionMaterialOverride]
    def __init__(
        self,
        *,
        fix_base: bool = True,
        disable_self_collision: bool = True,
        use_aggregate: bool = False,
        solver_position_iteration_count: int = 16,
        solver_velocity_iteration_count: int = 1,
        collision_group: int = 0,
        root_linear_damping: float = 0.0,
        root_angular_damping: float = 0.05,
        link_linear_damping: float = 0.0,
        link_angular_damping: float = 0.05,
        max_angular_velocity: float = 100.0,
        max_depenetration_velocity: float = 1e32,
        sleep_threshold: float = 0.005,
        stabilization_threshold: float = 0.0005,
        enable_gyroscopic_forces: bool = False,
        contact_offset: float = 0.02,
        rest_offset: float = 0.0,
        material_overrides: Sequence[CollisionMaterialOverride] = ...,
        enable_ccd: bool = False,
    ) -> None: ...
    def __repr__(self) -> str: ...
    @staticmethod
    def fixed_base() -> ArticulationConfig: ...
    @staticmethod
    def free_base() -> ArticulationConfig: ...

class ArticulationTemplate:
    source_data: ArticulationDesc
    body_names: list[str]
    source_frames: list[Any]
    fixed_frames: list[Any]
    body_source_indices: list[int]
    @staticmethod
    def create(data: Any, config: ArticulationConfig = ...) -> ArticulationTemplate: ...
    def num_links(self) -> int: ...
    def num_dofs(self) -> int: ...

class Articulation:
    def set_root_velocity(self, linear_velocity: ArrayLike, angular_velocity: ArrayLike) -> None: ...
    def get_link_masses(self) -> NDArray[np.float32]: ...
    def get_link_mass_space_inertias(self) -> NDArray[np.float32]: ...
    def get_link_local_com_poses(self) -> NDArray[np.float32]: ...
    def set_link_masses(self, link_indices: Sequence[int], masses: ArrayLike) -> None: ...
    def set_link_mass_space_inertias(self, link_indices: Sequence[int], inertias: ArrayLike) -> None: ...
    def set_link_local_com_poses(self, link_indices: Sequence[int], poses: ArrayLike) -> None: ...
    def get_root_quat_xyzw(self) -> NDArray[np.float32]: ...
    def get_link_quats_xyzw(self) -> NDArray[np.float32]:
        """Return flat world-space XYZW quaternions, with 4 values per link."""
        ...
    def reset_root(
        self, pos: ArrayLike = (0., 0., 0.),
        quat_xyzw: ArrayLike | Quat = (0., 0., 0., 1.),
    ) -> None: ...
    @property
    def body_names(self) -> list[str]: ...
    @property
    def frame_names(self) -> list[str]: ...
    def get_body_id(self, name: str) -> int: ...
    @staticmethod
    def build_from_template(
        physics: PhysicsWorld | NativePhysicsWorld, template: ArticulationTemplate, *,
        config: ArticulationConfig | None = None,
    ) -> Articulation: ...
    def link(self, name_or_index: str | int) -> JointBody: ...
    def set_armature(self, value: float) -> None: ...
    def set_armatures(self, values: list[float]) -> None: ...
    def get_local_debug_frames(self) -> list[dict]: ...
    def get_link_incoming_joint_forces(self) -> np.ndarray: ...
    def get_dof_projected_joint_forces(self) -> np.ndarray: ...
    def get_dof_joint_force_indices(self) -> list[int]: ...
    native: NativeArticulation
    def __init__(self, native_articulation: Any | None = None) -> None: ...
    @staticmethod
    def build(
        physics: PhysicsWorld | NativePhysicsWorld,
        data: Any,
        config: ArticulationConfig | None = None,
    ) -> Articulation: ...
    def num_links(self) -> int: ...
    def get_link_shape_counts(self) -> list[int]: ...
    def num_dofs(self) -> int: ...
    def release(self) -> None: ...
    def get_collision_materials(self) -> list[list[PhysicsMaterialDesc]]: ...
    def set_collision_material(
        self, physics: PhysicsWorld | NativePhysicsWorld, material: PhysicsMaterialDesc
    ) -> int: ...
    def set_collision_material_overrides(
        self,
        physics: PhysicsWorld | NativePhysicsWorld,
        material_overrides: Sequence[CollisionMaterialOverride],
    ) -> int: ...

class PhysicsBridge:
    native: NativePhysicsBridge
    def __init__(self) -> None: ...
    def add(
        self, artic: Articulation | NativeArticulation, skel_bridge: Any
    ) -> None: ...
    def sync(self) -> None: ...
    def set_collision_visible(self, visible: bool) -> None: ...
    def add_collision_visuals(
        self,
        artic: Articulation | NativeArticulation,
        scene: Any,
        path: str = "/collision",
        visible_by_default: bool = False,
    ) -> Any: ...

class GpuPhysicsConfig:
    cuda_device_id: int
    max_contact_pairs: int
    max_contact_points: int
    def __init__(
        self,
        *,
        cuda_device_id: int = 0,
        max_contact_pairs: int = 65536,
        max_contact_points: int = 262144,
    ) -> None: ...
    def __repr__(self) -> str: ...

class PhysicsGpuStateViews:
    rigid_accelerations: GpuArrayView
    articulation_dense_jacobians: GpuArrayView
    articulation_mass_matrices: GpuArrayView
    articulation_gravity_forces: GpuArrayView
    articulation_coriolis_forces: GpuArrayView
    articulation_link_accelerations: GpuArrayView
    articulation_link_forces: GpuArrayView
    articulation_link_torques: GpuArrayView
    articulation_com_world: GpuArrayView
    articulation_com_root: GpuArrayView
    articulation_centroidal_momentum_matrices: GpuArrayView
    articulation_centroidal_bias_forces: GpuArrayView

class PhysicsGpuSystem:
    def apply_rigid_vel(self, indices: GpuArrayView | None = None) -> None: ...
    native: NativePhysicsGpuSystem
    def __init__(
        self,
        world: PhysicsWorld | NativePhysicsWorld,
        config: GpuPhysicsConfig | None = None,
    ) -> None: ...
    def articulation_row(
        self, articulation: Articulation | NativeArticulation
    ) -> int: ...
    def rigid_row(self, rigid: RigidDynamic) -> int: ...
    def fetch_d6_wrenches(self, joints: Sequence[D6Joint], output: GpuArrayView) -> None: ...
    def rigid_accelerations(self) -> GpuArrayView: ...
    def fetch_rigid_accelerations(self) -> None: ...
    def articulation_generalized_dof_count(self, articulation_row: int) -> int: ...
    def articulation_jacobian_row_count(self, articulation_row: int) -> int: ...
    def articulation_max_generalized_dofs(self) -> int: ...
    def articulation_max_jacobian_rows(self) -> int: ...
    def articulation_dense_jacobians(self) -> GpuArrayView: ...
    def articulation_mass_matrices(self) -> GpuArrayView: ...
    def articulation_gravity_forces(self) -> GpuArrayView: ...
    def articulation_coriolis_forces(self) -> GpuArrayView: ...
    def compute_articulation_dense_jacobians(self) -> None: ...
    def compute_articulation_mass_matrices(self) -> None: ...
    def compute_articulation_gravity_forces(self) -> None: ...
    def compute_articulation_coriolis_forces(self) -> None: ...
    def articulation_link_accelerations(self) -> GpuArrayView: ...
    def articulation_link_forces(self) -> GpuArrayView: ...
    def articulation_link_torques(self) -> GpuArrayView: ...
    def fetch_articulation_link_accelerations(self) -> None: ...
    def prepare_articulation_link_commands(self) -> None: ...
    def apply_articulation_link_forces(self) -> None: ...
    def apply_articulation_link_torques(self) -> None: ...
    def articulation_com_world(self) -> GpuArrayView: ...
    def articulation_com_root(self) -> GpuArrayView: ...
    def articulation_centroidal_momentum_matrices(self) -> GpuArrayView: ...
    def articulation_centroidal_bias_forces(self) -> GpuArrayView: ...
    def compute_articulation_com_world(self) -> None: ...
    def compute_articulation_com_root(self) -> None: ...
    def compute_articulation_centroidal_momentum(self) -> None: ...
    def views(self) -> PhysicsGpuStateViews:
        """Return borrowed GPU state views owned by this PhysicsGpuSystem.

        The returned object may reference buffers managed by the native GPU
        physics system. Keep this PhysicsGpuSystem alive while using the views,
        and do not assume values remain unchanged after later simulation,
        synchronization, or refresh operations.
        """
        ...

aggregate_contact_sensors_cuda: Callable[..., Any] | None

class SimMemoryType: ...
class SimDType: ...
class SimLifetimePolicy: ...
class GpuArrayView: ...
class SimModel:
    def __init__(self) -> None: ...
    def add_shape(
        self,
        body_id: int,
        renderable_handle: int,
        local_pos: Sequence[float] = (0.0, 0.0, 0.0),
        local_quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        name: str = "",
        *,
        local_scale: Sequence[float] = (1.0, 1.0, 1.0),
    ) -> int: ...
class SimState: ...
class SimVisualBatch: ...
