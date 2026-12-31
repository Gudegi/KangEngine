"""Asset loaders and model assets."""

from __future__ import annotations

import numpy.typing as npt
from os import PathLike
from ..app import App
from ..visual.skin import SkinVisual
from ..tasks import TaskStatus
from types import ModuleType
from typing import Callable, Literal, Sequence, overload

from .. import UpAxis, Vec3, Mat4
from ..animation import SkeletonMotion, SkeletonTree
from ..tasks import BackgroundTasks as BackgroundTasks, TaskPriority as TaskPriority, TaskHandle
from ..utils import CoordinateSystem
from ..scene import MeshData, SkinnedMeshData, LightType, RectLight, DomeLight
from ..material import Material, NativeMaterial
from ..physics import PhysicsMaterialDesc
from . import amass as amass, smpl as smpl
from .manager import AssetJob as AssetJob, AssetManager as AssetManager
from .amass import AMASSInfo as AMASSInfo, AMASSLoader as AMASSLoader
from .rigid_asset import load_obj_rigid as load_obj_rigid, rigid_from_terrain_mesh as rigid_from_terrain_mesh
from .smpl import (
    SMPLBody as SMPLBody,
    SMPLHBody as SMPLHBody,
    SMPLHModel as SMPLHModel,
    SMPLModel as SMPLModel,
    SMPLXBody as SMPLXBody,
    SMPLXModel as SMPLXModel,
)

class SceneImport:
    """Import geometry under an unused path with native OpenGL or WebGPU."""

    def __init__(
        self, app: App, tasks: BackgroundTasks, path: str, source: str | PathLike[str],
        *, scale: float | None = None, priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> None: ...
    @staticmethod
    def from_fbx_character(
        app: App, tasks: BackgroundTasks, path: str, fbx_path: str | PathLike[str],
        *, bind_fbx_path: str | PathLike[str] | None = None, clip_index: int = -1,
        fps: float = -1.0, scale: float | None = None,
        priority: TaskPriority = TaskPriority.NORMAL, after: Sequence[TaskHandle] = (),
    ) -> SceneImport: ...
    def take_character(self) -> SkinVisual: ...
    def advance(self) -> bool: ...
    def cancel(self) -> None: ...
    def status(self) -> TaskStatus: ...
    def progress(self) -> tuple[str, int, int]: ...

class ImportDiagnostics:
    """Warnings collected while importing an asset."""

    warnings: list[str]

class ArticulationDesc:
    visual_geoms: list[VisualGeomDesc]
    collision_geoms: dict[int, list[CollisionGeomDesc]]
    inertials: dict[int, InertialDesc]
    joints: dict[int, list[JointDesc]]
    asset_dir: str
    fixed_frames: list[FixedFrameDesc]
    sites: dict[str, SiteDesc]
    def add_fixed_frame(self, frame: FixedFrameDesc) -> None:
        """Attach a named reference frame at a fixed transform relative to a link without introducing an actuated DOF."""
    skeleton_tree: SkeletonTree
    traversal_order: Literal["DFS", "BFS", "AUTHORED"]
    def __init__(self, skeleton_tree: SkeletonTree, *, joints: dict[int, list[JointDesc]],
                 collision_geoms: dict[int, list[CollisionGeomDesc]],
                 inertials: dict[int, InertialDesc],
                 visual_geoms: Sequence[VisualGeomDesc] = ...,
                 asset_dir: str = "") -> None: ...
class RigidDesc:
    """One body's source geometry; treat descriptors as immutable after instancing."""
    name: str
    asset_dir: str
    visual_geoms: list[VisualGeomDesc]
    collision_geoms: list[CollisionGeomDesc]
    inertial: InertialDesc | None
    def __init__(self, *, name: str = "rigid",
                 visual_geoms: Sequence[VisualGeomDesc] = ...,
                 collision_geoms: Sequence[CollisionGeomDesc] = ...,
                 inertial: InertialDesc | None = None, asset_dir: str = "") -> None: ...
    @staticmethod
    def from_articulation(data: ArticulationDesc) -> RigidDesc: ...
class CollisionGeomDesc:
    type: CollisionGeomDescType
    physics_material: PhysicsMaterialDesc
    name: str
    mesh_file: str
    mesh_data: MeshData | None
    pos: object
    quat: object
    size: list[float]
    has_from_to: bool
    from_pos: object
    to_pos: object
    @overload
    def __init__(self, *, type: CollisionGeomDescType, size: Sequence[float],
                 position: Sequence[float], quat_xyzw: Sequence[float]) -> None: ...
    @overload
    def __init__(self, *, type: CollisionGeomDescType, mesh: MeshData,
                 position: Sequence[float] = ...,
                 quat_xyzw: Sequence[float] = ...) -> None: ...
class CollisionGeomDescType:
    CAPSULE: CollisionGeomDescType
    CYLINDER: CollisionGeomDescType
    SPHERE: CollisionGeomDescType
    BOX: CollisionGeomDescType
    CONVEX_MESH: CollisionGeomDescType
    TRIANGLE_MESH: CollisionGeomDescType
class InertialDesc:
    mass: float
    com: object
    quat: object
    diag_inertia: object
    def __init__(self, mass: float, *, diag_inertia: Sequence[float],
                 com: Sequence[float], quat_xyzw: Sequence[float] = ...) -> None: ...
class JointDescType:
    REVOLUTE: JointDescType
    PRISMATIC: JointDescType
class JointDesc:
    name: str
    type: JointDescType
    axis: Vec3
    joint_offset: npt.NDArray
    lo_limit: float
    hi_limit: float
    kp: float
    kd: float
    armature: float
    effort_limit: float
    velocity_limit: float
    def __init__(self, name: str, *, type: JointDescType, axis: Sequence[float],
                 joint_offset: Sequence[float], lo_limit: float, hi_limit: float,
                 kp: float = 0., kd: float = 0.) -> None: ...
class FixedFrameDesc:
    name: str
    body_index: int
    pos: object
    quat: object
    def __init__(self, name: str, *, body_index: int,
                 pos: Sequence[float] = ..., quat_xyzw: Sequence[float] = ...) -> None: ...
class SiteDesc(FixedFrameDesc): ...
class SiteDescType: ...
class VisualGeomDesc:
    """Source mesh, material, and body-local pose in metres; scale precedes pose."""
    body_name: str
    body_index: int
    mesh_file: str
    mesh_data: MeshData | None
    @property
    def material(self) -> NativeMaterial | None: ...
    @material.setter
    def material(self, value: Material | NativeMaterial | None) -> None: ...
    pos: object
    quat: object
    quat_xyzw: tuple[float, float, float, float]
    rgba: object
    scale: object
    def __init__(self, *, mesh_data: MeshData | None = None, mesh_file: str = "",
                 position: Sequence[float] = ..., quat_xyzw: Sequence[float] = ...,
                 scale: Sequence[float] = ..., rgba: Sequence[float] = ...,
                 body_index: int = 0, body_name: str = "",
                 material: Material | NativeMaterial | None = None) -> None: ...

class MJCFImportResult:
    articulation: ArticulationDesc
    diagnostics: ImportDiagnostics

class MJCFLoader:
    """Load MJCF/XML articulation descriptions."""

    @staticmethod
    def load(
        mjcf_path: str,
        scale: float = 1.0,
        order: Literal["DFS", "BFS"] = "DFS",
        target_coordinate_system: CoordinateSystem = CoordinateSystem.Z_UP_X_FORWARD,
    ) -> ArticulationDesc: ...
    @staticmethod
    def parse(
        mjcf_path: str,
        scale: float = 1.0,
        order: Literal["DFS", "BFS"] = "DFS",
        target_coordinate_system: CoordinateSystem = CoordinateSystem.Z_UP_X_FORWARD,
    ) -> MJCFImportResult: ...

class URDFImportResult:
    articulation: ArticulationDesc
    diagnostics: ImportDiagnostics

class URDFLoader:
    """Load URDF articulation descriptions."""

    @staticmethod
    def load(
        urdf_path: str,
        scale: float = 1.0,
        order: Literal["DFS", "BFS"] = "DFS",
        target_coordinate_system: CoordinateSystem = CoordinateSystem.Z_UP_X_FORWARD,
    ) -> ArticulationDesc: ...
    @staticmethod
    def parse(
        urdf_path: str,
        scale: float = 1.0,
        order: Literal["DFS", "BFS"] = "DFS",
        target_coordinate_system: CoordinateSystem = CoordinateSystem.Z_UP_X_FORWARD,
    ) -> URDFImportResult: ...

class BVHImportResult:
    """BVH motion and source-file metadata returned by :meth:`BVHLoader.parse`."""

    motion: SkeletonMotion
    diagnostics: ImportDiagnostics
    frame_count: int
    frame_time: float
    frame_rate: float

class MotionLoadTask(TaskHandle):
    """An asynchronous BVH or FBX motion request."""

    def on_ready(self, callback: Callable[[SkeletonMotion], None]) -> None: ...
    def result(self) -> SkeletonMotion | None:
        """Take the motion once or return None if cancelled.

        Raises:
            RuntimeError: The load failed, is pending or was already consumed.
        """
        ...

class SkeletonLoadTask(TaskHandle):
    """Pending SkeletonTree result."""
    def on_ready(self, callback: Callable[[SkeletonTree], None]) -> None: ...
    def result(self) -> SkeletonTree | None: ...

class BVHImportTask(TaskHandle):
    """Pending BVHImportResult result."""
    def on_ready(self, callback: Callable[[BVHImportResult], None]) -> None: ...
    def result(self) -> BVHImportResult | None: ...

class BVHLoader:
    """Load a BVH hierarchy or sampled skeleton motion."""

    @staticmethod
    def load_skeleton_async(
        tasks: BackgroundTasks,
        bvh_path: str,
        scale: float = 1.0,
        has_armature_joint: bool = False,
        *,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> SkeletonLoadTask: ...

    @staticmethod
    def parse_async(
        tasks: BackgroundTasks,
        bvh_path: str,
        scale: float = 1.0,
        has_armature_joint: bool = False,
        *,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> BVHImportTask: ...

    @staticmethod
    def load_skeleton(
        bvh_path: str,
        scale: float = 1.0,
        has_armature_joint: bool = False,
    ) -> SkeletonTree:
        """Load only the skeleton hierarchy from ``bvh_path``."""
        ...

    @staticmethod
    def load_motion(
        bvh_path: str,
        scale: float = 1.0,
        has_armature_joint: bool = False,
    ) -> SkeletonMotion:
        """Load the hierarchy and animation frames as a ``SkeletonMotion``."""
        ...

    @staticmethod
    def load_motion_async(
        tasks: BackgroundTasks,
        bvh_path: str,
        scale: float = 1.0,
        has_armature_joint: bool = False,
        *,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> MotionLoadTask:
        """Run after the supplied tasks succeed. Keep all handles alive.

        A failed or cancelled prerequisite cancels its dependents. Priority
        selects among ready jobs and cannot interrupt a running job.
        """
        ...

    @staticmethod
    def parse(
        bvh_path: str,
        scale: float = 1.0,
        has_armature_joint: bool = False,
    ) -> BVHImportResult:
        """Load BVH motion together with diagnostics and source timing metadata."""
        ...

class FBXAnimationClipInfo:
    """Animation clip metadata discovered in an FBX file."""

    name: str
    start_time: float
    end_time: float
    frame_rate: float

class FBXMaterialInfo:
    """Material metadata imported from an FBX file."""

    metallic: float
    roughness: float
    emissive_color: list[float]
    metallic_texture_path: str
    roughness_texture_path: str
    ao_texture_path: str
    emissive_texture_path: str
    opacity_texture_path: str

    name: str
    diffuse_color: tuple[float, float, float, float]
    diffuse_texture_path: str
    normal_texture_path: str
    has_diffuse_texture: bool
    has_embedded_diffuse_texture: bool
    has_normal_texture: bool
    has_embedded_normal_texture: bool

class FBXMeshMetadata:
    name: str
    vertex_count: int
    index_count: int
    material_count: int
    primary_material_index: int
    has_normals: bool
    has_uvs: bool
    has_skin: bool
    skin_cluster_names: list[str]
    materials: list[FBXMaterialInfo]

class FBXSkinClusterInfo:
    mesh_name: str
    cluster_name: str
    link_name: str
    weight_count: int
    index_count: int
    min_index: int
    max_index: int
    min_weight: float
    max_weight: float
    weight_sum: float

class _FBXDebugModule(ModuleType):
    def load_skin_cluster_infos(
        self, fbx_path: str, scale: float | None = None, *, up_axis: UpAxis | None = UpAxis.Y
    ) -> list[FBXSkinClusterInfo]: ...

FBXDebug: _FBXDebugModule

class FBXSkinnedMeshInfo:
    """Imported skinned-mesh data and skin bindings."""

    name: str
    vertex_count: int
    index_count: int
    material_count: int
    primary_material_index: int
    materials: list[FBXMaterialInfo]
    has_normals: bool
    has_uvs: bool
    has_skin: bool
    skin_cluster_names: list[str]
    bone_names: list[str]
    overweight_vertex_count: int
    unweighted_vertex_count: int
    mismatched_cluster_count: int

    @property
    def mesh_data(self) -> SkinnedMeshData: ...

class FBXMeshInfo:
    """Imported static FBX mesh and material metadata."""

    name: str
    vertex_count: int
    index_count: int
    material_count: int
    primary_material_index: int
    materials: list[FBXMaterialInfo]
    has_normals: bool
    has_uvs: bool
    skin_cluster_names: list[str]

    @property
    def mesh_data(self) -> MeshData: ...

class FBXCharacterData:
    """An FBX motion and its skinned meshes."""

    motion: SkeletonMotion
    skinned_meshes: list[FBXSkinnedMeshInfo]

class FBXImportResult:
    """FBX character data, clips, and import diagnostics."""

    character: FBXCharacterData
    motion: SkeletonMotion
    skinned_meshes: list[FBXSkinnedMeshInfo]
    clips: list[FBXAnimationClipInfo]
    diagnostics: ImportDiagnostics

class FBXImportTask(TaskHandle):
    """A pending character, clips and diagnostics."""

    def on_ready(self, callback: Callable[[FBXImportResult], None]) -> None: ...
    def result(self) -> FBXImportResult | None: ...

class FBXMeshLoadTask(TaskHandle):
    """A pending list of static FBX meshes."""

    def on_ready(self, callback: Callable[[list[FBXMeshInfo]], None]) -> None: ...
    def result(self) -> list[FBXMeshInfo] | None: ...

class FBXClipLoadTask(TaskHandle):
    """Pending list[FBXAnimationClipInfo] result."""
    def on_ready(self, callback: Callable[[list[FBXAnimationClipInfo]], None]) -> None: ...
    def result(self) -> list[FBXAnimationClipInfo] | None: ...

class FBXSkinLoadTask(TaskHandle):
    """Pending list[FBXSkinnedMeshInfo] result."""
    def on_ready(self, callback: Callable[[list[FBXSkinnedMeshInfo]], None]) -> None: ...
    def result(self) -> list[FBXSkinnedMeshInfo] | None: ...

class FBXCharacterLoadTask(TaskHandle):
    """Pending FBXCharacterData result."""
    def on_ready(self, callback: Callable[[FBXCharacterData], None]) -> None: ...
    def result(self) -> FBXCharacterData | None: ...

class _FbxClip:
    motion: SkeletonMotion | None
    bind_tree: SkeletonTree
    meshes: list[FBXSkinnedMeshInfo]

class _FbxClipTask(TaskHandle):
    def result(self) -> _FbxClip | None: ...

class FBXLoader:
    """Import in meters and right-handed Y-up by default.

    A numeric scale replaces unit conversion. Pass up_axis=None to keep source axes.
    """

    @staticmethod
    def _parse_clip(
        fbx_path: str, scale: float, *, clip_index: int | None = -1, skin: bool = True
    ) -> _FbxClip: ...
    @staticmethod
    def _parse_clip_async(
        tasks: BackgroundTasks, fbx_path: str, scale: float, *, clip_index: int | None = -1, skin: bool = True
    ) -> _FbxClipTask: ...
    @staticmethod
    def load_skeleton_async(
        tasks: BackgroundTasks,
        fbx_path: str,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
        bind_pose: bool = False,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> SkeletonLoadTask: ...

    @staticmethod
    def load_animation_clip_infos_async(
        tasks: BackgroundTasks,
        fbx_path: str,
        *,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> FBXClipLoadTask: ...

    @staticmethod
    def load_skinned_meshes_async(
        tasks: BackgroundTasks,
        fbx_path: str,
        scale: float | None = None,
        *,
        skeleton_tree: SkeletonTree | None = None,
        up_axis: UpAxis | None = UpAxis.Y,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> FBXSkinLoadTask: ...

    @staticmethod
    def load_character_async(
        tasks: BackgroundTasks,
        fbx_path: str,
        clip_index: int = -1,
        fps: float = -1.0,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> FBXCharacterLoadTask: ...

    @staticmethod
    def load_character_with_bind_async(
        tasks: BackgroundTasks,
        motion_fbx_path: str,
        bind_fbx_path: str,
        clip_index: int = -1,
        fps: float = -1.0,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> FBXCharacterLoadTask: ...

    @staticmethod
    def load_skeleton(
        fbx_path: str, scale: float | None = None, *, up_axis: UpAxis | None = UpAxis.Y,
        bind_pose: bool = False,
    ) -> SkeletonTree:
        """Use node defaults or recover the skin bind pose in parent space."""
        ...

    @staticmethod
    def load_animation_clip_infos(fbx_path: str) -> list[FBXAnimationClipInfo]:
        """Return metadata for the animation clips in an FBX file."""
        ...

    @staticmethod
    def load_motion(
        fbx_path: str,
        clip_index: int = -1,
        fps: float = -1.0,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
    ) -> SkeletonMotion:
        """Load one FBX animation clip as a ``SkeletonMotion``."""
        ...

    @staticmethod
    def load_motion_async(
        tasks: BackgroundTasks,
        fbx_path: str,
        clip_index: int = -1,
        fps: float = -1.0,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> MotionLoadTask:
        """Load a motion clip without importing meshes or textures."""
        ...

    @staticmethod
    def load_meshes_async(
        tasks: BackgroundTasks,
        fbx_path: str,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> FBXMeshLoadTask:
        """Load static meshes without animation data."""
        ...

    @staticmethod
    def parse_async(
        tasks: BackgroundTasks,
        fbx_path: str,
        clip_index: int = -1,
        fps: float = -1.0,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> FBXImportTask:
        """Load FBX character data together with clip metadata and diagnostics."""
        ...

    @staticmethod
    def parse_with_bind_async(
        tasks: BackgroundTasks,
        motion_fbx_path: str,
        bind_fbx_path: str,
        clip_index: int = -1,
        fps: float = -1.0,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> FBXImportTask:
        """Parse animation using a separate FBX file for the bind pose."""
        ...

    @staticmethod
    def load_meshes(
        fbx_path: str, scale: float | None = None, *, up_axis: UpAxis | None = UpAxis.Y
    ) -> list[FBXMeshInfo]:
        """Load static meshes without animation data."""
        ...

    @staticmethod
    def parse(
        fbx_path: str,
        clip_index: int = -1,
        fps: float = -1.0,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
    ) -> FBXImportResult:
        """Load FBX character data together with clip metadata and diagnostics."""
        ...

    @staticmethod
    def parse_with_bind(
        motion_fbx_path: str,
        bind_fbx_path: str,
        clip_index: int = -1,
        fps: float = -1.0,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
    ) -> FBXImportResult:
        """Parse animation using a separate FBX file for the bind pose."""
        ...

    @staticmethod
    def load_character(
        fbx_path: str,
        clip_index: int = -1,
        fps: float = -1.0,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
    ) -> FBXCharacterData:
        """Load one animation clip and all associated skinned meshes."""
        ...

    @staticmethod
    def load_character_with_bind(
        motion_fbx_path: str,
        bind_fbx_path: str,
        clip_index: int = -1,
        fps: float = -1.0,
        scale: float | None = None,
        *,
        up_axis: UpAxis | None = UpAxis.Y,
    ) -> FBXCharacterData:
        """Load character data using a separate FBX file for the bind pose."""
        ...

    @staticmethod
    def load_skinned_meshes(
        fbx_path: str,
        scale: float | None = None,
        *,
        skeleton_tree: SkeletonTree | None = None,
        up_axis: UpAxis | None = UpAxis.Y,
    ) -> list[FBXSkinnedMeshInfo]:
        """Load bind-world meshes; optionally map bones to an existing skeleton."""
        ...

class USDMeshInfo:
    """Visible render mesh with world-baked geometry and Preview Surface factors."""

    ao_texture_path: str
    orm_texture_path: str
    use_base_color_alpha: bool
    prim_path: str
    name: str
    material_path: str
    diffuse_texture_path: str
    normal_texture_path: str
    metallic_roughness_texture_path: str
    metallic_texture_path: str
    roughness_texture_path: str
    emissive_texture_path: str
    opacity_texture_path: str
    diffuse_texture_srgb: bool
    emissive_texture_srgb: bool
    base_color: tuple[float, float, float, float]
    emissive_color: tuple[float, float, float]
    metallic: float
    roughness: float
    opacity_threshold: float
    double_sided: bool
    bounds: tuple[Vec3, Vec3]
    mesh_data: MeshData
    vertex_count: int
    index_count: int

class USDCameraInfo:
    """Perspective camera in scaled scene coordinates; vertical FOV in degrees."""

    prim_path: str
    position: Vec3
    target: Vec3
    vertical_fov: float
    near_plane: float
    far_plane: float
    exposure: float
    exposure_time: float
    exposure_iso: float
    exposure_f_stop: float
    exposure_responsivity: float
    linear_exposure_scale: float

class USDLightInfo:
    """Authored light parameters plus an evaluated world transform."""

    prim_path: str
    type: LightType
    world_transform: Mat4
    visible: bool
    rect: RectLight
    dome: DomeLight

class USDImportResult:
    meshes: list[USDMeshInfo]
    cameras: list[USDCameraInfo]
    lights: list[USDLightInfo]
    up_axis: UpAxis
    meters_per_unit: float
    diagnostics: ImportDiagnostics

    def take_meshes(self) -> list[USDMeshInfo]:
        """Move mesh records out of this snapshot, leaving its meshes empty."""
        ...

class USDArticulationImportResult:
    articulation: ArticulationDesc
    diagnostics: ImportDiagnostics

class USDImportTask(TaskHandle):
    """A pending USD render snapshot."""

    def on_ready(self, callback: Callable[[USDImportResult], None]) -> None: ...
    def result(self) -> USDImportResult | None: ...

class USDMeshLoadTask(TaskHandle):
    """Pending list[USDMeshInfo] result."""
    def on_ready(self, callback: Callable[[list[USDMeshInfo]], None]) -> None: ...
    def result(self) -> list[USDMeshInfo] | None: ...

class USDArticulationImportTask(TaskHandle):
    """Pending USDArticulationImportResult result."""
    def on_ready(self, callback: Callable[[USDArticulationImportResult], None]) -> None: ...
    def result(self) -> USDArticulationImportResult | None: ...

class USDArticulationLoadTask(TaskHandle):
    """Pending ArticulationDesc result."""
    def on_ready(self, callback: Callable[[ArticulationDesc], None]) -> None: ...
    def result(self) -> ArticulationDesc | None: ...

class USDLoader:
    """Load USD meshes or a supported free-base articulation."""

    @staticmethod
    def load_meshes_async(
        tasks: BackgroundTasks,
        usd_path: str,
        scale: float = 1.0,
        *,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> USDMeshLoadTask: ...

    @staticmethod
    def parse_articulation_async(
        tasks: BackgroundTasks,
        usd_path: str,
        prim_path: str = "",
        order: str = "DFS",
        *,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> USDArticulationImportTask: ...

    @staticmethod
    def load_articulation_async(
        tasks: BackgroundTasks,
        usd_path: str,
        prim_path: str = "",
        order: str = "DFS",
        *,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> USDArticulationLoadTask: ...

    @staticmethod
    def parse_articulation(usd_path: str, prim_path: str = "", order: str = "DFS") -> USDArticulationImportResult:
        """Return the articulation import result with USD-specific diagnostics.

        Use the stage prim path to select the source subtree.
        """
    @staticmethod
    def load_articulation(usd_path: str, prim_path: str = "", order: str = "DFS") -> ArticulationDesc:
        """Read the selected USD subtree and return a reusable articulation description for physics."""

    @staticmethod
    def parse(usd_path: str, scale: float = 1.0) -> USDImportResult: ...
    @staticmethod
    def parse_async(
        tasks: BackgroundTasks,
        usd_path: str,
        scale: float = 1.0,
        *,
        priority: TaskPriority = TaskPriority.NORMAL,
        after: Sequence[TaskHandle] = (),
    ) -> USDImportTask:
        """Read meshes, materials, cameras and lights from a USD file."""
        ...
    @staticmethod
    def load_meshes(usd_path: str, scale: float = 1.0) -> list[USDMeshInfo]: ...

class ObjMaterialInfo:
    metallic: float
    roughness: float
    emissive_color: list[float]
    metallic_texture_path: str
    roughness_texture_path: str
    ao_texture_path: str
    emissive_texture_path: str
    name: str
    ambient_color: tuple[float, float, float, float]
    diffuse_color: tuple[float, float, float, float]
    specular_color: tuple[float, float, float, float]
    shininess: float
    diffuse_texture_path: str
    specular_texture_path: str
    alpha_texture_path: str
    normal_texture_path: str
    has_diffuse_texture: bool
    has_specular_texture: bool
    has_alpha_texture: bool
    has_normal_texture: bool

class ObjMeshSubsetInfo:
    name: str
    material_index: int
    mesh_data: MeshData

class ObjMeshInfo:
    mesh_data: MeshData
    materials: list[ObjMaterialInfo]
    subsets: list[ObjMeshSubsetInfo]
    primary_material_index: int
    material_count: int
    subset_count: int

class MeshLoadTask(TaskHandle):
    """An asynchronous OBJ, STL, PLY or heightmap terrain mesh request."""

    def on_ready(self, callback: Callable[[MeshData], None]) -> None: ...
    def result(self) -> MeshData | None: ...

class ObjLoadTask(TaskHandle):
    """An asynchronous OBJ request including material metadata."""

    def on_ready(self, callback: Callable[[ObjMeshInfo], None]) -> None: ...
    def result(self) -> ObjMeshInfo | None: ...

def load_obj_async(
    tasks: BackgroundTasks,
    path: str,
    *,
    priority: TaskPriority = TaskPriority.NORMAL,
    after: Sequence[TaskHandle] = (),
) -> MeshLoadTask: ...
def load_obj_with_materials_async(
    tasks: BackgroundTasks,
    path: str,
    *,
    priority: TaskPriority = TaskPriority.NORMAL,
    after: Sequence[TaskHandle] = (),
) -> ObjLoadTask: ...
def load_stl_async(
    tasks: BackgroundTasks,
    path: str,
    *,
    priority: TaskPriority = TaskPriority.NORMAL,
    after: Sequence[TaskHandle] = (),
) -> MeshLoadTask: ...
def load_ply_async(
    tasks: BackgroundTasks,
    path: str,
    *,
    colors_srgb: bool = False,
    priority: TaskPriority = TaskPriority.NORMAL,
    after: Sequence[TaskHandle] = (),
) -> MeshLoadTask: ...

def load_obj(path: str) -> MeshData: ...
def load_obj_with_materials(path: str) -> ObjMeshInfo: ...
def load_stl(path: str) -> MeshData: ...
def load_ply(path: str, *, colors_srgb: bool = False) -> MeshData:
    """Load PLY meshes or points; optionally decode sRGB colors."""
    ...
def load_heightmap_terrain(
    path: str,
    up_axis: UpAxis = UpAxis.Y,
    horizontal_scale: float = 1.0,
    height_scale: float = 64.0,
    height_offset: float = -16.0,
    sample_stride: int = 1,
) -> MeshData: ...
def load_heightmap_terrain_async(
    tasks: BackgroundTasks,
    path: str,
    up_axis: UpAxis = UpAxis.Y,
    horizontal_scale: float = 1.0,
    height_scale: float = 64.0,
    height_offset: float = -16.0,
    sample_stride: int = 1,
    *,
    priority: TaskPriority = TaskPriority.NORMAL,
    after: Sequence[TaskHandle] = (),
) -> MeshLoadTask: ...
def height_field_to_mesh(
    heights: npt.ArrayLike,
    up_axis: UpAxis = UpAxis.Y,
    horizontal_scale: float = 1.0,
    center: bool = True,
) -> MeshData: ...
