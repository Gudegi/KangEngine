"""Asset loaders and model assets."""

from __future__ import annotations

import numpy.typing as npt
from types import ModuleType
from typing import Literal, Sequence, overload

from .. import UpAxis, Vec3, Mat4
from ..animation import SkeletonMotion, SkeletonTree
from ..utils import CoordinateSystem
from ..scene import MeshData, SkinnedMeshData, LightType, RectLight, DomeLight
from ..material import Material, NativeMaterial
from ..physics import PhysicsMaterialDesc
from . import amass as amass, smpl as smpl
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
    def add_fixed_frame(self, frame: FixedFrameDesc) -> None: ...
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

class BVHLoader:
    """Load a BVH hierarchy or sampled skeleton motion."""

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

class FBXLoader:
    """Import in meters and right-handed Y-up by default.

    A numeric scale replaces unit conversion. Pass up_axis=None to keep source axes.
    """

    @staticmethod
    def load_skeleton(
        fbx_path: str, scale: float | None = None, *, up_axis: UpAxis | None = UpAxis.Y
    ) -> SkeletonTree:
        """Load only the FBX skeleton hierarchy."""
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

class USDArticulationImportResult:
    articulation: ArticulationDesc
    diagnostics: ImportDiagnostics

class USDLoader:
    """Load USD meshes or a supported free-base articulation."""

    @staticmethod
    def parse_articulation(usd_path: str, prim_path: str = "", order: str = "DFS") -> USDArticulationImportResult: ...
    @staticmethod
    def load_articulation(usd_path: str, prim_path: str = "", order: str = "DFS") -> ArticulationDesc: ...

    @staticmethod
    def parse(usd_path: str, scale: float = 1.0) -> USDImportResult: ...
    @staticmethod
    def load_meshes(usd_path: str, scale: float = 1.0) -> list[USDMeshInfo]: ...

class ObjMaterialInfo:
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
def height_field_to_mesh(
    heights: npt.ArrayLike,
    up_axis: UpAxis = UpAxis.Y,
    horizontal_scale: float = 1.0,
    center: bool = True,
) -> MeshData: ...
