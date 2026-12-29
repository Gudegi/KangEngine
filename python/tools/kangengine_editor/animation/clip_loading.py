"""Share one skeletal import between texture preparation and scene creation."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from kangengine import UpAxis, animation, asset, tasks
from kangengine.animation.retarget.io import _default_scale as default_scale
from kangengine.utils import CoordinateSystem
from kangengine.visual.deformable import SkinnedSurface, _fbx_material

from .motion_units import bind_height


@dataclass(frozen=True)
class ClipImport:
    """Keep the active file settings separate from uncommitted viewer inputs."""

    path: Path
    scale: float
    coordinates: CoordinateSystem = CoordinateSystem.Y_UP_Z_FORWARD
    clip_index: int = -1
    armature: bool = False
    still_frames: int | None = None
    # Preserve the measurement when a viewer clip opens in the motion editor.
    bind_height_m: float | None = None

    @classmethod
    def for_edit(cls, path, scale, still_frames):
        if path.suffix.lower() == ".npz":
            if still_frames is not None or scale is not None:
                raise ValueError("Load saved projects without --scale or --still-frames")
            return None
        return cls(path.resolve(), default_scale(path) if scale is None else scale, still_frames=still_frames)

    def read(self):
        return read_clip(self.path, self.scale, clip_index=self.clip_index, armature=self.armature)

    def load(self, app):
        return load_clip(app, self.path, self.scale, clip_index=self.clip_index, armature=self.armature)

    def measured(self, clip):
        up = UpAxis.Z if self.coordinates == CoordinateSystem.Z_UP_X_FORWARD else UpAxis.Y
        return replace(self, bind_height_m=bind_height(clip.rest_tree, up))


@dataclass
class LoadedClip:
    motion: animation.SkeletonMotion
    meshes: Sequence[asset.FBXSkinnedMeshInfo] = ()
    bind_tree: animation.SkeletonTree | None = None

    @property
    def rest_tree(self):
        # BVH offsets define the rest skeleton. FBX may start in an animated pose.
        return self.bind_tree or self.motion.skeleton_tree

    @classmethod
    def from_fbx(cls, result):
        return cls(result.motion, result.meshes, result.bind_tree)

    def create_surface(self, app, path):
        return SkinnedSurface._from_fbx_meshes(
            app, path, self.motion.skeleton_tree, self.meshes,
            material=None, color=None, use_imported_materials=True,
        )


def read_clip(path, scale, *, clip_index=-1, armature=False) -> LoadedClip:
    if path.suffix.lower() == ".fbx":
        return LoadedClip.from_fbx(
            asset.FBXLoader._parse_clip(fbx_path=str(path), scale=scale, clip_index=clip_index)
        )
    if path.suffix.lower() == ".bvh":
        motion = asset.BVHLoader.load_motion(
            bvh_path=str(path), scale=scale, has_armature_joint=armature
        )
        return LoadedClip(motion)
    raise ValueError("Skeletal motion must be a BVH or FBX file")


def load_clip(app, path, scale, *, clip_index=-1, armature=False):
    session = app.loading.tasks
    if path.suffix.lower() == ".bvh":
        motion = yield asset.BVHLoader.load_motion_async(
            session, bvh_path=str(path), scale=scale, has_armature_joint=armature
        )
        return LoadedClip(motion)
    if path.suffix.lower() != ".fbx":
        raise ValueError("Skeletal motion must be a BVH or FBX file")
    result = yield asset.FBXLoader._parse_clip_async(
        session, fbx_path=str(path), scale=scale, clip_index=clip_index
    )
    clip = LoadedClip.from_fbx(result)
    del result
    # Match SkinnedSurface's material selection and texture cache keys.
    files = set()
    for mesh in clip.meshes:
        material = _fbx_material(mesh)
        if material is not None:
            for file in (material.diffuse_texture_path, material.normal_texture_path):
                if file and file not in files and Path(file).is_file():
                    files.add(file)
    if files:
        batch = tasks.TextureBatch(app, session)
        for file in files:
            batch.add(file)
        yield batch
    return clip
