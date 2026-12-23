"""Share one skeletal import between texture preparation and scene creation."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from kangengine import animation, asset, tasks
from kangengine.visual.deformable import SkinnedSurface, _fbx_material


@dataclass
class LoadedClip:
    motion: animation.SkeletonMotion
    meshes: Sequence[asset.FBXSkinnedMeshInfo] = ()

    @classmethod
    def from_fbx(cls, result):
        # Each access to the native skinned_meshes property copies all vertex data.
        return cls(result.motion, result.skinned_meshes)

    def create_surface(self, app, path):
        return SkinnedSurface._from_fbx_meshes(
            app, path, self.motion.skeleton_tree, self.meshes,
            material=None, color=None, use_imported_materials=True,
        )


def default_scale(path: str | Path) -> float:
    return 0.01 if Path(path).suffix.lower() == ".fbx" else 1.0


def read_clip(path, scale, *, clip_index=-1, armature=False) -> LoadedClip:
    if path.suffix.lower() == ".fbx":
        return LoadedClip.from_fbx(
            asset.FBXLoader.parse(fbx_path=str(path), scale=scale, clip_index=clip_index)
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
    result = yield asset.FBXLoader.parse_async(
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
