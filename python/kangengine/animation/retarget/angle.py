"""Angle-retarget configuration and reference-pose motion transfer."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from ..._core import _ke
from ..coordinates import CoordinateSystem
from .profile import (
    AngleTargetProfile, MotionSourceProfile, _ANGLE_TARGET_SUFFIX, _MOTION_SUFFIX,
    _load_object, _save_object, _validated_path,
)
from ...utils.batched_rotations import (
    quat_wxyz_conjugate,
    quat_wxyz_multiply,
    quat_wxyz_normalize,
)

if TYPE_CHECKING:
    from .. import SkeletonMotion, SkeletonState, SkeletonTree


_RETARGET_SUFFIX = "_angle_retarget.json"


def _vec3(value: object, name: str) -> tuple[float, float, float]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain three finite numbers")
    return tuple(float(item) for item in array)


def _quaternion(value: object, name: str) -> tuple[float, float, float, float]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain four finite WXYZ values")
    norm = float(np.linalg.norm(array))
    if norm <= 1.0e-12:
        raise ValueError(f"{name} must not be a zero quaternion")
    array /= norm
    return tuple(float(item) for item in array)


def _quaternion_map(
    value: object, name: str
) -> dict[str, tuple[float, float, float, float]]:
    if not isinstance(value, dict):
        raise ValueError(
            f"{name} must be an object mapping joint names to WXYZ quaternions"
        )
    return {
        str(joint): _quaternion(quaternion, f"{name}.{joint}")
        for joint, quaternion in value.items()
    }


@dataclass
class AngleRetargetConfig:
    """Serializable calibration between a source and target skeleton.

    ``joint_map`` maps source joint names to target joint names. Bind maps
    describe the imported local rotations. Retarget maps hold the calibrated
    local WXYZ rotations (bind times edit), not incremental rotations. Omitted
    joints use their configured bind, then the corresponding ``SkeletonTree``.
    ``translation_scale`` converts source root displacement into target units.
    """

    joint_map: dict[str, str]
    source_bind_local_wxyz: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )
    target_bind_local_wxyz: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )
    source_bind_root: tuple[float, float, float] = (0.0, 0.0, 0.0)
    target_bind_root: tuple[float, float, float] = (0.0, 0.0, 0.0)
    translation_scale: float = 1.0
    output_coordinate_system: str = CoordinateSystem.Y_UP_Z_FORWARD.value
    source_profile_path: str = ""
    target_profile_path: str = ""
    source_profile: MotionSourceProfile | None = None
    target_profile: AngleTargetProfile | None = None
    source_retarget_local_wxyz: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )
    target_retarget_local_wxyz: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        joint_map = {
            str(source): str(target) for source, target in self.joint_map.items()
        }
        if any(not source or not target for source, target in joint_map.items()):
            raise ValueError("joint_map names must not be empty")
        if len(set(joint_map.values())) != len(joint_map):
            raise ValueError(
                "joint_map must not map multiple source joints to one target joint"
            )
        scale = float(self.translation_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("translation_scale must be finite and positive")

        self.joint_map = joint_map
        for key in (
            "source_bind_local_wxyz", "target_bind_local_wxyz",
            "source_retarget_local_wxyz", "target_retarget_local_wxyz",
        ):
            setattr(self, key, _quaternion_map(getattr(self, key), key))
        self.source_bind_root = _vec3(self.source_bind_root, "source_bind_root")
        self.target_bind_root = _vec3(self.target_bind_root, "target_bind_root")
        self.translation_scale = scale
        self.output_coordinate_system = CoordinateSystem(
            self.output_coordinate_system
        ).value
        self.source_profile_path = str(self.source_profile_path)
        self.target_profile_path = str(self.target_profile_path)

    def to_dict(self, *, owner_path: Path | None = None) -> dict[str, object]:
        """Return the versioned JSON-compatible representation."""
        if not self.source_profile_path or not self.target_profile_path:
            raise ValueError(
                "serializing requires source_profile_path and target_profile_path"
            )
        source_profile = Path(self.source_profile_path)
        target_profile = Path(self.target_profile_path)
        if owner_path is not None:
            source_value = os.path.relpath(
                source_profile.resolve(), owner_path.parent.resolve()
            )
            target_value = os.path.relpath(
                target_profile.resolve(), owner_path.parent.resolve()
            )
        else:
            source_value = str(source_profile)
            target_value = str(target_profile)
        data = {
            "version": 2,
            "source_profile": source_value,
            "target_profile": target_value,
            "output_coordinate_system": self.output_coordinate_system,
            "joint_map": self.joint_map,
            "source_bind_local_wxyz": self.source_bind_local_wxyz,
            "target_bind_local_wxyz": self.target_bind_local_wxyz,
            "source_bind_root": self.source_bind_root,
            "target_bind_root": self.target_bind_root,
            "translation_scale": self.translation_scale,
        }
        if self.source_retarget_local_wxyz or self.target_retarget_local_wxyz:
            data.update(
                version=3,
                source_retarget_local_wxyz=self.source_retarget_local_wxyz,
                target_retarget_local_wxyz=self.target_retarget_local_wxyz,
            )
        return data

    @classmethod
    def from_dict(
        cls, data: dict[str, object], *, owner_path: str | Path
    ) -> AngleRetargetConfig:
        """Construct a config from its versioned JSON representation."""
        return cls._read_pair(data, Path(owner_path))

    @classmethod
    def _read_pair(cls, data, config_path: Path, *, editor=False, source_clip: Path | None = None):
        if not isinstance(data, dict):
            raise ValueError("retarget config root must be a JSON object")
        if data.get("version") not in (2, 3):
            raise ValueError(
                f"unsupported retarget config version: {data.get('version')!r}"
            )
        joint_map = data.get("joint_map")
        if not isinstance(joint_map, dict):
            raise ValueError("joint_map must be a JSON object")
        source_profile_path = _referenced_path(
            config_path, data.get("source_profile"), "source_profile"
        )
        target_profile_path = _referenced_path(
            config_path, data.get("target_profile"), "target_profile"
        )
        source_bind = data.get("source_bind_local_wxyz", {})
        source_pose = data.get("source_retarget_local_wxyz", {})
        if editor:
            source_profile, rebase_bvh_pose = _editor_source(source_profile_path, source_clip)
            if rebase_bvh_pose and data["version"] == 2:
                # BVH rests have identity joint rotations. V2 stored edits
                # in the bind map, so recover both before changing axes.
                source_pose = source_bind
                source_bind = {name: (1, 0, 0, 0) for name in source_pose}
        else:
            source_profile = MotionSourceProfile.load(source_profile_path)
            if source_profile.reference_skeleton is None:
                raise ValueError("angle retarget source profile requires reference_skeleton")
        target_profile = AngleTargetProfile.load(target_profile_path)
        return cls(
            joint_map={
                str(source): str(target) for source, target in joint_map.items()
            },
            source_bind_local_wxyz=source_bind,
            target_bind_local_wxyz=data.get("target_bind_local_wxyz", {}),
            source_retarget_local_wxyz=source_pose,
            target_retarget_local_wxyz=data.get("target_retarget_local_wxyz", {}),
            source_bind_root=_vec3(
                data.get("source_bind_root", (0, 0, 0)), "source_bind_root"
            ),
            target_bind_root=_vec3(
                data.get("target_bind_root", (0, 0, 0)), "target_bind_root"
            ),
            translation_scale=float(data.get("translation_scale", 1.0)),
            output_coordinate_system=str(
                data.get("output_coordinate_system", "y_up_z_forward")
            ),
            source_profile_path=str(source_profile_path),
            target_profile_path=str(target_profile_path),
            source_profile=source_profile,
            target_profile=target_profile,
        )

    @classmethod
    def load(cls, path: str | Path) -> AngleRetargetConfig:
        """Load a ``*_retarget.json`` calibration file."""
        config_path = _validated_path(path, _RETARGET_SUFFIX, "retarget config")
        return cls.from_dict(_load_object(config_path), owner_path=config_path)

    @classmethod
    def _load_for_clip(cls, path: str | Path, source_clip: Path | None):
        config_path = _validated_path(path, _RETARGET_SUFFIX, "retarget config")
        return cls._read_pair(
            _load_object(config_path), config_path, editor=True, source_clip=source_clip
        )

    def save(self, path: str | Path) -> Path:
        """Save this calibration to a ``*_retarget.json`` file."""
        config_path = _validated_path(path, _RETARGET_SUFFIX, "retarget config")
        self._ensure_profile_files(config_path)
        return _save_object(config_path, self.to_dict(owner_path=config_path))

    def _ensure_profile_files(self, config_path: Path) -> None:
        if self.source_profile is None or self.target_profile is None:
            raise ValueError("saving requires source_profile and target_profile")
        if self.source_profile.reference_skeleton is None:
            raise ValueError("angle source profile requires reference_skeleton")
        directory = config_path.parent.resolve()
        in_library = directory.name == "pairs" and directory.parent.name == "angle"
        motion_dir = (directory.parent.parent if in_library else directory) / "motions"
        target_dir = (directory.parent if in_library else directory) / "targets"

        source = (directory / self.source_profile.reference_skeleton).resolve()
        target = (directory / self.target_profile.skeleton).resolve()
        self.source_profile = replace(self.source_profile, reference_skeleton=source)
        self.target_profile = replace(self.target_profile, skeleton=target)
        source_path = self.source_profile_path or motion_dir / f"{source.stem}{_MOTION_SUFFIX}"
        target_path = self.target_profile_path or target_dir / f"{target.stem}{_ANGLE_TARGET_SUFFIX}"
        self.source_profile_path = _save_profile(
            self.source_profile, directory / Path(source_path).expanduser(), _MOTION_SUFFIX
        )
        self.target_profile_path = _save_profile(
            self.target_profile, directory / Path(target_path).expanduser(), _ANGLE_TARGET_SUFFIX
        )


def _save_profile(profile, path: Path, suffix: str) -> str:
    # Multiple pairs, including IK, can share a profile. Never rewrite their inputs.
    path = path.resolve()
    stem = path.name.removesuffix(suffix)
    candidate = path
    number = 1
    while candidate.exists():
        if _load_object(candidate) == profile.to_dict(owner_path=candidate):
            return str(candidate)
        number += 1
        candidate = path.with_name(f"{stem}_{number}{suffix}")
    return str(profile.save(candidate))


def _editor_source(path: Path, clip: Path | None) -> tuple[MotionSourceProfile, bool]:
    """Resolve a pair's source and identify BVH edits that need FBX bind axes."""
    data = MotionSourceProfile._read_data(path)
    reference = data.get("reference_skeleton")
    if not reference:
        raise ValueError("angle retarget source profile requires reference_skeleton")
    suffix = Path(str(reference)).suffix.lower()
    if suffix == ".bvh" and clip is not None and clip.suffix.lower() == ".fbx":
        data["reference_skeleton"] = str(clip)
        return MotionSourceProfile.from_dict(data, owner_path=path), True

    # An unset dataset root fails during URI resolution. A missing local
    # reference or a configured but incomplete dataset resolves to a path.
    try:
        profile = MotionSourceProfile.from_dict(data, owner_path=path)
    except FileNotFoundError:
        if suffix not in (".bvh", ".fbx"):
            raise
    else:
        if suffix not in (".bvh", ".fbx") or profile.reference_skeleton.is_file():
            return profile, False
    if clip is not None and clip.suffix.lower() != suffix:
        raise ValueError(f"Missing {reference}. Open a compatible {suffix} source first.")
    data["reference_skeleton"] = str(clip) if clip else None
    return MotionSourceProfile.from_dict(data, owner_path=path), False


def _referenced_path(owner: Path, value: object, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty path string")
    result = Path(value).expanduser()
    if not result.is_absolute():
        result = owner.parent / result
    return result.resolve()


def _normalized_rotations(values: object) -> torch.Tensor:
    result = torch.as_tensor(values, dtype=torch.float64)
    if result.ndim == 0 or result.shape[-1] != 4:
        raise ValueError("rotation data must have shape [..., 4]")
    if torch.any(torch.linalg.vector_norm(result, dim=-1) <= 1.0e-12):
        raise ValueError("rotation data contains a zero quaternion")
    return quat_wxyz_normalize(result)


def _tree_bind_local(tree: SkeletonTree) -> torch.Tensor:
    values = torch.empty((tree.num_joints(), 4), dtype=torch.float64)
    for joint in range(tree.num_joints()):
        rotation = tree.local_rotation(joint)
        values[joint] = torch.tensor(
            (rotation.w, rotation.x, rotation.y, rotation.z), dtype=torch.float64
        )
    return _normalized_rotations(values)


def _retarget_local(
    tree: SkeletonTree,
    overrides: dict[str, tuple[float, float, float, float]],
    label: str,
) -> torch.Tensor:
    output = _tree_bind_local(tree)
    indices = {name: index for index, name in enumerate(tree.node_names())}
    unknown = sorted(set(overrides) - set(indices))
    if unknown:
        raise ValueError(f"unknown {label} retarget-pose joints: {unknown}")
    for name, quaternion in overrides.items():
        output[indices[name]] = torch.tensor(quaternion, dtype=torch.float64)
    return output


def _global_rotations(local: torch.Tensor, parents: list[int]) -> torch.Tensor:
    output = torch.empty_like(local)
    for joint, parent in enumerate(parents):
        output[..., joint, :] = (
            local[..., joint, :]
            if parent < 0
            else quat_wxyz_multiply(output[..., parent, :], local[..., joint, :])
        )
    return quat_wxyz_normalize(output)


def _hemisphere_continuous(rotations: torch.Tensor) -> None:
    for frame in range(1, rotations.shape[0]):
        flip = torch.sum(rotations[frame - 1] * rotations[frame], dim=-1) < 0.0
        rotations[frame, flip] *= -1.0


class AngleRetargeter:
    """Compiled reference-pose mapping reusable for motions and live poses.

    Joint names, retarget poses, and correction rotations are resolved once
    during construction. Create a new retargeter after editing its config.
    """

    def __init__(
        self,
        source_skeleton: SkeletonTree,
        target_skeleton: SkeletonTree,
        config: AngleRetargetConfig,
    ) -> None:
        self.source_skeleton = source_skeleton
        self.target_skeleton = target_skeleton
        self.config = config
        self._source_names = tuple(source_skeleton.node_names())
        self._target_names = tuple(target_skeleton.node_names())
        self._source_parents = source_skeleton.parent_indices()
        self._target_parents = target_skeleton.parent_indices()

        source_index = {name: index for index, name in enumerate(self._source_names)}
        target_index = {name: index for index, name in enumerate(self._target_names)}
        missing_source = sorted(set(config.joint_map) - set(source_index))
        missing_target = sorted(set(config.joint_map.values()) - set(target_index))
        if missing_source or missing_target:
            raise ValueError(
                "unknown retarget joints: "
                f"source={missing_source}, target={missing_target}"
            )

        source_pose_global = _global_rotations(
            _retarget_local(
                source_skeleton,
                config.source_bind_local_wxyz | config.source_retarget_local_wxyz,
                "source",
            ),
            self._source_parents,
        )
        self._target_pose_local = _retarget_local(
            target_skeleton,
            config.target_bind_local_wxyz | config.target_retarget_local_wxyz,
            "target",
        )
        target_pose_global = _global_rotations(
            self._target_pose_local, self._target_parents
        )
        reverse_map = {
            target_index[target]: source_index[source]
            for source, target in config.joint_map.items()
        }
        self._source_joint_for_target = tuple(
            reverse_map.get(joint, -1) for joint in range(len(self._target_names))
        )
        self._correction = torch.empty(
            (len(self._target_names), 4), dtype=torch.float64
        )
        self._correction[:, 0] = 1.0
        self._correction[:, 1:] = 0.0
        for target_joint, source_joint in enumerate(self._source_joint_for_target):
            if source_joint >= 0:
                self._correction[target_joint] = quat_wxyz_multiply(
                    quat_wxyz_conjugate(source_pose_global[source_joint]),
                    target_pose_global[target_joint],
                )

        self._source_bind_root = np.asarray(config.source_bind_root, dtype=np.float32)
        self._target_bind_root = np.asarray(config.target_bind_root, dtype=np.float32)
        self._translation_scale = config.translation_scale

    def _retarget_global(self, source_global: torch.Tensor) -> torch.Tensor:
        if source_global.shape[-2:] != (len(self._source_names), 4):
            raise ValueError(
                f"source rotations must have shape [..., {len(self._source_names)}, 4]"
            )
        output_shape = source_global.shape[:-2] + (len(self._target_names), 4)
        target_global = torch.empty(output_shape, dtype=source_global.dtype)
        target_local = torch.empty_like(target_global)
        for joint, parent in enumerate(self._target_parents):
            source_joint = self._source_joint_for_target[joint]
            if source_joint < 0:
                target_local[..., joint, :] = self._target_pose_local[joint]
                target_global[..., joint, :] = (
                    self._target_pose_local[joint]
                    if parent < 0
                    else quat_wxyz_multiply(
                        target_global[..., parent, :],
                        self._target_pose_local[joint],
                    )
                )
                continue

            desired_global = quat_wxyz_multiply(
                source_global[..., source_joint, :], self._correction[joint]
            )
            target_global[..., joint, :] = desired_global
            target_local[..., joint, :] = (
                desired_global
                if parent < 0
                else quat_wxyz_multiply(
                    quat_wxyz_conjugate(target_global[..., parent, :]),
                    desired_global,
                )
            )
        return quat_wxyz_normalize(target_local)

    def _retarget_root(self, source_root: object) -> np.ndarray:
        root = np.asarray(source_root, dtype=np.float32)
        if root.shape[-1:] != (3,):
            raise ValueError("root_translation must have shape [..., 3]")
        return (
            root - self._source_bind_root
        ) * self._translation_scale + self._target_bind_root

    def retarget_pose(
        self,
        root_translation: object,
        local_rotations_wxyz: object,
    ) -> SkeletonState:
        """Retarget one raw local pose for real-time use."""
        source_local = _normalized_rotations(local_rotations_wxyz)
        if source_local.shape != (len(self._source_names), 4):
            raise ValueError(
                f"local_rotations_wxyz must have shape [{len(self._source_names)}, 4]"
            )
        source_global = _global_rotations(source_local, self._source_parents)
        target_local = self._retarget_global(source_global)
        target_root = self._retarget_root(root_translation)
        if target_root.shape != (3,):
            raise ValueError("root_translation must have shape [3]")
        return _ke.animation.SkeletonState.from_rotation_and_root_translation(
            self.target_skeleton,
            target_local.to(dtype=torch.float32),
            target_root,
            True,
        )

    def retarget_state(self, source_state: SkeletonState) -> SkeletonState:
        """Retarget one ``SkeletonState`` using its stored rotation space."""
        if source_state.num_joints() != len(self._source_names):
            raise ValueError("source_state joint count does not match source_skeleton")
        rotations = torch.empty((len(self._source_names), 4), dtype=torch.float64)
        if source_state.is_local():
            for joint in range(len(self._source_names)):
                rotation = source_state.get_joint_quat(joint)
                rotations[joint] = torch.tensor(
                    (rotation.w, rotation.x, rotation.y, rotation.z),
                    dtype=torch.float64,
                )
            source_global = _global_rotations(
                _normalized_rotations(rotations), self._source_parents
            )
        else:
            for joint in range(len(self._source_names)):
                rotation = source_state.get_joint_quat(joint)
                rotations[joint] = torch.tensor(
                    (rotation.w, rotation.x, rotation.y, rotation.z),
                    dtype=torch.float64,
                )
            source_global = _normalized_rotations(rotations)

        root = source_state.root_translation()
        target_root = self._retarget_root((root.x, root.y, root.z))
        target_local = self._retarget_global(source_global)
        return _ke.animation.SkeletonState.from_rotation_and_root_translation(
            self.target_skeleton,
            target_local.to(dtype=torch.float32),
            target_root,
            True,
        )

    def retarget_motion(self, source_motion: SkeletonMotion) -> SkeletonMotion:
        """Retarget a complete motion using the compiled mapping."""
        if tuple(source_motion.node_names()) != self._source_names:
            raise ValueError("source_motion skeleton does not match source_skeleton")
        source_global = _normalized_rotations(source_motion.global_rotations_wxyz())
        target_local = self._retarget_global(source_global)
        _hemisphere_continuous(target_local)
        root_translations = self._retarget_root(source_motion.root_translations())
        return _ke.animation.SkeletonMotion.from_arrays(
            self.target_skeleton,
            root_translations,
            target_local.to(dtype=torch.float32),
            source_motion.fps(),
            source_motion.motion_name(),
        )


def retarget_angle_motion(
    source_motion: SkeletonMotion,
    target_skeleton: SkeletonTree,
    config: AngleRetargetConfig,
) -> SkeletonMotion:
    """Retarget a motion with a temporary ``AngleRetargeter``."""
    return AngleRetargeter(
        source_motion.skeleton_tree, target_skeleton, config
    ).retarget_motion(source_motion)


__all__ = ["AngleRetargetConfig", "AngleRetargeter", "retarget_angle_motion"]
