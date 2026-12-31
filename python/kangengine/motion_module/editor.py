"""ImGui motion timeline"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from .._core import _ke
from ..animation.contact_detector import _contact_mask
from ..utils import (
    DEFAULT_CONTACT_SEMANTICS,
    DEFAULT_TRACKING_SEMANTICS,
    JointMapper,
    JointSemantic,
)

imgui = _ke.imgui

# Offline support thresholds in meters and meters per second.
_CONTACT_HEIGHT = 0.045
_CONTACT_SPEED = 0.35


def _vec3_to_list(value) -> list[float]:
    return [float(value.x), float(value.y), float(value.z)]


def _vec3_to_array(value) -> np.ndarray:
    return np.asarray(_vec3_to_list(value), dtype=np.float32)


@dataclass
class MotionSampleData:
    positions: np.ndarray
    matrices: np.ndarray
    velocities: np.ndarray
    node_names: list[str]
    fps: float
    mapper: JointMapper

    @classmethod
    def from_motion(cls, motion, profiles=None) -> "MotionSampleData":
        """Cache global transforms, XYZ positions and velocities for all frames with a joint-name mapper."""
        matrices = np.asarray(motion.global_matrices(), dtype=np.float32)
        positions = np.asarray(motion.global_positions(), dtype=np.float32)
        velocities = np.asarray(motion.global_linear_velocities(), dtype=np.float32)
        fps = max(float(motion.fps()), 1e-6)
        mapper = JointMapper.from_motion(motion, profiles=profiles or None)
        return cls(
            positions,
            matrices,
            velocities,
            mapper.joint_names,
            fps,
            mapper,
        )

    def joint_indices(self, names: list[str]) -> list[int]:
        """Resolve joint names to distinct available indices in input order."""
        return self.mapper.find_names(names)

    def semantic_indices(self, semantics: list[JointSemantic | str]) -> list[int]:
        """Resolve semantic body roles to distinct matching joint indices using the sample's mapper."""
        return self.mapper.find_many(semantics)


@dataclass
class RootTrajectoryData:
    positions: np.ndarray
    velocities: np.ndarray
    directions: np.ndarray

    @classmethod
    def from_motion(
        cls,
        motion,
        root_index: int = 0,
        samples: Optional[MotionSampleData] = None,
    ) -> "RootTrajectoryData":
        """Estimate root position, velocity and travel direction for each frame from the selected joint."""
        samples = samples or MotionSampleData.from_motion(motion)
        if root_index >= samples.positions.shape[1]:
            empty = np.zeros((0, 3), dtype=np.float32)
            return cls(empty, empty, empty)

        positions = samples.positions[:, root_index, :]
        velocities = samples.velocities[:, root_index, :]
        directions = velocities.copy()
        directions[:, 1] = 0.0
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        directions = np.divide(
            directions,
            np.maximum(norms, 1e-8),
            out=np.zeros_like(directions),
        )
        return cls(positions, velocities, directions)


@dataclass
class TrackingData:
    positions: np.ndarray
    velocities: np.ndarray
    joint_indices: list[int]
    joint_names: list[str]

    @classmethod
    def from_motion(
        cls,
        motion,
        joint_names: Optional[list[str]] = None,
        joint_indices: Optional[list[int]] = None,
        joint_semantics: Optional[list[JointSemantic | str]] = None,
        samples: Optional[MotionSampleData] = None,
    ) -> "TrackingData":
        """Collect frame samples for the tracking joints resolved on this motion."""
        samples = samples or MotionSampleData.from_motion(motion)
        indices = list(joint_indices or [])
        if joint_semantics is None and joint_names is None:
            joint_semantics = list(DEFAULT_TRACKING_SEMANTICS)
        indices.extend(samples.semantic_indices(joint_semantics or []))
        indices.extend(samples.joint_indices(joint_names or []))

        unique_indices = []
        for index in indices:
            index = int(index)
            if 0 <= index < samples.positions.shape[1] and index not in unique_indices:
                unique_indices.append(index)
        if not unique_indices and samples.positions.shape[1] > 0:
            unique_indices = [0]

        names = [
            samples.node_names[index]
            if index < len(samples.node_names)
            else f"joint_{index}"
            for index in unique_indices
        ]
        return cls(
            samples.positions[:, unique_indices, :],
            samples.velocities[:, unique_indices, :],
            unique_indices,
            names,
        )


@dataclass
class ContactData:
    positions: np.ndarray
    velocities: np.ndarray
    foot_indices: list[int]
    foot_names: list[str]
    up_axis: int = 1

    @classmethod
    def from_motion(
        cls,
        motion,
        foot_names: Optional[list[str]] = None,
        foot_indices: Optional[list[int]] = None,
        foot_semantics: Optional[list[JointSemantic | str]] = None,
        up_axis: int = 1,
        samples: Optional[MotionSampleData] = None,
    ) -> "ContactData":
        """Sample foot positions and velocities for contact detection.

        If both names and semantics are omitted, default feet are added to
        ``foot_indices``. Pass ``foot_semantics=[]`` to use only your indices.
        ``up_axis`` selects the height component for contact detection.
        """
        mapper = samples.mapper if samples else JointMapper.from_motion(motion)
        indices = list(foot_indices or [])
        if foot_semantics is None and foot_names is None:
            foot_semantics = list(DEFAULT_CONTACT_SEMANTICS)
        indices.extend(mapper.find_many(foot_semantics or []))
        indices.extend(mapper.find_names(foot_names or []))

        unique_indices = []
        for index in indices:
            index = int(index)
            if 0 <= index < len(mapper.joint_names) and index not in unique_indices:
                unique_indices.append(index)

        if samples is None:
            return cls._from_positions(
                motion.global_positions(), motion.fps(), mapper.joint_names, unique_indices, up_axis
            )
        return cls(
            samples.positions[:, unique_indices, :],
            samples.velocities[:, unique_indices, :],
            unique_indices,
            [mapper.joint_names[index] for index in unique_indices],
            up_axis,
        )

    @classmethod
    def _from_positions(cls, positions, fps, names, foot_ids, up_axis):
        # Match SkeletonMotion's centered differences without a second full-skeleton FK pass.
        points = np.ascontiguousarray(positions[:, foot_ids, :])
        if len(points) > 1:
            velocities = np.gradient(points, axis=0)
            velocities *= fps
        else:
            velocities = np.zeros_like(points)
        return cls(points, velocities, foot_ids, [names[i] for i in foot_ids], up_axis)

    def contacts(
        self,
        height_threshold: float,
        velocity_threshold: float,
    ) -> np.ndarray:
        """Return a boolean frame-by-foot mask where height above the foot's lowest position and speed satisfy the contact thresholds."""
        if self.positions.size == 0:
            return np.zeros((0, 0), dtype=bool)
        axis = int(np.clip(self.up_axis, 0, 2))
        heights = self.positions[:, :, axis]
        floor_heights = np.min(heights, axis=0, keepdims=True)
        return _contact_mask(
            heights,
            self.velocities,
            floor_heights + float(height_threshold),
            float(velocity_threshold),
        )


class MotionCameraFollower:
    def __init__(
        self,
        motion,
        samples: Optional[MotionSampleData] = None,
        target_semantic: JointSemantic | str = JointSemantic.HIPS,
        target_index: Optional[int] = None,
        target_offset=(0.0, 0.85, 0.0),
        camera_offset=(0.0, 0.65, 3.2),
        smoothing: float = 0.12,
    ):
        self.samples = samples or MotionSampleData.from_motion(motion)
        if target_index is None:
            target_index = self.samples.mapper.find(target_semantic)
        if target_index is None:
            target_index = 0
        self.target_index = int(target_index)
        self.target_offset = np.asarray(target_offset, dtype=np.float32)
        self.camera_offset = np.asarray(camera_offset, dtype=np.float32)
        self.smoothing = max(0.0, float(smoothing))

    def target_at(self, frame_index: int) -> np.ndarray:
        """Compute the world-space camera target for the requested clip frame."""
        if self.samples.positions.size == 0:
            return self.target_offset.copy()
        frame = int(np.clip(frame_index, 0, self.samples.positions.shape[0] - 1))
        joint = int(np.clip(self.target_index, 0, self.samples.positions.shape[1] - 1))
        return self.samples.positions[frame, joint, :] + self.target_offset

    def update(self, camera, frame_index: int, force: bool = False) -> None:
        """Move the camera to follow the requested frame while preserving the follower's framing settings."""
        target = self.target_at(frame_index)
        camera_pos = target + self.camera_offset

        if not force and self.smoothing > 0.0:
            alpha = min(self.smoothing, 1.0)
            old_target = _vec3_to_array(camera.get_target_pos())
            old_camera = _vec3_to_array(camera.get_camera_pos())
            target = old_target * (1.0 - alpha) + target * alpha
            camera_pos = old_camera * (1.0 - alpha) + camera_pos * alpha

        camera.set_target_pos(
            _ke.Vec3(float(target[0]), float(target[1]), float(target[2]))
        )
        camera.set_camera_pos(
            _ke.Vec3(
                float(camera_pos[0]),
                float(camera_pos[1]),
                float(camera_pos[2]),
            )
        )


class _PlaybackField:
    """Keep the dataclass constructor and defaults while storing state on the timeline."""

    def __init__(self, default, read, write):
        self.default = default
        self.read = read
        self.write = write

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, player, owner=None):
        return self.default if player is None else self.read(player._panel)

    def __set__(self, player, value):
        if "_panel" in vars(player):
            self.write(player._panel, value)
        else:
            vars(player)[self.name] = value


_Panel = _ke.MotionSequencerPanel


@dataclass
class MotionPlayer:
    """Track playback time and select frames from a sampled motion."""

    duration: float
    fps: float
    num_frames: int
    time: float = _PlaybackField(0.0, _Panel.current_time, _Panel.set_current_time)
    playing: bool = _PlaybackField(True, _Panel.is_playing, _Panel.set_playing)
    loop: bool = _PlaybackField(True, _Panel.loop, _Panel.set_loop)
    time_scale: float = _PlaybackField(1.0, _Panel.time_scale, _Panel.set_time_scale)

    def __post_init__(self):
        self._panel = _Panel()
        self._panel.set_motion("Motion", self.num_frames, self.fps)
        # Interpret the initial time only after the caller's loop mode is set.
        for name in ("loop", "playing", "time_scale", "time"):
            setattr(self, name, vars(self).pop(name))

    @classmethod
    def from_motion(cls, motion, playing: bool = True) -> "MotionPlayer":
        """Initialize playback timing from the clip's frame count and frame rate."""
        return cls(
            duration=max(float(motion.duration()), 0.0),
            fps=max(float(motion.fps()), 1e-6),
            num_frames=max(int(motion.num_frames()), 1),
            playing=playing,
        )

    @property
    def frame_index(self) -> int:
        return self._panel._source_frame(self.num_frames, self.fps)

    @property
    def playback_duration(self) -> float:
        return self.num_frames / self.fps

    @property
    def normalized_time(self) -> float:
        if self.duration <= 1e-6:
            return 0.0
        return max(0.0, min(1.0, self.time / self.duration))

    def set_frame(self, frame: int) -> None:
        """Seek to the specified source frame using the clip's frame rate."""
        self._panel._seek_source_frame(int(frame), self.num_frames, self.fps)

    def reset(self) -> None:
        """Seek to the first source frame."""
        self.set_frame(0)

    def update(
        self, dt: float, *, loop_range: tuple[float, float] | None = None
    ) -> bool:
        """Advance playback; loop_range uses seconds with an exclusive end."""
        return self._panel._advance(dt, loop_range)


class MotionEditor:
    """Motion playback, sequencer UI, and pluggable motion modules."""

    def __init__(
        self,
        motion,
        motion_name: str = "Motion",
        panel_name: str = "MotionSequencer",
        fit_to_content: bool = True,
    ) -> None:
        self.motion = motion
        self.player = MotionPlayer.from_motion(motion)
        self.panel_name = panel_name
        self.motion_name = motion_name
        self.fit_to_content = fit_to_content
        self.first_frame = 0
        self.legend_width = 200.0
        self.is_expanded = True  # Show progress bar
        self.selected_track_idx = -1
        self.modules = []
        self._motion_samples: Optional[MotionSampleData] = None
        self.panel = self.player._panel
        self.panel._set_motion_name(motion_name)

    def set_playing(self, playing: bool):
        """Resume or pause playback without seeking."""
        self.panel.set_playing(playing)

    def update(self, dt: float) -> bool:
        """Advance playback by the supplied seconds and update enabled modules if the frame changes.

        Return whether playback changed.
        """
        is_changed = self.player.update(dt)
        if is_changed:
            self.update_modules()
        return is_changed

    def reset(self) -> None:
        """Seek to frame zero and recompute the enabled modules."""
        self.player.reset()
        self.update_modules()

    def motion_samples(self) -> MotionSampleData:
        """Compute global transforms and velocities on first use and reuse the same samples.

        Copy arrays before editing. Changes to the source clip do not invalidate this cache.
        """
        if self._motion_samples is None:
            self._motion_samples = MotionSampleData.from_motion(self.motion)
        return self._motion_samples

    def global_positions(self) -> np.ndarray:
        """Return cached world-space XYZ positions indexed by frame and joint.

        Copy before modifying.
        """
        return self.motion_samples().positions

    def add_module(self, module):
        """Initialize and attach the module, update it once and return the attached instance."""
        module.initialize(self)
        self.modules.append(module)
        module.update(self)
        return module

    def update_modules(self, state=None) -> None:
        """Recompute enabled modules using the supplied state or current motion sample."""
        for module in self.modules:
            if module.enabled:
                module.update(self, state)

    def render_modules_ui(self) -> bool:
        """Draw module controls for enabling processing and toggling overlays."""
        is_changed = False
        if not self.modules:
            return False

        imgui.separator()
        imgui.text("Modules")
        for module in self.modules:
            changed, module.enabled = imgui.checkbox(module.name, module.enabled)
            is_changed = is_changed or changed
            imgui.same_line()
            visible_changed, module.visible = imgui.checkbox(
                f"visible##{module.name}",
                module.visible,
            )
            is_changed = is_changed or visible_changed
            if module.enabled:
                is_changed = module.ui(self) or is_changed
            if changed or visible_changed:
                module.update(self)
        return is_changed

    def render_panel_py(self, motion_name: Optional[str] = None) -> bool:
        """Draw the shared timeline and module controls in the current window."""
        self.panel._set_view(
            self.first_frame, self.is_expanded, self.selected_track_idx, self.fit_to_content
        )
        changed, _, _ = self._render_timeline(embedded=True, motion_name=motion_name)
        (
            self.first_frame,
            self.is_expanded,
            self.selected_track_idx,
            self.fit_to_content,
        ) = self.panel._view()
        progress = self.player.normalized_time
        imgui.progress_bar(progress, -1.0, 0.0, f"{progress * 100.0:.1f}%")
        if self.render_modules_ui():
            self.update_modules()
            return True
        return changed

    def render_panel(self, motion_name: Optional[str] = None) -> bool:
        """Draw a standalone timeline and return whether its current time changed."""
        changed, _, _ = self._render_timeline(embedded=False, motion_name=motion_name)
        return changed

    def _render_timeline(
        self, *, embedded: bool, motion_name: Optional[str] = None
    ) -> tuple[bool, str, bool]:
        previous_time = self.panel.current_time()
        if motion_name is not None and self.motion_name != str(motion_name):
            self.motion_name = str(motion_name)
            self.panel._set_motion_name(self.motion_name)

        self.panel.set_legend_width(self.legend_width)
        if embedded:
            track, pressed = self.panel._build_timeline()
        else:
            self.panel.build_panel()
            track, pressed = "", False

        self.legend_width = self.panel.legend_width()
        is_changed = self.panel.current_time() != previous_time
        if is_changed:
            self.update_modules()
        return is_changed, track, pressed

    def render(self) -> bool:
        """Draw the motion panel and return whether the timeline position changed."""
        return self.render_panel()
