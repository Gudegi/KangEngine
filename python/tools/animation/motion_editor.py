"""Edit joint trajectories, contacts and poses on a Y-up motion clip."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import kangengine as ke
from kangengine import imgui
from kangengine.animation._editing.motion_document import (
    Edits,
    Hinge,
    MotionDocument,
    PoseKey,
    Target,
    pose_key,
    pose_keys,
)
from kangengine.animation._editing.motion_evaluator import (
    Evaluation,
    control_points,
    evaluate,
)
from kangengine.animation._editing.sample_motion import walking_clip
from kangengine.exports import save_motion_bvh
from kangengine.utils._example_args import render_example_parser
from kangengine.utils.batched_rotations import matrix_to_quat_wxyz

from retarget_editor_common import RetargetFileDialogs, retarget_button


def _open_document(
    path: Path | None = None,
    scale: float | None = None,
    still_frames: int | None = None,
) -> MotionDocument:
    if path is None:
        motion = walking_clip()
    elif path.suffix.lower() == ".npz":
        if still_frames is not None or scale is not None:
            raise ValueError("Load saved projects without --scale or --still-frames")
        return MotionDocument.load(path)
    elif path.suffix.lower() == ".bvh":
        motion = ke.asset.BVHLoader.load_motion(
            bvh_path=str(path),
            scale=1.0 if scale is None else scale,
            has_armature_joint=False,
        )
    elif path.suffix.lower() == ".fbx":
        motion = ke.asset.FBXLoader.load_motion(
            fbx_path=str(path), scale=0.01 if scale is None else scale
        )
    else:
        raise ValueError("Expected a BVH, FBX or NPZ file")

    if still_frames is not None:
        if still_frames < 1:
            raise ValueError("--still-frames must be positive")
        motion = ke.animation.SkeletonMotion.from_arrays(
            motion.skeleton_tree,
            np.repeat(motion.root_translations()[:1], still_frames, axis=0),
            np.repeat(motion.local_rotations_wxyz()[:1], still_frames, axis=0),
            motion.fps(),
            motion.motion_name(),
        )
    return MotionDocument(motion)


def _rotation_wxyz(rotation: np.ndarray) -> tuple[float, float, float, float]:
    return tuple(matrix_to_quat_wxyz(torch.from_numpy(rotation)).tolist())


def _choice_buttons(label: str, names: Iterable[str], selected: str) -> str:
    for idx, name in enumerate(names):
        if idx:
            imgui.same_line()
        if retarget_button(
            f"{name}##{label}", "primary" if selected == name else "neutral"
        ):
            return name
    return selected


class MotionEditorApp(ke.App):
    """Preview sparse pose and trajectory edits on the native skeleton viewer."""

    def __init__(self, document: MotionDocument) -> None:
        super().__init__()
        self.document = document
        self.source = document.source
        self.names = self.source.node_names()
        self.parents = np.asarray(self.source.skeleton_tree.parent_indices())
        self.timeline = ke.motion_module.MotionEditor(
            self.source, self.source.motion_name()
        )

        # Timeline sliders include both endpoints. Targets store [start, end).
        self.last_frame = self.source.num_frames() - 1
        self.range_start, self.range_end = 0, min(60, self.last_frame)

        # A locked root cannot follow an IK drag. Start on a hand or another leaf.
        self.joint_idx = next(
            (
                joint_idx
                for joint_idx, name in enumerate(self.names)
                if name.lower().endswith("righthand")
            ),
            len(self.names) - 1,
        )
        self.mode = "IK"
        self.offset = (0.0, 0.0, 0.0)
        self.radius = -1
        self.interpolation = "linear"
        self.multi = False
        self.selected_frames: frozenset[int] = frozenset()
        self.show_trail = True
        self.show_original = False

        self.pending: Edits | None = None
        self.preview_error: float | None = None
        self.track_drag: tuple[str, int, list[PoseKey | Target]] | None = None
        self.docked: set[str] = set()
        self.hinge_joint_idx: int | None = None
        self.hinge_source: Hinge | None = None
        self.axis = "X"
        self.lower = 0.0
        self.upper = 150.0

        # The source is immutable throughout this session.
        self.source_matrices = self.source.global_matrices()
        self._track_cache = {}
        self._keys_by_frame: dict[int, dict[int, PoseKey]] = {}
        self._path_points: np.ndarray | None = None
        self._path_key: tuple[int, tuple[float, float, float]] | None = None
        self._set_evaluation(
            evaluate(self.source, self.edits, source_matrices=self.source_matrices)
        )

    @property
    def edits(self) -> Edits:
        return self.document.edits

    @property
    def frame(self) -> int:
        return min(
            self.last_frame, int(self.timeline.player.time * self.source.fps() + 1e-6)
        )

    def _seek(self, frame: int) -> None:
        self.playback_controller.set_playing(False)
        self.timeline.player.set_frame(frame)

    def _set_evaluation(self, result: Evaluation) -> None:
        """Display a committed evaluation and discard any drag preview."""
        if self.pending is not None:
            self._cancel_preview()
        self.result = result

        self._displayed_state = None
        self._trail_state = None
        self._path_key = None
        self._path_points = None

        # Undo, redo and commits all replace the same timeline and target indexes.
        self._track_cache.clear()
        self._keys_by_frame.clear()
        for key in result.edits.keys:
            self._keys_by_frame.setdefault(key.frame, {})[key.channel] = key
        self._pins = [target for target in result.edits.targets if target.pinned]
        self._target_keys = {
            (target.frame, target.joint): target
            for target in result.edits.targets
            if not target.pinned
        }
        self.status = ""

    def _commit(self, edits: Edits) -> None:
        result = evaluate(self.source, edits, source_matrices=self.source_matrices)
        self.document.commit(edits)
        self._set_evaluation(result)

    def setup(self) -> None:
        self.set_ui_layout_mode(mode=ke.UILayoutMode.EDITOR)
        self.playback_controller.add_target(self.timeline)
        self._seek(0)
        self.set_interaction_mode(ke.InteractionMode.EDIT)
        self.scene.add_ground()

        points = self.result.matrices[: self.range_end + 1, :, :3, 3].reshape(-1, 3)
        center = (points.max(axis=0) + points.min(axis=0)) * 0.5
        distance = max(0.1, np.linalg.norm(np.ptp(points, axis=0)))
        self.set_camera_view(
            position=center + np.array([1.01, 0.2, 0.68]) * distance, target=center
        )

        self.size = max(
            float(np.ptp(self.result.matrices[0, :, :3, 3], axis=0).max()), 0.1
        )
        materials = self.create_standard_materials()
        self.skeleton = ke.visual.SkeletalVisual.define(
            app=self,
            path="/Actor",
            state=self.source.frame(0),
            material=materials.common,
            config=ke.visual.SkeletalVisualConfig(
                bone_radius=self.size * 0.012,
                joint_radius=self.size * 0.022,
                bone_color=ke.preset_rgba(ke.ColorType.STEEL_BLUE),
                joint_color=ke.preset_rgba(ke.ColorType.PASTEL_CYAN),
            ),
        )
        self.skeleton.set_bone_pickable(False)
        self.skeleton.set_joint_pickable(True)

        # Keep the scene-owned gizmo separate from the instanced trail points.
        self.trail = self.debug.geometry.add_spheres(
            "/Trail", [[0, 0, 0]], radii=0.01, material=materials.debug
        )
        self.handle = self.scene.add_mesh(
            "/Control",
            ke.geometry.create_sphere_data(0.022 * self.size, 12, 8),
            materials.debug,
        )
        self.handle.set_base_color(ke.preset_rgba(ke.ColorType.ORANGE))
        self.handle.set_casts_shadow(False)
        self._select_joint(self.joint_idx, self.mode)

    def pre_render(self) -> None:
        if self.pending is None:
            self.timeline.update(self.get_delta_time())
        else:
            self.playback_controller.set_playing(False)

        try:
            self._update_drag_preview()
        except ValueError as error:
            self._cancel_preview()
            self.status = str(error)

        self._apply_pose()

    def _select_joint(self, joint_idx: int, mode: str) -> None:
        self._seek(self.frame)
        if joint_idx != self.joint_idx or mode != self.mode:
            self.selected_frames = frozenset()
            self.offset = (0.0, 0.0, 0.0)
        self.joint_idx, self.mode = joint_idx, mode
        self.set_gizmo_operation(
            ke.GizmoOperation.ROTATE if mode == "FK" else ke.GizmoOperation.TRANSLATE
        )
        self.set_gizmo_space(
            ke.GizmoSpace.LOCAL if mode == "FK" else ke.GizmoSpace.WORLD
        )
        self.select_prim(self.handle.prim)
        self._displayed_state = None

    def on_ray_picked(self, result: ke.RayPickResult) -> None:
        if self.pending is not None:
            self.select_prim(self.handle.prim)
        elif result.hit and result.handle == self.skeleton.joint_handle():
            self._select_joint(
                result.instance_index, "FK" if self.mode == "FK" else "IK"
            )
        elif result.hit and result.handle == self.get_scene_render_system()._handle(
            self.trail.component
        ):
            frame = self.range_start + result.instance_index
            self._seek(frame)
            if self.multi:
                self.selected_frames ^= {frame}
            self._select_joint(self.joint_idx, "IK")

    def _current_target(self) -> Target | None:
        frame = self.frame
        target = self._target_keys.get((frame, self.joint_idx))
        if target is not None:
            return target
        return next(
            (
                pin
                for pin in self._pins
                if pin.joint == self.joint_idx and pin.start <= frame < pin.end
            ),
            None,
        )

    def _control_path(self) -> np.ndarray:
        key = (self.joint_idx, self.offset)
        if self._path_points is None or self._path_key != key:
            self._path_points = control_points(
                self.result.matrices, self.joint_idx, self.offset
            )
            self._path_key = key
        return self._path_points

    def _new_target(self, position: np.ndarray, pinned: bool = False) -> Target:
        return Target(
            self.frame,
            self.joint_idx,
            tuple(position.tolist()),
            self.range_start,
            self.range_end + 1,
            self.offset,
            pinned=pinned,
            falloff_frames=None if pinned or self.radius < 0 else self.radius,
        )

    def _drag_edits(self, matrix: np.ndarray) -> Edits:
        frame_idx, joint_idx = self.frame, self.joint_idx
        position = matrix[:3, 3]

        if self.mode == "IK":
            if (
                self.parents[joint_idx] < 0
                and self.edits.lock_root
                and not any(self.offset)
            ):
                raise ValueError("Use Root mode to move the locked root.")
            if self.selected_frames:
                return self.edits.translate_trail(
                    self.selected_frames,
                    self._control_path(),
                    position - self.drag_start_matrix[:3, 3],
                    joint=joint_idx,
                    offset=self.offset,
                    start=self.range_start,
                    end=self.range_end + 1,
                    falloff_frames=None if self.radius < 0 else self.radius,
                )
            target = self._current_target()
            if target:
                return self.edits.put_target(
                    replace(target, position=tuple(position.tolist()))
                )
            return self.edits.put_target(self._new_target(position))

        if self.mode == "Root":
            key = PoseKey(frame_idx, -1, tuple(position.tolist()), self.interpolation)
        else:
            # FK keys store parent-local rotations, including when the gizmo is world-aligned.
            rotation = matrix[:3, :3]
            if self.parents[joint_idx] >= 0:
                rotation = (
                    self.result.matrices[frame_idx, self.parents[joint_idx], :3, :3].T
                    @ rotation
                )
            key = PoseKey(
                frame_idx, joint_idx, _rotation_wxyz(rotation), self.interpolation
            )
        return self.edits.put_keys([key])

    def _update_drag_preview(self) -> None:
        if (
            self._displayed_state is None
            or self.timeline.player.playing
            or self.frame != self._displayed_state[0]
        ):
            return
        matrix = np.asarray(self.handle.compute_world_matrix())
        if np.allclose(matrix, self.last_handle_matrix, rtol=0, atol=1e-6):
            return

        # Every sample uses the committed motion so dragging never accumulates solver drift.
        self.last_handle_matrix = matrix.copy()
        edits = self._drag_edits(matrix)
        if self.mode == "IK":
            change = edits.target(self.frame, self.joint_idx)
        else:
            change = edits.key(
                self.frame, -1 if self.mode == "Root" else self.joint_idx
            )

        # A multi-selection can exclude the current frame. Show moved goals
        # without solving an unrelated pose or rebuilding the committed trail.
        self.preview_error = None
        if change is not None and (
            not self.selected_frames or self.frame in self.selected_frames
        ):
            state, self.preview_error = self.result.preview(
                self.frame, change, edits.lock_root
            )
            self.skeleton.apply_state(state=state)
        if self.selected_frames:
            goals = [
                target.position
                for target in edits.targets
                if target.joint == self.joint_idx
                and target.frame in self.selected_frames
            ]
            self.log_debug_points(
                "/drag",
                goals,
                ke.preset_rgba(ke.ColorType.PASTEL_GREEN),
                9.0,
                overlay=True,
            )
        self.pending = edits
        self.status = ""

    def _cancel_preview(self) -> None:
        self.clear_debug_points("/drag")
        self.pending = None
        self.preview_error = None
        self._displayed_state = None

    def _apply_pose(self) -> None:
        if self.pending is not None:
            return
        frame_idx, joint_idx = self.frame, self.joint_idx
        trail_state = (
            joint_idx,
            self.mode,
            self.range_start,
            self.range_end,
            self.offset,
            self.selected_frames,
            self.show_trail,
        )
        token = (frame_idx, trail_state, self.show_original)
        if self._displayed_state == token:
            return

        self._displayed_state = token
        self._update_skeleton()
        if self._trail_state != trail_state:
            self._update_trail()
            self._trail_state = trail_state

        transform = self.result.matrices[frame_idx, joint_idx].copy()
        if self.mode == "IK":
            target = self._current_target()
            transform[:3, 3] = (
                target.position if target else self._control_path()[frame_idx]
            )
        self.handle.set_world_matrix(transform.T.copy())
        self.drag_start_matrix = self.last_handle_matrix = np.array(
            self.handle.compute_world_matrix()
        )

    def _update_skeleton(self) -> None:
        self.skeleton.apply_state(state=self.result.motion.frame(self.frame))
        if self.show_original:
            points = self.source_matrices[self.frame, :, :3, 3]
            self.log_debug_lines(
                "/source",
                points[self.parents[1:]],
                points[1:],
                ke.preset_rgba(ke.ColorType.PASTEL_BLUE),
                2.0,
            )
        else:
            self.clear_debug_lines("/source")

        anchors = [
            target.position
            for target in self._pins
            if target.start <= self.frame < target.end
        ]
        if anchors:
            self.log_debug_points(
                "/pins", anchors, ke.preset_rgba(ke.ColorType.ORANGE), 9.0, overlay=True
            )
        else:
            self.clear_debug_points("/pins")

    def _update_trail(self) -> None:
        visible = self.show_trail and self.mode == "IK"
        self.trail.set_visible(visible)
        if not visible or self.range_start == self.range_end:
            self.clear_debug_lines("/path")
        if visible:
            path = self._control_path()[self.range_start : self.range_end + 1]
            if len(path) > 1:
                self.log_debug_lines(
                    "/path",
                    path[:-1],
                    path[1:],
                    ke.preset_rgba(ke.ColorType.PASTEL_PURPLE),
                    2.0,
                    overlay=True,
                )
            keys = {
                target.frame
                for target in self.edits.targets
                if target.joint == self.joint_idx
            }
            colors = []
            for frame_idx in range(self.range_start, self.range_end + 1):
                color = ke.ColorType.PASTEL_PURPLE
                if frame_idx in self.selected_frames:
                    color = ke.ColorType.PASTEL_GREEN
                elif frame_idx in keys:
                    color = ke.ColorType.ORANGE
                colors.append(ke.preset_rgba(color))
            self.trail.update_spheres(path, radii=0.009 * self.size, colors=colors)

    def _select_contact_range(self) -> None:
        data = ke.motion_module.ContactData.from_motion(
            self.result.motion, foot_indices=[self.joint_idx], foot_semantics=[]
        )
        mask = data.contacts(0.045, 0.35)[:, 0]
        spans = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
        if not len(spans):
            raise ValueError("No contact detected for this joint")
        start, stop = min(
            spans,
            key=lambda span: max(span[0] - self.frame, self.frame - span[1] + 1, 0),
        )
        self._set_range(int(start), int(stop) - 1)
        self._seek(self.range_start)

    def _set_range(self, first: int, end: int) -> None:
        if (first, end) == (self.range_start, self.range_end):
            return
        self.range_start, self.range_end = first, end
        self.selected_frames = frozenset(
            frame_idx for frame_idx in self.selected_frames if first <= frame_idx <= end
        )

    def _render_tools_panel(self) -> None:
        joint_idx = self.joint_idx
        mode = _choice_buttons("mode", ("IK", "FK", "Root"), self.mode)
        if mode != self.mode:
            self._select_joint(0 if mode == "Root" else joint_idx, mode)
            return

        imgui.text_wrapped(self.names[joint_idx])
        if mode != "Root":
            changed, selected_idx = imgui.slider_int(
                "Joint", joint_idx, 0, len(self.names) - 1
            )
            if changed:
                self._select_joint(selected_idx, mode)
                return

        if mode == "IK":
            self._render_ik_controls()
        else:
            self._render_pose_controls()

    def _render_ik_controls(self) -> None:
        frame_idx = self.frame
        _, self.show_trail = imgui.checkbox("Show path", self.show_trail)
        imgui.same_line()
        changed, self.multi = imgui.checkbox("Multi-select", self.multi)
        if changed:
            self.selected_frames = frozenset()
        if self.multi:
            if imgui.button(f"Toggle frame ({len(self.selected_frames)})"):
                if not self.range_start <= frame_idx <= self.range_end:
                    raise ValueError("Select a frame in the range")
                self.selected_frames ^= {frame_idx}
            imgui.same_line()
            if imgui.button("Clear"):
                self.selected_frames = frozenset()

        if imgui.button("Find contact"):
            self._select_contact_range()
            return
        imgui.same_line()
        if imgui.button("Pin range"):
            self._commit(
                self.edits.put_target(
                    self._new_target(self._control_path()[frame_idx], True)
                )
            )

        target = self._current_target()
        if target:
            if imgui.button("Use key range"):
                self._set_range(target.start, target.end - 1)
                self.offset = target.offset
                self.radius = (
                    -1 if target.falloff_frames is None else target.falloff_frames
                )
            imgui.same_line()
            if imgui.button("Delete pin" if target.pinned else "Delete target"):
                self._commit(self.edits.remove([target]))
                return
            changed, lock = imgui.checkbox(
                "Lock rotation", target.rotation_wxyz is not None
            )
            if changed:
                rotation = (
                    _rotation_wxyz(
                        self.result.matrices[frame_idx, self.joint_idx, :3, :3]
                    )
                    if lock
                    else None
                )
                self._commit(
                    self.edits.put_target(replace(target, rotation_wxyz=rotation))
                )
            if imgui.collapsing_header("Bend direction"):
                self._render_bend_controls(target)
        else:
            imgui.same_line()
            if imgui.button("Add target"):
                self._commit(
                    self.edits.put_target(
                        self._new_target(self._control_path()[frame_idx])
                    )
                )

        if imgui.collapsing_header("Path settings"):
            _, self.radius = imgui.slider_int(
                "Falloff", self.radius, -1, self.last_frame
            )
            imgui.text_wrapped(
                "New keys use the full range at -1. Offset is joint-local in meters."
            )
            self.offset = tuple(
                imgui.slider_float(axis, value, -self.size * 0.3, self.size * 0.3)[1]
                for axis, value in zip("XYZ", self.offset)
            )
            if target and not target.pinned and imgui.button("Update falloff"):
                self._commit(
                    self.edits.put_target(
                        replace(
                            target,
                            falloff_frames=None if self.radius < 0 else self.radius,
                        )
                    )
                )

    def _render_pose_controls(self) -> None:
        frame_idx = self.frame
        channel = -1 if self.mode == "Root" else self.joint_idx
        self.interpolation = _choice_buttons(
            "keys", ("single", "linear", "step"), self.interpolation
        )
        if imgui.button("Key channel"):
            key = pose_key(self.result.motion, frame_idx, channel, self.interpolation)
            self._commit(self.edits.put_keys([key]))
        imgui.same_line()
        if imgui.button("Key pose"):
            self._commit(
                self.edits.put_keys(
                    pose_keys(self.result.motion, frame_idx, self.interpolation)
                )
            )
        key = self._keys_by_frame.get(frame_idx, {}).get(channel)
        if key and imgui.button("Delete channel key"):
            self._commit(self.edits.remove([key]))
        if imgui.button("Delete pose keys"):
            self._commit(
                self.edits.remove(self._keys_by_frame.get(frame_idx, {}).values())
            )

    def _render_bend_controls(self, target: Target) -> None:
        for axis_idx, axis in enumerate("XYZ"):
            if axis_idx:
                imgui.same_line()
            for sign in (1, -1):
                if sign < 0:
                    imgui.same_line()
                if imgui.button(("+" if sign > 0 else "-") + axis):
                    direction = tuple((np.eye(3)[axis_idx] * sign).tolist())
                    self._commit(
                        self.edits.put_target(replace(target, bend_direction=direction))
                    )
        if imgui.button("Clear bend"):
            self._commit(self.edits.put_target(replace(target, bend_direction=None)))

    def _render_solver_panel(self) -> None:
        if self.pending is not None:
            if self.preview_error is not None:
                imgui.text_wrapped(f"Frame error {self.preview_error * 1000:.1f} mm")
            imgui.text_wrapped("Apply to solve the full trajectory.")
            return
        imgui.text_wrapped(
            f"Max error {self.result.errors.max() * 1000:.1f} mm / {self.result.angle_errors_deg.max():.1f} deg"
        )
        changed, locked = imgui.checkbox("Lock root", self.edits.lock_root)
        imgui.same_line()
        _, self.show_original = imgui.checkbox("Show original", self.show_original)
        if changed:
            self._commit(replace(self.edits, lock_root=locked))

        imgui.text("Temporal smoothing")
        levels = {"Off": 0.0, "Normal": 1.0, "Strong": 4.0}
        current = next(
            (name for name, value in levels.items() if self.edits.smoothing == value),
            "",
        )
        level = _choice_buttons("smoothing", levels, current)
        if level != current:
            self._commit(replace(self.edits, smoothing=levels[level]))

        if self.joint_idx and imgui.collapsing_header("Hinge limits"):
            hinge = next(
                (limit for limit in self.edits.hinges if limit.joint == self.joint_idx),
                None,
            )
            if self.hinge_joint_idx != self.joint_idx or self.hinge_source != hinge:
                self.hinge_joint_idx = self.joint_idx
                self.hinge_source = hinge
                self.axis = "XYZ"[np.argmax(hinge.axis)] if hinge else "X"
                self.lower, self.upper = (
                    np.degrees([hinge.lower, hinge.upper]) if hinge else (0.0, 150.0)
                )

            self.axis = _choice_buttons("axis", "XYZ", self.axis)
            _, self.lower = imgui.slider_float("Min", self.lower, -180.0, 180.0)
            _, self.upper = imgui.slider_float("Max", self.upper, -180.0, 180.0)
            if imgui.button("Set hinge"):
                axis = tuple(np.eye(3)["XYZ".index(self.axis)].tolist())
                self._commit(
                    self.edits.with_hinge(
                        self.joint_idx,
                        Hinge(
                            self.joint_idx,
                            axis,
                            np.radians(self.lower),
                            np.radians(self.upper),
                        ),
                    )
                )
            imgui.same_line()
            if imgui.button("Remove"):
                self._commit(self.edits.with_hinge(self.joint_idx, None))

    def _render_track(self, name: str) -> None:
        # All pose channels on a frame share a marker and move together.
        cache_key = (name, self.joint_idx if name == "Path" else None)
        if cache_key not in self._track_cache:
            if name == "Pose":
                color = ke.ColorType.PASTEL_BLUE
                targets = []
                spans = [(frame, frame) for frame in self._keys_by_frame]
            else:
                color = ke.ColorType.ORANGE
                targets = [
                    target
                    for target in self.edits.targets
                    if target.joint == self.joint_idx
                ]
                spans = [
                    (target.start, target.end - 1)
                    if target.pinned
                    else (target.frame, target.frame)
                    for target in targets
                ]
            colors = [ke.Vec4(*ke.preset_rgba(color))] * len(spans)
            self._track_cache[cache_key] = targets, spans, colors
        targets, spans, colors = self._track_cache[cache_key]
        imgui.text(name)
        imgui.same_line()
        active, frame, pressed = imgui.interval_track(
            "##" + name, self.frame, 0, self.last_frame, spans, colors
        )

        if pressed:
            if name == "Pose":
                picked = list(self._keys_by_frame.get(frame, {}).values())
            elif frame in self.selected_frames:
                picked = [
                    target
                    for target in targets
                    if not target.pinned and target.frame in self.selected_frames
                ]
            else:
                picked = [
                    target
                    for target, (left, right) in zip(targets, spans)
                    if left <= frame <= right
                ]
            self.track_drag = (name, frame, picked)

        if active:
            self._seek(frame)
        elif self.track_drag and self.track_drag[0] == name:
            _, start, picked = self.track_drag
            self.track_drag = None
            delta = self.frame - start
            if picked and delta:
                self._commit(self.edits.move(picked, delta, self.last_frame + 1))
                self.selected_frames = frozenset()

    def _render_keyframes_panel(self) -> None:
        if self.pending is not None:
            if retarget_button("Apply", "success") or self.was_key_pressed(
                ke.keys.ENTER
            ):
                self._commit(self.pending)
            imgui.same_line()
            if imgui.button("Cancel") or self.was_key_pressed(ke.keys.BACKSPACE):
                self._cancel_preview()
            imgui.same_line()
            imgui.text("Preview   Enter to apply, Backspace to cancel")
            return

        playing = self.timeline.player.playing
        if retarget_button("Pause" if playing else "Play", "primary"):
            self.playback_controller.set_playing(not playing)
        for label, action in (
            ("Undo", self.document.undo),
            ("Redo", self.document.redo),
        ):
            imgui.same_line()
            if imgui.button(label):
                action()
                self._set_evaluation(
                    evaluate(
                        self.source, self.edits, source_matrices=self.source_matrices
                    )
                )
        for label, ext in (("Save project", "npz"), ("Export BVH", "bvh")):
            imgui.same_line()
            if imgui.button(label):
                if ext == "bvh":
                    self.result.check_export()
                RetargetFileDialogs.open_save(
                    ext, label, f"Motion{{.{ext}}}", f"motion.{ext}"
                )

        changed, frame = imgui.slider_int("Frame", self.frame, 0, self.last_frame)
        if changed:
            self._seek(frame)
        imgui.set_next_item_width(imgui.content_region_avail()[0] * 0.26)
        _, first = imgui.slider_int("Start", self.range_start, 0, self.range_end)
        imgui.same_line()
        imgui.set_next_item_width(imgui.content_region_avail()[0] * 0.45)
        _, end = imgui.slider_int("End", self.range_end, first, self.last_frame)
        self._set_range(first, end)
        imgui.same_line()
        if imgui.button("Full clip"):
            self._set_range(0, self.last_frame)

        self._render_track("Pose")
        self._render_track("Path")
        imgui.text_wrapped(
            self.status or "Drag the joint gizmo to edit. Drag a key to change timing."
        )

    def render(self) -> None:
        if self.hide_ui:
            return
        for name, target, position, build in (
            ("Keyframes", "Viewport", "below", self._render_keyframes_panel),
            ("Motion Tools", "Scene", "tab", self._render_tools_panel),
            ("Solver", "Inspector", "tab", self._render_solver_panel),
        ):
            if name not in self.docked and imgui.dock_window(
                name, target, position=position, ratio=0.35
            ):
                self.docked.add(name)
            try:
                if imgui.begin(name):
                    if self.pending is not None and name == "Motion Tools":
                        imgui.text_wrapped("Apply or cancel the preview in Keyframes.")
                    else:
                        build()
            except ValueError as error:
                self.status = str(error)
            finally:
                imgui.end()

        self._process_save_dialogs()

    def _process_save_dialogs(self) -> None:
        try:
            for ext in ("npz", "bvh"):
                filename = RetargetFileDialogs.selected(ext)
                if filename:
                    path = Path(filename).with_suffix("." + ext)
                    if ext == "npz":
                        self.document.save(path)
                    else:
                        self.result.check_export()
                        save_motion_bvh(path, self.result.motion)
                    self.status = f"Saved {path}"
        except (OSError, ValueError) as error:
            self.status = str(error)


def main() -> None:
    parser = render_example_parser(description=__doc__, web_viewer=False)
    parser.add_argument(
        "motion", nargs="?", type=Path, help="BVH, FBX or saved NPZ project"
    )
    parser.add_argument(
        "--scale", type=float, help="Meters per input unit (BVH 1, FBX 0.01)"
    )
    parser.add_argument(
        "--still-frames", type=int, help="Repeat the first pose for this many frames"
    )
    args = parser.parse_args()
    if args.renderer != "native":
        parser.error("Motion editing requires the native viewer")
    app = MotionEditorApp(_open_document(args.motion, args.scale, args.still_frames))
    try:
        app.initialize(width=1440, height=900, up_axis=ke.UpAxis.Y)
        app.start()
    finally:
        app.close()


if __name__ == "__main__":
    main()
