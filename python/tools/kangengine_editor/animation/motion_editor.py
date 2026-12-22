"""Edit joint trajectories, contacts and poses on a Y-up motion clip."""

from __future__ import annotations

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
from kangengine.utils.batched_rotations import matrix_to_quat_wxyz

from .. import ui
from ..commands import Commands
from .motion_commands import describe_motion, inspect_motion, key_ref, motion_commands
from .retarget_editor_common import RetargetFileDialogs

_DEFAULT_EDIT_SPAN = 60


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


class MotionEditor:
    """Preview sparse pose and trajectory edits on the native skeleton viewer."""

    def __init__(self, app, document: MotionDocument, *, frame: int = 0, commands=None) -> None:
        self.app = app
        self.document = document
        self.source = document.source
        self.names = self.source.node_names()
        self.parents = np.asarray(self.source.skeleton_tree.parent_indices())
        self.timeline = ke.motion_module.MotionEditor(
            self.source, Path(self.source.motion_name()).name
        )
        self.timeline.player.set_frame(frame)

        # Keep the initial window when possible, otherwise center it on entry.
        self.last_frame = self.source.num_frames() - 1
        span = min(_DEFAULT_EDIT_SPAN, self.last_frame)
        self.range_start = (
            0 if frame <= span else min(frame - span // 2, self.last_frame - span)
        )
        self.range_end = self.range_start + span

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
        self.gizmo_changed = False
        self._save_extension: str | None = None
        self._save_paths: dict[str, str] = {}
        self.preview_error: float | None = None
        self._preview_rotation: ke.Quat | None = None
        self._preview_target: Target | None = None
        self.track_drag: tuple[int, list[PoseKey | Target]] | None = None
        self.hinge_joint_idx: int | None = None
        self.hinge_source: Hinge | None = None
        self.axis = "X"
        self.lower = 0.0
        self.upper = 150.0

        # The source is immutable throughout this session.
        self.source_matrices = self.source.global_matrices()
        self._keys_by_frame: dict[int, dict[int, PoseKey]] = {}
        self._path_points: np.ndarray | None = None
        self._path_key: tuple[int, tuple[float, float, float]] | None = None
        self._set_evaluation(
            evaluate(self.source, self.edits, source_matrices=self.source_matrices)
        )

        self.command_doc = (commands or Commands()).open(
            "Edit", document.history, motion_commands(self.last_frame + 1, len(self.names)),
            prepare=lambda edits: evaluate(self.source, edits, source_matrices=self.source_matrices),
            install=self._set_evaluation, describe=describe_motion,
            busy=self.owns_input,
            cancel=self._cancel_gesture, inspect=inspect_motion,
        )

    def has_unsaved_edits(self):
        return self.document.history.dirty

    def _cancel_gesture(self):
        self.gizmo_changed = False
        self._displayed_state = None
        self.track_drag = None
        if self.pending is not None:
            self._cancel_preview()

    @property
    def edits(self) -> Edits:
        return self.document.edits

    @property
    def frame(self) -> int:
        return self.timeline.player.frame_index

    def _seek(self, frame: int) -> None:
        self.timeline.panel.set_current_frame(frame)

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
        self.track_drag = None
        self._track_joint = None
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
        self.command_doc.ui("motion.apply_preview", edits=edits)

    def setup(self) -> None:
        from .preview_stage import PreviewStage

        self.stage = PreviewStage(self.app, "Edit", ke.UpAxis.Y)
        self.app.playback_controller.add_target(self.timeline, initial_playing=False)

        points = self.result.matrices[
            self.range_start : self.range_end + 1, :, :3, 3
        ].reshape(-1, 3)
        center = (points.max(axis=0) + points.min(axis=0)) * 0.5
        distance = max(0.1, np.linalg.norm(np.ptp(points, axis=0)))
        self.stage.set_camera(
            position=center + np.array([1.01, 0.2, 0.68]) * distance, target=center
        )

        self.size = max(
            float(np.ptp(self.result.matrices[self.frame, :, :3, 3], axis=0).max()), 0.1
        )
        materials = self.app.create_standard_materials()
        self.skeleton = ke.visual.SkeletalVisual.define(
            app=self.app,
            path=f"{self.stage.path}/Actor",
            state=self.stage.display_state(self.result.motion.frame(self.frame)),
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
        self.trail = self.app.debug.geometry.add_spheres(
            f"{self.stage.path}/Trail",
            [[0, 0, 0]],
            radii=0.01,
            material=materials.debug,
        )
        self.handle = self.app.scene.add_mesh(
            f"{self.stage.path}/Control",
            ke.geometry.create_sphere_data(0.022 * self.size, 12, 8),
            materials.debug,
        )
        self.handle.prim.set_manipulation_policy(ke.scene.ManipulationPolicy.ROOT)
        self.handle.set_base_color(ke.preset_rgba(ke.ColorType.ORANGE))
        self.handle.set_casts_shadow(False)
        self.resume()

    def clear_debug(self):
        for name in ("source", "path"):
            self.app.clear_debug_lines(f"{self.stage.path}/{name}")
        for name in ("drag", "pins"):
            self.app.clear_debug_points(f"{self.stage.path}/{name}")
        self._trail_state = self._displayed_state = None

    def resume(self):
        self.app.set_interaction_mode(ke.InteractionMode.EDIT)
        self._sync_gizmo()

    def pre_render(self) -> None:
        if self.pending is None:
            self.timeline.update(self.app.get_delta_time())
        elif self.app.playback_controller.playing:
            self.app.playback_controller.set_playing(False)

        # Track key releases even between edits, independently of the timeline tab.
        apply = self.app.was_key_pressed(ke.keys.ENTER)
        cancel = self.app.was_key_pressed(ke.keys.BACKSPACE)
        try:
            self.gizmo_changed = False
            self._update_drag_preview()
        except ValueError as error:
            self._cancel_preview()
            self.status = f"Preview failed. {error}"
        if self.pending is not None and not self.app.keyboard_input_captured:
            if cancel:
                self.command_doc.cancel_preview()
            elif apply:
                self._apply_preview()

        self._apply_pose()

    def _select_joint(self, joint_idx: int, mode: str, *, frame=None) -> None:
        self._seek(self.frame if frame is None else frame)
        if joint_idx != self.joint_idx or mode != self.mode:
            self.selected_frames = frozenset()
            self.offset = (0.0, 0.0, 0.0)
        self.joint_idx, self.mode = joint_idx, mode
        self._sync_gizmo()

    def _sync_gizmo(self) -> None:
        self.app.set_gizmo_operation(
            ke.GizmoOperation.ROTATE
            if self.mode == "FK"
            else ke.GizmoOperation.TRANSLATE
        )
        self.app.set_gizmo_space(
            ke.GizmoSpace.LOCAL if self.mode == "FK" else ke.GizmoSpace.WORLD
        )
        self.app.select_prim(self.handle.prim)
        self._displayed_state = None

    def owns_input(self) -> bool:
        return self.gizmo_changed or self.pending is not None or self.track_drag is not None

    def _picked_frame(self, result: ke.RayPickResult) -> int | None:
        trail = self.app.get_scene_render_system()._handle(self.trail.component)
        if result.handle == trail:
            return self.range_start + result.instance_index
        return None

    def hover_label(self, result: ke.RayPickResult) -> str:
        if result.handle == self.skeleton.joint_handle():
            return self.names[result.instance_index]
        frame = self._picked_frame(result)
        return f"{self.names[self.joint_idx]}   /   Frame {frame}" if frame is not None else ""

    def on_ray_picked(self, result: ke.RayPickResult) -> None:
        if self.pending is not None:
            self.app.select_prim(self.handle.prim)
        elif not result.hit:
            return
        elif result.handle == self.skeleton.joint_handle():
            self._select_joint(
                result.instance_index, "FK" if self.mode == "FK" else "IK"
            )
        elif (frame := self._picked_frame(result)) is not None:
            self._select_joint(self.joint_idx, "IK", frame=frame)
            if self.multi:
                self.selected_frames ^= {frame}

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
        matrix = np.asarray(self.handle.compute_local_matrix())
        if np.allclose(matrix, self.last_handle_matrix, rtol=0, atol=1e-6):
            return

        # Every sample uses the committed motion so dragging never accumulates solver drift.
        self.last_handle_matrix = matrix.copy()
        edits = self._drag_edits(matrix)
        if self.mode == "IK":
            self._preview_target = edits.target(self.frame, self.joint_idx)
            change = self._preview_target
        else:
            change = edits.key(
                self.frame, -1 if self.mode == "Root" else self.joint_idx
            )

        # A multi-selection can exclude the current frame. Show moved goals
        # without solving an unrelated pose or rebuilding the committed trail.
        self.preview_error = None
        self._preview_rotation = None
        if change is not None and (
            not self.selected_frames or self.frame in self.selected_frames
        ):
            state, self.preview_error = self.result.preview(
                self.frame, change, edits.lock_root
            )
            # Read the local quaternion before display_state rotates the root to scene space.
            self._preview_rotation = state.get_joint_quat(self.joint_idx)
            self.skeleton.apply_state(state=self.stage.display_state(state))
        if self.selected_frames:
            goals = [
                target.position
                for target in edits.targets
                if target.joint == self.joint_idx
                and target.frame in self.selected_frames
            ]
            self.app.log_debug_points(
                f"{self.stage.path}/drag",
                self.stage.points(goals) if goals else [],
                ke.preset_rgba(ke.ColorType.PASTEL_GREEN),
                9.0,
                overlay=True,
            )
        self.pending = edits
        self.status = ""

    def _apply_preview(self) -> None:
        try:
            candidate, self.pending = self.pending, None
            self._commit(candidate)
            self._cancel_preview()
        except ValueError as error:
            self.pending = candidate
            self.status = f"Apply failed. {error} Adjust the pose and try again."
        else:
            self.status = f"Applied {self.mode} at frame {self.frame}."

    def _cancel_preview(self) -> None:
        self.status = "Preview canceled."
        self.app.clear_debug_points(f"{self.stage.path}/drag")
        self.pending = None
        self.preview_error = None
        self._preview_rotation = None
        self._preview_target = None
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
        self.handle.set_local_matrix(transform.T.copy())
        self.drag_start_matrix = self.last_handle_matrix = transform

    def _update_skeleton(self) -> None:
        self.skeleton.apply_state(
            state=self.stage.display_state(self.result.motion.frame(self.frame))
        )
        if self.show_original:
            points = self.stage.points(self.source_matrices[self.frame, :, :3, 3])
            self.app.log_debug_lines(
                f"{self.stage.path}/source",
                points[self.parents[1:]],
                points[1:],
                ke.preset_rgba(ke.ColorType.PASTEL_BLUE),
                2.0,
            )
        else:
            self.app.clear_debug_lines(f"{self.stage.path}/source")

        anchors = [
            target.position
            for target in self._pins
            if target.start <= self.frame < target.end
        ]
        if anchors:
            self.app.log_debug_points(
                f"{self.stage.path}/pins",
                self.stage.points(anchors),
                ke.preset_rgba(ke.ColorType.ORANGE),
                9.0,
                overlay=True,
            )
        else:
            self.app.clear_debug_points(f"{self.stage.path}/pins")

    def _update_trail(self) -> None:
        visible = self.show_trail and self.mode == "IK"
        self.trail.set_visible(visible)
        if not visible or self.range_start == self.range_end:
            self.app.clear_debug_lines(f"{self.stage.path}/path")
        if visible:
            path = self.stage.points(
                self._control_path()[self.range_start : self.range_end + 1]
            )
            if len(path) > 1:
                self.app.log_debug_lines(
                    f"{self.stage.path}/path",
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

    def draw_inspector(self) -> None:
        joint = self.joint_idx
        ui.heading(self.names[joint])
        frame = self.frame
        ui.hint(f"{self.mode}   /   Frame {frame}")
        ui.section("Pose preview" if self.pending is not None else "Joint transform")
        if self.pending is not None and self.mode != "FK":
            label = "IK target" if self.mode == "IK" else "Root position"
            start = self.drag_start_matrix[:3, 3]
            current = self.last_handle_matrix[:3, 3]
            ui.vector3(f"{label} (Y up, m)", current, read_only=True)
            ui.vector3("Before (m)", start, read_only=True)
            ui.vector3("Change (m)", current - start, read_only=True)
        else:
            position = self.result.matrices[frame, joint, :3, 3]
            ui.vector3("Position (Y up, m)", position, read_only=True)

        original = self.result.motion.local_rotation(frame, joint)
        rotation = self._preview_rotation if self._preview_rotation is not None else original
        ui.rotation("Local rotation (degrees)", rotation)
        parent = self.parents[joint]
        ui.property_row("Relative to", self.names[parent] if parent >= 0 else "Motion space")

        if self.pending is not None and self.mode == "FK":
            ui.rotation("Before (degrees)", original)
            ui.rotation("Change (local axes, degrees)", rotation, relative_to=original)

        if self.mode == "IK":
            ui.section("Constraints")
            target = self._preview_target if self.pending is not None else self._current_target()
            if target is None:
                ui.hint("No active IK target")
            else:
                ui.property_row("Constraint", "Pinned" if target.pinned else "IK target")
                ui.property_row("Frames", f"{target.start} to {target.end - 1}")

    def _render_tools_panel(self) -> None:
        joint_idx = self.joint_idx
        mode = ui.choice("mode", ("IK", "FK", "Root"), self.mode)
        if mode != self.mode:
            self._select_joint(0 if mode == "Root" else joint_idx, mode)
            return

        ui.property_row("Joint", self.names[joint_idx])
        if mode != "Root":
            imgui.set_next_item_width(-1)
            changed, selected_idx = imgui.slider_int(
                "##Joint", joint_idx, 0, len(self.names) - 1
            )
            if changed:
                self._select_joint(selected_idx, mode)
                return

        if mode == "IK":
            ui.hint("Drag arrows to move. Switch to FK to rotate.")
            ui.section("IK targets")
            self._render_ik_controls()
        else:
            ui.hint(
                "Drag a ring to rotate the joint."
                if mode == "FK" else "Drag the arrows to move the root."
            )
            ui.section("Pose keys")
            self._render_pose_controls()

    def _put_target(self, target):
        self.command_doc.ui("motion.put_target", **vars(target))

    def _render_ik_controls(self) -> None:
        frame_idx = self.frame
        _, self.show_trail = imgui.checkbox("Show path", self.show_trail)
        ui.same_line_if_fits("Multi-select", checkbox=True)
        changed, self.multi = imgui.checkbox("Multi-select", self.multi)
        if changed:
            self.selected_frames = frozenset()
        if self.multi:
            if imgui.button(f"Toggle frame ({len(self.selected_frames)})"):
                if not self.range_start <= frame_idx <= self.range_end:
                    raise ValueError("Select a frame in the range")
                self.selected_frames ^= {frame_idx}
            ui.same_line_if_fits("Clear")
            if imgui.button("Clear"):
                self.selected_frames = frozenset()

        if imgui.button("Find contact"):
            self._select_contact_range()
            return
        ui.same_line_if_fits("Pin range")
        if ui.button("Pin range"):
            self._put_target(self._new_target(self._control_path()[frame_idx], True))

        target = self._current_target()
        if target:
            if imgui.button("Use key range"):
                self._set_range(target.start, target.end - 1)
                self.offset = target.offset
                self.radius = (
                    -1 if target.falloff_frames is None else target.falloff_frames
                )
            remove = "Delete pin" if target.pinned else "Delete target"
            ui.same_line_if_fits(remove)
            if ui.button(remove, "danger"):
                self.command_doc.ui("motion.remove_keys", keys=[key_ref(target)])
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
                self._put_target(replace(target, rotation_wxyz=rotation))
            if imgui.collapsing_header("Bend direction"):
                self._render_bend_controls(target)
        else:
            ui.same_line_if_fits("Add target")
            if ui.button("Add target", "primary"):
                self._put_target(self._new_target(self._control_path()[frame_idx]))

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
                self._put_target(replace(target, falloff_frames=None if self.radius < 0 else self.radius))

    def _render_pose_controls(self) -> None:
        frame_idx = self.frame
        channel = -1 if self.mode == "Root" else self.joint_idx
        self.interpolation = ui.choice(
            "keys", ("single", "linear", "step"), self.interpolation
        )
        if ui.button("Key channel", "primary"):
            key = pose_key(self.result.motion, frame_idx, channel, self.interpolation)
            self.command_doc.ui("motion.put_keys", keys=[vars(key)])
        ui.same_line_if_fits("Key pose")
        if ui.button("Key pose"):
            keys = pose_keys(self.result.motion, frame_idx, self.interpolation)
            self.command_doc.ui("motion.put_keys", keys=[vars(key) for key in keys])
        key = self._keys_by_frame.get(frame_idx, {}).get(channel)
        if key and ui.button("Delete channel key", "danger"):
            self.command_doc.ui("motion.remove_keys", keys=[key_ref(key)])
        if frame_idx in self._keys_by_frame and ui.button("Delete pose keys", "danger"):
            self.command_doc.ui(
                "motion.remove_keys", keys=[key_ref(item) for item in self._keys_by_frame[frame_idx].values()]
            )

    def _render_bend_controls(self, target: Target) -> None:
        for axis_idx, axis in enumerate("XYZ"):
            for sign in (1, -1):
                label = ("+" if sign > 0 else "-") + axis
                if axis_idx or sign < 0:
                    ui.same_line_if_fits(label)
                if ui.button(label):
                    direction = tuple((np.eye(3)[axis_idx] * sign).tolist())
                    self._put_target(replace(target, bend_direction=direction))
        if imgui.button("Clear bend"):
            self._put_target(replace(target, bend_direction=None))

    def _render_solver_panel(self) -> None:
        imgui.text_wrapped(
            f"Max error {self.result.errors.max() * 1000:.1f} mm / {self.result.angle_errors_deg.max():.1f} deg"
        )
        changed, locked = imgui.checkbox("Lock root", self.edits.lock_root)
        ui.same_line_if_fits("Show original", checkbox=True)
        _, self.show_original = imgui.checkbox("Show original", self.show_original)
        if changed:
            self.command_doc.ui("motion.set_solver", lock_root=locked)

        imgui.text("Temporal smoothing")
        levels = {"Off": 0.0, "Normal": 1.0, "Strong": 4.0}
        current = next(
            (name for name, value in levels.items() if self.edits.smoothing == value),
            "",
        )
        level = ui.choice("smoothing", levels, current)
        if level != current:
            self.command_doc.ui("motion.set_solver", smoothing=levels[level])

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

            self.axis = ui.choice("axis", "XYZ", self.axis)
            _, self.lower = imgui.slider_float("Min", self.lower, -180.0, 180.0)
            _, self.upper = imgui.slider_float("Max", self.upper, -180.0, 180.0)
            if imgui.button("Set hinge"):
                axis = tuple(np.eye(3)["XYZ".index(self.axis)].tolist())
                self.command_doc.ui(
                    "motion.set_hinge", joint=self.joint_idx, axis=axis,
                    lower=np.radians(self.lower), upper=np.radians(self.upper),
                )
            ui.same_line_if_fits("Remove")
            if ui.button("Remove", "danger"):
                self.command_doc.ui("motion.set_hinge", joint=self.joint_idx)

    def _render_timeline(self) -> None:
        # Transfer markers only when the evaluation or selected joint changes.
        if self._track_joint != self.joint_idx:
            poses = [(frame, frame) for frame in self._keys_by_frame]
            path = [
                (target.start, target.end - 1)
                if target.pinned
                else (target.frame, target.frame)
                for target in self.edits.targets
                if target.joint == self.joint_idx
            ]
            self.timeline.panel._set_key_tracks([("Pose", None, poses), ("Path", None, path)])
            self._track_joint = self.joint_idx

        _, track, pressed = self.timeline._render_timeline(embedded=True)
        if pressed:
            # A pose marker owns every keyed channel at that frame.
            if track == "Pose":
                picked = list(self._keys_by_frame.get(self.frame, {}).values())
            elif self.frame in self.selected_frames:
                picked = [
                    target
                    for (frame, joint), target in self._target_keys.items()
                    if joint == self.joint_idx and frame in self.selected_frames
                ]
            else:
                target = self._current_target()
                picked = [target] if target else []
            self.track_drag = (self.frame, picked) if picked else None

        if not track and self.track_drag:
            start, picked = self.track_drag
            self.track_drag = None
            delta = self.frame - start
            if delta:
                self.command_doc.ui(
                    "motion.move_keys", keys=[key_ref(item) for item in picked], delta_frames=delta
                )
                self.selected_frames = frozenset()

    def _preview_actions(self) -> None:
        if ui.button("Apply", "success", tooltip="Apply preview (Enter)"):
            self._apply_preview()
        ui.same_line_if_fits("Cancel")
        if ui.button("Cancel", tooltip="Cancel preview (Backspace)"):
            self.command_doc.cancel_preview()

    def _render_keyframes_panel(self) -> None:
        if self.pending is not None:
            self._preview_actions()
            hint = "Playback paused until you apply (Enter) or cancel (Backspace)."
            ui.same_line_if_fits(hint)
            ui.hint(hint)
            imgui.begin_disabled()
            try:
                self._render_timeline()
            finally:
                imgui.end_disabled()
            return

        for label, stack in (("Undo", self.document.history.past), ("Redo", self.document.history.future)):
            if label == "Redo":
                ui.same_line_if_fits(label)
            imgui.begin_disabled(not stack or self.command_doc.preview)
            clicked = ui.button(label)
            imgui.end_disabled()
            if clicked:
                self.command_doc.ui("history." + label.lower())
                self.selected_frames = frozenset()
        self.draw_save_actions(enabled=not self.command_doc.preview)

        field_width = imgui.calc_text_size("00000000")[0]
        ui.same_line_if_fits("Edit start", field_width)
        imgui.set_next_item_width(field_width)
        first = imgui._input_int("Edit start", self.range_start)
        ui.same_line_if_fits("Edit end", field_width)
        imgui.set_next_item_width(field_width)
        end = imgui._input_int("Edit end", self.range_end)
        first = min(max(first, 0), self.range_end)
        self._set_range(first, min(max(end, first), self.last_frame))
        ui.same_line_if_fits("Full clip")
        if imgui.button("Full clip"):
            self._set_range(0, self.last_frame)

        if self.status:
            imgui.text_wrapped(self.status)
        self._render_timeline()

    def draw(self, panel: str) -> None:
        try:
            if panel == "Timeline":
                self._render_keyframes_panel()
            elif self.pending is not None:
                ui.section("Pose preview")
                ui.property_row("Mode", self.mode)
                ui.property_row("Joint", self.names[self.joint_idx])
                if self.preview_error is not None and self.mode == "IK":
                    ui.property_row("Frame error", f"{self.preview_error * 1000:.1f} mm")
                if self.status:
                    imgui.text_wrapped(self.status)
                if panel == "Motion Tools":
                    if self.app._panel_layout.is_panel_open("Timeline"):
                        ui.hint("Apply or cancel in Timeline.")
                    else:
                        self._preview_actions()
            elif panel == "Solver":
                self._render_solver_panel()
            else:
                self._render_tools_panel()
        except ValueError as error:
            self.status = str(error)

    def draw_save_actions(self, *, menu=False, enabled=True):
        for label, ext in (("Save Motion Project", "npz"), ("Export BVH", "bvh")):
            if menu:
                clicked = imgui._menu_item(label + "...", enabled)
            else:
                action = "Save project" if ext == "npz" else label
                ui.same_line_if_fits(action)
                imgui.begin_disabled(not enabled)
                clicked = ui.button(action, "primary" if ext == "npz" else "neutral")
                imgui.end_disabled()
            if clicked:
                try:
                    if ext == "bvh":
                        self.result.check_export()
                    RetargetFileDialogs.open_save(
                        ext, label, f"Motion{{.{ext}}}", self._save_paths.get(ext, f"motion.{ext}")
                    )
                    self._save_extension = ext
                except ValueError as error:
                    self.status = str(error)

    def process_save_dialog(self) -> None:
        ext = self._save_extension
        if ext is None or self.app.hide_ui or self.app._physics_preview_active:
            return
        finished, filename = imgui.display_file_dialog(ext)
        if not finished:
            return
        self._save_extension = None
        if not filename:
            return

        try:
            path = Path(filename).with_suffix("." + ext)
            self._save_paths[ext] = str(path)
            if ext == "npz":
                if self.command_doc.preview:
                    raise ValueError("Apply or cancel the current preview first")
                self.document.save(path)
                self.command_doc.session.record(self.command_doc, "file.save", "saved")
                self.app._remember_editor_file(str(path))
            else:
                self.result.check_export()
                save_motion_bvh(path, self.result.motion)
                self.command_doc.session.record(self.command_doc, "file.export", "exported")
            self.status = f"Saved {path}"
        except (OSError, ValueError) as error:
            self.command_doc.session.record(
                self.command_doc, "file.save" if ext == "npz" else "file.export", "failed", reason=str(error)
            )
            action = "Save project" if ext == "npz" else "Export BVH"
            self.status = f"Save failed. {error} Choose {action} to retry."
