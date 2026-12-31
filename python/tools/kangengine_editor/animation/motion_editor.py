"""Edit joint trajectories, contacts and poses on a Y-up motion clip."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

import kangengine as ke
from kangengine import imgui
from kangengine._core import _ke
from kangengine.animation._editing.curves import INTERPOLATIONS
from kangengine.animation._editing.motion_document import (
    Edits,
    FBXSkin,
    Hinge,
    MotionDocument,
    PoseKey,
    Target,
    pose_keys,
    split_axis,
)
from kangengine.animation._editing.motion_evaluator import (
    Evaluation,
    control_points,
    evaluate,
)
from kangengine.exports import save_motion_bvh
from kangengine.utils.batched_rotations import matrix_to_quat_wxyz

from .. import ui
from ..commands import Commands
from . import kw_walk
from .clip_loading import ClipImport, LoadedClip, load_clip, read_clip
from .motion_channels import MotionChannels
from .motion_commands import describe_motion, inspect_motion, key_ref, motion_commands
from .motion_key_tools import motion_key_tools
from .motion_tracks import MotionTracks, marker, pose_track, track_of
from .motion_units import MotionUnits
from .motion_viewer import Clip
from .preview_stage import (
    JOINT,
    PATH_KEY,
    PATH_LINE,
    PATH_POINT,
    PATH_SELECTED,
    SINGLE_VIEW_OFFSET,
    PreviewStage,
    frame_preview,
    joint_bounds,
    motion_display,
    motion_to_scene,
    set_motion_display,
    skeleton_style,
)
from .retarget_editor_common import RetargetFileDialogs

_DEFAULT_EDIT_SPAN = 60
_EDIT_COORDINATES = ke.utils.CoordinateSystem.Y_UP_Z_FORWARD
_POSE_TOOLS = {
    "IK": (ui.MotionIcon.target, "Inverse kinematics. Choose a joint and drag an arrow to move it."),
    "FK": (ui.MotionIcon.rotate, "Forward kinematics. Drag a ring to rotate the selected joint."),
    "Root": (ui.MotionIcon.move, "Drag an arrow to move the whole character."),
}


@dataclass
class LinkedSkin:
    """Keep a missing or unreadable FBX separate from the saved clip."""

    clip: LoadedClip | None
    error: str = ""

    @classmethod
    def load(cls, app, settings):
        try:
            clip = yield from load_clip(
                app, Path(settings.path), settings.scale, clip_index=settings.clip_index
            )
            return cls(clip)
        except (OSError, RuntimeError, ValueError) as error:
            return cls(None, str(error))


def _open_document(
    path: Path | None = None,
    scale: float | None = None,
    still_frames: int | None = None,
) -> tuple[MotionDocument, LoadedClip | None, ClipImport | None]:
    if path is None:
        return _document_from_clip(LoadedClip(kw_walk.motion()), None, still_frames)
    imported = ClipImport.for_edit(path, scale, still_frames)
    if imported is None:
        return MotionDocument.load(path), None, None
    return _document_from_clip(imported.read(), imported)


def _document_from_clip(clip: LoadedClip, imported: ClipImport | None, still_frames=None):
    motion = clip.motion
    skin = None
    if imported:
        imported = imported.measured(clip)
        still_frames = imported.still_frames
    if clip.meshes:
        skin = FBXSkin(str(imported.path), imported.scale, imported.clip_index, imported.coordinates)
    if imported and imported.coordinates != _EDIT_COORDINATES:
        motion = ke.animation.convert_motion_coordinates(
            motion, source=imported.coordinates, target=_EDIT_COORDINATES
        )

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
    return MotionDocument(motion, skin=skin), clip if skin else None, imported


def _rotation_wxyz(rotation: np.ndarray) -> tuple[float, float, float, float]:
    return tuple(matrix_to_quat_wxyz(torch.from_numpy(rotation)).tolist())


class MotionEditor:
    """Preview sparse pose and trajectory edits on a skeleton and its optional skin."""

    @staticmethod
    def prepare_motion(document: MotionDocument):
        """Evaluate a detached clip before creating timeline and preview controls."""
        matrices = document.source.global_matrices()
        result = evaluate(document.source, document.edits, source_matrices=matrices)
        return matrices, result

    def __init__(
        self, app, document: MotionDocument, *, frame: int = 0, commands=None, imported=None,
        prepared: tuple[np.ndarray, Evaluation] | None = None,
    ) -> None:
        self.app = app
        self.document = document
        # A project can own the edited clip before its first viewport preview.
        self.stage = None
        self.surface = None
        self.skin_basis = None
        self.display = "Skeleton"
        self.source = document.source
        self.is_kw_walk = document.skin is None and kw_walk.matches(document)
        self.fps = self.source.fps()
        self.imported = imported
        if imported:
            self.units = MotionUnits(imported.bind_height_m)
        self.names = self.source.node_names()
        self.joints = ui.SearchPicker(self.names)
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
            self.names.index("RightElbow") if self.is_kw_walk else len(self.names) - 1,
        )
        self.mode = "IK"
        self.rotation_joint = self.joint_idx
        self.offset = (0.0, 0.0, 0.0)
        self.radius = -1
        self.interpolation = "linear"
        self.multi = False
        self.selected_frames: frozenset[int] = frozenset()
        self.show_trail = True
        self._saved_mode = None

        self.pending: Edits | None = None
        self.gizmo_changed = False
        self._exporting_bvh = False
        self._bvh_path = "motion.bvh"
        self.preview_error: float | None = None
        self._preview_rotation: ke.Quat | None = None
        self._preview_target: Target | None = None
        self.key_tracks = ui.TimelineTracks(self.timeline.panel)
        self._size_legend = True
        self.key_tracks.tools = motion_key_tools(self)
        self.channels = MotionChannels()
        self.review = ui.MotionReview(self.parents, self.fps)
        self.preview_in_header = False
        self.tracks = MotionTracks(self.names, self.parents)
        self.key_preview: Evaluation | None = None
        self._displayed_targets = None
        self._track_frames = frozenset()
        self.hinge_joint_idx: int | None = None
        self.hinge_source: Hinge | None = None
        self.axis = "X"
        self.lower = 0.0
        self.upper = 150.0

        # The source is immutable throughout this session.
        self.source_matrices, result = prepared or self.prepare_motion(document)
        self._path_points: np.ndarray | None = None
        self._path_key: tuple[int, tuple[float, float, float]] | None = None
        self.mirror = ui.MotionMirror(
            self.source, name=Path(document.skin.path).stem if document.skin else None, remote=True
        )
        self.contacts = ui.MotionContacts(self.source, self.timeline.panel, remote=True)
        self._set_evaluation(result)

        operations = motion_commands(self.last_frame + 1, len(self.names), self._evaluation)
        operations.update(self.mirror.commands())
        operations.update(self.contacts.commands(evaluation=self._evaluation))
        self.command_doc = (commands or Commands()).open(
            "Edit", document.history, operations,
            prepare=self._prepare,
            install=self._set_evaluation, describe=describe_motion,
            busy=self.owns_input,
            cancel=self._cancel_gesture, inspect=self._inspect,
        )

    def _inspect(self, edits, offset, limit):
        # A reopened project can be inspected before the preview is instantiated.
        return dict(
            inspect_motion(edits, offset, limit),
            up_axis="Y", length_unit="meter",
            motion_to_scene=motion_to_scene(self.app, ke.UpAxis.Y).tolist(),
            mirror=self.mirror.inspect(edits, offset, limit),
            contacts=self.contacts.inspect(offset, limit),
        )

    def has_unsaved_edits(self):
        return self.document.history.dirty

    def _cancel_gesture(self):
        self.gizmo_changed = False
        self._displayed_state = None
        self.key_tracks.cancel()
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

    @property
    def display_result(self):
        return self.key_preview or self.result

    def _evaluation(self, edits):
        # A batched insert may follow edits that have not reached the viewport yet.
        return self.result if edits is self.edits else self._prepare(edits)

    def _prepare(self, edits):
        if self.key_preview is not None and self.key_preview.edits == edits:
            self.key_preview.edits = edits
            return self.key_preview
        return evaluate(self.source, edits, source_matrices=self.source_matrices)

    def _set_evaluation(self, result: Evaluation) -> None:
        """Display a committed evaluation and discard any drag preview."""
        if self.pending is not None:
            self._cancel_preview()
        if self.key_tracks.selection and self.key_preview is None:
            self._follow_key_moves(result.edits)
        self.result = result
        self.mirror.update(result.motion, check_export=result.check_export)
        self.contacts.update(result.motion, positions=result.matrices[:, :, :3, 3] if self.contacts.enabled else None)
        self._set_key_preview(None)
        self._track_state = None
        self.channels.invalidate()
        self.tracks.index(result.edits)
        self.status = ""
        self.status_tone = "selected"

    def _set_key_preview(self, preview):
        # A committed change or live key drag must be visible immediately.
        if self.review.original:
            self.review.view = "B Edited"
        self.key_preview = preview
        self.channels.preview_samples = None
        self._displayed_state = None
        self._trail_state = None
        self._path_key = None
        self._path_points = None

        # The trail follows the preview. Keep timeline hit testing on the committed keys.
        targets = self.display_result.edits.targets
        if targets is self._displayed_targets:
            return
        self._displayed_targets = targets
        self._pins = [target for target in targets if target.pinned]
        self._target_keys = {
            (target.frame, target.joint): target
            for target in targets
            if not target.pinned
        }

    def _commit(self, edits: Edits) -> None:
        self.command_doc.ui("motion.apply_preview", edits=edits)

    def setup(
        self, skin: Clip | LoadedClip | LinkedSkin | None = None, *, defer_skin=False
    ) -> None:
        # A replacement preview can coexist with the old one during setup.
        self._resume_skin = False
        self.stage = PreviewStage(self.app, f"Edit_{self.command_doc.id}", ke.UpAxis.Y)
        self.app.playback_controller.add_target(self.timeline, initial_playing=False)

        joints = self.result.matrices[self.frame, :, :3, 3]
        has_skin = skin is not None or self.document.skin is not None
        if self.is_kw_walk:
            points = self.result.matrices[:, :, :3, 3].reshape(-1, 3)
            kw_walk.frame_walk(self.app, self.stage.points(points))
        elif has_skin:
            frame_preview(self.app, self.stage.points(joints), side_offset=SINGLE_VIEW_OFFSET)
        else:
            points = self.result.matrices[
                self.range_start : self.range_end + 1, :, :3, 3
            ].reshape(-1, 3)
            center = (points.max(axis=0) + points.min(axis=0)) * 0.5
            distance = max(0.1, np.linalg.norm(np.ptp(points, axis=0)))
            self.stage.set_camera(
                position=center + np.array([1.01, 0.2, 0.68]) * distance, target=center
            )

        self.size = max(float(np.ptp(joints, axis=0).max()), 0.1)
        self._display_sample = self.result.motion.frame(self.frame)
        self.skeleton = ke.visual.SkeletalVisual.define(
            app=self.app,
            path=f"{self.stage.path}/Actor",
            state=self.stage.display_state(self._display_sample),
            material=self.app.rig_material(),
            config=skeleton_style(self.size, self.stage.units_per_meter, editing=True),
        )
        self.skeleton.set_bone_pickable(False)
        self.skeleton.set_joint_pickable(True)
        self._joint_path = f"{self.stage.path}/Actor/joints"
        self._joint_prim = self.app.scene.get_prim_at_path(self._joint_path)
        self._trail_path = f"{self.stage.path}/path"
        self._pin_path = f"{self.stage.path}/pins"
        self._pins_visible = False
        self._guide_scale = 1.0
        if self.is_kw_walk:
            self._set_surface(kw_walk.surface(self.app, f"{self.stage.path}/KW"), "Mesh")
        elif has_skin and not defer_skin:
            self._setup_skin(skin)

        # Exclude pickable helpers from clean camera passes without hiding the rig.
        helpers = self.app.control_material()
        self.trail = self.app.debug.geometry.add_spheres(
            f"{self.stage.path}/Trail",
            [[0, 0, 0]],
            radii=0.01,
            material=helpers,
        )
        self.handle = self.app.scene.add_mesh(
            f"{self.stage.path}/Control",
            ke.geometry.create_sphere_data(0.022 * self.size, 12, 8),
            helpers,
        )
        self.handle.prim.set_manipulation_policy(ke.scene.ManipulationPolicy.ROOT)
        self.handle.set_base_color(ke.preset_rgba(ke.ColorType.ORANGE))
        self.handle.set_casts_shadow(False)
        self.resume()

    def load_linked_skin(self):
        self._resume_skin = False
        settings = self.document.skin

        def load():
            try:
                skin = yield from LinkedSkin.load(self.app, settings)
            except GeneratorExit:
                # Switching tools cancels uploads but keeps the skeleton alive.
                self._resume_skin = True
                raise
            self._setup_skin(skin)
            self._displayed_state = None

        self.app.loading.start(Path(settings.path).name, load(), document=self.command_doc)

    def _setup_skin(self, skin):
        path = f"{self.stage.path}/Skin"
        settings = self.document.skin
        coordinates = skin.coordinates if isinstance(skin, Clip) else settings.coordinates
        if coordinates != _EDIT_COORDINATES:
            self.skin_basis = np.eye(4, dtype=np.float32)
            self.skin_basis[:3, :3] = ke.utils.coordinate_conversion_matrix(
                coordinates, _EDIT_COORDINATES
            )
        try:
            if skin is None:
                # A saved project owns its animation even when the FBX has moved.
                if not Path(settings.path).is_file():
                    raise FileNotFoundError(settings.path)
                skin = LinkedSkin(
                    read_clip(Path(settings.path), settings.scale, clip_index=settings.clip_index)
                )
            if isinstance(skin, LinkedSkin):
                if skin.clip is None:
                    raise ValueError(skin.error)
                skin = skin.clip
                tree = skin.motion.skeleton_tree
                if self.skin_basis is not None:
                    tree = ke.animation.convert_skeleton_coordinates(
                        tree, source=coordinates, target=_EDIT_COORDINATES
                    )
                if not skin.meshes or not self.document.matches_rig(tree):
                    raise ValueError("The linked FBX no longer matches the project rig.")

            if isinstance(skin, Clip):
                surface = skin.visual.create_instance(path)
            else:
                surface = skin.create_surface(self.app, path)
        except (OSError, RuntimeError, ValueError) as error:
            if self.app.scene.get_prim_at_path(path) is not None:
                self.app.remove_prim(path)
            self.status = f"Showing skeleton only. FBX skin unavailable. {error}"
            self.status_tone = "warning"
            return

        self._set_surface(surface, "Both")

    def _set_surface(self, surface, display):
        # Let the ray picker reach joint handles through the mesh.
        for prim in surface.prims:
            prim.set_pickable(False)
        self.surface = surface
        self.display = display
        set_motion_display(surface, self.skeleton, self.display)

    def clear_debug(self):
        self.app.remove_debug(self._trail_path)
        self.app.remove_debug(self._joint_path)
        self.app.clear_debug_points(f"{self.stage.path}/drag")
        self.app.clear_debug_points(self._pin_path)
        self._pins_visible = False
        self._trail_state = self._displayed_state = None

    def resume(self):
        self._saved_mode = None
        self.handle.set_visible(True)
        self.app.set_interaction_mode(ke.InteractionMode.EDIT)
        self._sync_gizmo()
        if self._resume_skin:
            self.load_linked_skin()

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
            self.status_tone = "danger"
        if self.pending is not None and not self.app.keyboard_input_captured:
            if cancel:
                self.command_doc.cancel_preview()
            elif apply:
                self._apply_preview()

        # The renderer sizes dots and strokes in framebuffer pixels.
        self._guide_scale = max(1.0, self.app.get_render_height() / 1080)
        self._apply_pose()

        # The Scene Graph eyes also control the screen-space guide layers.
        for path, prim in ((self._joint_path, self._joint_prim), (self._trail_path, self.trail.prim)):
            self.app.set_debug_visible(path, prim.is_visible_in_hierarchy() and prim.is_active_in_hierarchy())

    def _select_joint(self, joint_idx: int, mode: str, *, frame=None, keep_selection=False) -> None:
        self._seek(self.frame if frame is None else frame)
        track = "Root" if mode == "Root" else "Rotation"
        if joint_idx != self.joint_idx or mode != self.mode or self.channels.track != track:
            self.selected_frames = frozenset()
            if self.channels.pinned is None:
                if not keep_selection:
                    self.key_tracks.select(())
                self.channels.track = track
                if mode == "IK" and self.channels.view == "Curves":
                    self.channels.view = "Channels"
            self.offset = (0.0, 0.0, 0.0)
        self.joint_idx, self.mode = joint_idx, mode
        if mode != "Root":
            self.rotation_joint = joint_idx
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
        return self.gizmo_changed or self.pending is not None or self.key_tracks.dragging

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
            # Selecting the handle synchronously calls on_ray_picked again.
            if result.prim != self.handle.prim:
                self.app.select_prim(self.handle.prim)
        elif not result.hit:
            return
        elif result.handle == self.skeleton.joint_handle():
            self._select_joint(
                result.instance_index, "FK" if self.mode == "FK" or self.channels.view == "Curves" else "IK"
            )
        elif (frame := self._picked_frame(result)) is not None:
            self._select_joint(self.joint_idx, "IK", frame=frame)
            if self.multi:
                self.selected_frames ^= {frame}

    def _current_target(self, joint=None) -> Target | None:
        frame = self.frame
        if joint is None:
            joint = self.joint_idx
        target = self._target_keys.get((frame, joint))
        if target is not None:
            return target
        return next(
            (
                pin
                for pin in self._pins
                if pin.joint == joint and pin.start <= frame < pin.end
            ),
            None,
        )

    def _control_path(self) -> np.ndarray:
        key = (self.joint_idx, self.offset)
        if self._path_points is None or self._path_key != key:
            self._path_points = control_points(
                self.display_result.matrices, self.joint_idx, self.offset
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
        existing = self.edits.key(frame_idx, key.channel)
        if existing:
            key = replace(existing, value=key.value)
        # A viewport edit sets the displayed pose. Keep any overriding scalar
        # channels in sync so releasing the gizmo cannot undo part of the drag.
        updates = [key]
        xyz = None
        for axis in range(3):
            curve = self.result.axis_curves.get((key.channel, axis))
            if not curve or not curve.covers(frame_idx):
                continue
            if xyz is None:
                xyz = key.value if key.channel == -1 else _ke.animation._curve_degrees([key.value])[0].tolist()
            current = self.tracks.components[key.channel, axis].get(frame_idx)
            if current:
                updates.append(replace(current, value=xyz[axis]))
            else:
                for part in split_axis(curve, key.channel, axis, frame_idx):
                    updates.append(replace(part, value=xyz[axis]) if part.frame == frame_idx else part)
        return self.edits.put_keys(updates)

    def _update_drag_preview(self) -> None:
        if (
            self._displayed_state is None
            or self._saved_mode is not None
            or self.review.original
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
            self._display_pose(state)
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
            self.status_tone = "danger"
        else:
            span = (
                f"across {len(self.selected_frames)} frames"
                if self.selected_frames else f"at frame {self.frame}"
            )
            self.status = f"Applied {self.mode} to {self.names[self.joint_idx]} {span}."
            self.status_tone = "success"

    def _cancel_preview(self) -> None:
        self.status = "Preview canceled."
        self.status_tone = "selected"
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
        clean = self.timeline.player.playing and self.review.clean_playback
        hide_control = clean or self.review.original
        if hide_control:
            mode = self.app.get_interaction_mode()
            if self._saved_mode is None:
                self._saved_mode = mode
                self.handle.set_visible(False)
            if mode != ke.InteractionMode.INSPECT:
                self.app.set_interaction_mode(ke.InteractionMode.INSPECT)
        elif self._saved_mode is not None:
            self.app.set_interaction_mode(self._saved_mode)
            self._saved_mode = None
            self.handle.set_visible(True)
            self._sync_gizmo()

        show_path = (
            self.show_trail and self.mode == "IK" and not self.review.original and not self.review.trajectory
        )
        trail_state = (
            joint_idx,
            self.mode,
            self.range_start,
            self.range_end,
            self.offset,
            self.selected_frames,
            show_path,
            self._guide_scale,
        )
        token = (frame_idx, trail_state, self.review.original, clean)
        if self._displayed_state == token:
            return

        self._displayed_state = token
        self._display_pose()
        self._update_pins(hide_control)
        if self._trail_state != trail_state:
            self._update_trail(show_path)
            self._trail_state = trail_state

        if hide_control:
            return
        transform = self.display_result.matrices[frame_idx, joint_idx].copy()
        if self.mode == "IK":
            target = self._current_target()
            transform[:3, 3] = (
                target.position if target else self._control_path()[frame_idx]
            )
        self.handle.set_local_matrix(transform.T.copy())
        self.drag_start_matrix = self.last_handle_matrix = transform

    def _display_pose(self, preview=None):
        # A pending drag can switch display modes without running the solver again.
        matrices = (
            preview.compute_global_matrices() if preview is not None
            else self._view_matrices()[self.frame]
        )
        draw_rig = preview is not None or self.display != "Mesh"
        draw_surface = self.surface is not None and (preview is not None or self.display != "Skeleton")
        if draw_rig or self.is_kw_walk:
            state = preview
            if state is None:
                state = self._display_sample
                self._view_motion().sample_into(self.frame / self.fps, state, False)
            # The MJCF inherits the stage transform. display_state mutates the root
            # for instanced bones, so apply the local pose to the model first.
            if self.is_kw_walk and draw_surface:
                self.surface.apply_state(state)
        if draw_rig:
            # Take centers before applying the FBX inverse-bind basis or rotating the root.
            self.app.log_debug_points(
                self._joint_path, self.stage.points(matrices[:, :3, 3]), JOINT, 7.5 * self._guide_scale, overlay=True,
            )
            self.skeleton.apply_state(state=self.stage.display_state(state))
        if draw_surface and not self.is_kw_walk:
            if self.skin_basis is not None:
                # The inverse binds still map vertices into the original FBX joint axes.
                matrices = matrices @ self.skin_basis
            self.surface.apply_global_matrices(matrices)

    def _view_motion(self):
        return self.source if self.review.original else self.display_result.motion

    def _view_matrices(self):
        return self.source_matrices if self.review.original else self.display_result.matrices

    def selection_bounds(self):
        points = self.stage.points(self._view_matrices()[self.frame, :, :3, 3])
        return joint_bounds(points, points[self.joint_idx])

    def _update_pins(self, hidden):
        anchors = None
        if not hidden and self._pins:
            frame = self.frame
            anchors = [target.position for target in self._pins if target.start <= frame < target.end]
        if anchors:
            self.app.log_debug_points(
                self._pin_path,
                self.stage.points(anchors),
                ke.preset_rgba(ke.ColorType.ORANGE),
                9.0,
                overlay=True,
            )
        elif self._pins_visible:
            self.app.clear_debug_points(self._pin_path)
        self._pins_visible = bool(anchors)

    def _update_trail(self, visible) -> None:
        self.trail.set_visible(visible)
        if not visible:
            self.app.clear_debug_lines(self._trail_path)
            self.app.clear_debug_points(self._trail_path)
            return

        first, last = self.range_start, self.range_end
        path = self.stage.points(self._control_path()[first : last + 1])
        if len(path) > 1:
            self.app.log_debug_lines(
                self._trail_path, path[:-1], path[1:], PATH_LINE, 1.45 * self._guide_scale, overlay=True,
            )
        else:
            self.app.clear_debug_lines(self._trail_path)

        # Mark fifths of a second without dropping any selectable frame.
        dots = np.full((len(path), 4), PATH_POINT, dtype=np.float32)
        step = max(1, round(self.fps / 5))
        halos = dots.copy()
        halos[:, 3] = 0.016
        halos[(-first) % step::step, 3] = 0.22
        for target in self.display_result.edits.targets:
            if target.joint == self.joint_idx and first <= target.frame <= last:
                halos[target.frame - first] = dots[target.frame - first] = PATH_KEY
        for frame in self.selected_frames:
            halos[frame - first] = dots[frame - first] = PATH_SELECTED
        self.app.log_debug_points(self._trail_path, path, dots, 4.0 * self._guide_scale, overlay=True)
        self.trail.update_spheres(path, radii=0.009 * self.size * self.stage.units_per_meter, colors=halos)

    def _select_contact_range(self) -> None:
        start, stop = self.contacts.nearest(self.joint_idx, self.frame)
        self._set_range(start, stop - 1)
        self.key_tracks.frame_range(start, stop - 1)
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
        frame = self.frame
        parent = self.parents[joint]
        relative = self.names[parent] if parent >= 0 else "Motion space"
        brand = imgui._editor_brand()
        if brand:
            detail = f"Parent  {relative}" if parent >= 0 else relative
            imgui._motion_header(self.names[joint], detail, self.mode, joint=True)
        else:
            ui.heading(self.names[joint])
            ui.property_row("Mode", f"{self.mode}    /    Frame {frame}")
        preview = self.pending is not None or self.key_preview is not None
        ui.section("Pose preview" if preview else "Joint transform")
        imgui._pose_axes("Y up")
        if self.pending is not None and self.mode != "FK":
            label = "IK target" if self.mode == "IK" else "Root position"
            start = self.drag_start_matrix[:3, 3]
            current = self.last_handle_matrix[:3, 3]
            caption = "Target (m)" if self.mode == "IK" else "Root (m)"
            ui.vector3(f"{label} (Y up, m)", current, read_only=True, row=caption)
            ui.vector3("Before (m)", start, read_only=True, row="Before (m)")
            ui.vector3("Change (m)", current - start, read_only=True, row="Change (m)")
        else:
            position = self._view_matrices()[frame, joint, :3, 3]
            ui.vector3("Position (Y up, m)", position, read_only=True, row="Position (m)")

        original = self._view_motion().local_rotation(frame, joint)
        rotation = self._preview_rotation if self._preview_rotation is not None else original
        ui.rotation("Local rotation (degrees)", rotation, row="Local rot. (°)")
        if not brand:
            ui.property_row("Relative to", relative)
        if self.review.original:
            ui.hint("Original pose. Switch to B Edited to adjust this joint.")
            return
        if self.review.view == "Overlay" and self.pending is None:
            ui.section("Change from original")
            delta = position - self.source_matrices[frame, joint, :3, 3]
            ui.vector3("Position change (m)", delta, read_only=True, row="Position (m)")
            ui.rotation("Local change (degrees)", rotation, relative_to=self.source.local_rotation(frame, joint),
                        row="Local rot. (°)")

        if self.pending is not None and self.mode == "FK":
            ui.rotation("Before (degrees)", original, row="Before (°)")
            ui.rotation("Change (local axes, degrees)", rotation, relative_to=original, row="Change (°)")

        self._draw_constraint(self.joint_idx)
        if self.pending is None and not self.key_tracks.graph.maximized:
            self._curve_inspector()

    def _draw_constraint(self, joint):
        target = self._preview_target if self.pending is not None else self._current_target(joint)
        if target or self.mode == "IK":
            if target is None:
                ui.property_row("Constraint", "None")
            else:
                kind = "Pinned" if target.pinned else "IK target"
                ui.property_row("Constraint", f"{kind}    /    {target.start} - {target.end - 1}")

    def _curve_inspector(self):
        if self.key_tracks.graph.maximized:
            ui.heading(f"Frame {self.frame}")
            self._draw_constraint(max(0, self.channels.channel(self)))
        imgui.begin_disabled(self.command_doc.preview or self.timeline.player.playing)
        try:
            self.channels.inspector(self)
            self.channels.transform_controls(self)
        except ValueError as error:
            self.status, self.status_tone = str(error), "danger"
        finally:
            imgui.end_disabled()
        if self.key_tracks.graph.maximized and self.status:
            ui.status(self.status, self.status_tone)

    def _graph_channels(self):
        ui.heading(self.tracks.names[max(0, self.channels.channel(self))])
        ui.section("Select keys")
        imgui.begin_disabled(self.key_tracks.dragging)
        action = ui.actions("All visible", "Active", "Clear")
        if action == "All visible":
            self.key_tracks.select_curves()
        elif action == "Active":
            self.key_tracks.select_curves({self.channels.track})
        elif action == "Clear":
            self.key_tracks.select(())
        imgui.end_disabled()
        ui.section("New keys")
        self.interpolation = ui.choice("graph_keys", INTERPOLATIONS, self.interpolation, stretch=True)
        self.tracks.draw(self)

    def draw_summary(self, *, paused=False):
        dirty = self.app.project.dirty
        path = self.app.project.path
        title = path.name if path else self.timeline.motion_name
        if path is None and self.document.skin:
            title = Path(self.document.skin.path).name
        state = "Saved" if path else "Original"
        if paused:
            detail = f"Editing paused at frame {self.frame}"
        elif imgui._editor_brand() and self.app._panel_layout.is_panel_open("Timeline"):
            detail = f"{self.last_frame + 1} frames  ·  {self.fps:g} fps"
        else:
            detail = f"Frame {self.frame} / {self.last_frame}   /   {self.fps:g} fps"
        badge = "Unsaved" if dirty else state
        if imgui._editor_brand():
            imgui._motion_header(title, detail, badge, dirty=dirty)
        else:
            ui.summary(title, detail, badge=badge, tone="warning" if dirty else "selected")
        # The KE save button already lists both shortcuts. Leave room for
        # the contact and IK controls above the fixed export footer.
        if not paused and self.pending is None and (self.status or not imgui._editor_brand()):
            self._status_line()

    def _status_line(self):
        if self.status:
            ui.status(self.status, self.status_tone, single_line=True)
        else:
            ui.hint(f"{ui.SAVE_SHORTCUT}  Save project     {ui.SAVE_AS_SHORTCUT}  Save as")

    def draw_review(self):
        self.preview_in_header = False
        if self.pending is not None and imgui._editor_brand():
            self.preview_in_header = self.draw_viewport_actions(header=True)
            if self.preview_in_header:
                return
        imgui.begin_disabled(self.command_doc.preview)
        try:
            self.review.draw_controls()
        finally:
            imgui.end_disabled()

    def _contact_controls(self):
        self.contacts.draw(self.command_doc, compact=imgui._editor_brand())
        if not self.contacts.enabled or not self.contacts.rows:
            return
        target = self._current_target()
        pinned = target and target.pinned and self.joint_idx in self.contacts.rows
        span = (target.start, target.end) if pinned else self.contacts.interval(self.joint_idx, self.frame)
        if span:
            start, end = span
        if self.review.original:
            ui.hint("Switch to B Edited to review contacts.")
        elif span:
            ui.property_row("Pinned" if pinned else "Contact",
                            f"{self.tracks.names[self.joint_idx]}    /    {start} - {end - 1}")
        else:
            ui.hint("Select a contact bar in the timeline.")

        # Keep the transport and pose controls stationary while scrubbing.
        imgui.begin_disabled(not span or self.review.original)
        row = ui.ButtonRow(("Unpin contact", "Frame contact"))
        occupied = target is not None and not pinned
        imgui.begin_disabled(occupied)
        if pinned:
            toggle = row.button("Unpin contact", "selected", tooltip="Release this pin")
        else:
            hint = "Remove the IK target first" if occupied else "Hold the joint for this interval"
            toggle = row.button("Pin contact", "primary", tooltip=hint)
        imgui.end_disabled()
        focus = row.button("Frame contact", tooltip="Zoom to this interval in the timeline")
        action = ui.actions("Loop contact", "Frame character")
        imgui.end_disabled()
        if not span:
            return
        if toggle:
            if pinned:
                self.command_doc.ui("motion.remove_keys", keys=[key_ref(target)])
            else:
                self.command_doc.ui("motion.pin_contact", joint=self.joint_idx, frame=self.frame)
                self._set_range(start, end - 1)
        if focus or action == "Loop contact":
            self.key_tracks.frame_range(start, end - 1)
        if action == "Loop contact":
            self.timeline.panel.set_loop_range(start, end - 1)
            self.timeline.panel.set_loop(True)
            self._seek(start)
            self.timeline.set_playing(True)
        elif action == "Frame character":
            points = self.stage.points(self.result.matrices[start:end, :, :3, 3])
            frame_preview(self.app, points.reshape(-1, 3), side_offset=SINGLE_VIEW_OFFSET)

    def _render_tools_panel(self) -> None:
        brand = imgui._editor_brand()
        if not brand:
            self._contact_controls()
        joint_idx = self.joint_idx
        ui.section("Pose")
        mode = ui.choice("mode", _POSE_TOOLS, self.mode, tools=_POSE_TOOLS,
                         caption=None if brand else "Mode", stretch=True)
        if mode != self.mode:
            if self.mode == "Root":
                joint_idx = self.rotation_joint
            self._select_joint(0 if mode == "Root" else joint_idx, mode)
            return

        if mode == "Root":
            ui.property_row("Root", self.names[0])
        else:
            ui.field_label("Joint", 10)
            selected_idx = self.joints.draw("Search joints", joint_idx)
            if selected_idx != joint_idx:
                self._select_joint(selected_idx, mode)
                return

        if mode == "IK" and not joint_idx and self.edits.lock_root and not any(self.offset):
            ui.status("Root locked. Choose Root to move it or pick another joint.", "warning")
        elif not brand:
            ui.hint(_POSE_TOOLS[mode][1])

        # Pinning a target must not move the contact buttons under the pointer.
        if brand:
            self._contact_controls()
        if mode == "IK":
            ui.section("IK path", align=True)
            ui.align_end(("Find contact",))
            if ui.button("Find contact", "quiet", tooltip="Select and frame the nearest stationary interval"):
                self._select_contact_range()
                return
            self._render_ik_controls()
        else:
            ui.section("New keys")
            self.interpolation = ui.choice("keys", INTERPOLATIONS, self.interpolation, stretch=True)
            if self.channels.view == "Keys":
                ui.hint("Use Channels or Curves in the timeline to edit individual joints.")
        if self.channels.view != "Keys":
            self.tracks.draw(self)

    def _put_target(self, target):
        self.command_doc.ui("motion.put_target", **vars(target))

    def _render_ik_controls(self) -> None:
        self._draw_edit_range()
        frame_idx = self.frame
        target = self._current_target()
        in_range = self.range_start <= frame_idx <= self.range_end
        row = ui.ButtonRow(("Pin range", "Add target"))
        imgui.begin_disabled(not in_range or (target is not None and not target.pinned))
        pin_range = row.button("Pin range", symbol=ui.MotionIcon.pin, tooltip="Hold this position across the edit range")
        imgui.end_disabled()
        if pin_range:
            self._put_target(self._new_target(self._control_path()[frame_idx], True))
            return
        imgui.begin_disabled(not in_range or target is not None)
        add = row.button("Add target", "primary", symbol=ui.MotionIcon.target,
                         tooltip="Keep the joint at this position on this frame")
        imgui.end_disabled()
        if add:
            self._put_target(self._new_target(self._control_path()[frame_idx]))
            return

        imgui.begin_disabled(self.review.trajectory or self.review.original)
        _, self.show_trail = imgui.checkbox("Show path", self.show_trail)
        imgui.end_disabled()
        ui.same_line_if_fits("Multi-select", checkbox=True)
        changed, self.multi = imgui.checkbox("Multi-select", self.multi)
        if self.review.trajectory:
            ui.hint("Turn off Trajectory to pick IK path points.")
        if changed:
            self.selected_frames = frozenset()
        if self.multi:
            if imgui.button(f"Toggle frame ({len(self.selected_frames)})"):
                if not in_range:
                    raise ValueError("Select a frame in the range")
                self.selected_frames ^= {frame_idx}
            ui.same_line_if_fits("Clear")
            if imgui.button("Clear"):
                self.selected_frames = frozenset()

        if not in_range:
            ui.hint("Outside the edit range")
            ui.align_end(("Include frame",))
            if ui.button("Include frame"):
                self._set_range(min(frame_idx, self.range_start), max(frame_idx, self.range_end))
        if target:
            remove = "Delete pin" if target.pinned else "Delete target"
            contact_pin = target.pinned and self.contacts.enabled and self.joint_idx in self.contacts.rows
            action = ui.ButtonRow(("Use key range",) if contact_pin else ("Use key range", remove))
            if action.button("Use key range"):
                self._set_range(target.start, target.end - 1)
                self.offset = target.offset
                self.radius = (
                    -1 if target.falloff_frames is None else target.falloff_frames
                )
            if not contact_pin and action.button(remove, "danger"):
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
            if imgui._editor_disclosure("Bend direction", secondary=True):
                self._render_bend_controls(target)

        falloff = "Full range" if self.radius < 0 else f"Falloff  {self.radius}f"
        if imgui._editor_disclosure("Path settings", falloff, secondary=True):
            ui.field_label("Falloff")
            imgui.set_next_item_width(-1)
            _, self.radius = imgui.slider_int("##Falloff", self.radius, -1, self.last_frame)
            ui.hint("Use -1 for the full edit range.")
            ui.hint("Joint-local offset (m)")
            offset = []
            for axis, value in zip("XYZ", self.offset):
                ui.field_label(axis)
                imgui.set_next_item_width(-1)
                offset.append(imgui.slider_float(f"##offset_{axis}", value, -self.size * 0.3, self.size * 0.3)[1])
            self.offset = tuple(offset)
            if target and not target.pinned and imgui.button("Update falloff"):
                self._put_target(replace(target, falloff_frames=None if self.radius < 0 else self.radius))

    def _key_pose(self, frame):
        existing = self.tracks.by_frame.get(frame, {})
        keys = [replace(existing[key.channel, None], value=key.value) if (key.channel, None) in existing else key
                for key in pose_keys(self.result.motion, frame, self.interpolation)]
        self.tracks.check_unlocked(keys)
        self.command_doc.ui("motion.put_keys", keys=[vars(key) for key in keys])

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
        if changed:
            self.command_doc.ui("motion.set_solver", lock_root=locked)

        levels = {"Off": 0.0, "Normal": 1.0, "Strong": 4.0}
        current = next(
            (name for name, value in levels.items() if self.edits.smoothing == value),
            "",
        )
        level = ui.choice("smoothing", levels, current, caption="Smoothing")
        if level != current:
            self.command_doc.ui("motion.set_solver", smoothing=levels[level])

        if self.joint_idx and imgui._editor_disclosure("Hinge limits", secondary=True):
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

            self.axis = ui.choice("axis", "XYZ", self.axis, caption="Axis")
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

    def _sync_key_tracks(self, *, reveal_frame=None):
        if self.key_tracks.dragging:
            return
        channels = self.channels
        tree = self.tracks.tree
        if channels.view == "Curves":
            rows = channels.view_state(self), frozenset(tree.pinned)
        elif channels.view == "Channels":
            rows = tree.leaves(self.tracks.focused(self), self.tracks.counts)
        else:
            rows = self.rotation_joint
        state = channels.view, rows, frozenset(tree.locked), frozenset(tree.collapsed)
        if self._track_state != state:
            callbacks = dict(move=self._move_keys, preview=self._preview_keys,
                             remove=self._remove_keys, menu=self._key_menu)
            if channels.view == "Curves":
                channel = channels.channel(self)
                samples = channels.samples(self)[:, channels.component]
                overlays = channels.overlays(self)
                self.key_tracks.set_curve(
                    channels.track, samples, channels.keys(self),
                    unit=channels.unit, axis=channels.component,
                    view_id=channel, reveal_frame=reveal_frame,
                    min_span=channels.min_span,
                    overlays=overlays, normalized=channels.normalize,
                    tangents=channels.slopes(self), linked=channels.tangents.linked,
                    tangent=lambda *args: channels.edit_tangent(self, *args),
                    preview_tangent=lambda *args: channels.edit_tangent(self, *args, preview=True),
                    activate=lambda label: channels.activate_overlay(self, label),
                    locked=pose_track(channel) in tree.locked, **callbacks,
                )
            elif channels.view == "Channels":
                tracks = self.tracks.rows(rows)
                locked = {self.tracks.labels[key] for key in tree.locked}
                locked.update(self.tracks.summaries)
                if not tracks:
                    tracks = {"No matching channels": []}
                    locked.update(tracks)
                self.key_tracks.set_tracks(tracks, locked=locked, activate=self._activate_track, **callbacks)
            else:
                self._path_keys = {
                    marker(target): target for target in self.edits.targets if target.joint == self.rotation_joint
                }
                pose = [(frame, frame) for frame in self.tracks.by_frame]
                path = [(start, target.end - 1 if target.pinned else start)
                        for start, target in self._path_keys.items()]
                self.key_tracks.set_tracks({"Pose": pose, "Path": path}, **callbacks)
            self._track_state = state
        if channels.view != "Curves" and self._track_frames != self.selected_frames:
            self._track_frames = self.selected_frames
            label = "Path" if channels.view == "Keys" else self.tracks.labels["Target", self.rotation_joint]
            self.key_tracks.select((label, frame) for frame in self.selected_frames)

    def _activate_track(self, label):
        if label == "Path":
            self._select_joint(self.rotation_joint, "IK", keep_selection=True)
        elif label in self.tracks.summaries:
            self.tracks.tree.collapsed.discard(self.tracks.summaries[label])
        elif label in self.tracks.by_label:
            self.tracks.activate(self, self.tracks.by_label[label], keep_selection=True)

    def _track_id(self, label):
        if self.channels.view == "Curves":
            return pose_track(self.channels.channel(self))
        return self.tracks.by_label[label]

    def _picked_keys(self, selection):
        # One Pose marker represents every keyed channel at that frame.
        picked = []
        for track, frame in selection:
            if track == "Pose":
                picked.extend(self.tracks.by_frame[frame].values())
            elif track == "Path":
                picked.append(self._path_keys[frame])
            elif self.channels.view == "Curves":
                picked.append(self.channels.keys(self, track)[frame])
            else:
                picked.extend(self.tracks.keys[self._track_id(track)][frame])
        self.tracks.check_unlocked(picked)
        return picked

    def _follow_key_moves(self, edits):
        # Edits.move preserves document order. Install runs before history advances.
        before = self.edits
        if len(before.keys) != len(edits.keys) or len(before.targets) != len(edits.targets):
            return
        moved = {}
        if self.channels.view == "Curves":
            labels = {self.channels.component_id(self, label): label for label, _ in self.key_tracks.selection}
        for previous, current in ((before.keys, edits.keys), (before.targets, edits.targets)):
            if previous is current:
                continue
            for old, new in zip(previous, current):
                if old.frame == new.frame or track_of(old) != track_of(new):
                    continue
                key = track_of(old)
                if self.channels.view == "Keys":
                    if isinstance(old, Target) and old.joint != self.rotation_joint:
                        continue
                    label = "Path" if isinstance(old, Target) else "Pose"
                elif self.channels.view == "Curves":
                    label = None if isinstance(old, Target) else labels.get((old.channel, old.axis))
                    if label is None:
                        continue
                else:
                    label = self.tracks.labels[key]
                moved[label, marker(old)] = marker(new)
        if moved:
            self.key_tracks.selection = frozenset(
                (track, moved.get((track, frame), frame)) for track, frame in self.key_tracks.selection
            )

    def _validate_move(self, selection, delta, value_delta=0.0):
        keys = self._picked_keys(selection)
        if not value_delta:
            return self.edits.move(keys, delta, self.last_frame + 1)
        if any(not 0 <= key.frame + delta <= self.last_frame for key in keys):
            raise ValueError("Key outside clip")
        updated = self.channels.updates(keys, delta, value_delta)
        return self.edits.remap({(k.channel, k.axis, k.frame): new for k, new in zip(keys, updated)}, {})

    def _preview_keys(self, selection, delta, value_delta=0.0):
        if not delta and not value_delta:
            if self.key_preview is not None:
                self._set_key_preview(None)
            return
        edits = self._validate_move(selection, delta, value_delta)
        self._set_key_preview(self._prepare(edits))
        if self.channels.view == "Curves":
            return self.channels.preview(self, self.key_preview.motion)

    def _move_keys(self, selection, delta, value_delta=0.0):
        keys = self._picked_keys(selection)
        if value_delta:
            self.channels.change(self, keys, delta, value_delta)
        else:
            self.command_doc.ui(
                "motion.move_keys", keys=[key_ref(item) for item in keys], delta_frames=delta,
            )
        self._track_frames = self.selected_frames = frozenset()

    def _remove_keys(self, selection):
        self.command_doc.ui(
            "motion.remove_keys", keys=[key_ref(item) for item in self._picked_keys(selection)]
        )

    def _key_menu(self, track, frame, selection):
        kind, joint = (track, self.rotation_joint) if track in ("Pose", "Path") else self._track_id(track)
        if selection:
            if len(selection) > 1:
                label = "Delete selected keys"
            elif kind == "Pose":
                label = "Delete pose keys"
            elif kind in ("Rotation", "Root"):
                label = "Delete channel key"
            else:
                (_, start), = selection
                contact = self._path_keys[start].pinned if kind == "Path" else kind == "Contact"
                label = "Delete pin" if contact else "Delete target"
            if ui.menu_item(label):
                self._remove_keys(selection)
        elif kind == "Pose":
            if ui.menu_item("Key pose"):
                self._key_pose(frame)
        elif kind in ("Rotation", "Root"):
            if self.channels.key_axis is not None and ui.menu_item("Insert Key"):
                self.channels.insert(self, frame)
            if ui.menu_item("Set Key" if self.channels.key_axis is not None else "Key channel"):
                self._activate_track(track)
                self.channels.put(self, frame)
        else:
            in_range = self.range_start <= frame <= self.range_end
            pin = kind == "Contact"
            if ui.menu_item("Pin range" if pin else "Add target", in_range):
                self._activate_track(track)
                self._put_target(self._new_target(self._control_path()[frame], pinned=pin))
            if not in_range and ui.menu_item("Include frame in edit range"):
                self._set_range(min(frame, self.range_start), max(frame, self.range_end))
        frames = self.key_tracks.frames_on(track)
        if ui.menu_item("Select all on track", bool(frames)):
            self.key_tracks.select((track, start) for start in frames)

    def select_contact(self, joint):
        span = self.contacts.interval(joint, self.frame)
        if span:
            self._set_range(span[0], span[1] - 1)
            self.offset = (0.0, 0.0, 0.0)
            self._select_joint(joint, "IK")

    def _render_timeline(self) -> None:
        # The first dock frame may not have a usable width yet. Once sized,
        # the sequencer keeps the user's divider position.
        if self._size_legend and imgui._editor_brand():
            width = imgui._motion_legend_width()
            if width:
                self.timeline.legend_width = width
                self._size_legend = False
        self._sync_key_tracks()
        self.contacts.sync_timeline(visible=not self.review.original)
        self.key_tracks.set_edit_range(self.range_start, self.range_end)
        previous = self.frame
        _, track, pressed = self.timeline._render_timeline(embedded=True)
        joint = self.contacts.clicked_joint()
        if joint is not None:
            self.select_contact(joint)
            return
        self.key_tracks.handle(track, pressed, previous)
        if pressed and (track, self.frame) in self.key_tracks.selection:
            self._activate_track(track)

    def draw_viewport_actions(self, *, header: bool) -> bool:
        if not imgui._begin_motion_preview_actions(self.app, header=header):
            return False
        try:
            self._preview_actions(viewport=True)
        finally:
            imgui.end_child()
        return True

    def _preview_actions(self, *, viewport=False) -> None:
        labels = ("Apply##viewport", "Cancel##viewport") if viewport else ("Apply", "Cancel")
        row = ui.ButtonRow(labels)
        if row.button(labels[0], "primary", tooltip="Apply preview (Enter)"):
            self._apply_preview()
        if row.button(labels[1], tooltip="Cancel preview (Backspace)"):
            self.command_doc.cancel_preview()

    def _draw_preview(self):
        brand = imgui._editor_brand()
        if brand:
            ui.section("Pose preview")
            ui.property_row("Joint", self.names[self.joint_idx])
            ui.property_row("Frame", f"{self.frame}   ·   {self.mode}")
        else:
            ui.summary(
                self.names[self.joint_idx], f"{self.mode}   /   Frame {self.frame}",
                badge="Preview", tone="preview",
            )
        if self.mode == "FK":
            original = self.result.motion.local_rotation(self.frame, self.joint_idx)
            ui.rotation("Change (local axes, degrees)", self._preview_rotation, relative_to=original)
        else:
            delta = self.last_handle_matrix[:3, 3] - self.drag_start_matrix[:3, 3]
            ui.vector3("Change (Y up, m)", delta, read_only=True)
            if self.selected_frames:
                ui.property_row("Selected", f"{len(self.selected_frames)} frames")
            if self.preview_error is not None and self.mode == "IK":
                ui.property_row("IK error", f"{self.preview_error * 1000:.1f} mm")
        if self.status:
            ui.status(self.status, self.status_tone)
        self._preview_actions()
        if not brand:
            ui.hint("Apply to update the motion or cancel to keep the original pose.")

    def _draw_edit_range(self):
        # Size the inputs for the whole clip so scrubbing never moves the end field.
        digits = max(4, len(str(self.last_frame)))
        field_width = imgui.calc_text_size("0" * digits)[0] + imgui.calc_text_size("M")[0] * 1.5
        if imgui._editor_brand():
            ui.hint("Range", align=True)
            ui.same_line_if_fits("to", field_width * 2)
        else:
            ui.field_label("Edit range", 11)
        imgui.set_next_item_width(field_width)
        first = imgui._input_int("##Edit start", self.range_start)
        ui.same_line_if_fits("to", field_width)
        imgui.text_disabled("to")
        imgui.same_line()
        imgui.set_next_item_width(field_width)
        end = imgui._input_int("##Edit end", self.range_end)
        first = min(max(first, 0), self.range_end)
        self._set_range(first, min(max(end, first), self.last_frame))
        ui.align_end(("Full clip",))
        if ui.button("Full clip", "quiet", tooltip="Set the edit range to every frame"):
            self._set_range(0, self.last_frame)

    def _render_keyframes_panel(self) -> None:
        if self.pending is not None:
            if not self.app._panel_layout.is_panel_open("Motion Tools"):
                self._preview_actions()
                ui.same_line_if_fits("Playback paused")
            ui.status("Playback paused during pose preview.", "preview")
            imgui.begin_disabled()
            try:
                self._render_timeline()
            finally:
                imgui.end_disabled()
            return

        graph = self.key_tracks.graph
        width = imgui.content_region_avail()[0] / imgui.calc_text_size("M")[1]
        if not graph.maximized:
            self.channels.select_view(self)
        # Keep room for the plot. The curve value and axes get priority over history.
        brand = imgui._editor_brand()
        curves = self.channels.view == "Curves"
        narrow = brand and width < (78 if curves else 60)
        overflow = narrow or (brand and curves and width < 104 and not graph.maximized)
        if not narrow:
            if not graph.maximized:
                ui.toolbar_divider()
            self.channels.toolbar(self, inline=not graph.maximized, compact=overflow)
            if brand and self.channels.view == "Keys" and width >= 78:
                ui.toolbar_divider()
                imgui.begin_disabled(self.command_doc.preview or self.timeline.player.playing)
                if self.key_tracks.selection or self.key_tracks.tools.clipboard:
                    self.key_tracks.quick_actions(compact=width < 96)
                else:
                    self.key_tracks.snap_toggle()
                imgui.end_disabled()

        maximize = curves and not graph.maximized
        if overflow:
            if not graph.maximized:
                ui.align_end(("Key tools...", "Maximize") if maximize else ("Key tools...",))
            clicked = ui.button("Key tools...", tooltip="Key actions, history and curve settings")
            if imgui._begin_key_menu(clicked, "Key actions", anchored=True):
                try:
                    if narrow:
                        self.channels.toolbar(self, inline=False)
                    self._key_history(inline=False)
                finally:
                    imgui._end_key_menu()
        else:
            self._key_history(inline=True)
        if maximize:
            ui.same_line_if_fits("Maximize")
            graph.button()

        if graph.maximized:
            if not graph.inspector and self.status:
                ui.status(self.status, self.status_tone, single_line=True)
        elif not self.app._panel_layout.is_panel_open("Motion Tools"):
            self._status_line()
        self._render_timeline()

    def _key_history(self, *, inline):
        graph = self.key_tracks.graph
        if self.key_tracks.selection and not (graph.maximized and graph.inspector):
            detail = f"{len(self.key_tracks.selection)} selected"
            if inline:
                ui.same_line_if_fits(detail)
            ui.hint(detail, align=True)

        if inline:
            right = (ui.icons["previous"], ui.icons["next"], ui.icons["undo"], ui.icons["redo"],
                     self.key_tracks.edit_label())
            if self.channels.view == "Curves" and not graph.maximized:
                right += ("Maximize",)
            ui.align_end(right)
        imgui.begin_disabled(not self.key_tracks.has_keys or self.command_doc.preview)
        for label, icon, forward in (("Prev key", "previous", False), ("Next key", "next", True)):
            if forward:
                ui.same_line_if_fits(ui.icons[icon])
            if ui.icon_button(label, icon):
                self.key_tracks.jump(forward=forward)
        imgui.end_disabled()
        for label, stack in (("Undo", self.document.history.past), ("Redo", self.document.history.future)):
            ui.same_line_if_fits(ui.icons[label.lower()])
            imgui.begin_disabled(not stack or self.command_doc.preview)
            clicked = ui.icon_button(label, label.lower(), tooltip=f"{label} {stack[-1].label}" if stack else None)
            imgui.end_disabled()
            if clicked:
                self.command_doc.ui("history." + label.lower())
                self.selected_frames = frozenset()
        self.key_tracks.edit_button(inline=True)

    def draw(self, panel: str) -> None:
        try:
            if panel == "Motion Tools" and self.surface is not None:
                mode = motion_display(self.display, caption=None if imgui._editor_brand() else "Display")
                if mode != self.display:
                    self.display = mode
                    set_motion_display(self.surface, self.skeleton, mode)
                    if self._preview_rotation is None:
                        self._display_pose()
            if panel == "Timeline":
                graph = self.key_tracks.graph
                if self.channels.view != "Curves":
                    graph.maximized = False
                graph.draw(self._render_keyframes_panel, channels=self._graph_channels,
                           inspector=self._curve_inspector)
            elif self.pending is not None:
                if panel == "Motion Tools":
                    self._draw_preview()
                else:
                    ui.hint("Apply or cancel the pose preview to adjust IK.")
            elif panel == "Solver":
                self._render_solver_panel()
            elif not self.key_tracks.graph.maximized:
                self._render_tools_panel()
            if panel == "Motion Tools" and self.imported and self.pending is None:
                ui.section("Source units")
                scale = self.units.draw(self.imported.scale, compact=True)
                if scale is not None:
                    self.app.files.request("reimport", replace(self.imported, scale=scale))
        except ValueError as error:
            self.status = str(error)
            self.status_tone = "danger"

    def _export_menu(self, enabled):
        if imgui._menu_item("Export BVH...", enabled):
            self._export_bvh()
        self.mirror.draw(self.command_doc, menu=True, enabled=enabled)

    def draw_save_actions(self, *, menu=False, enabled=True):
        if menu:
            self._export_menu(enabled)
            return

        brand = imgui._editor_brand()
        label = "Export..." if brand else "Export BVH"
        imgui.begin_disabled(not enabled)
        row = ui.ButtonRow(("Save project", label))
        if row.button("Save project", "primary" if self.app.project.dirty else "neutral",
                      tooltip=f"Save project ({ui.SAVE_SHORTCUT}) or Save As ({ui.SAVE_AS_SHORTCUT})"):
            self.app.files.request("save")
        export = row.button(label, tooltip="Export the edited motion as BVH")
        imgui.end_disabled()
        if not brand:
            if export:
                self._export_bvh()
            self.mirror.draw(self.command_doc, enabled=enabled)
            return

        if imgui._begin_key_menu(export, "Motion export", anchored=True):
            try:
                self._export_menu(enabled)
                ui.hint("Export Both saves the original and mirrored BVHs.")
            finally:
                imgui._end_key_menu()
        if self.mirror.error:
            ui.status(self.mirror.error, "warning", single_line=True)
        elif self.mirror.status:
            ui.status(self.mirror.status, self.mirror.tone, single_line=True)

    def _export_bvh(self):
        try:
            self.result.check_export()
        except ValueError as error:
            self.status, self.status_tone = str(error), "danger"
            return
        RetargetFileDialogs.open_save("bvh", "Export BVH", "Motion{.bvh}", self._bvh_path)
        self._exporting_bvh = True

    def process_save_dialog(self) -> None:
        if self.app.hide_ui or self.app._physics_preview_active:
            return
        self.mirror.process_dialog(self.command_doc)
        if not self._exporting_bvh:
            return
        finished, filename = imgui.display_file_dialog("bvh")
        if not finished:
            return
        self._exporting_bvh = False
        if not filename:
            return

        path = Path(filename).with_suffix(".bvh")
        try:
            self._bvh_path = str(path)
            self.result.check_export()
            save_motion_bvh(path, self.result.motion)
            self.command_doc.session.record(self.command_doc, "file.export", "exported")
            self.status = f"Saved {path}"
            self.status_tone = "success"
        except (OSError, ValueError) as error:
            self.command_doc.session.record(
                self.command_doc, "file.export", "failed", reason=str(error)
            )
            self.status = f"Save failed. {error} Choose Export BVH to retry."
            self.status_tone = "danger"
