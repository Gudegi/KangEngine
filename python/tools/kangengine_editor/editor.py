"""Edit scenes, motions and retarget configurations in one application.

Open a .kproj to resume editing, a .kscene to start from a snapshot, or a USD
file to edit a linked scene. Save Project keeps the USD source unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Callable, Literal
import weakref

import kangengine as ke
from kangengine import imgui
from kangengine.app.playback_controller import _motion_frame
from kangengine.utils._example_args import render_example_parser

from .animation.motion_viewer import Clip, MotionTools, MotionViewer, PreviewVisual, add_motion_arguments
from . import ui
from .commands import Commands
from .loading import Loading
from .project import PreparedProject, Project
from .project_files import ProjectFiles
from .scene import shapes
from .scene.commands import SceneEdits
from .scene.scene_editor import SceneEditor, parse_scene_args, run_editor
from .scene.viewport import ViewportStage
from .tool import EditorTool
from .workspaces import BUILTINS, Registry, WorkspaceError, animation, retarget, simulation


@dataclass(frozen=True)
class _Timeline:
    """Snapshot the track identity so exports can detect replacement on the same panel."""

    panel: ke.MotionSequencerPanel
    motion_id: int


def _call_tool(tool, event, *args):
    if not isinstance(tool, EditorTool):
        return getattr(tool, event)(*args)

    # A paused document can still be closed and must release its overlays and workers.
    if tool._callback_error and event not in ("has_unsaved_edits", "clear_debug", "close"):
        return
    try:
        return getattr(tool, event)(*args)
    except (Exception, SystemExit) as error:
        tool._callback_error = f"{event}: {str(error) or type(error).__name__}"
        print(f"Add-on tool {type(tool).__name__} failed in {tool._callback_error}", file=sys.stderr)
        # Require explicit discard when the tool cannot report unsaved changes.
        return event == "has_unsaved_edits"


def _unsaved_documents(editor):
    """Include independent tool edits even when their workspace is inactive."""
    edits = [
        name
        for name, tool in editor.tools.items()
        if name != "Edit" and _call_tool(tool, "has_unsaved_edits")
    ]
    scene = getattr(editor, "scene_edits", None)
    if scene:
        scene.collect()
        project = editor.project
        if project.motion_dirty:
            edits.insert(0, "Edit")
        if scene.doc.history.dirty or project.source != project.saved_source:
            edits.insert(0, "Scene")
    return edits


class Editor(MotionTools, SceneEditor):
    GRID_PATH = "editor/grid"

    @property
    def preview_units_per_meter(self):
        return self.viewport_stage.units_per_meter

    def __init__(self, args):
        super().__init__(backend=args.backend, default_light=False)
        self.args = args
        self.viewport_stage = ViewportStage(studio=args.studio)
        self.tools = {}
        self.active = "Viewer"
        self._suspended = {}
        self._motion_views = {}
        self._welcome = False
        self._review_target = ""
        self._opening_motion = None
        self.output = None
        self.registry = None
        self.commands = Commands(self._check_document_change)
        self.loading = Loading(self.commands)
        self.project = Project()
        self.files = ProjectFiles(self)
        self._shape_dialog = None
        self._pending_project = None
        self._installing_project = False
        self.scene_edits = None
        self._history_error = ""
        self._suppress_drag = False

        # Register editor navigation before initialize() loads the camera preferences.
        owner = weakref.ref(self)
        self._set_editor_action(
            lambda action, path: owner()._editor_action(action, path),
            lambda path, parent: owner()._editor_reparent(path, parent),
        )

    def execute(self, document_id, command, args=None, *, expected_revision=None):
        return self.commands.execute(document_id, command, args, expected_revision=expected_revision)

    def unsaved_documents(self):
        return _unsaved_documents(self)

    def open_project(self, path):
        """Queue a project or scene open and return its job ID. Refuse unsaved work."""
        return self.files.open(Path(path))

    def save_project(self, path=None, *, _request_id=None):
        """Capture the current project and return the publication job ID."""
        return self.files.save(path, request_id=_request_id)

    def _editor_request(self, session, command, arguments):
        if command == "editor_execute":
            return self.commands.remote(session, arguments["request"], frame_id=int(self.frame_index))
        response = self.files.remote.query(command, arguments)
        if command == "editor_documents" and self.loading.job:
            response["loading"] = self.loading.job.copy()
        return response

    def _focused_document(self):
        if self.scene_edits.timeline.active or (
            self.registry is not None and self._panel_layout.workspace in ("Layout", "Simulation")
        ):
            return self.commands.documents["Scene"]
        return self.commands.documents.get(self.active, self.commands.documents["Scene"])

    def _editor_reparent(self, path, parent):
        try:
            self.scene_edits.reparent(path, parent)
        except (ValueError, RuntimeError) as error:
            return str(error)
        return ""

    def _editor_action(self, action, path):
        if action == "add_menu":
            self._shape_dialog = shapes.add_menu(self)
            return True
        if action in ("can_add", "created", "delete", "colliders"):
            if action == "colliders" and not ui.button("Edit colliders..."):
                return True
            try:
                if action != "created":
                    self.files.check_idle()
                if action == "colliders":
                    self._shape_dialog = shapes.EditColliders(self, path)
                elif action != "can_add":
                    self.scene_edits.change_tree(path, created=action == "created")
                self._history_error = ""
                return True
            except (ValueError, RuntimeError) as error:
                self._history_error = str(error)
                return False
        if action == "project_step":
            self.files.step()
            return True
        if action == "exit":
            self.files.request("exit")
            return True
        if action == "view":
            self.viewport_stage.draw(self)
            return True
        if action == "frame_selection":
            self.viewport_stage.frame(self, selection=True)
            return True
        scene = self.scene_edits
        if action == "preview":
            if self._suppress_drag or self.is_video_recording():
                return False
            if self.active == "Angle":
                self.tools["Angle"].editing.pending = True
            elif self.active == "Edit":
                self.tools["Edit"].gizmo_changed = True
            return True
        if action in ("transform", "state", "tint", "lens", "light", "velocity"):
            try:
                return scene.begin(action, path)
            except (ValueError, RuntimeError) as error:
                self._history_error = str(error)
                return False
        if action == "removed":
            scene.removed(path)
            return True
        if action == "saving":
            return not scene.doc.preview
        if action == "saved":
            # A standalone scene write cannot establish a project save point.
            return True
        doc = self._focused_document()
        if action == "cancel":
            if scene.timeline.active and scene.timeline.tracks.dragging:
                scene.timeline.tracks.cancel()
                return True
            if self.files.cancel():
                return True
            if self._pending_project is not None:
                self._pending_project = None
                return True
            if self.loading.cancel():
                return True
            active = self.commands.documents.get(self.active)
            if scene.doc.cancel_preview() or (active and active.cancel_preview()):
                self._suppress_drag = True
                return True
            tool = self._input_tool()
            if isinstance(tool, EditorTool) and tool.key_tracks.dragging:
                tool.key_tracks.cancel()
                return True
            if tool and tool.key_tracks.graph.maximized:
                if not tool.key_tracks.was_dragging:
                    tool.key_tracks.graph.maximized = False
                return True
            return False
        if action == "title":
            name = self.project.path.name if self.project.path else "Untitled"
            imgui._project_title(name, str(self.project.path or name), self.project.dirty)
            return True
        if action in imgui._project_file_items:
            if self._document_busy() or self.files.job or self.loading.job:
                return False
            self.files.request(action)
            return True
        # Keep shortcuts on the current tool, but let users undo Scene changes
        # such as New from View without leaving the Rendering workspace.
        documents = [doc]
        if action == "menu" and doc is not scene.doc:
            documents.append(scene.doc)
        for target in documents:
            h = target.history
            if target is not doc:
                if not h.past and not h.future:
                    continue
                imgui.separator()
                imgui.text_disabled("Scene")
            for key, stack in (("undo", h.past), ("redo", h.future)):
                enabled = bool(stack) and not self._document_busy() and not target.preview
                if action == "menu":
                    label = key.title()
                    if stack:
                        label += f" {stack[-1].label} ({stack[-1].origin})"
                    if not imgui._menu_item(label + "##" + target.name, enabled):
                        continue
                elif action != key or not enabled:
                    continue
                result = self.commands.execute(target.id, "history." + key, origin="ui")
                self._history_error = result.get("reason", "")
                return True
        if action == "menu":
            if self._document_busy() or doc.preview:
                imgui.text("Finish the current edit, simulation or recording first.")
            if self._history_error:
                imgui.text_wrapped(self._history_error)
        return True

    def setup(self) -> None:
        super().setup()
        if self.scene_edits is None:
            self.scene_edits = SceneEdits(self)
            self.project.scene = self.scene_edits.history
            self.viewport_stage.install(self)
        if not self.hide_ui:
            owner = weakref.ref(self)
            self._setup_workspaces()
            self._set_editor_controls(
                lambda: animation.draw_file_menu(owner()),
                lambda prim: owner()._draw_inspector(prim),
                lambda hit: owner()._hover_label(hit),
                lambda: owner()._tool_owns_input(),
                lambda: owner()._draw_viewport("draw_viewport_header"),
                lambda: owner()._draw_viewport("draw_viewport_overlay"),
            )
            if not self.args.studio:
                self._set_editor_background()
                if self.args.path is None and self.args.edit is None:
                    self._show_grid()
        if self.args.path is not None:
            if self._interactive_start:
                self.files.open(self.args.path, startup=True)
                return
            self._install_project(self._prepare_project(self.args.path))
            if self.project.path is None and not self.hide_ui:
                self._remember_editor_file(str(self.args.path.resolve()))
        elif self.args.edit is not None:
            path = f"{self._motion_preview_root()}/Ground"
            if self.hide_ui:
                self.scene.add_ground(path=path)
            else:
                # Keep contact shadows on the preview floor just below the guide lines.
                ground = self.scene.add_ground(path=path, scale=100.0, material=self.create_standard_materials().common)
                ground.set_casts_shadow(False)
                ground.set_base_color((0.010, 0.0115, 0.014, 1.0))
                ground.prim.set_local_translation((0, -0.002, 0))
                self._show_grid()
        self._start_project_tools()

    def _start_project_tools(self):
        # A startup scene must be installed before attaching its previews.
        if self.args.edit is not None:
            interactive = self._interactive_start and Path(self.args.edit).suffix.lower() in (
                ".bvh", ".fbx", ".npz"
            )
            open_clip = self.open_motion_async if interactive else self.open_motion
            open_clip(
                self.args.edit,
                scale=self.args.scale,
                still_frames=self.args.still_frames,
            )
        elif self.args.retarget:
            mode = "Angle" if self.args.retarget == "angle" else "IK"
            self.open_retarget(mode, background=self._interactive_start, **self.args.retarget_options)
        else:
            self._start_motion_tools()

    def _light_studio(self, center, size):
        stage = self.viewport_stage
        stage.center, stage.size = center, size
        if stage.mode == "Studio":
            stage.set_lighting(self, stage.mode)

    def _show_grid(self):
        import numpy as np

        # One persistent batch in meters. Fade the subdivisions before the
        # meter lines so distant cells don't shimmer during camera motion.
        radius, step = 12, 0.5
        ticks = np.arange(-radius, radius + 0.25, 0.25, dtype=np.float32)
        along = np.arange(-radius, radius, step, dtype=np.float32)
        x, y = np.meshgrid(ticks, along)
        distance_sq = x**2 + (y + step * 0.5)**2
        major = x % 1 == 0
        fade = np.maximum(0, 1 - distance_sq / np.where(major, radius**2, 4**2)) ** 3
        alpha = fade * np.where(x == 0, 0.33, np.where(major, 0.24, 0.12))
        visible = alpha >= 2 / 255
        x, y = x[visible], y[visible]
        starts = np.column_stack((x, y, np.zeros_like(x)))
        ends = starts.copy()
        ends[:, 1] += step
        colors = np.full((2, x.size, 4), (0.125, 0.152, 0.175, 1.0), np.float32)
        y_up = self.up_axis == ke.UpAxis.Y
        colors[0, x == 0, :3] = (0.12, 0.20, 0.37) if y_up else (0.115, 0.287, 0.202)
        colors[1, x == 0, :3] = (0.335, 0.145, 0.138)
        colors[..., 3] = alpha[visible]

        def on_floor(points):
            lines = np.vstack((points, points[:, [1, 0, 2]])) * self.preview_units_per_meter
            return lines[:, [0, 2, 1]] if y_up else lines

        self.log_debug_lines(self.GRID_PATH, on_floor(starts), on_floor(ends), colors.reshape(-1, 4))

    def _setup_workspaces(self) -> None:
        from .rendering.render_output import RenderOutput

        self.output = RenderOutput(self, self._video_capture)
        self.registry = Registry()
        self.registry.install(self, BUILTINS, self.args.enable_addon, self.args.workspace)

    def _scene_open_warning(self) -> str:
        edits = [
            "scene" if name == "Scene" else name for name in _unsaved_documents(self)
        ]
        return f"Discard unsaved {', '.join(edits)} edits?" if edits else ""

    def _check_project_open(self, discard, *, installing=False):
        """Recheck gestures and individual discard decisions at each boundary."""
        self.files.check_idle(installing=installing)
        documents = self.commands.documents.values()

        unsaved = frozenset(_unsaved_documents(self))
        unresolved = unsaved - discard
        if unresolved:
            raise RuntimeError("Unsaved edits in " + ", ".join(sorted(unresolved)))
        revisions = {doc.id: doc.history.revision for doc in documents}
        revisions[self.project.id] = self.project.revision
        return revisions, unsaved

    def _prepare_project(self, path, *, discard=()) -> PreparedProject:
        """Stage an Open after the caller has resolved each unsaved document by name."""
        self._pending_project = None
        revisions, unsaved = self._check_project_open(frozenset(discard))
        self._pending_project = PreparedProject.read(
            self, Path(path), revisions, unsaved
        )
        return self._pending_project

    def _install_project(self, candidate: PreparedProject) -> None:
        """Commit only the latest request, between frames on the App thread."""
        if candidate is not self._pending_project:
            raise RuntimeError("Project open request superseded.")
        self._pending_project = None
        revisions, _ = self._check_project_open(candidate.discard, installing=True)
        if revisions != candidate.revisions:
            raise RuntimeError("Documents changed while opening the project.")

        # Native installation calls _on_scene_replaced synchronously on success.
        self._installing_project = True
        try:
            self._install_scene(candidate.scene)
        finally:
            self._installing_project = False

        self.project = candidate.project
        self.project.scene = self.scene_edits.history
        if candidate.edit is not None:
            self.tools["Edit"] = candidate.edit
            self.commands.attach(candidate.edit.command_doc)
        if not self.hide_ui and self.project.path is not None:
            self._remember_editor_file(str(self.project.path))
        self._notify_scene_replaced()

    def _on_scene_replaced(self, up_axis) -> None:
        # Clear the viewport overlay without removing prims in the new document.
        self._pending_project = None
        self._shape_dialog = None
        self._welcome = False
        self.clear_debug_lines(self.GRID_PATH)
        if self.output is not None:
            self.output.reset(self, scene_replaced=True)
        if self.active in self.tools:
            _call_tool(self.tools[self.active], "clear_debug")
        super()._on_scene_replaced(up_axis)
        if self.output is not None:
            self._unlock_output_camera()
        self._clear_tools()
        if self.scene_edits:
            self.scene_edits.gesture = None
        self.scene_edits = SceneEdits(self)
        self.viewport_stage.install(self)
        self.scene_edits.timeline.attach()

        # A project must attach its clip and add-on data before observers run.
        if not self._installing_project:
            self.project = Project(scene=self.scene_edits.history)
            self._notify_scene_replaced()

    def _notify_scene_replaced(self):
        if self.registry is not None:
            self.registry.notify(self, "on_scene_replaced")

    def _can_frame_selection(self):
        if self.has_selection() or self.active == "Edit":
            return True
        if self.active in ("Angle", "IK"):
            return self.tools[self.active].has_joint_selection()
        return False

    def _selection_bounds(self):
        if self._tool_owns_input() or self.loading.job or self.files.job:
            return None
        pick = self.get_selection()
        prim = pick.prim
        # An active joint can come from the mapping list or a hidden control
        # during clean playback. A selected scene object still takes priority.
        if self.active in ("Edit", "Angle", "IK"):
            tool = self.tools[self.active]
            if prim is None or prim.get_path().startswith(tool.stage.path + "/"):
                if self.active != "Edit" and tool.review:
                    return tool.review.selection_bounds(prim)
                return tool.selection_bounds()
        if self.active == "Viewer" and self.sequencer is not None:
            bounds = self._viewer_selection_bounds(pick)
            if bounds is not None:
                return bounds
        if prim is None or not prim.is_active_in_hierarchy() or not prim.is_visible_in_hierarchy():
            return None
        bounds = self._scene_bounds(selection=True)
        if bounds is not None:
            return bounds
        # A light, camera or empty group only has a pivot.
        if prim.get_type() in (ke.scene.PrimType.LIGHT, ke.scene.PrimType.CAMERA, ke.scene.PrimType.XFORM):
            center = prim.get_world_translation()
            return center, center
        return None

    def _input_tool(self):
        tool = self.tools.get(self.active)
        if not self._physics_preview_active and (
            self.active == "Edit" or isinstance(tool, EditorTool)
        ):
            return tool
        return None

    def _draw_viewport(self, event):
        if self._physics_preview_active:
            return
        if self._panel_layout.workspace == "Animation" and self.active in ("Viewer", "Edit"):
            if event == "draw_viewport_overlay":
                animation.draw_overlay(self)
            elif self.active == "Edit":
                self.tools["Edit"].draw_review()
            return
        tool = self.tools.get(self.active)
        if isinstance(tool, EditorTool) or (
            self.active in ("Angle", "IK") and self._panel_layout.workspace == "Retarget"
        ):
            _call_tool(tool, event)

    def _hover_label(self, hit):
        if self.active in ("Angle", "IK") and not self._physics_preview_active:
            return self.tools[self.active].hover_label(hit)
        tool = self._input_tool()
        if tool is None:
            return ""
        return _call_tool(tool, "hover_label", hit) or ""

    def _tool_owns_input(self):
        tool = self._input_tool()
        if isinstance(tool, EditorTool) and tool.key_tracks.dragging:
            return True
        return tool is not None and bool(_call_tool(tool, "owns_input"))

    def _draw_inspector(self, prim):
        if prim is None:
            if self._review_target and self._panel_layout.workspace == "Retarget":
                if self.active == "IK":
                    imgui._motion_header("Inspect a link", "Select a robot link in the viewport or Scene Graph.",
                                         "", model=True)
                else:
                    ui.header("Inspect a motion", "Select a preview object in Scene Graph.",
                              "", ui.MotionIcon.motion)
                return True
            if self._panel_layout.workspace in ("Layout", "Simulation", "Rendering") and imgui._editor_brand():
                shapes.draw_creation_tools(self)
                return True
            if (self.active == "Viewer" and self._panel_layout.workspace == "Animation"
                    and not self._physics_preview_active):
                animation.draw_motion_inspector(self)
                return True
            return False
        tool = self.tools.get(self.active)
        if isinstance(tool, EditorTool):
            _call_tool(tool, "draw_inspector", prim)
            return False
        return animation.draw_inspector(self, prim)

    def _clear_tools(self):
        self.playback_controller.detach_targets()
        for name, tool in self.tools.items():
            if name in ("Angle", "IK") and tool.editing:
                tool.editing.pending = False
                if name == "IK" and tool._pending_solve:
                    tool._clear_solution()
            if isinstance(tool, EditorTool):
                tool._detach_commands()
                _call_tool(tool, "close")
            self.commands.close(name)
        self.tools.clear()
        self._suspended.clear()
        self._motion_views.clear()
        self.active = "Viewer"

    def cleanup(self):
        self.files.close()
        self._pending_project = None
        self.loading.cancel()
        self._set_editor_action(None)
        if "IK" in self.tools:
            self.tools["IK"]._release_loaded_assets()
        self._clear_tools()
        if self.scene_edits:
            self.commands.close("Scene")
        if self.registry is not None:
            self.registry.notify(self, "on_close")
            self.registry = None
        if self.output is not None:
            self.output.reset(self)
        super().cleanup()

    def _sync_tracks(self, clips):
        # Viewer clips and scene keys have different clocks and frame grids.
        self.scene_edits.timeline.suspend()
        super()._sync_tracks(clips)
        self.scene_edits.timeline.attach()

    def _show(self, name, visible):
        if name == "Viewer":
            if self.sequencer is not None and self.clips:
                subjects = self.scene.get_prim_at_path(
                    f"{self._motion_preview_root()}/Subjects"
                )
                subjects.set_visible(visible)
        elif name in self.tools:
            tool = self.tools[name]
            if name == "Edit" and tool.stage is None:
                return
            if isinstance(tool, EditorTool):
                tool.key_tracks.cancel()
                root = self.scene.get_prim_at_path(tool.path)
                if root is not None:
                    root.set_visible(visible)
            else:
                tool.stage.root.set_visible(visible)
            if not visible:
                _call_tool(tool, "clear_debug")

    def _document_busy(self):
        return self._physics_preview_active or self.is_video_recording() or (
            self.output is not None and self.output.animation
        )

    def _check_document_change(self):
        if self._document_busy():
            raise RuntimeError("Stop physics and recording before changing documents.")

    def preview_motion(
        self, source: str | Path, motion: ke.animation.SkeletonMotion,
        create_visual: Callable[[str], PreviewVisual], *,
        slot: Literal["articulation", "skeletal"] = "articulation",
    ) -> PreviewVisual:
        """Attach a motion in stage coordinates. The visual is the ownership token."""
        self._check_document_change()
        self._ensure_motion_tools()
        if self.active != "Viewer" or slot not in ("skeletal", "articulation"):
            raise RuntimeError("Select Motion Viewer and specify a skeletal or articulation preview.")

        def load(path):
            visual = create_visual(path)
            return Clip(Path(source), motion, visual, coordinates=self.stage_coordinates), ""

        return self._install_clip(slot, load)

    def _preview_id(self, visual):
        if self.sequencer is not None:
            for clip_id, clip in self.clips.items():
                if clip.visual is visual:
                    return clip_id
        return None

    def has_preview(self, visual: PreviewVisual) -> bool:
        return self._preview_id(visual) is not None

    def preview_frame(self, visual: PreviewVisual) -> int | None:
        clip_id = self._preview_id(visual)
        if self.active != "Viewer" or clip_id is None or not self.clips[clip_id].is_shown():
            return None
        motion = self.clips[clip_id].motion
        return self.sequencer._source_frame(motion.num_frames(), motion.fps())

    def release_preview(self, visual: PreviewVisual) -> None:
        """Remove only the clip that owns this visual."""
        clip_id = self._preview_id(visual)
        if clip_id is None:
            return
        self._check_document_change()
        if self.active != "Viewer":
            raise RuntimeError("Select Motion Viewer before releasing a preview.")
        self._remove(clip_id)
        self._arrange()

    def open_tool(self, name: str, *args, **kwargs) -> EditorTool:
        """Create a document once. Further calls resume its playback targets."""
        self._check_document_change()
        _, factory = self.registry.tools[name]
        if name in self.tools:
            if args or kwargs:
                raise RuntimeError(f"Close the current {name} document first.")
            self.activate(name)
            return self.tools[name]

        previous = self.active
        path = f"{self._motion_preview_root()}/Tool_{list(self.registry.tools).index(name)}"
        tool = factory(self, path, *args, **kwargs)
        if not isinstance(tool, EditorTool):
            raise TypeError("Expected an EditorTool")
        self.activate(name)
        self.tools[name] = tool
        try:
            tool.setup()
            self.playback_controller.add_target(tool.sequencer, initial_playing=False)
        except BaseException:
            self._release_tool(name, previous)
            raise
        return tool

    def close_tool(self, name: str, *, discard: bool = False) -> None:
        self._check_document_change()
        if name not in self.registry.tools:
            raise KeyError(name)
        if not discard and _call_tool(self.tools[name], "has_unsaved_edits"):
            raise RuntimeError("Save or explicitly discard unsaved edits first.")
        self._release_tool(name, "Viewer")

    def _release_tool(self, name, resume):
        if self.active == name:
            self.activate(resume)
        self._suspended.pop(name, None)
        tool = self.tools.pop(name)
        tool._detach_commands()
        try:
            _call_tool(tool, "close")
        finally:
            if self.scene.get_prim_at_path(tool.path) is not None:
                self.remove_prim(tool.path)

    def activate(self, name):
        if self.active == name:
            return
        if self._physics_preview_active:
            raise RuntimeError("Stop scene physics before switching tools.")

        previous = self.active
        self.loading.cancel()
        if self.output is not None:
            self.output.cancel_animation(self)

        # A viewer comparison and an edit can have completely different framing.
        if self.active in ("Viewer", "Edit") and not self.has_active_scene_camera():
            camera = self.get_camera()
            self._motion_views[self.active] = (camera.get_camera_pos(), camera.get_target_pos())
        controller = self.playback_controller
        self.scene_edits.timeline.suspend()
        if controller.has_targets:
            controller.set_playing(False)
            self._suspended[self.active] = controller.detach_targets()
        if self.active in self.commands.documents:
            self.commands.documents[self.active].cancel_preview()
        self._show(self.active, False)

        self.clear_selection()
        self.set_interaction_mode(ke.InteractionMode.INSPECT)
        self.active = name
        if name == "Edit" and self.output is not None:
            self._panel_layout.set_panel_open("Timeline", True)
        self._show(name, True)
        view = self._motion_views.pop(name, None)
        if view and not self.has_active_scene_camera():
            self.set_camera_view(*view)
        for target in self._suspended.pop(name, ()):
            controller.add_target(target, initial_playing=False)
        self.scene_edits.timeline.attach()

        # Project Open restores the document without changing the saved viewport.
        edit = self.tools.get("Edit")
        if name == "Edit" and edit is not None and edit.stage is None:
            try:
                defer_skin = self._interactive_start and edit.document.skin is not None
                edit.setup(defer_skin=defer_skin)
                if edit.command_doc.session is None:
                    self.commands.attach(edit.command_doc)
                if defer_skin:
                    edit.load_linked_skin()
            except BaseException:
                controller.remove_target(edit.timeline)
                if edit.stage is not None:
                    self.remove_prim(edit.stage.path)
                    edit.stage = None
                    edit.surface = None
                    edit._joint_prim = None
                self.activate(previous)
                self._motion_views.pop("Edit", None)
                raise
        elif name in ("Edit", "Angle") and name in self.tools:
            self.tools[name].resume()

        if self.registry is not None:
            self.registry.clear_tool_errors()

    def open_motion(self, path=None, *, scale=None, still_frames=None):
        from .animation.motion_editor import _open_document

        self.loading.cancel()
        path = Path(path) if path else None
        return self._install_document(path, *_open_document(path, scale, still_frames))

    def open_motion_async(self, path, *, scale=None, still_frames=None):
        """Read a saved motion, BVH or skinned FBX while the preview keeps running."""
        from .animation.clip_loading import ClipImport

        path = Path(path).expanduser()
        return self._load_motion_async(path, ClipImport.for_edit(path, scale, still_frames))

    def _load_motion_async(self, path, imported, *, frame=0):
        from .animation.motion_editor import (
            LinkedSkin, MotionEditor, _document_from_clip, _open_document,
        )

        self._check_document_change()

        def load():
            if imported is None:
                document, skin, settings = yield self.files.worker.submit(_open_document, path)
                if document.skin is not None:
                    skin = yield from LinkedSkin.load(self, document.skin)
            else:
                clip = yield from imported.load(self)
                document, skin, settings = _document_from_clip(clip, imported)
            prepared = yield self.files.worker.submit(MotionEditor.prepare_motion, document)
            self._install_document(path, document, skin, settings, frame=frame, prepared=prepared)

        return self.loading.start(path.name, load(), document=self.commands.documents.get("Edit"))

    def _install_document(self, path, document, skin, imported, *, frame=0, prepared=None):
        editor = self._edit_document(
            document, skin=skin, prepared=prepared, imported=imported,
            frame=min(frame, document.source.num_frames() - 1),
        )
        if path and not self.hide_ui:
            self._remember_editor_file(str(path))
        return editor

    def edit_loaded_motion(self):
        from kangengine.animation._editing.motion_document import MotionDocument

        clip = self.skeletal_clip
        motion = clip.motion
        target = ke.utils.CoordinateSystem.Y_UP_Z_FORWARD
        if clip.coordinates != target:
            motion = ke.animation.convert_motion_coordinates(
                motion, source=clip.coordinates, target=target
            )
        # The viewer can loop a shorter skeletal clip alongside a longer robot clip.
        frame = _motion_frame(
            motion, self.sequencer.current_time(), self.sequencer.loop()
        )
        skin = clip if isinstance(clip.visual, ke.visual.SkinnedSurface) else None
        editor = self._edit_document(
            MotionDocument(motion, skin=clip.skin), frame=frame, skin=skin, imported=clip.imported
        )
        if self.contacts.enabled:
            editor.command_doc.ui("motion.set_contacts", enabled=True,
                                  height=self.contacts.height, speed=self.contacts.speed)
            if self.contacts.selected_joint is not None and not self.mirror.enabled:
                editor.select_contact(self.contacts.selected_joint)
        return editor

    def _edit_document(self, document, *, frame=0, skin=None, prepared=None, imported=None):
        from .animation.motion_editor import MotionEditor

        # Keep the outgoing preview and command bindings until setup succeeds.
        self._check_document_change()
        editor = MotionEditor(self, document, frame=frame, prepared=prepared, imported=imported)
        old = self.tools.get("Edit")
        previous = self.active
        if previous == "Edit":
            self.activate("Viewer")
        self.tools.pop("Edit", None)
        self._suspended.pop("Edit", None)
        self.activate("Edit")
        try:
            editor.setup(skin)
        except BaseException:
            self.playback_controller.remove_target(editor.timeline)
            if editor.stage is not None:
                self.remove_prim(editor.stage.path)
            self.activate("Viewer")
            if old:
                self.tools["Edit"] = old
                if old.stage:
                    self._suspended["Edit"] = [old.timeline]
            self.activate(previous)
            raise
        if old and old.stage:
            self.remove_prim(old.stage.path)
        self.commands.attach(editor.command_doc)
        self.tools["Edit"] = editor
        self.project.replace_motion(editor)
        return editor

    def close_motion(self):
        """Release the preview while keeping the clip and its undo history."""
        if self.active == "Edit":
            self.activate("Viewer")
        self.commands.close("Edit")
        self._suspended.pop("Edit", None)
        self._motion_views.pop("Edit", None)
        edit = self.tools["Edit"]
        if edit.stage is not None:
            self.remove_prim(edit.stage.path)
            edit.stage = edit.surface = edit.handle = edit.skeleton = edit.trail = None
            edit._joint_prim = None

    def remove_motion(self):
        self.close_motion()
        self.tools.pop("Edit")
        self.project.replace_motion(None)

    def open_retarget(self, mode, *, background=False, **options):
        if mode == "Angle":
            from .animation.angle_retarget_editor import RetargetEditor as Tool
        else:
            from .animation.ik_retarget_editor import IKRetargetConfigEditor as Tool
        self.activate(mode)
        if mode not in self.tools:
            tool = Tool(self, **options)
            self.tools[mode] = tool
            tool.setup(background=background)
            from .animation.retarget_commands import AngleEdits, RobotEdits

            binding = AngleEdits if mode == "Angle" else RobotEdits
            tool.editing = binding(self.commands, tool)
        return self.tools[mode]

    def pre_render(self):
        if self.loading.job:
            if self._document_busy():
                self.loading.cancel()
            else:
                self.loading.poll()
        robot = self.tools.get("IK")
        if robot and self.active != "IK" and robot._pending_solve and robot._pending_solve.future.done():
            robot._finish_solve()
        for tool in self.tools.values():
            if isinstance(tool, EditorTool):
                _call_tool(tool, "poll")
        if self.output is not None and self.output.prepare_frame(self):
            return
        self._evaluate_motion()
        if self.registry is not None and self._panel_layout.workspace == "Retarget":
            review = self.tools[self.active].review if self.active in ("Angle", "IK") else None
            target = review.target.path if review else ""
            if target != self._review_target:
                self._panel_layout._set_retarget_review(target)
                self._review_target = target

    def _evaluate_motion(self):
        if self.active == "Viewer":
            self._sync_visibility()
            scene = self.scene_edits.timeline
            if not self.playback_controller.has_targets:
                scene.attach()
            if scene.active and not self._physics_preview_active:
                scene.advance()
                return
            super().pre_render()
        elif self.active in self.tools and not self._physics_preview_active:
            tool = self.tools[self.active]
            if not isinstance(tool, EditorTool):
                tool.pre_render()
                return
            if not tool._callback_error:
                tool.sequencer._advance(self.get_delta_time())
                _call_tool(tool, "pre_render")
            if tool._callback_error:
                if self.output.animation:
                    # RenderOutput must not publish a stale pose as a new frame.
                    raise RuntimeError(tool._callback_error)
                if self.playback_controller.playing:
                    self.playback_controller.set_playing(False)

    def on_ray_picked(self, result):
        if self.active in self.tools and not self._physics_preview_active:
            _call_tool(self.tools[self.active], "on_ray_picked", result)

    def render(self):
        if not self.hide_ui:
            self.loading.draw()
            self.files.draw()
            if self._shape_dialog and self._shape_dialog.draw(self):
                self._shape_dialog = None
        if self._welcome:
            action, path = self._editor_welcome()
            self._welcome = not action
            if action == "physics":
                simulation.start_sample(self)
            elif action == "retarget":
                self._panel_layout.select_workspace("Retarget")
            elif action in ("project", "scene"):
                self.files.request(action)
            elif action == "recent":
                if Path(path).suffix.lower() in (".npz", ".bvh", ".fbx"):
                    self.files.request("import", path)
                else:
                    self.files.request("open", path)
            elif action in ("walk", "edit"):
                self._panel_layout.select_workspace("Animation")
                if action == "walk":
                    self.open_motion()
                else:
                    animation.choose_motion(self)
        if self._opening_motion:
            animation.process_open_dialog(self)
        if self.active == "Edit":
            self.tools["Edit"].process_save_dialog()
        super().render()

    def post_render(self):
        super().post_render()
        dragging = imgui._editing_value()
        if not dragging:
            self._suppress_drag = False
        if self.active in ("Angle", "IK") and not self._physics_preview_active:
            tool = self.tools[self.active]
            if tool.editing:
                tool.editing.poll(dragging)
        if self.scene_edits and not dragging:
            try:
                self.scene_edits.finish()
                self.scene_edits.collect()
            except (ValueError, RuntimeError) as error:
                self._history_error = str(error)
        if self.output is not None:
            self.output.save_pending(self)

    def _draw_panel(self, name):
        session = self.registry
        panel = session.panels[name]
        addon = name not in session.builtin_panels
        if addon:
            # A failed scene hook can leave every panel of this module with stale handles.
            if panel.owner in session.errors:
                imgui.text_wrapped(session.errors[panel.owner])
                return
            if name in session.panel_errors:
                self._show_panel_error(name, retry=True)
                return
            handled = (Exception, SystemExit)
        else:
            if name not in ("Motion Tools", "Solver", "Retarget", "Timeline"):
                return panel.draw(self)
            if self._physics_preview_active:
                if name == "Timeline" and imgui._editor_brand() and self._panel_layout.workspace == "Rendering":
                    ui.header("Live physics", "Use Start recording to capture the viewport.", "", ui.MotionIcon.camera)
                    return
                imgui.text_wrapped(
                    "Live physics does not support seeking."
                    if name == "Timeline"
                    else "Stop scene physics to use motion tools."
                )
                return
            if name == "Timeline":
                return panel.draw(self)
            self._show_panel_error(name)
            handled = (OSError, ValueError, RuntimeError)

        try:
            panel.draw(self)
        except handled as error:
            session.panel_errors[name] = str(error) or type(error).__name__
            if addon:
                self._show_panel_error(name, retry=True)

    def _show_panel_error(self, name, *, retry=False):
        errors = self.registry.panel_errors
        if name in errors:
            imgui.text_wrapped(f"Panel error: {errors[name]}" if retry else errors[name])
            if retry and imgui.button("Retry"):
                del errors[name]

    def _active_timeline(self) -> _Timeline | None:
        if self._physics_preview_active or not self.playback_controller.has_targets:
            return None
        target = self.playback_controller.get_targets()[0]
        panel = target.panel if self.active == "Edit" else target
        return _Timeline(panel, panel._motion_id)

    def timeline_frame(self) -> int | None:
        timeline = self._active_timeline()
        return timeline.panel.current_frame() if timeline else None

    def _draw_timeline(self):
        timeline = self._active_timeline()
        scene = self.scene_edits.timeline
        if self.active == "Scene" and self.scene_end_frame:
            if ui.button("Resume Scene Timeline"):
                self.activate("Viewer")
            return
        if scene.active or (timeline is None and self.active == "Viewer"
                            and self._panel_layout.workspace != "Retarget"
                            and (self.sequencer is None or not self.clips)):
            scene.draw()
            return
        if timeline is None and self._panel_layout.workspace == "Retarget":
            if imgui._editor_brand():
                retarget.draw_timeline(self)
            elif self.active == "Angle" and self.tools["Angle"].source_motion is not None:
                imgui.text_wrapped("Choose Source or preview a mapped motion to start playback.")
            else:
                imgui.text_wrapped("Open a source motion in Retarget to preview it here.")
            return
        if timeline is None:
            if imgui._editor_brand() and self._panel_layout.workspace == "Rendering":
                ui.header("No motion tracks", "Open a clip to render an animation.", "", ui.MotionIcon.motion)
            else:
                imgui.text_wrapped("Load or show a motion to use the timeline.")
            if not self._panel_layout.is_panel_open("Motion Tools") and imgui.button(
                "Open Motion Tools"
            ):
                self._panel_layout.set_panel_open("Motion Tools", True)
        elif self.active == "Edit":
            self.tools["Edit"].draw("Timeline")
        else:
            tool = self.tools.get(self.active)
            addon = isinstance(tool, EditorTool)
            imgui.begin_disabled(bool(_call_tool(tool, "owns_input")) if addon else self._tool_owns_input())
            try:
                if addon:
                    _call_tool(tool, "_draw_tracks")
                elif self.active == "Viewer" and timeline.panel is self.sequencer and self.selected_clip:
                    self._draw_motion_timeline()
                else:
                    timeline.panel._build_timeline()
            finally:
                imgui.end_disabled()
            if addon:
                _call_tool(tool, "draw_timeline")


def parse_args(argv=None):
    parser = render_example_parser(description=__doc__)
    parser.add_argument(
        "--workspace",
        help=f"Starting tab: {', '.join(BUILTINS.workspaces)} or an enabled add-on tab",
    )
    parser.add_argument(
        "--enable-addon", action="append", default=[], metavar="ID",
        help="Load a trusted installed or local add-on by ID for this session (repeatable)",
    )
    add_motion_arguments(parser)
    tool = parser.add_mutually_exclusive_group()
    tool.add_argument(
        "--studio", action="store_true",
        help="Start the Y-up motion studio in Animation",
    )
    tool.add_argument(
        "--edit", nargs="?", const="", metavar="MOTION",
        help="Import BVH, FBX or legacy NPZ for editing, or start with the sample walk",
    )
    tool.add_argument("--retarget", choices=("angle", "ik"))
    parser.add_argument(
        "--scale", type=float, help="Meters per input unit (BVH 1, FBX 0.01)"
    )
    parser.add_argument(
        "--still-frames", type=int, help="Repeat the first pose for this many frames"
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--output", type=Path, help="Angle motion or IK configuration output"
    )
    parser.add_argument("--ascend-person")
    parser.add_argument("--ascend-pose-key")
    parser.add_argument("--ascend-translation-key")
    parser.add_argument("--ascend-fps", type=float)
    parser.add_argument(
        "--screenshot", type=Path, help="Save the startup frame to a PNG"
    )
    parser.add_argument(
        "--width", type=int, help="Framebuffer width in pixels. Disables startup maximization."
    )
    parser.add_argument(
        "--height", type=int, help="Framebuffer height in pixels. Disables startup maximization."
    )
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    args = parse_scene_args(parser, argv)
    editing = args.edit is not None
    if args.path and args.path.suffix.lower() == ".kproj" and (
        editing or args.motion or args.articulation or args.retarget
    ):
        parser.error("Open a .kproj without --edit, --motion, --articulation or --retarget.")
    # Explicit launch targets and automated captures bypass the start screen.
    args.welcome = (
        args.workspace is None and not args.studio and not args.headless
        and not args.frames and not args.screenshot and args.path is None
        and not args.motion and not args.articulation and not editing and not args.retarget
    )
    if args.frames < 0:
        parser.error("--frames must be nonnegative")
    if args.headless and args.screenshot is None and not args.frames:
        parser.error("--headless requires --screenshot or a positive --frames count")
    if editing and args.motion:
        parser.error("Pass the motion path directly to --edit")
    if (editing or args.retarget) and args.articulation:
        parser.error("--articulation starts the Motion Viewer")
    args.y_up = args.path is None and (args.studio or editing or args.retarget == "angle")
    # UI sessions validate the tab after reading the user's enabled modules.
    if args.renderer != "native" or (args.headless and args.screenshot is not None):
        if args.enable_addon:
            parser.error("--enable-addon requires the integrated editor with UI")
        if args.workspace is not None:
            try:
                BUILTINS.require_workspace(args.workspace)
            except WorkspaceError as error:
                parser.error(str(error))
    if args.workspace is None:
        if args.retarget:
            args.workspace = "Retarget"
        elif args.studio or editing or args.motion or args.articulation:
            args.workspace = "Animation"
        else:
            args.workspace = "Layout"
    ascend = {
        key: value
        for key, value in vars(args).items()
        if key.startswith("ascend_") and value is not None
    }
    if ascend and args.retarget != "angle":
        parser.error("ASCEND options require angle retargeting")
    if args.retarget:
        args.retarget_options = dict(
            source_path=Path(args.motion) if args.motion else None,
            config_path=args.config,
            output_path=args.output,
        )
        if args.retarget == "angle":
            args.retarget_options["target_path"] = (
                Path(args.model) if args.model else None
            )
            args.retarget_options.update(ascend)
        elif args.model:
            parser.error("IK uses the target model specified in --config")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.studio and (
        (args.headless and not args.frames) or args.renderer != "native"
    ):
        app = MotionViewer(args)
    else:
        app = Editor(args)
        app._welcome = args.welcome
        if args.viewer == "local" and not (
            args.size_explicit or args.headless or args.frames or args.screenshot
        ):
            app._maximize_on_start()
    try:
        run_editor(app, args)
    except WorkspaceError as error:
        raise SystemExit(str(error)) from error
