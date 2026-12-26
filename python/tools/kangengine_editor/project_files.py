"""Coordinate project jobs, file dialogs and unsaved work in the integrated editor."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kangengine import imgui, scene

from .animation.retarget_editor_common import RetargetFileDialogs
from .project import MissingSource, PreparedProject
from .project_automation import ProjectAutomation
from .project_io import (
    USD_EXTENSIONS,
    ProjectSnapshot,
    project_extension,
    publish_staged,
    stage_project,
)

_PROJECTS = "Project{.kproj}"
_RETARGET = ("Angle", "IK")
_USD = "USD{" + ",".join(USD_EXTENSIONS) + "}"


def _discard_archive(future):
    if not future.cancelled() and future.exception() is None:
        future.result().unlink(missing_ok=True)


def publish_steps(worker, path, snapshot):
    """Only the editor can authorize replacement after the last cancel point."""
    data = ProjectSnapshot(snapshot.scene, snapshot.motion, snapshot.addons)
    future = worker.submit(stage_project, path, data)
    try:
        yield
        while not future.done():
            yield
    except GeneratorExit:
        future.cancel()
        future.add_done_callback(_discard_archive)
        raise
    publish_staged(future.result(), path)


class ProjectFiles:
    """Advance one project operation between frames, independently of asset previews."""

    def __init__(self, app):
        self.app = app
        self.remote = ProjectAutomation(app)
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="editor-files"
        )
        self.job = self._steps = None
        self.dialog = self.intent = None
        self.discard = {}
        self.error = ""
        self.missing = None

    def check_idle(self, *, installing=False):
        if (
            (self.job and not installing)
            or self.app.loading.job
            or self.app._installing_project
            or self.app._pending_project
        ):
            raise RuntimeError("Finish the current file operation first.")
        self.app._check_document_change()
        if self.app._tool_owns_input() or any(
            doc.preview for doc in self.app.commands.documents.values()
        ):
            raise RuntimeError("Finish the current edit first.")

    def save(self, path, *, omit=None, request_id=None):
        project = self.app.project
        save_as = path is not None
        path = Path(path).expanduser().resolve() if path is not None else project.path
        if not path or path.suffix.lower() != ".kproj":
            raise ValueError("Choose a .kproj project filename.")

        # Only immutable captures and identifiers cross the publication boundary.
        snapshot = project.capture(self.app, path, omit=omit)
        steps = self._publish(
            path,
            snapshot,
            project.id,
            project.motion_id,
            project.scene.state.copy(),
            project.scene.structural_revision,
            save_as,
        )
        return self._start(
            "project.save",
            steps,
            path,
            request_id=request_id,
            project_id=project.id,
            captured_project_revision=project.revision,
        )

    def _publish(
        self, path, snapshot, project_id, motion_id, state, structural_revision, save_as
    ):
        yield from publish_steps(self.worker, path, snapshot)
        project = self.app.project
        if project.id != project_id:
            return
        self.app.scene_edits.collect()
        if save_as:
            self.remote.set_enabled(False)
            project.set_destination(path)
        project.scene.mark_saved(state, structural_revision)
        project.addon_data.mark_saved(snapshot)
        project.saved_source = project.source
        project.saved_motion_id = motion_id
        if project.motion is not None and project.motion_id == motion_id:
            project.motion.history.saved = snapshot.motion.edits
        if not self.app.hide_ui:
            self.app._remember_editor_file(str(path))

    def open(self, path, *, discard=(), relink=None, startup=False):
        revisions, unsaved = self.app._check_project_open(frozenset(discard))
        if path is not None:
            path = Path(path).expanduser().resolve()
            project_extension(path)
        return self._start(
            "project.open", self._open(path, revisions, unsaved, relink, startup), path
        )

    def _open(self, path, revisions, discard, relink, startup):
        # Decode without touching live documents or the graphics device.
        future = self.worker.submit(
            PreparedProject.prepare, type(self.app), path, relink
        )
        try:
            while not future.done():
                yield
            data = future.result()
        except MissingSource:
            self.missing = path
            raise
        finally:
            future.cancel()

        # Upload in frame-sized batches while the old scene is still visible.
        candidate = PreparedProject.finish(self.app, data, revisions, discard)
        tasks = self.app.loading.tasks
        while (progress := self.app._advance_scene(candidate.scene, tasks)) is not None:
            self._stage, done, total = progress
            self._fraction = done / total if total else -1
            yield

        # Leave a final cancellation point before swapping the live scene.
        self._stage, self._fraction = "Installing scene", -1
        self.app._pending_project = candidate
        yield
        self.app._install_project(candidate)
        if path is None and not self.app.hide_ui:
            self.app._show_grid()
        if path and not candidate.project.path and not self.app.hide_ui:
            self.app._remember_editor_file(str(path))
        if startup:
            return self.app._start_project_tools

    def _start(self, command, steps, path, *, request_id=None, **fields):
        self.error = ""
        self.missing = None
        self._steps = steps
        self._label = path.name if path else "Untitled"
        self._stage = "Saving project" if command == "project.save" else "Reading scene"
        self._fraction = -1
        self.job = self.app.commands.start_file_job(
            command, request_id=request_id, **fields
        )
        self.app._request_project_step()
        return self.job["job_id"]

    def step(self):
        if not self.job:
            return
        try:
            next(self._steps)
        except StopIteration as done:
            self._finish("completed")
            # A failed startup tool cannot roll back an installed scene.
            if done.value is not None:
                try:
                    done.value()
                except Exception as error:
                    self.error = f"Scene opened. Could not start tool: {error}"
        except Exception as error:
            self.error = str(error) or type(error).__name__
            self._finish("failed")
        else:
            self.app._request_project_step()

    def _finish(self, status):
        job_id = self.job["job_id"]
        self._steps = self.job = None
        if status != "completed":
            self._clear_intent()
        commands = self.app.commands
        # Keep detailed filesystem errors in the local dialog.
        details = {}
        if status == "failed":
            details["reason"] = "Project file operation failed"
        project = self.app.project
        if commands.jobs[job_id].get("project_id") == project.id:
            details.update(
                project_revision=project.revision, project_dirty=project.dirty
            )
        commands.job(commands.documents.get("Scene"), job_id, status, **details)

    def cancel(self):
        if not self.job:
            return False
        self._steps.close()
        self.app._pending_project = None
        self._finish("cancelled")
        return True

    def close(self):
        if self.job and self.job["command"] == "project.open":
            self.cancel()
        # A save may still be waiting for its first frame to submit the write.
        if self.job:
            self.step()
        self.worker.shutdown(wait=True, cancel_futures=False)
        if self.job:
            self.step()

    def _clear_intent(self):
        self.intent = None
        self.discard.clear()

    def request(self, action, path=None):
        """Resolve dialogs and independent dirty documents before starting a job."""
        if self.dialog or self.intent:
            return
        try:
            if action == "exit":
                self.intent = (action, None, None)
                return
            edit = self.app.tools.get("Edit")
            if action in ("save", "save_as") and edit and edit.pending is not None:
                self.intent = (action, None, None)
                return
            self.check_idle()
            if action in ("save", "save_as"):
                self._save_dialog(action == "save_as")
            elif action in ("new", "remove") or path:
                self.intent = (action, path, None)
            else:
                self._choose(action)
        except Exception as error:
            self.error = str(error)
            self._clear_intent()

    def _save_dialog(self, save_as):
        project = self.app.project
        if project.path and not save_as:
            self.app.save_project()
        else:
            RetargetFileDialogs.open_save(
                "project_save",
                "Save Project As",
                _PROJECTS,
                str(project.path or "untitled.kproj"),
            )
            self.dialog = "project_save"

    def _choose(self, action):
        filters = (
            "Scene{.kscene," + ",".join(USD_EXTENSIONS) + "}"
            if scene.has_usd_support()
            else "Scene{.kscene}"
        )
        if action == "project":
            RetargetFileDialogs.open_file(action, "Open Project", _PROJECTS)
        elif action == "scene":
            RetargetFileDialogs.open_file(action, "Open Scene", filters)
        elif action == "relink":
            RetargetFileDialogs.open_file(action, "Locate USD Source", _USD)
        elif action == "export":
            RetargetFileDialogs.open_save(
                action, "Export Scene", filters, "scene.kscene"
            )
        elif action == "layer":
            RetargetFileDialogs.open_save(
                action, "Export USD Layer", "USD Layer{.usda}", "edits.usda"
            )
        self.dialog = action

    def _process_dialog(self):
        finished, path = imgui.display_file_dialog(self.dialog)
        if not finished:
            return
        action, self.dialog = self.dialog, None
        if not path:
            self._clear_intent()
            return
        path = Path(path).expanduser().resolve()
        if action == "project_save":
            self.app.save_project(path)
        elif action == "export":
            self.app._export_scene(str(path))
        elif action == "layer":
            self.app._export_usd_layer(str(path))
        elif action == "relink":
            self.intent = ("project", self.missing, path)
        elif action in _RETARGET:
            tool = self.app.tools[action]
            tool.save_config(path)
            if tool.has_unsaved_edits():
                self.error = tool.status
        else:
            self.intent = (action, path, None)

    def _resolve(self):
        app = self.app
        action, path, relink = self.intent
        if action in ("save", "save_as"):
            self._resolve_pose(action)
            return
        if action == "reimport":
            edit = app.tools["Edit"]
            # A fresh import already marks the project dirty, even before the first edit.
            if edit.document.history.revision:
                choice = imgui._project_prompt(
                    "Reload the source and clear motion edits and undo history?", ["Reload"]
                )
                if not choice:
                    return
                if choice == "Cancel":
                    self._clear_intent()
                    return
            self._clear_intent()
            self.check_idle()
            imported = path
            app._load_motion_async(imported.path, imported, frame=edit.frame)
            return
        if not self._confirm_unsaved(action):
            return

        discard = tuple(self.discard)
        self._clear_intent()
        if action == "exit":
            app.request_close()
        elif action in _RETARGET:
            self.check_idle()
            app.tools[action].open_config(path, background=True)
        elif action == "remove":
            app.remove_motion()
        elif action == "import":
            app._panel_layout.select_workspace("Animation")
            app.open_motion_async(path)
        else:
            self.open(path, discard=discard, relink=relink)

    def _resolve_pose(self, action):
        app = self.app
        edit = app.tools.get("Edit")
        if not edit or edit.pending is None:
            self._clear_intent()
            return
        choice = imgui._project_prompt(
            f"The pose at frame {edit.frame} has not been applied.",
            ["Review in Animation", "Apply and Save", "Discard Pose"],
        )
        if not choice:
            return
        self._clear_intent()
        if choice == "Review in Animation":
            app._panel_layout.select_workspace("Animation")
            app.activate("Edit")
        elif choice == "Discard Pose":
            edit._cancel_preview()
        elif choice == "Apply and Save":
            edit._apply_preview()
            if edit.pending is not None:
                self.error = edit.status
            else:
                self.request(action)

    def _confirm_unsaved(self, action):
        """Prompt for one document per frame and expire decisions after edits."""
        app = self.app
        motion = action in ("import", "remove")
        if action in _RETARGET:
            dirty = [action] if app.tools[action].has_unsaved_edits() else []
        elif motion:
            dirty = (
                ["Edit"]
                if app.project.motion is not None and app.project.motion_dirty
                else []
            )
        else:
            dirty = app.unsaved_documents()

        project_names = {"Scene", "Edit"}
        if app.commands.documents:
            project_names.update(app.project.addon_data.bound)
        discard = {"import": "Replace", "remove": "Remove"}.get(action, "Discard")
        for name in dirty:
            doc = app.commands.documents.get(name)
            project = name in project_names
            if project:
                token = (app.project.id, app.project.revision)
            elif doc:
                token = (doc.id, doc.history.revision)
            else:
                token = id(app.tools[name])
            if self.discard.get(name) == token:
                continue

            if project or name in _RETARGET:
                label = "project" if project else name
                if motion:
                    label = "motion"
                choice = imgui._project_prompt(
                    f"Save unsaved {label} changes?", ["Save", discard]
                )
            else:
                choice = imgui._project_prompt(
                    f"Discard unsaved changes in {name}?", [discard]
                )

            if choice == "Cancel":
                self._clear_intent()
            elif choice == discard:
                self.discard[name] = token
                if project and not motion:
                    self.discard.update({n: token for n in dirty if n in project_names})
            elif choice == "Save":
                if project:
                    self._save_dialog(False)
                else:
                    self._save_retarget(name)
            return False
        return True

    def _save_retarget(self, name):
        tool = self.app.tools[name]
        current = tool.config_path_text if name == "Angle" else tool.output_path_text
        RetargetFileDialogs.open_save(
            name, f"Save {name} Config", "Config{.json}", current
        )
        self.dialog = name

    def draw(self):
        try:
            if self.error:
                choice = imgui._project_prompt(
                    self.error, ["Relink..."] if self.missing else []
                )
                if choice:
                    self.error = ""
                    if choice == "Relink...":
                        self._choose("relink")
                return
            if self.job:
                if not self.app.loading.job and not self.app.loading.error:
                    stage = self._stage
                    if stage in ("decoding", "uploading"):
                        stage = "Preparing textures"
                    if imgui._loading_status(self._label, stage, self._fraction, ""):
                        self.cancel()
                return
            if self.dialog:
                self._process_dialog()
            elif self.intent:
                self._resolve()
        except Exception as error:
            self.error = str(error) or type(error).__name__
            self._clear_intent()
