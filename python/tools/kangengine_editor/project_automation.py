"""Limit automation to aggregate project status and locally authorized saves."""

from .commands import Command, Rejected


class ProjectAutomation:
    """Grant a Scene command for one open project, source and destination."""

    def __init__(self, app):
        self.app = app
        self._target = None

    def _current_target(self):
        project = self.app.project
        return project.id, project.source, project.path

    @property
    def enabled(self):
        return self._target == self._current_target()

    @property
    def has_destination(self):
        path = self.app.project.path
        return path is not None and path.is_file()

    def set_enabled(self, enabled):
        """Only the local File menu can grant access to an existing destination."""
        app = self.app
        commands = app.commands.documents["Scene"].commands
        if enabled:
            if not self.has_destination:
                app.files.error = "Save the project locally first."
                return
            self._target = self._current_target()
            commands["project.save"] = Command(
                "Save current project",
                dict(
                    project_id="current project ID", expected_project_revision="integer"
                ),
                self._save,
                remote=True,
                kind="file",
            )
        else:
            self._target = None
            commands.pop("project.save", None)

    def save_blocker(self):
        app = self.app
        project = app.project
        if not self.has_destination:
            return "NO_DESTINATION"
        if not self.enabled:
            return "LOCAL_PERMISSION_REQUIRED"
        if app.files.intent or app.files.dialog or app.files.error:
            return "BUSY"
        try:
            app.files.check_idle()
        except RuntimeError:
            return "BUSY"
        if app.scene_edits.unlinked_path:
            return "UNLINKED_EDITS"
        if project.addon_data.blocks_remote_save:
            return "LOCAL_EDITS"
        return None

    def summary(self):
        app = self.app
        project = app.project
        blocker = self.save_blocker()
        return dict(
            project_id=project.id,
            revision=project.revision,
            dirty=project.dirty,
            has_destination=blocker != "NO_DESTINATION",
            allowed_operations=[] if blocker else ["project.save"],
            save_blocker=blocker,
            job_id=app.files.job["job_id"] if app.files.job else None,
        )

    def query(self, command, arguments):
        """Add project metadata without exposing hidden documents or file names."""
        app = self.app
        if command in ("editor_documents", "editor_commands", "editor_job"):
            app.scene_edits.collect()
        response = app.commands.query(command, **arguments)
        if command == "editor_documents":
            response["project"] = self.summary()
        elif command == "editor_commands" and response["name"] == "Scene":
            if self.save_blocker():
                response["commands"].pop("project.save", None)
        elif command == "editor_job" and response.get("project_id") == app.project.id:
            response.update(
                project_revision=app.project.revision, project_dirty=app.project.dirty
            )
        return response

    def _save(self, origin, request_id, scene_revision, args):
        """Recheck both revisions after retry lookup and before capture."""
        if origin != "mcp" or not request_id:
            raise Rejected("UNAVAILABLE", "Use a revision-checked automation request")
        if (
            set(args) != {"project_id", "expected_project_revision"}
            or type(args["expected_project_revision"]) is not int
        ):
            raise ValueError(
                "Expected project_id and integer expected_project_revision"
            )

        app = self.app
        project = app.project
        if args["project_id"] != project.id:
            raise Rejected("STALE_PROJECT", "Refresh the open project")
        # Native edits can arrive after the previous automation frame.
        app.scene_edits.collect()
        if (
            scene_revision != project.scene.revision
            or args["expected_project_revision"] != project.revision
        ):
            raise Rejected("REVISION_CONFLICT", "Refresh the project revision")
        blocker = self.save_blocker()
        if blocker:
            raise Rejected(blocker, "Check editor_documents.project before saving")

        try:
            job_id = app.save_project(_request_id=request_id)
        except Exception as error:
            # Capture errors may contain asset paths or private add-on details.
            raise Rejected("SAVE_FAILED", "Project capture failed") from error
        return dict(
            job_id=job_id,
            project_id=project.id,
            captured_project_revision=args["expected_project_revision"],
        )
