"""Prepare an editor project without replacing live documents or previews."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from kangengine.animation._editing.motion_document import MotionDocument
from kangengine.scene import has_usd_support

from .project_addons import ProjectAddons
from .project_io import (
    USD_EXTENSIONS,
    LinkedScene,
    ProjectSnapshot,
    project_extension,
    read_project,
)

if TYPE_CHECKING:
    from .animation.motion_editor import MotionEditor
    from .scene.commands import SceneHistory


class MissingSource(ValueError):
    """A project can be retried with a different USD source."""


@dataclass(frozen=True, kw_only=True)
class ProjectSave(ProjectSnapshot):
    """Keep immutable save points out of the archive and independent of live tools."""

    # Entry -> immutable state at capture.
    addon_states: dict[str, object]


@dataclass
class Project:
    """Keep the project destination and editable clip separate from scene exports."""

    path: Path | None = None
    source: Path | None = None
    scene: SceneHistory | None = None
    motion: MotionDocument | None = None
    motion_id: str | None = None
    saved_motion_id: str | None = None
    saved_source: Path | None = None
    _revision: int = 0
    addon_data: ProjectAddons = field(default_factory=ProjectAddons)
    # Reopening the same file starts a distinct editing session.
    id: str = field(default_factory=lambda: uuid4().hex, init=False)

    @property
    def addons(self):
        return self.addon_data.records

    @property
    def revision(self):
        motion = self.motion.history.revision if self.motion else 0
        return self._revision + self.scene.revision + motion + self.addon_data.revision

    @property
    def motion_dirty(self):
        return self.motion_id != self.saved_motion_id or (
            self.motion is not None and self.motion.history.dirty
        )

    @property
    def dirty(self):
        return (
            self.scene.dirty
            or self.source != self.saved_source
            or self.motion_dirty
            or self.addon_data.dirty
        )

    def set_destination(self, path: Path):
        # A pending request for the old destination must stay stale after reauthorization.
        if self.path is not None and self.path != path:
            self._revision += 1
        self.path = path

    def replace_motion(self, edit: MotionEditor | None):
        # Retiring a document must not reset the project revision.
        self._revision += 1 + (self.motion.history.revision if self.motion else 0)
        self.motion = edit.document if edit else None
        self.motion_id = edit.command_doc.id if edit else None

    def capture(self, app, path: Path, *, omit=None) -> ProjectSave:
        """Capture committed documents for Save As without changing live paths."""
        directory = path.expanduser().resolve().parent
        app.files.check_idle()
        app.scene_edits.collect()

        if app._has_linked_stage:
            if app.scene_edits.unlinked_path:
                raise RuntimeError(
                    f"{app.scene_edits.unlinked_path} has changes outside the USD layer. "
                    "Use Export Scene to save a native snapshot."
                )
            source, edits, viewport = app._capture_usd()
            try:
                source = Path(os.path.relpath(source, directory)).as_posix()
            except ValueError:
                # A different Windows drive requires an absolute source link.
                pass
            scene = LinkedScene(source, edits, viewport)
        else:
            scene = app._capture_scene(str(directory))
        motion = self.motion.capture(directory) if self.motion is not None else None
        records, states = self.addon_data.capture(omit)
        return ProjectSave(scene, motion, records, addon_states=states)


@dataclass(frozen=True)
class _DecodedProject:
    """Carry detached scene, add-on bytes and motion evaluation to the App thread."""

    project: Project
    scene: object
    records: dict[str, bytes] | None = None
    motion: tuple | None = None


@dataclass(frozen=True)
class PreparedProject:
    """Own a single Open request and the outgoing revisions it may replace."""

    project: Project
    scene: object
    edit: MotionEditor | None
    revisions: dict[str, int]
    discard: frozenset[str]

    @classmethod
    def read(cls, app, path: Path, revisions, discard) -> PreparedProject:
        """Resolve linked assets from the archive's folder before installation."""
        data = cls.prepare(type(app), path)
        return cls.finish(app, data, revisions, discard)

    @classmethod
    def finish(cls, app, data: _DecodedProject, revisions, discard):
        """Attach command sessions and run add-on callbacks on the App thread."""
        from .animation.motion_editor import MotionEditor

        project = data.project
        edit = None
        if project.motion is not None:
            edit = MotionEditor(app, project.motion, prepared=data.motion)
            project.motion_id = project.saved_motion_id = edit.command_doc.id
        if data.records is not None:
            project.addon_data.prepare(data.records, app.registry)
        return cls(project, data.scene, edit, revisions, discard)

    @staticmethod
    def prepare(app_type, path, relink=None) -> _DecodedProject:
        """Read only detached CPU data using the static native decoders."""
        if path is None:
            empty = "version: 1\nupAxis: Z\nmetersPerUnit: 1\nscene: {}\n"
            scene = app_type._prepare_scene(empty, str(Path.cwd()))
            return _DecodedProject(Project(), scene)

        path = path.expanduser().resolve()
        extension = project_extension(path)
        if extension == ".kscene":
            scene = app_type._prepare_scene(
                path.read_text(encoding="utf-8"), str(path.parent)
            )
            return _DecodedProject(Project(), scene)
        if extension in USD_EXTENSIONS:
            scene = app_type._prepare_usd_scene(str(path))
            return _DecodedProject(Project(source=path, saved_source=path), scene)

        with path.open("rb") as stream:
            data = read_project(stream)

        project = Project(path=path)
        prepared = None
        if data.motion_metadata is not None:
            from .animation.motion_editor import MotionEditor

            project.motion = MotionDocument.from_snapshot(
                data.motion_metadata, data.arrays, path.parent
            )
            prepared = MotionEditor.prepare_motion(project.motion)

        if isinstance(data.scene, LinkedScene):
            project.saved_source = (path.parent / data.scene.source).resolve()
            source = project.source = relink or project.saved_source
            if has_usd_support() and not source.is_file():
                raise MissingSource(f"Missing USD source: {source}")
            if source != project.saved_source:
                project._revision += 1
            scene = app_type._prepare_usd_scene(
                str(source), data.scene.edits, data.scene.viewport
            )
        else:
            scene = app_type._prepare_scene(data.scene, str(path.parent))
        return _DecodedProject(project, scene, data.addons, prepared)
