"""Prepare an editor project without replacing live documents or previews."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from kangengine.animation._editing.motion_document import MotionDocument

from .project_io import read_project

if TYPE_CHECKING:
    from .animation.motion_editor import MotionEditor


@dataclass
class Project:
    """Keep the project destination and editable clip separate from scene exports."""

    path: Path | None = None
    motion: MotionDocument | None = None
    # Preserve records even when their owning add-on is unavailable.
    addons: dict[str, bytes] = field(default_factory=dict)
    # Reopening the same file starts a distinct editing session.
    id: str = field(default_factory=lambda: uuid4().hex, init=False)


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
        from .animation.motion_editor import MotionEditor

        path = path.expanduser().resolve()
        if path.suffix.lower() != ".kproj":
            raise ValueError("Use a .kproj project filename")
        with path.open("rb") as stream:
            data = read_project(stream)

        # Evaluate sparse edits in an isolated command session. Creating the
        # viewport preview waits until the user resumes editing.
        project = Project(path=path, addons=data.addons)
        edit = None
        if data.motion_metadata is not None:
            project.motion = MotionDocument.from_snapshot(
                data.motion_metadata, data.arrays, path.parent
            )
            edit = MotionEditor(app, project.motion)

        scene = app._prepare_scene(data.scene, str(path.parent))
        return cls(project, scene, edit, revisions, discard)
