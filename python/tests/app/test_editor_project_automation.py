"""Check permission and job boundaries without a renderer or MCP SDK."""

import json
from pathlib import Path
import sys
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from kangengine_editor import Editor, EditorTool, Registration
from kangengine_editor.commands import Command, Commands
from kangengine_editor.project import Project
from kangengine_editor.project_files import ProjectFiles
from kangengine_editor import project_io
from kangengine_editor.scene.commands import SceneHistory
from kangengine_editor.workspaces.registry import Registry


@pytest.fixture
def app(tmp_path):
    path = tmp_path / "private.kproj"
    path.write_bytes(b"original")
    scene = SceneHistory()
    commands = Commands()
    commands.open(
        "Scene", scene, {"scene.edit": Command("Edit", {}, Mock(), remote=True)}
    )
    editor = SimpleNamespace(
        project=Project(path=path, scene=scene),
        commands=commands,
        scene_edits=SimpleNamespace(collect=Mock(), unlinked_path=None),
        loading=SimpleNamespace(job=None),
        registry=Registry(),
        tools={},
        frame_index=2,
        hide_ui=True,
        _has_linked_stage=False,
        _check_document_change=Mock(),
        _tool_owns_input=lambda: False,
        _pending_project=None,
        _installing_project=False,
        _request_project_step=Mock(),
        _capture_scene=Mock(return_value="scene"),
    )
    editor.files = ProjectFiles(editor)
    editor.save_project = Editor.save_project.__get__(editor)
    editor.request = Editor._editor_request.__get__(editor)
    editor.files.remote.set_enabled(True)
    yield editor
    editor.files.close()


def submit(app, key="save", **args):
    doc = app.commands.documents["Scene"]
    request = dict(
        command="project.save",
        request_id=key,
        app_session_id="session",
        document_id=doc.id,
        expected_revision=doc.history.revision,
        args=dict(
            project_id=app.project.id, expected_project_revision=app.project.revision
        )
        | args,
    )
    return app.request("session", "editor_execute", {"request": request})


def test_cancelled_save_and_retries_share_one_job(app):
    receipt = submit(app)
    assert receipt["status"] == "started"
    job_id = receipt["job_id"]
    app.files.step()
    assert submit(app) == receipt
    info = app.request("session", "editor_documents", {})["project"]
    assert info["job_id"] == job_id and info["save_blocker"] == "BUSY"
    assert submit(app, "overlap")["code"] == "BUSY"
    assert app.files.cancel()
    assert submit(app) == receipt and not app.files.job
    app._capture_scene.assert_called_once()
    assert app.project.path.read_bytes() == b"original"
    job = app.request("session", "editor_job", {"job_id": job_id})
    assert job["status"] == "cancelled" and job["request_id"] == "save"
    assert job["origin"] == "mcp" and not job["project_dirty"]


@pytest.mark.parametrize("cancel", [True, False])
def test_save_while_worker_is_writing(app, monkeypatch, cancel):
    owner = get_ident()
    writing, resume = Event(), Event()
    write = project_io.write_project

    def delayed(stream, snapshot):
        assert get_ident() != owner
        writing.set()
        assert resume.wait(5)
        write(stream, snapshot)

    monkeypatch.setattr(project_io, "write_project", delayed)
    path = app.project.path
    job = app.save_project()
    try:
        app.files.step()
        assert writing.wait(5)
        app.files.step()
        assert path.read_bytes() == b"original"
        if cancel:
            assert app.files.cancel()
    finally:
        resume.set()

    # Shutdown drains an accepted save and discards a cancelled temporary file.
    app.files.close()
    assert list(path.parent.iterdir()) == [path]
    if cancel:
        assert path.read_bytes() == b"original"
        assert app.commands.jobs[job]["status"] == "cancelled"
    else:
        with path.open("rb") as stream:
            assert project_io.read_project(stream).scene == "scene"
        assert app.commands.jobs[job]["status"] == "completed"


def test_save_permission_bound_to_current_target(app, tmp_path):
    app.project.source = tmp_path / "changed.usda"
    assert not app.files.remote.enabled
    assert submit(app)["code"] == "LOCAL_PERMISSION_REQUIRED"
    app.files.remote.set_enabled(True)
    app.project.path.rename(tmp_path / "moved.kproj")
    assert submit(app, "missing")["code"] == "NO_DESTINATION"
    assert not app.project.path.exists() and not app.files.job


def test_native_change_after_inspection_invalidates_scene(app):
    app.scene_edits.collect.side_effect = app.project.scene.structural_change
    result = submit(app, expected_project_revision=app.project.revision + 1)
    assert result["code"] == "REVISION_CONFLICT"
    app._capture_scene.assert_not_called()


def test_capture_failure_is_private_and_cached(app):
    app._capture_scene.side_effect = ValueError(str(app.project.path))
    receipt = submit(app)
    assert receipt["code"] == "SAVE_FAILED" and not app.files.job
    assert submit(app) == receipt
    app._capture_scene.assert_called_once()
    assert "private.kproj" not in json.dumps(app.commands.changes(remote=True))


@pytest.mark.parametrize("remote_save", [True, False])
def test_private_addon_requires_independent_save_permission(app, remote_save):
    declarations = Registration("notes")
    declarations.register_tool("Notes", EditorTool)
    declarations.register_command(
        "Notes", "notes.add", lambda old: "secret", label="Add", schema={}
    )
    declarations.register_project_data(
        "Notes",
        key="labels",
        version=1,
        encode=str,
        decode=lambda version, data: data,
        remote_save=remote_save,
    )
    app.registry.include(declarations)
    tool = app.tools["Notes"] = EditorTool(app, "/Notes")
    doc = tool.bind_commands("", install=Mock())
    doc.ui("notes.add")
    info = app.request("session", "editor_documents", {})
    assert info["project"]["dirty"] and [d["name"] for d in info["documents"]] == [
        "Scene"
    ]
    if remote_save:
        receipt = submit(app)
        assert receipt["status"] == "started"
        while app.files.job:
            app.files.step()
        assert (
            not app.project.dirty
            and b"secret" in app.project.addons["addons/notes/labels.json"]
        )
    else:
        assert info["project"]["save_blocker"] == "LOCAL_EDITS"
        assert submit(app)["code"] == "LOCAL_EDITS"
        assert app.project.path.read_bytes() == b"original"
        doc.ui("history.undo")
        assert app.files.remote.save_blocker() is None
    output = json.dumps([info, app.commands.changes(remote=True)])
    for private in ("Notes", "secret", "labels", "private.kproj"):
        assert private not in output
