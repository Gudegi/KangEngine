"""Exercise add-on project data without a scene or graphics context."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from kangengine_editor import EditorTool
from kangengine_editor.commands import Commands
from kangengine_editor.project import Project
from kangengine_editor.workspaces.registry import Registration, Registry


ENTRY = "addons/review/notes.json"
ORIGINAL = b'{ "version": 1, "data": ["first"] }\n'


def declare(
    owner="review",
    name="Review",
    *,
    key="notes",
    version=2,
    encode=list,
    decode=lambda version, data: tuple(data),
):
    pending = Registration(owner)
    pending.register_tool(name, EditorTool)
    pending.register_project_data(
        name, key=key, version=version, encode=encode, decode=decode
    )
    return pending


def session(records, **options):
    pending = declare(**options)
    pending.register_command(
        "Review",
        "review.add",
        lambda old, text: (*old, text),
        label="Add annotation",
        schema={"text": "string"},
    )
    project = Project(scene=SimpleNamespace(dirty=False, revision=0))
    app = SimpleNamespace(
        registry=Registry(),
        commands=Commands(),
        project=project,
        _has_linked_stage=False,
        files=Mock(),
        scene_edits=Mock(),
        _capture_scene=lambda directory: "scene",
    )
    app.registry.include(pending)
    project.addon_data.prepare(records, app.registry)
    app.tools = {"Review": EditorTool(app, "/Review")}
    return app


def test_project_data_requires_unique_tool_and_entry():
    pending = Registration("review")
    options = dict(key="notes", version=1, encode=list, decode=tuple)
    with pytest.raises(ValueError, match="Register the tool"):
        pending.register_project_data("Review", **options)

    pending = declare()
    pending.register_tool("Other", EditorTool)
    with pytest.raises(ValueError, match="Duplicate"):
        pending.register_project_data("Other", **options)
    with pytest.raises(ValueError, match="Duplicate"):
        pending.register_project_data("Review", **(options | {"key": "other"}))

    registry = Registry()
    registry.include(pending)
    with pytest.raises(ValueError, match="Duplicate"):
        registry.include(declare(name="Renamed"))
    assert "Renamed" not in registry.tools
    registry.include(declare("another", "Another"))
    assert set(registry.project_data) == {"Review", "Another"}


@pytest.mark.parametrize("invalid", ["", ".", "..", "a/b", r"a\b", "two words"])
def test_project_data_uses_archive_names(invalid):
    with pytest.raises(ValueError, match="entry"):
        declare(key=invalid)
    with pytest.raises(ValueError, match="entry"):
        declare(owner=invalid)


@pytest.mark.parametrize("version", [0, -1, True, 1.5])
def test_project_data_requires_version(version):
    with pytest.raises(ValueError, match="version"):
        declare(version=version)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"version":3,"data":[]}',
        b'{"version":true,"data":[]}',
        b'{"version":1,"data":NaN}',
        b'{"version":1,"data":1e500}',
        b'{"version":1}',
        b"\xff",
        b"not json",
    ],
)
def test_unreadable_entries_survive_until_explicit_removal(tmp_path, raw):
    decode = Mock()
    unknown = "addons/other/options.json"
    records = {ENTRY: raw, unknown: ORIGINAL}
    app = session(records, decode=decode)
    project = app.project
    data = project.addon_data
    path = tmp_path / "copy.kproj"
    decode.assert_not_called()
    assert set(data.unavailable) == set(records)
    assert project.capture(app, path).addons == records

    # Cancellation or failure before publication must leave the source intact.
    snapshot = project.capture(app, path, omit=ENTRY)
    assert snapshot.addons == {unknown: ORIGINAL}
    assert project.addons == records and ENTRY in data.unavailable
    data.mark_saved(snapshot)
    assert project.addons == snapshot.addons and set(data.unavailable) == {unknown}


def test_failed_decode_cannot_be_overwritten_by_default(tmp_path):
    app = session({ENTRY: ORIGINAL}, decode=Mock(side_effect=ValueError("bad note")))
    project = app.project
    path = tmp_path / "review.kproj"
    assert project.addon_data.unavailable == {ENTRY: "bad note"}
    doc = app.tools["Review"].bind_commands((), install=Mock())
    assert project.capture(app, path).addons[ENTRY] == ORIGINAL
    doc.ui("review.add", text="replacement")
    with pytest.raises(ValueError, match="preserved"):
        project.capture(app, path)
    assert project.addons[ENTRY] == ORIGINAL and project.dirty

    snapshot = project.capture(app, path, omit=ENTRY)
    project.addon_data.mark_saved(snapshot)
    assert json.loads(project.addons[ENTRY]) == {"version": 2, "data": ["replacement"]}
    assert not project.dirty and not project.addon_data.unavailable
    with pytest.raises(ValueError, match="unavailable"):
        project.capture(app, path, omit=ENTRY)


def test_lazy_restore_and_save_while_editing(tmp_path):
    decode = Mock(return_value=("first",))
    encode = Mock(side_effect=list)
    app = session({ENTRY: ORIGINAL}, encode=encode, decode=decode)
    project = app.project
    path = tmp_path / "notes.kproj"
    decode.assert_called_once_with(1, ["first"])
    tool = app.tools["Review"]
    preview = Mock()
    with pytest.raises(ValueError, match="preview failed"):
        tool.bind_commands(
            (),
            prepare=Mock(side_effect=RuntimeError("preview failed")),
            install=preview,
        )
    preview.assert_not_called()
    assert not app.commands.documents and not project.addon_data.bound

    doc = tool.bind_commands((), prepare=" ".join, install=preview)
    preview.assert_called_once_with("first")
    assert not doc.history.past and not project.dirty
    assert project.capture(app, path).addons[ENTRY] == ORIGINAL
    encode.assert_not_called()

    doc.ui("review.add", text="둘")
    snapshot = project.capture(app, path)
    assert json.loads(snapshot.addons[ENTRY]) == {"version": 2, "data": ["first", "둘"]}
    doc.ui("review.add", text="third")
    project.addon_data.mark_saved(snapshot)
    assert project.dirty and doc.history.saved == ("first", "둘")
    doc.ui("history.undo")
    assert not project.dirty
    doc.ui("history.redo")
    revision = project.revision
    tool._detach_commands()
    assert not project.dirty and project.revision > revision
    restored = tool.bind_commands((), install=preview)
    assert restored.history.state == ("first", "둘")
    assert not restored.history.past and not restored.history.dirty


def test_reopened_tool_compares_against_the_published_record(tmp_path):
    app = session({ENTRY: ORIGINAL})
    tool = app.tools["Review"]
    doc = tool.bind_commands((), install=Mock())
    doc.ui("review.add", text="second")
    snapshot = app.project.capture(app, tmp_path / "notes.kproj")

    # The tool can reopen before the file job finishes replacing the old bytes.
    tool._detach_commands()
    reopened = tool.bind_commands((), install=Mock())
    assert reopened.history.state == ("first",)
    app.project.addon_data.mark_saved(snapshot)
    assert reopened.history.state == ("first",) and app.project.dirty
    reopened.ui("review.add", text="second")
    assert not app.project.dirty


def test_failed_encoding_keeps_original_record_and_dirty_state(tmp_path):
    encode = Mock(side_effect=[ValueError("bad note"), [float("nan")], ["valid"]])
    app = session({ENTRY: ORIGINAL}, encode=encode)
    doc = app.tools["Review"].bind_commands((), install=Mock())
    doc.ui("review.add", text="valid")
    path = tmp_path / "notes.kproj"
    for _ in range(2):
        with pytest.raises(ValueError, match=ENTRY):
            app.project.capture(app, path)
        assert app.project.dirty and app.project.addons[ENTRY] == ORIGINAL
    assert json.loads(app.project.capture(app, path).addons[ENTRY])["data"] == ["valid"]


def test_headless_project_never_decodes_addons(tmp_path):
    app = session({})
    app.project = Project()
    app.project.addon_data.prepare({ENTRY: ORIGINAL}, None)
    assert (
        app.project.capture(app, tmp_path / "headless.kproj").addons[ENTRY] == ORIGINAL
    )
