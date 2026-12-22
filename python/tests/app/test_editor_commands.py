"""Exercise one command path from direct edits, UI and serialized automation."""

from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from kangengine._edit_history import EditHistory
from kangengine.animation._editing.sample_motion import walking_clip

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from kangengine_editor.animation.motion_editor import MotionDocument, MotionEditor
from kangengine_editor.commands import Command, Commands, _EVENT_LIMIT


def request(doc, command, args, request_id="req"):
    return dict(app_session_id="app", request_id=request_id, command=command, args=args,
                document_id=doc.id, expected_revision=doc.history.revision)


def test_motion_transaction_and_replay(tmp_path, monkeypatch):
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    doc = editor.command_doc
    commands = doc.session
    h = doc.history
    doc.ui("motion.put_keys", keys=[
        dict(frame=f, channel=3, value=[1, 0, 0, 0]) for f in (12, 18)
    ])
    editor.document.save(tmp_path / "saved.npz")
    assert not h.dirty
    move = request(doc, "motion.move_keys", dict(
        keys=[dict(kind="pose", frame=12, channel=3)], delta_frames=4
    ))
    receipt = commands.remote("app", move)
    assert receipt["changes"] == [
        dict(kind="pose", channel=3, before_frame=12, after_frame=16)
    ]
    assert h.dirty and editor.result.edits is h.state
    assert commands.remote("app", move) == receipt
    assert h.revision == 2
    result = editor.result
    with monkeypatch.context() as patch:
        patch.setattr(doc, "prepare", Mock(side_effect=ValueError("IK failed")))
        failure = commands.execute(doc.id, "history.undo")
        assert failure["code"] == "EVALUATION_FAILED"
    assert h.revision == 2 and not h.future and editor.result is result
    undo = commands.remote("app", request(doc, "history.undo", {}, "undo"))
    assert undo["transaction_id"] == receipt["transaction_id"]
    assert not h.dirty and h.revision == 3
    assert commands.remote("app", dict(move, request_id="late"))["code"] == "REVISION_CONFLICT"

    collision = dict(command="motion.move_keys", args=dict(move["args"], delta_frames=6))
    batch = [dict(command="motion.set_solver", args=dict(lock_root=False)), collision]
    rejected = commands.execute(doc.id, "history.batch", {"commands": batch})
    assert rejected["item_index"] == 1 and h.state.lock_root and h.future
    doc.ui("history.redo")
    assert h.state.key(16, 3)
    doc.ui("history.undo")
    doc.ui("motion.set_solver", smoothing=4)
    assert not h.future and h.dirty
    with pytest.raises(ValueError):
        editor.document.save(tmp_path / "bad.bvh")
    assert h.dirty
    reopened = MotionDocument.load(tmp_path / "saved.npz")
    assert not reopened.history.past and reopened.edits.key(12, 3)


def test_round_trip_move_preserves_save_point_and_redo():
    editor = MotionEditor(Mock(), MotionDocument(walking_clip()))
    doc = editor.command_doc
    doc.ui("motion.put_keys", keys=[
        dict(frame=frame, channel=3, value=[1, 0, 0, 0]) for frame in (12, 18)
    ])
    doc.saved()
    doc.ui("motion.set_solver", smoothing=4)
    doc.ui("history.undo")
    revision = doc.history.revision
    result = editor.result
    commands = [
        dict(command="motion.move_keys", args=dict(
            keys=[dict(kind="pose", frame=frame, channel=3)], delta_frames=delta
        ))
        for frame, delta in ((12, 4), (16, -4))
    ]
    assert doc.ui("history.batch", commands=commands)["status"] == "unchanged"
    assert doc.history.revision == revision and not doc.history.dirty
    assert editor.result is result and doc.history.future
    for item in commands:
        doc.ui(item["command"], **item["args"])
    assert not doc.history.dirty


def test_listener_order_and_document_lifetime():
    commands = Commands()
    doc = commands.open("test", 0, {"inc": Command("Increase", {}, lambda state: state + 1)})
    seen = []

    def follow(event):
        if event["revision"] == 1:
            doc.ui("inc")

    remove = commands.subscribe(follow)
    commands.subscribe(lambda event: seen.append(event["revision"]))
    doc.ui("inc")
    remove()
    assert seen == [1, 2]
    commands.close(doc.name)
    assert commands.execute(doc.id, "inc")["code"] == "STALE_DOCUMENT"


def test_batch_prepares_once_and_rejects_request_id_reuse():
    commands = Commands()
    prepare = Mock(side_effect=lambda value: value)
    doc = commands.open("test", 0, {
        "add": Command("Add", {"delta": "int"}, lambda state, delta: state + delta, remote=True),
    }, prepare=prepare)
    batch = request(doc, "history.batch", dict(commands=[
        dict(command="add", args=dict(delta=delta)) for delta in (1, 2, 3)
    ]))
    receipt = commands.remote("app", batch)
    prepare.assert_called_once_with(6)
    assert receipt["revision"] == 1 and len(doc.history.past) == 1
    with pytest.raises(ValueError, match="Request ID"):
        commands.remote("app", request(doc, "history.undo", {}))
    assert doc.ui("add", delta=0)["status"] == "unchanged"
    assert prepare.call_count == 1 and doc.history.revision == 1
    doc.ui("history.undo")
    assert doc.history.state == 0 and not doc.history.dirty


def test_expired_cursor_and_private_documents():
    commands = Commands()
    doc = commands.open("test", 0, {"inc": Command("Add", {}, lambda state: state + 1, remote=True)})
    for _ in range(_EVENT_LIMIT):
        doc.ui("inc")
    private = commands.open("private", 0, {})
    page = commands.query("editor_changes", after=1, limit=2)
    assert page["gap"] and len(page["events"]) == 2
    cursor = page["cursor"]
    assert cursor == page["events"][-1]["event_id"]
    rest = commands.query("editor_changes", after=cursor, limit=_EVENT_LIMIT)
    assert not rest["gap"] and rest["cursor"] == rest["latest"]
    assert rest["events"][0]["event_id"] == cursor + 1
    assert all(event["document_id"] == doc.id for event in rest["events"])
    assert commands.changes(after=rest["latest"] - 1)["events"][0]["document_id"] == private.id


def test_mixed_addon_does_not_publish_local_changes():
    commands = Commands()
    doc = commands.open("test", 0, {
        "local": Command("Private", {}, lambda state: 1),
        "public": Command("Shared", {}, lambda state: 2, remote=True),
    })
    doc.ui("local")
    info = commands.query("editor_commands", document_id=doc.id)
    assert "public" in info["commands"] and "local" not in info["commands"]
    assert info["undo"] is None and "history.undo" not in info["commands"]
    assert not commands.query("editor_changes")["events"]
    assert commands.remote("app", request(doc, "history.undo", {}))["code"] == "UNAVAILABLE"


def test_history_prunes_whole_entries_without_losing_save_point():
    history = EditHistory(0, budget=1)
    history.commit(1)
    history.saved = history.state
    history.commit(2)
    history.commit(3)
    assert len(history.past) == 1
    history.undo()
    assert history.state == 2 and history.dirty
    history.commit(1)
    assert not history.dirty and not history.future
