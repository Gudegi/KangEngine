"""Exercise locally authorized project saves through the loopback MCP adapter."""

import asyncio
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

import kangengine as ke
from kangengine.adapters.mcp import McpServer
from kangengine.animation._editing.sample_motion import walking_clip
from kangengine.exports import save_motion_bvh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rendering/webgpu"))
from editor_project_actions_smoke import menu
from editor_workspace_smoke import finish_project, run_session
from remote_ui_smoke import isolated_preferences
from kangengine_editor import project_files


def request(info, key):
    scene = next(doc for doc in info["documents"] if doc["name"] == "Scene")
    project = info["project"]
    return dict(
        app_session_id=info["app_session_id"],
        document_id=scene["document_id"],
        expected_revision=scene["revision"],
        request_id=key,
        command="project.save",
        args=dict(
            project_id=project["project_id"],
            expected_project_revision=project["revision"],
        ),
    )


async def exercise(app, directory, client):
    async def call(name, **args):
        # The HTTP client yields while the owner thread advances real editor frames.
        task = asyncio.create_task(client.call_tool(name, args))
        while not task.done():
            app.update_and_draw()
            await asyncio.sleep(0.003)
        result = task.result().structured_content
        assert str(directory) not in json.dumps(result), result
        return result

    async def poll(receipt, status="completed"):
        assert receipt["status"] == "started", receipt
        for _ in range(32):
            job = await call("editor_job", job_id=receipt["job_id"])
            if job["status"] != "running":
                assert job["status"] == status, job
                return job
        raise AssertionError(job)

    unsaved = await call("editor_documents")
    assert not unsaved["project"]["has_destination"]
    path = directory / "private.kproj"
    edit = app.open_motion()
    app.save_project(path)
    finish_project(app)
    initial = await call("editor_documents")
    assert initial["project"]["allowed_operations"] == []
    denied = await call("editor_execute", **request(initial, "denied"))
    assert denied["code"] == "UNAVAILABLE"
    assert not (await call("engine_status"))["capabilities"]["project_save"]
    menu(app, "Allow MCP Project Save")
    assert (await call("engine_status"))["capabilities"]["project_save"]
    before = await call("editor_documents")
    stale = request(before, "stale")
    commands = await call("editor_commands", document_id=stale["document_id"])
    assert "project.save" in commands["commands"]

    edit.command_doc.ui("motion.set_solver", lock_root=False)
    app.close_motion()
    info = await call("editor_documents")
    assert info["project"]["dirty"] and not any(
        d["name"] == "Edit" for d in info["documents"]
    )
    assert request(info, "new")["expected_revision"] == stale["expected_revision"]
    assert (await call("editor_execute", **stale))["code"] == "REVISION_CONFLICT"

    # Independent retarget work must neither block nor be saved by project.save.
    motion = save_motion_bvh(directory / "walk.bvh", walking_clip())
    angle = app.open_retarget("Angle", source_path=motion, target_path=motion)
    angle._auto_map_joints()
    assert angle.has_unsaved_edits()
    app.activate("Edit")
    info = await call("editor_documents")
    save = request(info, "capture")
    for key, change, code in (
        ("scene", dict(expected_revision=-1), "REVISION_CONFLICT"),
        ("project", dict(args=dict(save["args"], project_id="other")), "STALE_PROJECT"),
        (
            "extra",
            dict(args=dict(save["args"], path="another.kproj")),
            "INVALID_ARGUMENT",
        ),
        (
            "batch",
            dict(
                command="history.batch",
                args=dict(commands=[dict(command="project.save", args=save["args"])]),
            ),
            "INVALID_ARGUMENT",
        ),
    ):
        result = await call("editor_execute", **dict(save, request_id=key, **change))
        assert result["code"] == code, result

    def edit_during_save(event):
        if event.get("request_id") == "capture" and event["status"] == "started":
            edit.command_doc.ui("motion.set_solver", lock_root=True)

    remove = app.commands.subscribe(edit_during_save)
    receipt = await call("editor_execute", **save)
    remove()
    job = await poll(receipt)
    assert job["captured_project_revision"] == info["project"]["revision"]
    assert (
        job["project_revision"] > job["captured_project_revision"]
        and job["project_dirty"]
    )
    assert angle.has_unsaved_edits() and edit.edits.lock_root
    assert await call("editor_execute", **save) == receipt
    changed = dict(save, expected_revision=-1)
    assert (await call("editor_execute", **changed))["error"][
        "code"
    ] == "INVALID_ARGUMENT"

    events = (await call("editor_changes", limit=200))["events"]
    remote = [e for e in events if e.get("request_id") == "capture"]
    assert [e["status"] for e in remote] == ["started", "completed"], remote
    assert all(e["origin"] == "mcp" and e["job_id"] == job["job_id"] for e in remote)

    # Never disclose filesystem failures in the job or change stream.
    original = path.read_bytes()
    failure = request(await call("editor_documents"), "failure")
    with patch.object(project_files, "publish_steps", side_effect=OSError(str(path))):
        await poll(await call("editor_execute", **failure), "failed")
    assert path.read_bytes() == original and app.project.dirty
    await call("editor_changes", limit=200)
    app.files.error = ""

    copy = directory / "other.kproj"
    app.save_project(copy)
    finish_project(app)
    assert not (await call("editor_documents"))["project"]["allowed_operations"]
    assert await call("editor_execute", **save) == receipt
    menu(app, "Allow MCP Project Save")
    assert (await call("editor_execute", **dict(failure, request_id="old-path")))[
        "code"
    ] == "REVISION_CONFLICT"
    app.files.open(path, discard={"Angle"})
    finish_project(app)
    reopened = await call("editor_documents")
    assert not reopened["project"]["allowed_operations"]
    assert not app.tools["Edit"].edits.lock_root
    assert (await call("editor_execute", **dict(save, request_id="closed")))[
        "code"
    ] == "STALE_DOCUMENT"
    assert await call("editor_execute", **save) == receipt

    if ke.scene.has_usd_support():
        from editor_usd_layer_smoke import CAMERA, PART, SOURCE

        source = directory / "original.usda"
        source.write_text(SOURCE)
        (directory / "part.usda").write_text(PART)
        app.open_project(source)
        finish_project(app)
        linked = directory / "linked.kproj"
        app.save_project(linked)
        finish_project(app)
        menu(app, "Allow MCP Project Save")
        app.scene_edits.doc.ui("scene.set_state", path=CAMERA, visible=False)
        current = request(await call("editor_documents"), "linked")
        assert not (await poll(await call("editor_execute", **current)))[
            "project_dirty"
        ]
        app.open_project(linked)
        finish_project(app)
        assert not app.scene.get_prim_at_path(CAMERA).is_visible()
        assert (
            source.read_text() == SOURCE
            and (directory / "part.usda").read_text() == PART
        )


async def connect(app, directory, server):
    async with httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {server.token}"}
    ) as http:
        async with Client(
            streamable_http_client(server.url, http_client=http), cache=None
        ) as client:
            await exercise(app, directory, client)


def check(app, directory):
    with McpServer(app.automation, port=0) as server:
        asyncio.run(connect(app, directory, server))


if __name__ == "__main__":
    with (
        isolated_preferences(font_size=14) as directory,
        patch.dict(os.environ, KANGENGINE_MCP_TOOLS="editor"),
    ):
        run_session(["--workspace", "Layout"], check, directory, width=1280)
