"""Round-trip annotations through real editor sessions with the owner disabled."""

import json
from unittest.mock import patch

import numpy as np

import kangengine as ke
from editor_workspace_smoke import finish_project, open_addons, run_session
from remote_ui_smoke import click_button, isolated_preferences
from kangengine_editor.project_io import read_project
from kangengine_editor.workspaces import registry


ENTRY = "addons/review/annotations.json"
ADDON = """
from kangengine_editor import EditorTool


class Review(EditorTool):
    def setup(self):
        self.sequencer.set_motion("Review", 10, 30)
        self.label = ""
        self.bind_commands((), prepare=" / ".join, install=self.display)

    def display(self, label):
        self.label = label


def encode(state):
    if "fail" in state:
        raise ValueError("cannot encode this note")
    return list(state)


def register(registration):
    registration.register_tool("Review", Review)
    registration.register_command(
        "Review", "review.add", lambda old, text: (*old, text),
        label="Add annotation", schema={"text": "string"},
    )
    registration.register_project_data(
        "Review", key="annotations", version=1,
        encode=encode, decode=lambda version, data: tuple(data),
    )
"""


def records(path):
    with path.open("rb") as stream:
        return read_project(stream).addons


def create(app, path):
    tool = app.open_tool("Review")
    doc = tool.command_doc
    doc.ui("review.add", text="첫 번째")
    assert "Review" in app.unsaved_documents() and app.project.dirty
    app.save_project(path)
    doc.ui("review.add", text="second")
    finish_project(app)
    assert json.loads(records(path)[ENTRY]) == {"version": 1, "data": ["첫 번째"]}
    assert tool.has_unsaved_edits() and app.project.dirty
    doc.ui("history.undo")
    assert not app.project.dirty
    doc.ui("history.redo")

    original = path.read_bytes()
    doc.ui("review.add", text="fail")
    with np.testing.assert_raises_regex(ValueError, "cannot encode this note"):
        app.save_project()
    assert path.read_bytes() == original and app.project.dirty and not app.files.job
    doc.ui("history.undo")

    # A project Save from the unsaved prompt must include the inactive tool.
    app.activate("Viewer")
    app.files.request("new")
    with patch.object(ke.imgui, "_project_prompt", return_value="Save") as prompt:
        app.update_and_draw()
        finish_project(app)
        app.update_and_draw()
        finish_project(app)
    assert "Save" in prompt.call_args.args[1]
    assert not app.project.path and not app.tools and not app.project.dirty
    assert json.loads(records(path)[ENTRY])["data"] == ["첫 번째", "second"]


def copy_disabled(app, source, copy):
    assert ENTRY in app.project.addon_data.unavailable
    assert "Review" not in app.registry.tools
    app.save_project(copy)
    finish_project(app)
    assert records(copy) == records(source)


def restore(app, path):
    assert "Review" not in app.tools and not app.project.addon_data.unavailable
    tool = app.open_tool("Review")
    assert tool.label == "첫 번째 / second"
    assert not tool.command_doc.history.past and not app.project.dirty
    tool.command_doc.ui("review.add", text="discard")
    app.close_tool("Review", discard=True)
    assert app.open_tool("Review").label == "첫 번째 / second"
    assert not app.project.dirty and app.project.path == path

    # Rebinding during publication keeps the displayed draft independent of disk.
    app.tools["Review"].command_doc.ui("review.add", text="third")
    app.save_project()
    app.close_tool("Review", discard=True)
    reopened = app.open_tool("Review")
    finish_project(app)
    assert reopened.label == "첫 번째 / second" and app.project.dirty
    reopened.command_doc.ui("review.add", text="third")
    assert not app.project.dirty


def remove(app, path):
    app.files.save(None, omit=ENTRY)
    assert app.files.cancel()
    assert ENTRY in app.project.addon_data.unavailable and ENTRY in records(path)
    open_addons(app, brand=True)
    click_button(app, f"Remove saved data...##{ENTRY}")
    click_button(app, f"Cancel##{ENTRY}")
    assert ENTRY in records(path)
    click_button(app, f"Remove saved data...##{ENTRY}")
    click_button(app, f"Remove and save##{ENTRY}")
    finish_project(app)
    assert not app.project.addon_data.unavailable and not records(path)


def main():
    with (
        isolated_preferences(font_size=14) as directory,
        patch.object(registry, "ADDON_DIR", directory),
    ):
        (directory / "review.py").write_text(ADDON, encoding="utf-8")
        source = directory / "review.kproj"
        copy = directory / "copy.kproj"
        enabled = ["--enable-addon", "review"]
        run_session(enabled, create, source)
        with patch.object(
            registry.Source, "load", side_effect=AssertionError("disabled")
        ) as load:
            run_session([str(source)], copy_disabled, source, copy)
            load.assert_not_called()
        run_session([str(copy), *enabled], restore, copy)
        run_session([str(copy)], remove, copy)
        assert ENTRY in records(source)

        if ke.scene.has_usd_support():
            from editor_usd_layer_smoke import PART, SOURCE

            usd = directory / "base.usda"
            usd.write_text(SOURCE)
            (directory / "part.usda").write_text(PART)
            linked = directory / "linked.kproj"
            run_session([str(usd), *enabled], create, linked)
            run_session([str(linked), *enabled], restore, linked)
            assert usd.read_text() == SOURCE


if __name__ == "__main__":
    main()
