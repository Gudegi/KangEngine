"""Exercise editor registration without a graphics context."""

from importlib import util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kangengine import imgui

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from kangengine_editor.editor import Editor, parse_args
from kangengine_editor.workspaces import BUILTINS, WorkspaceError, registry


def make_editor(*args):
    app = Mock(args=parse_args(list(args)), _physics_preview_active=False,
               _editor_addons=[], _editor_addon_folders=[])
    app._video_capture.max_resolution = (640, 480)
    app._panel_layout.has_panel.side_effect = {
        "Scene", "Inspector", "Viewport", "Camera View", "Renderer Debug",
    }.__contains__
    return app


def test_addon_commands_follow_tool_lifetime():
    from kangengine_editor import EditorTool
    from kangengine_editor.commands import Commands

    pending = registry.Registration("review")
    pending.register_tool("Review", EditorTool)
    pending.register_command("Review", "review.set", lambda old, value: value,
                             label="Set score", schema={"value": "int"})
    with pytest.raises(ValueError, match="Duplicate"):
        pending.register_command("Review", "review.set", int, label="Invalid", schema={})
    with pytest.raises(ValueError, match="namespace"):
        pending.register_command("Review", "other.set", int, label="Invalid", schema={})

    app = SimpleNamespace(registry=registry.Registry(), commands=Commands())
    app.registry.include(pending)
    tool = EditorTool(app, "/Review")
    app.tools = {"Review": tool}
    scores, events = [], []
    doc = tool.bind_commands(0, install=scores.append)
    tool.on_change(events.append)
    doc.ui("review.set", value=3)
    assert tool.has_unsaved_edits()
    assert not app.commands.query("editor_documents")["documents"]
    doc.ui("history.undo")
    assert scores == [3, 0] and not tool.has_unsaved_edits()
    tool._detach_commands()
    assert app.commands.execute(doc.id, "review.set", {"value": 1})["code"] == "STALE_DOCUMENT"
    assert len(events) == 2


@pytest.mark.parametrize("remote", [False, True])
def test_addon_motion_commands_are_opt_in(remote):
    from kangengine.animation._editing.sample_motion import walking_clip
    from kangengine_editor import EditorTool, ui
    from kangengine_editor.commands import Commands

    app = SimpleNamespace(registry=registry.Registry(), commands=Commands())
    tool = EditorTool(app, "/Review")
    app.tools = {"Review": tool}
    shown = []
    motion = walking_clip()
    tool.sequencer.set_motion("Walk", motion.num_frames(), motion.fps())
    contacts = ui.MotionContacts(motion, tool.sequencer, remote=remote)

    def preview(clip):
        shown.append(clip)
        contacts.update(clip)

    mirror = ui.MotionMirror(motion, preview=preview, remote=remote)
    doc = tool.bind_commands(None, install=None, mirror=mirror, contacts=contacts)
    doc.ui("motion.set_contacts", enabled=True)
    original = contacts.mask.copy()
    doc.ui("motion.preview_mirror", enabled=True)
    assert (contacts.mask == original[:, ::-1]).all()
    assert shown == [mirror.mirrored()] and not tool.has_unsaved_edits()
    assert doc.exposed == remote
    if remote:
        ops = app.commands.query("editor_commands", document_id=doc.id)["commands"]
        assert set(ops) == {"motion.preview_mirror", "motion.export_mirrored", "motion.set_contacts"}
        info = app.commands.query("editor_inspect", document_id=doc.id)["state"]
        assert info["mirrored"] and len(info["contacts"]["probes"]) == 2
    tool._detach_commands()
    assert not app.commands.documents


def test_builtin_panel_and_workspace_order():
    app = make_editor("--workspace", "Rendering")
    Editor._setup_workspaces(app)
    calls = app._panel_layout.method_calls
    registrations = [(name, args[0], kw) for name, args, kw in calls if name != "has_panel"]
    panels = [
        "Motion Tools", "Timeline", "Physics Inspector", "Solver", "Retarget",
        "Pair Inspector", "Motion Output", "Recording", "Render Result", "Render Settings", "Render Output", "Add-ons",
    ]
    assert registrations == [
        *(("add_tool_panel", name, {}) for name in panels),
        ("add_workspace", "Layout", {}),
        ("add_workspace", "Animation", dict(left=("Motion Tools",), bottom="Timeline")),
        ("add_workspace", "Retarget", dict(
            left=("Retarget",), right=("Pair Inspector",), inspector=("Motion Output",), bottom="Timeline",
        )),
        ("add_workspace", "Simulation", dict(left=("Physics Inspector",))),
        ("add_workspace", "Rendering", dict(
            left=("Render Output", "Render Settings"), bottom="Timeline",
            preview=("Camera View", "Render Result"),
        )),
        ("select_workspace", "Rendering", {}),
    ]


@pytest.fixture
def addons(tmp_path, monkeypatch):
    directory = tmp_path / "addons"
    directory.mkdir()
    monkeypatch.setattr(registry, "ADDON_DIR", directory)
    monkeypatch.setattr(registry, "entry_points", lambda **kw: [])
    return directory


def installed(name="monitor", distribution="demo_tools"):
    dist = SimpleNamespace(name=distribution, version="1", locate_file=lambda _: "/site")
    module = SimpleNamespace(register=lambda editor: editor.register_panel("Demo", Mock()))
    return SimpleNamespace(name=name, value="demo.panel", dist=dist, load=Mock(return_value=module))


def test_folder_lifecycle_preserves_code_and_permissions(addons, tmp_path):
    root = tmp_path / "local_review"
    root.mkdir()
    marker = root / "imported"
    (root / "panel.py").write_text('name = "Review"\n')
    (root / "addon.py").write_text(
        'from .panel import name\n'
        'from pathlib import Path\n'
        'Path(__file__).with_name("imported").touch()\n'
        'def register(editor): editor.register_workspace(name)\n'
    )
    app = make_editor()
    Editor._setup_workspaces(app)
    session = app.registry
    session.add_folder(app, root)
    app._save_editor_addons.assert_called_once_with([], [str(root)])
    session.add_folder(app, root / ".")
    assert "already" in session.folder_message
    app._editor_addon_folders = [str(root)]
    Editor._setup_workspaces(app)
    session = app.registry
    assert session.addon_status(root.name) == "Off" and not marker.exists()
    session.set_enabled(app, root.name, True)
    assert session.addon_status(root.name) == "Starts on restart" and not marker.exists()
    app._editor_addons = list(session.saved)
    original = sys.path.copy()
    try:
        Editor._setup_workspaces(app)
        assert "Review" in app.registry.workspaces and marker.is_file()
        assert sys.path == original
        app._save_editor_addons.side_effect = [False, True]
        app.registry.remove_folder(app, root)
        assert app.registry.save_error and root in app.registry.folders and app.registry.saved
        app.registry.remove_folder(app, root)
        app._save_editor_addons.assert_called_with([], [])
        assert root not in app.registry.folders and (root / "panel.py").exists()
        assert "Review" in app.registry.workspaces
        assert app.registry.addon_status(root.name) == "Active until restart"
        app._save_editor_addons.side_effect = None
        replacement = tmp_path / "other" / root.name
        replacement.mkdir(parents=True)
        (replacement / "addon.py").write_text('raise AssertionError("must wait for restart")')
        app.registry.add_folder(app, replacement)
        assert not app.registry.saved
        assert app.registry.addon_status(root.name) == "Previous source active until restart"
        app.registry.set_enabled(app, root.name, True)
        assert app.registry.addon_status(root.name) == "Switches on restart"
        assert "Review" in app.registry.workspaces
    finally:
        sys.modules.pop("_ke_addon_local_review", None)
        sys.modules.pop("_ke_addon_local_review.panel", None)


def make_package(tmp_path, module):
    package = tmp_path / "src" / "demo"
    package.parent.mkdir()
    register = 'def register(editor): editor.register_workspace("Monitor")\n'
    if module == "demo":
        package.with_suffix(".py").write_text(register)
    else:
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "panel.py").write_text(register)
    (tmp_path / "pyproject.toml").write_text(
        f'[project.entry-points."kangengine.editor_addons"]\nmonitor = "{module}"\n'
    )
    return package


@pytest.mark.parametrize("module", ["demo", "demo.panel"])
def test_folder_package_loads_only_the_selected_source(addons, tmp_path, monkeypatch, module):
    package = make_package(tmp_path, module)
    point = installed()
    point.value = module
    monkeypatch.setattr(registry, "entry_points", lambda **kw: [point])
    monkeypatch.syspath_prepend(str(package.parent))
    app = make_editor("--enable-addon", "monitor")
    app._editor_addon_folders = [str(tmp_path)]
    try:
        Editor._setup_workspaces(app)
        point.load.assert_not_called()
        assert "Monitor" in app.registry.workspaces and not app.registry.saved
        assert len(app.registry.addons["monitor"]) == 1
    finally:
        sys.modules.pop("demo.panel", None)
        sys.modules.pop("demo", None)


def test_register_enabled_editable_source(addons, tmp_path, monkeypatch):
    package = make_package(tmp_path, "demo.panel")
    point = installed()
    monkeypatch.setattr(registry, "entry_points", lambda **kw: [point])
    monkeypatch.syspath_prepend(str(package.parent))
    app = make_editor()
    app._editor_addons = ["dist:demo-tools:monitor"]
    Editor._setup_workspaces(app)
    session = app.registry
    lookup = Mock(wraps=util.find_spec)
    monkeypatch.setattr(util, "find_spec", lookup)
    session.add_folder(app, tmp_path)
    key = f"folder:{tmp_path}:monitor"
    app._save_editor_addons.assert_called_once_with([key], [str(tmp_path)])
    app._editor_addons, app._editor_addon_folders = app._save_editor_addons.call_args.args
    assert session.addon_status("monitor") == "Active"
    session.set_enabled(app, "monitor", False)
    assert session.addon_status("monitor") == "Active until restart"
    session.set_enabled(app, "monitor", True)
    lookup.assert_called_once_with("demo")
    monkeypatch.setattr(registry, "entry_points", lambda **kw: [])
    try:
        Editor._setup_workspaces(app)
        assert app.registry.addon_status("monitor") == "Active"
        assert "Monitor" in app.registry.workspaces
    finally:
        sys.modules.pop("demo.panel", None)
        sys.modules.pop("demo", None)


def test_repair_missing_entry_without_importing(addons, tmp_path):
    package = make_package(tmp_path, "demo.panel")
    (package / "__init__.py").write_text('raise AssertionError("unexpected import")')
    (package / "panel.py").unlink()
    app = make_editor()
    app._editor_addons = [f"folder:{tmp_path}:monitor"]
    app._editor_addon_folders = [str(tmp_path)]
    Editor._setup_workspaces(app)
    session = app.registry
    assert tmp_path in session.folder_errors and "monitor" in session.errors
    session.add_folder(app, tmp_path)
    assert "demo.panel" in session.folder_message
    app._save_editor_addons.assert_not_called()
    (package / "panel.py").touch()
    session.add_folder(app, tmp_path)
    assert not session.folder_errors and not session.errors
    assert session.addon_status("monitor") == "Starts on restart"
    assert "demo" not in sys.modules


def test_missing_duplicate_and_broken_folders_are_isolated(addons, tmp_path):
    root = tmp_path / "broken"
    root.mkdir()
    app = make_editor()
    Editor._setup_workspaces(app)
    session = app.registry
    session.add_folder(app, root)
    assert session.folder_message and not session.folders
    (root / "addon.py").write_text("raise SystemExit('broken code')\n")
    app._save_editor_addons.return_value = False
    session.add_folder(app, root)
    assert session.save_error and not session.folders
    app._save_editor_addons.return_value = True
    session.add_folder(app, root)
    other = tmp_path / "other" / "broken"
    other.mkdir(parents=True)
    (other / "addon.py").write_text("raise AssertionError('wrong source')\n")
    session.add_folder(app, other)
    assert "already registered" in session.folder_message
    session.set_enabled(app, "broken", True)
    app._editor_addons = list(session.saved)
    app._editor_addon_folders = [str(root)]
    Editor._setup_workspaces(app)
    assert app.registry.errors == {"broken": "broken code"}
    assert "_ke_addon_broken" not in sys.modules
    root.rename(tmp_path / "moved")
    app._editor_addon_folders.append(str(other))
    Editor._setup_workspaces(app)
    assert root in app.registry.folder_errors and not app.registry.errors
    assert app.registry.addon_status("broken") == "Off"
    app.registry.remove_folder(app, root)
    app._save_editor_addons.assert_called_with([], [str(other)])


def test_installed_permissions_follow_source_not_just_id(addons, monkeypatch):
    point = installed()
    discover = Mock(return_value=[point])
    monkeypatch.setattr(registry, "entry_points", discover)
    app = make_editor()
    app._editor_addons = ["monitor"]
    Editor._setup_workspaces(app)
    discover.assert_called_once_with(group="kangengine.editor_addons")
    point.load.assert_not_called()
    app.registry.set_enabled(app, "monitor", True)
    app._save_editor_addons.assert_called_with(["dist:demo-tools:monitor"])
    app._editor_addons = sorted(app.registry.saved)
    Editor._setup_workspaces(app)
    point.load.assert_called_once()
    app.registry.panels["Demo"].draw.assert_not_called()

    other = installed(distribution="other")
    discover.return_value = [other]
    Editor._setup_workspaces(app)
    other.load.assert_not_called()
    discover.return_value = []
    Editor._setup_workspaces(app)
    assert app.registry.addon_status("monitor") == "Missing"
    app.registry.set_enabled(app, "monitor", False)
    assert not app.registry.saved


def test_conflicts_and_failed_tools_do_not_publish_partial_registrations(addons, monkeypatch):
    (addons / "monitor.py").write_text('raise AssertionError("must stay disabled")')
    conflict, broken, good = installed(), installed("broken"), installed("good")
    def fail(stage):
        stage.register_tool("Tool", Mock())
        stage.register_tool("Edit", Mock())
    broken.load.return_value.register = fail
    monkeypatch.setattr(registry, "entry_points", lambda **kw: [conflict, broken, good])
    app = make_editor("--enable-addon", "monitor", "--enable-addon", "broken", "--enable-addon", "good")
    Editor._setup_workspaces(app)
    conflict.load.assert_not_called()
    assert "Multiple" in app.registry.errors["monitor"]
    assert "Duplicate tool" in app.registry.errors["broken"]
    assert not app.registry.tools and set(app.registry.loaded) == {"good"}
    assert app.registry.saved == set()


def test_only_enabled_local_modules_run_in_id_order(addons):
    marker = addons.parent / "executed"
    code = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
    for path in (addons / "_private.py", addons / "disabled.py", addons.parent / "outside.py"):
        path.write_text(code)
    (addons / "a.py").write_text(
        'def register(editor):\n'
        '    editor.register_workspace("Monitor", left=("Stats",), bottom="Timeline")\n'
        '    editor.register_panel("Stats", lambda app: app.report(app.timeline_frame()))\n'
    )
    (addons / "b.py").write_text(
        'def register(editor):\n'
        '    editor.register_workspace("Camera", left=("Render Output",), preview=("Camera View",))\n'
    )
    app = make_editor(
        "--enable-addon", "b", "--enable-addon", "a", "--enable-addon", "a",
        "--enable-addon", "../outside", "--workspace", "Monitor",
    )
    Editor._setup_workspaces(app)
    assert app.registry.addon_ids == ["../outside", "a", "b", "disabled"]
    assert "../outside" not in app.registry.addons
    assert list(app.registry.workspaces)[-2:] == ["Monitor", "Camera"]
    assert app.registry.panels["Stats"].owner == "a"
    assert app.registry.workspaces["Camera"].owner == "b"
    assert set(app.registry.errors) == {"../outside"}
    assert app.registry.addon_status("a") == "Active until restart"
    assert app.registry.addon_status("disabled") == "Off"
    assert app.registry.addon_status("../outside") == "Missing"
    assert not marker.exists()
    app._panel_layout.select_workspace.assert_called_once_with("Monitor")
    app.timeline_frame.return_value = 7
    Editor._draw_panel(app, "Stats")
    app.report.assert_called_once_with(7)

    other = make_editor()
    Editor._setup_workspaces(other)
    assert "Stats" not in other.registry.panels
    assert "Monitor" not in other.registry.workspaces
    assert not marker.exists()


@pytest.mark.parametrize("invalid", [
    'raise RuntimeError("registration failed")',
    'editor.register_panel("Half", print)',
    'editor.register_panel("Timeline", print)',
    'editor.register_panel("Camera View", print)',
    'editor.register_panel("Other", print)',
    'editor.register_workspace("Layout")',
    'editor.register_workspace("Broken", left=("Unknown",))',
    'editor.register_workspace("Broken", left=("Other",))',
    'editor.register_workspace("Broken", left=("Half",), bottom="Half")',
    'editor.register_workspace("Broken", preview=("Half",))',
    'editor.register_workspace("Broken", left=("Timeline",), preview=("Half",), hidden=("Half",))',
])
def test_failed_registration_leaves_no_native_panels(addons, invalid):
    (addons / "a.py").write_text(
        'def register(editor):\n    editor.register_panel("Other", print)\n'
    )
    (addons / "bad.py").write_text(
        'def register(editor):\n'
        '    editor.register_panel("Half", print)\n'
        '    editor.register_workspace("Partial")\n'
        f'    {invalid}\n'
    )
    (addons / "c.py").write_text(
        'def register(editor):\n    editor.register_workspace("Last")\n'
    )
    app = make_editor("--enable-addon", "a", "--enable-addon", "bad", "--enable-addon", "c")
    Editor._setup_workspaces(app)
    assert set(app.registry.errors) == {"bad"}
    assert app.registry.addon_status("bad") == "Error"
    panels = [call.args[0] for call in app._panel_layout.add_tool_panel.call_args_list]
    tabs = [call.args[0] for call in app._panel_layout.add_workspace.call_args_list]
    assert panels == [*BUILTINS.panels, "Other"]
    assert tabs == [*BUILTINS.workspaces, "Last"]


def test_unavailable_starting_tab_fails_before_native_registration(addons, capsys):
    (addons / "broken.py").write_text('raise ImportError("missing dependency")')
    (addons / "empty.py").touch()
    app = make_editor("--workspace", "Missing", "--enable-addon", "broken", "--enable-addon", "empty")
    with pytest.raises(WorkspaceError, match="Missing.*Layout.*Rendering"):
        Editor._setup_workspaces(app)
    app._panel_layout.add_tool_panel.assert_not_called()
    app._panel_layout.add_workspace.assert_not_called()
    assert set(app.registry.errors) == {"broken", "empty"}
    assert "missing dependency" in capsys.readouterr().err


def test_help_and_non_editor_commands_skip_discovery(monkeypatch):
    def forbidden(*args):
        pytest.fail("Unexpected add-on discovery")

    monkeypatch.setattr(registry.Registry, "_load_addons", forbidden)
    with pytest.raises(SystemExit) as help_exit:
        parse_args(["--enable-addon", "sample", "--help"])
    assert help_exit.value.code == 0
    for args in (
        ["--workspace", "Missing", "--headless", "--screenshot", "frame.png"],
        ["--enable-addon", "sample", "--headless", "--screenshot", "frame.png"],
        ["--studio", "--enable-addon", "sample", "--renderer", "ovrtx"],
    ):
        with pytest.raises(SystemExit) as error:
            parse_args(args)
        assert error.value.code == 2


def test_missing_directory_keeps_builtin_tabs(addons):
    addons.rmdir()
    app = make_editor()
    Editor._setup_workspaces(app)
    assert not app.registry.addons
    app._panel_layout.select_workspace.assert_called_once_with("Layout")


def test_saved_and_temporary_enablement_are_independent(addons):
    for name in ("one", "two"):
        (addons / f"{name}.py").write_text(
            f'def register(editor):\n    editor.register_workspace("{name}")\n'
        )
    app = make_editor("--enable-addon", "two")
    app._editor_addons = ["one", "removed"]
    Editor._setup_workspaces(app)
    session = app.registry
    assert set(session.loaded) == {"one", "two"}
    assert set(session.errors) == {"removed"}
    app._save_editor_addons.assert_not_called()

    app._save_editor_addons.side_effect = [False, True]
    session.set_enabled(app, "removed", False)
    assert session.save_error and session.saved == {"one", "removed"}
    session.set_enabled(app, "removed", False)
    app._save_editor_addons.assert_called_with(["one"])
    assert not session.save_error and session.saved == {"one"}
    assert set(session.loaded) == {"one", "two"}


def test_workspace_from_preferences_validated_after_loading(addons):
    path = addons / "preview.py"
    path.write_text('def register(editor):\n    editor.register_workspace("Preview")\n')
    app = make_editor("--workspace", "Preview")
    app._editor_addons = ["preview"]
    Editor._setup_workspaces(app)
    app._panel_layout.select_workspace.assert_called_once_with("Preview")
    path.unlink()
    other = make_editor("--workspace", "Preview")
    other._editor_addons = ["preview"]
    with pytest.raises(WorkspaceError, match="Preview.*Layout"):
        Editor._setup_workspaces(other)
    other._panel_layout.add_tool_panel.assert_not_called()


def test_tool_reset_keeps_addon_errors_until_the_scene_changes(addons):
    (addons / "monitor.py").write_text(
        'def register(editor): editor.register_panel("Monitor", print)\n'
    )
    app = make_editor("--enable-addon", "monitor")
    Editor._setup_workspaces(app)
    session = app.registry
    session.panel_errors.update({"Motion Tools": "Bad clip", "Monitor": "No data"})
    session.clear_tool_errors()
    assert session.panel_errors == {"Monitor": "No data"}
    assert list(session.addon_errors("monitor")) == ["Monitor: No data"]
    session.notify(app, "on_scene_replaced")
    assert not session.panel_errors


def test_scene_failure_blocks_only_its_own_panels_until_recovery(addons, monkeypatch):
    (addons / "preview.py").write_text(
        'def register(editor):\n'
        '    editor.register_panel("Preview", lambda app: app.preview())\n'
        'def on_scene_replaced(app): app.reset_preview()\n'
        'def on_close(app): app.release_preview()\n'
    )
    (addons / "stats.py").write_text(
        'def register(editor): editor.register_panel("Stats", lambda app: app.stats())\n'
    )
    app = make_editor("--enable-addon", "preview", "--enable-addon", "stats")
    Editor._setup_workspaces(app)
    session = app.registry
    app.reset_preview.side_effect = [RuntimeError("stale preview"), None, RuntimeError("again")]
    message = Mock()
    monkeypatch.setattr(imgui, "text_wrapped", message)

    session.notify(app, "on_scene_replaced")
    assert session.addon_status("preview") == "Error"
    Editor._draw_panel(app, "Preview")
    Editor._draw_panel(app, "Stats")
    app.preview.assert_not_called()
    app.stats.assert_called_once()
    assert "stale preview" in message.call_args.args[0]

    session.notify(app, "on_scene_replaced")
    assert session.addon_status("preview") == "Active until restart" and not session.errors
    Editor._draw_panel(app, "Preview")
    app.preview.assert_called_once()
    session.notify(app, "on_scene_replaced")
    session.notify(app, "on_close")
    app.release_preview.assert_called_once()


def test_bad_hooks_do_not_block_other_modules(addons):
    (addons / "broken.py").write_text(
        'def register(editor): pass\n'
        'def on_close(editor): raise RuntimeError("release failed")\n'
    )
    (addons / "good.py").write_text(
        'def register(editor): pass\n'
        'def on_close(editor): editor.release_resource()\n'
    )
    app = make_editor("--enable-addon", "broken", "--enable-addon", "good")
    Editor._setup_workspaces(app)
    app.registry.notify(app, "on_close")
    assert "release failed" in app.registry.errors["broken"]
    app.release_resource.assert_called_once_with()
