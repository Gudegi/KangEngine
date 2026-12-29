"""Collect panel and workspace declarations before changing the native layout."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
import re
import runpy
import sys
from typing import TYPE_CHECKING, Callable
import weakref

from ..commands import Command
from .folders import ADDON_ID, ENTRY_GROUP, Folder

if TYPE_CHECKING:
    from ..editor import Editor
    from ..tool import EditorTool

ADDON_DIR = Path(__file__).resolve().parents[1] / "addons"


@dataclass(frozen=True)
class Source:
    key: str
    description: str
    origin: Path | EntryPoint | Folder
    aliases: frozenset[str] = frozenset()

    def enabled(self, saved):
        return self.key in saved or not self.aliases.isdisjoint(saved)

    def load(self):
        if isinstance(self.origin, Path):
            package = __package__.rpartition(".")[0]
            return runpy.run_path(str(self.origin), run_name=f"{package}.addons.{self.key}")
        return vars(self.origin.load())


def _discover():
    for path in ADDON_DIR.glob("*.py"):
        if not path.name.startswith("_") and ":" not in path.stem and path.is_file() and not path.is_symlink():
            yield path.stem, Source(path.stem, str(path), path)
    for point in entry_points(group=ENTRY_GROUP):
        dist = point.dist
        name = re.sub(r"[-_.]+", "-", dist.name).lower()
        if ADDON_ID.fullmatch(point.name):
            yield point.name, Source(
                f"dist:{name}:{point.name}",
                f"{dist.name} {dist.version} · {point.value} · {dist.locate_file('')}", point,
            )


class WorkspaceError(ValueError):
    """The requested tab is absent from this editor session."""


@dataclass(frozen=True)
class Panel:
    owner: str
    draw: Callable
    menu_order: int


@dataclass(frozen=True)
class Workspace:
    owner: str
    options: dict


def _check_name(name):
    # Native lookup uses C strings and ImGui reserves ## for hidden IDs.
    if not isinstance(name, str) or not name.strip() or "\0" in name or "##" in name:
        raise ValueError(f"Invalid name: {name!r}")


class Registration:
    """Stage one module's declarations without exposing the editor or its layout."""

    def __init__(self, owner):
        self.owner = owner
        self.tools = {}
        self.commands = {}
        self.project_data = {}
        self.panels = {}
        self.workspaces = {}

    def register_panel(self, name: str, draw: Callable[[Editor], None], *, menu_order: int = 0) -> None:
        _check_name(name)
        if name in self.panels:
            raise ValueError(f"Duplicate panel: {name}")
        if not callable(draw):
            raise TypeError(f"Panel {name} needs a draw callback")
        self.panels[name] = Panel(self.owner, draw, menu_order)

    def register_tool(self, name: str, factory: Callable[..., EditorTool]) -> None:
        _check_name(name)
        if name in self.tools or name in ("Viewer", "Edit", "Angle", "IK", "Scene"):
            raise ValueError(f"Duplicate tool: {name}")
        if not callable(factory):
            raise TypeError(f"Tool {name} needs a factory")
        self.tools[name] = (self.owner, factory)

    def register_project_data(self, tool, *, key, version, encode, decode, remote_save=False):
        """Persist the immutable command state of one declared tool.

        The owner and key identify the record across tool renames. Decode receives
        the stored version and JSON data before the tool creates its preview.
        Edited records block MCP saves unless the owner opts in with remote_save=True.
        """
        from ..project_addons import ProjectCodec
        from ..project_io import addon_entry

        if tool not in self.tools:
            raise ValueError("Register the tool before its project data")
        codec = ProjectCodec(addon_entry(self.owner, key), version, encode, decode, remote_save)
        if tool in self.project_data or any(
            item.entry == codec.entry for item in self.project_data.values()
        ):
            raise ValueError(f"Duplicate project data for {tool} or {codec.entry}")
        self.project_data[tool] = codec

    def register_command(self, tool, name, apply, *, label, schema, remote=False):
        """Register a pure edit for a tool declared by this add-on."""
        _check_name(name)
        _check_name(label)
        if tool not in self.tools or not callable(apply) or not isinstance(schema, dict):
            raise ValueError("Expected a registered tool, edit function and schema")
        if not name.startswith(self.owner + ".") or name.startswith("history."):
            raise ValueError(f"Use the {self.owner}. command namespace")
        if name in self.commands:
            raise ValueError(f"Duplicate command: {name}")
        self.commands[name] = (tool, Command(label, schema, apply, remote))

    def register_workspace(
        self, name: str, *, left: tuple[str, ...] = (), bottom: str = "",
        preview: tuple[str, ...] = (), hidden: tuple[str, ...] = (),
        right: tuple[str, ...] = (), inspector: tuple[str, ...] = (),
    ) -> None:
        _check_name(name)
        if name in self.workspaces:
            raise ValueError(f"Duplicate workspace: {name}")
        options = {}
        for slot, names in (
            ("left", left), ("preview", preview), ("right", right),
            ("inspector", inspector), ("hidden", hidden),
        ):
            if isinstance(names, str):
                raise TypeError(f"{slot} expects a sequence of panel names")
            names = tuple(names)
            if names:
                options[slot] = names
        if bottom != "":
            options["bottom"] = bottom
        # PanelLayout docks previews below the left column.
        if "preview" in options and "left" not in options:
            raise ValueError(f"Workspace {name} needs a left panel for its preview")
        self.workspaces[name] = Workspace(self.owner, options)


def _references(options):
    for slot, value in options.items():
        if slot == "bottom":
            yield value
        else:
            yield from value


class Registry:
    """Keep each editor's ordered definitions independent of native docking state."""

    def __init__(self):
        self.panels = {}
        self.workspaces = {}
        self.builtin_panels = ()
        self.tools = {}
        self.commands = {}
        self.project_data = {}
        self.addons = {}
        self.folders = {}
        self.folder_errors = {}
        self.folder_message = ""
        self.picking_folder = False
        self.addon_ids = ()
        self.saved = set()
        self.loaded = {}
        self.errors = {}
        self.panel_errors = {}
        self.remove_record = None
        self.save_error = ""

    def include(self, declarations):
        for kind, existing, new in (
            ("panel", self.panels, declarations.panels),
            ("workspace", self.workspaces, declarations.workspaces),
            ("tool", self.tools, declarations.tools),
            ("command", self.commands, declarations.commands),
        ):
            for name in new:
                if name in existing:
                    raise ValueError(f"Duplicate {kind}: {name}")
        entries = {codec.entry for codec in self.project_data.values()}
        for codec in declarations.project_data.values():
            if codec.entry in entries:
                raise ValueError(f"Duplicate project data: {codec.entry}")
        self.project_data.update(declarations.project_data)
        self.commands.update(declarations.commands)
        self.tools.update(declarations.tools)
        self.panels.update(declarations.panels)
        self.workspaces.update(declarations.workspaces)

    def require_workspace(self, start):
        if start not in self.workspaces:
            raise WorkspaceError(
                f"Unknown or disabled workspace {start!r}. Enable its module with "
                f"--enable-addon ID. Available: {', '.join(self.workspaces)}"
            )

    def install(self, editor, builtins, enabled, start):
        layout = editor._panel_layout
        self._validate(builtins, layout, ())
        self.include(builtins)
        self.builtin_panels = builtins.panels.keys()
        self.saved = set(editor._editor_addons)
        self._defaults = tuple(_discover())
        self._requested = set(enabled)
        for path in editor._editor_addon_folders:
            root = Path(path)
            try:
                self.folders[root] = self._folder_source(root)
            except (OSError, ValueError, RuntimeError) as error:
                self.folder_errors[root] = str(error)
        self._refresh_sources()
        self._load_addons(layout)
        self.require_workspace(start)

        # The native panels live on the app, so callbacks must not own it.
        owner = weakref.ref(editor)
        for name in self.panels:
            layout.add_tool_panel(name, lambda panel=name: owner()._draw_panel(panel))
        for name, workspace in self.workspaces.items():
            layout.add_workspace(name, **workspace.options)
        layout.select_workspace(start)

    @staticmethod
    def _validate(declarations, layout, shared):
        for name in declarations.panels:
            if layout.has_panel(name):
                raise ValueError(f"Duplicate native panel: {name}")
        for name, workspace in declarations.workspaces.items():
            seen = set()
            for panel in _references(workspace.options):
                _check_name(panel)
                if panel in seen:
                    raise ValueError(f"Repeated panel in {name}: {panel}")
                seen.add(panel)
                if not (panel in declarations.panels or panel in shared or layout.has_panel(panel)):
                    raise ValueError(f"Unknown panel in {name}: {panel}")

    def _folder_source(self, root):
        folder = Folder.read(root)
        # Only a verified editable installation can share the folder's permission.
        aliases = frozenset(
            source.key for name, source in self._defaults
            if name == folder.name and folder.matches_install(source.origin)
        )
        return Source(f"folder:{root}:{folder.name}", str(root), folder, aliases)

    def _refresh_sources(self):
        previous = self.addons
        self.addons = {}
        for source in self.folders.values():
            self.addons.setdefault(source.origin.name, []).append(source)
        for addon_id, source in self._defaults:
            if any(source.key in other.aliases for other in self.addons.get(addon_id, ())):
                continue
            self.addons.setdefault(addon_id, []).append(source)
        # Discard obsolete discovery failures, keeping errors from running hooks.
        for name in self.errors.keys() - self.loaded.keys():
            if previous.get(name) != self.addons.get(name):
                del self.errors[name]
        self._refresh_preferences()

    def _refresh_preferences(self):
        self.saved_sources = {}
        for key in sorted(self.saved):
            self.saved_sources.setdefault(key.rsplit(":", 1)[-1], []).append(key)
        self.enabled_next = {
            name for name, sources in self.addons.items()
            if len(sources) == 1 and sources[0].enabled(self.saved)
        }
        names = self.addons.keys() | self._requested | self.loaded.keys() | self.saved_sources.keys()
        self.addon_ids = sorted(names)
        local = {source.origin.name for source in self.folders.values()}
        self.display_order = sorted(self.addon_ids, key=lambda name: name not in local)

    def _load_addons(self, layout):
        for addon_id in self.addon_ids:
            sources = self.addons.get(addon_id, ())
            try:
                if not sources:
                    raise FileNotFoundError("No registered folder, local module or installed package.")
                if len(sources) != 1:
                    raise ValueError("Multiple sources. Remove the duplicate before enabling.")
                source = sources[0]
                if addon_id not in self._requested and addon_id not in self.enabled_next:
                    continue
                module = source.load()
                if not callable(module.get("register")):
                    raise TypeError("Expected register(editor)")
                pending = Registration(addon_id)
                module["register"](pending)
                hooks = {}
                for name in ("on_scene_replaced", "on_close"):
                    if name in module:
                        if not callable(module[name]):
                            raise TypeError(f"Expected {name}(editor)")
                        hooks[name] = module[name]
                self._validate(pending, layout, self.builtin_panels)
                self.include(pending)
                self.loaded[addon_id] = (source, hooks)
            except (Exception, SystemExit) as error:
                self.errors[addon_id] = str(error) or type(error).__name__
                print(f"Skipping add-on {addon_id}: {error}", file=sys.stderr)

    def addon_status(self, addon_id):
        sources = self.addons.get(addon_id, ())
        if not sources:
            return "Active until restart" if addon_id in self.loaded else "Missing"
        if len(sources) != 1 or addon_id in self.errors:
            return "Error"
        enabled = addon_id in self.enabled_next
        if addon_id not in self.loaded:
            return "Starts on restart" if enabled else "Off"
        source = sources[0]
        running, _ = self.loaded[addon_id]
        if running.key == source.key or running.key in source.aliases or source.key in running.aliases:
            return "Active" if enabled else "Active until restart"
        return "Switches on restart" if enabled else "Previous source active until restart"

    def addon_errors(self, addon_id):
        if addon_id in self.errors:
            yield self.errors[addon_id]
        for name, message in self.panel_errors.items():
            if name not in self.builtin_panels and self.panels[name].owner == addon_id:
                yield f"{name}: {message}"

    def clear_tool_errors(self):
        for name in self.builtin_panels:
            self.panel_errors.pop(name, None)

    def _save(self, editor, updated, folders=None):
        if folders is None:
            saved = editor._save_editor_addons(sorted(updated))
        else:
            saved = editor._save_editor_addons(sorted(updated), sorted(map(str, folders)))
        self.save_error = "" if saved else "Could not save preferences. No change was saved."
        if saved:
            self.saved = updated
        return saved

    def add_folder(self, editor, path):
        self.folder_message = ""
        try:
            root = Path(path).expanduser().resolve()
            if root in self.folders:
                raise ValueError("Folder already registered.")
            source = self._folder_source(root)
            name = source.origin.name
            for other in self.addons.get(name, ()):
                if other.key not in source.aliases:
                    raise ValueError(f"ID {name} already registered by {other.description}.")
        except (OSError, ValueError, RuntimeError) as error:
            self.folder_message = str(error)
            return
        paths = self.folders.keys() | self.folder_errors.keys() | {root}
        updated = self.saved
        if source.enabled(updated):
            updated = (updated - source.aliases) | {source.key}
        if self._save(editor, updated, paths):
            self.folder_errors.pop(root, None)
            self.folders[root] = source
            self._refresh_sources()
            self.folder_message = f"Registered {name}."

    def remove_folder(self, editor, root):
        paths = (self.folders.keys() | self.folder_errors.keys()) - {root}
        updated = {key for key in self.saved if key.rpartition(":")[0] != f"folder:{root}"}
        if self._save(editor, updated, paths):
            self.folders.pop(root, None)
            self.folder_errors.pop(root, None)
            self._refresh_sources()
            self.folder_message = "Registration removed. Restart to unload active tools."

    def set_enabled(self, editor, addon_id, enabled):
        # Session-only flags never become preferences through an unrelated edit.
        updated = self.saved.difference(self.saved_sources.get(addon_id, ()))
        if enabled:
            source, = self.addons[addon_id]
            updated.add(source.key)
        if self._save(editor, updated):
            self.folder_message = ""
            self._refresh_preferences()

    def notify(self, editor, event):
        if event == "on_scene_replaced":
            self.panel_errors.clear()
        for addon_id, (_, hooks) in self.loaded.items():
            if event not in hooks:
                continue
            try:
                hooks[event](editor)
            except (Exception, SystemExit) as error:
                self.errors[addon_id] = f"{event}: {error}"
                print(f"Add-on {addon_id} failed in {event}: {error}", file=sys.stderr)
            else:
                if event == "on_scene_replaced":
                    self.errors.pop(addon_id, None)
