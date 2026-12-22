"""Collect panel and workspace declarations before changing the native layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable
import weakref

if TYPE_CHECKING:
    from ..editor import Editor
    from ..tool import EditorTool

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

    def register_workspace(
        self, name: str, *, left: tuple[str, ...] = (), bottom: str = "",
        preview: tuple[str, ...] = (), hidden: tuple[str, ...] = (),
    ) -> None:
        _check_name(name)
        if name in self.workspaces:
            raise ValueError(f"Duplicate workspace: {name}")
        options = {}
        for slot, names in (("left", left), ("preview", preview), ("hidden", hidden)):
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
        self.panel_errors = {}

    def include(self, declarations):
        for kind, existing, new in (
            ("panel", self.panels, declarations.panels),
            ("workspace", self.workspaces, declarations.workspaces),
            ("tool", self.tools, declarations.tools),
        ):
            for name in new:
                if name in existing:
                    raise ValueError(f"Duplicate {kind}: {name}")
        self.tools.update(declarations.tools)
        self.panels.update(declarations.panels)
        self.workspaces.update(declarations.workspaces)

    def require_workspace(self, start):
        if start not in self.workspaces:
            raise WorkspaceError(
                f"Unknown or disabled workspace {start!r}. Available: {', '.join(self.workspaces)}"
            )

    def install(self, editor, builtins, start):
        layout = editor._panel_layout
        self._validate(builtins, layout, ())
        self.include(builtins)
        self.builtin_panels = builtins.panels.keys()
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

    def clear_tool_errors(self):
        for name in self.builtin_panels:
            self.panel_errors.pop(name, None)
