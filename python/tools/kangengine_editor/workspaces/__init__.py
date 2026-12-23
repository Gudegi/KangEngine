"""Declare built-in panels once, independently of the native UI and add-ons."""

from . import animation, rendering, retarget, simulation
from .addon_panel import draw_addons
from .registry import Registration, Registry, WorkspaceError


def _builtins():
    builtins = Registry()
    common = Registration("editor")
    common.register_workspace("Layout")
    common.register_panel("Timeline", lambda app: app._draw_timeline(), menu_order=2)
    common.register_panel("Add-ons", draw_addons, menu_order=10)
    builtins.include(common)
    for module in (animation, retarget, simulation, rendering):
        pending = Registration(module.__name__)
        module.register(pending)
        builtins.include(pending)

    # The View menu predates workspace tabs and has a different order.
    builtins.panels = dict(sorted(builtins.panels.items(), key=lambda item: item[1].menu_order))
    return builtins


BUILTINS = _builtins()
