"""Optional Newton simulation and viewer adapters."""

from importlib import import_module

from ._dependency import NewtonUnavailableError, is_newton_available
from .motion import NewtonMotionAdapter, NewtonMotionBuffers, NewtonMotionState

__all__ = [
    "NewtonUnavailableError",
    "NewtonMotionAdapter",
    "NewtonMotionBuffers",
    "NewtonMotionState",
    "NewtonVisualizer",
    "NewtonViewer",
    "is_newton_available",
]


def __getattr__(name):
    # Scene simulation and dependency checks do not need the viewer stack.
    if name not in ("NewtonViewer", "NewtonVisualizer"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = ".viewer" if name == "NewtonViewer" else ".visualizer"
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
