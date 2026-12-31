"""Lazy Newton/Warp dependency discovery."""

from __future__ import annotations

from importlib import import_module


class NewtonUnavailableError(ImportError):
    """Raised when the optional Newton adapter is used without Newton."""


def _require(name):
    try:
        return import_module(name)
    except ImportError as exc:
        raise NewtonUnavailableError(
            "The KangEngine Newton adapter requires Newton and Warp. "
            "Install 'kangengine[newton]' for Newton, MuJoCo, and USD import support. Importing "
            "kangengine itself does not require them."
        ) from exc


def load_warp():
    return _require("warp")


def load_newton():
    """Load both dependencies only when the adapter is used."""
    return _require("newton"), load_warp()


def load_viewer_base():
    """Return Newton's renderer-agnostic base viewer class.

    Newton does not currently re-export ``ViewerBase`` from ``newton.viewer``.
    Keep this version-sensitive import isolated in one adapter module.
    """

    load_newton()
    try:
        module = import_module("newton._src.viewer.viewer")
        return module.ViewerBase
    except (ImportError, AttributeError) as exc:
        raise NewtonUnavailableError(
            "This Newton version does not provide the ViewerBase contract "
            "expected by KangEngine."
        ) from exc


def load_picking():
    """Return Newton's viewer picking helper from the isolated private API."""

    load_newton()
    try:
        module = import_module("newton._src.viewer.picking")
        return module.Picking
    except (ImportError, AttributeError) as exc:
        raise NewtonUnavailableError(
            "This Newton version does not provide the Picking contract "
            "expected by KangEngine."
        ) from exc


def is_newton_available() -> bool:
    """Check whether the optional Newton dependency can be found in this environment."""
    try:
        load_newton()
    except NewtonUnavailableError:
        return False
    return True


def load_shape_transform_kernel():
    """Use Newton's model-to-viewer row mapping and world/layer conventions."""
    return import_module("newton._src.viewer.kernels").update_model_shape_xforms


def load_raycast_kernel():
    """Reuse Newton's shape raycasts without starting its force-drag interaction."""
    return import_module("newton._src.geometry.raycast").raycast_kernel
