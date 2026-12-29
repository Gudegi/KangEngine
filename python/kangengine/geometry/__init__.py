"""Geometry data factories and pure geometry helpers.

``ke.geometry`` owns operations that create or transform geometry data without
creating scene prims, render resources, or simulation objects.
"""

from __future__ import annotations

from .primitive import (
    create_arrow_data,
    create_box_data,
    create_capsule_data,
    create_cone_data,
    create_cube_data,
    create_cylinder_data,
    create_plane_data,
    create_sphere_data,
)
from .ray_batch import RaycastBatch, RaycastData, RayMotion, RayPattern, RayTarget
from .signed_distance import SignedDistanceMesh

__all__ = [
    "RayPattern",
    "RayMotion",
    "RayTarget",
    "RaycastBatch",
    "RaycastData",
    "SignedDistanceMesh",
    "create_arrow_data",
    "create_box_data",
    "create_capsule_data",
    "create_cone_data",
    "create_cube_data",
    "create_cylinder_data",
    "create_plane_data",
    "create_sphere_data",
]
