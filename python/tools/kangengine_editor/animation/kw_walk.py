"""The editable KW sample uses the same MJCF and clip as the motion viewer example."""

from pathlib import Path

import kangengine as ke
import numpy as np

from .preview_stage import stage_vector

_ROOT = Path(ke.__file__).resolve().parent / "assets/characters/kw"
_MODEL = _ROOT / "kw.xml"
_AXES = ke.utils.CoordinateSystem.Y_UP_Z_FORWARD
_NAME = "KW Walking"


def _skeleton():
    return ke.asset.MJCFLoader.load(
        mjcf_path=str(_MODEL), order="DFS", target_coordinate_system=_AXES.value
    ).skeleton_tree


def motion():
    # Only the bundled NPY uses a pickled dictionary. Its poses are already Y-up.
    data = np.load(_ROOT / "motions/Walking.npy", allow_pickle=True).item()
    return ke.animation.SkeletonMotion.from_arrays(
        _skeleton(),
        data["rootTranslations"],
        data["localRotations"],
        data["frameRate"],
        _NAME,
    )


def matches(document):
    # Projects embed the source rig, so an old procedural walk keeps its original preview.
    return document.source.motion_name() == _NAME and document.matches_rig(_skeleton())


def surface(app, path):
    return ke.visual.ArticulatedSurface.create_from_mjcf(
        app=app,
        path=path,
        mjcf_path=_MODEL,
        material=app.robot_material(),
        color=(1.0, 1.0, 1.0, 1.0),
        order="DFS",
        target_coordinate_system=_AXES,
    )


def frame_walk(app, points):
    # Look across the path so the first and last steps stay at a similar size.
    up = 2 if app.up_axis == ke.UpAxis.Z else 1
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower + upper) * 0.5
    span = upper - lower
    center[up] += 0.04 * span[up]
    aspect = app.get_render_width() / max(1, app.get_render_height())
    height = max(span[up], span[3 - up] / max(aspect, 0.5))
    distance = 0.75 * height / np.tan(np.radians(app.get_camera().get_fov()) * 0.5)
    offset = np.asarray(stage_vector(app.up_axis, -1, 0.14, 0.28))
    app.set_camera_view(position=center + offset * distance, target=center)
    return center, height
