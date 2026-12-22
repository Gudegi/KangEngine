"""Python API surface for KangEngine."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

import os as _os
from pathlib import Path as _Path

_assets_dir = _Path(__file__).resolve().parent / "assets"
if _assets_dir.exists():
    _os.environ.setdefault("KANGENGINE_ASSETS_ROOT", str(_assets_dir))

from ._core import _ke
from ._public import set_public_module as _set_public_module

_LAZY_IMPORTS = {
    "SimulationPacer": (".sim.run_mode", "SimulationPacer"),
    "SimulationRunConfig": (".sim.run_mode", "SimulationRunConfig"),
    "SimulationRunMode": (".sim.run_mode", "SimulationRunMode"),
    "SimulationTimingConfig": (".sim.timing", "SimulationTimingConfig"),
    "KangEngineEngine": (".adapters.mimickit", "KangEngineEngine"),
    "build_mimickit_engine": (".adapters.mimickit", "build_engine"),
    "install_mimickit_engine_builder": (
        ".adapters.mimickit",
        "install_mimickit_engine_builder",
    ),
}
_LAZY_MODULES = {name: f".{name}" for name in (
    "adapters", "animation", "asset", "geometry", "input", "material", "physics",
    "recording", "render", "scene", "terrain", "utils", "visual", "exports",
    "motion_module", "sim", "app", "tasks",
)}
for _name in (
    "App", "DebugGeometry", "DebugOverlay", "ObjImportView", "RenderablePrimView",
    "ScreenText", "SceneContext", "WorldText",
):
    _LAZY_IMPORTS[_name] = (".app", _name)
for _name in (
    "COMMON", "DEFAULT_PROFILE_ORDER", "GENO", "JOINT_PROFILES", "JointMapper",
    "JointSemantic", "KW", "KW5", "MIXAMO", "preset_rgba",
):
    _LAZY_IMPORTS[_name] = (".utils", _name)

if _TYPE_CHECKING:
    from . import exports as exports
    from . import motion_module as motion_module
    from . import sim as sim
    from . import tasks as tasks
    from .app import App as App
    from .sim.run_mode import SimulationPacer, SimulationRunConfig, SimulationRunMode
    from .sim.timing import SimulationTimingConfig
    from .adapters.mimickit import (
        KangEngineEngine,
        build_engine as build_mimickit_engine,
        install_mimickit_engine_builder,
    )


def __getattr__(name):
    module_name = _LAZY_MODULES.get(name)
    if module_name is not None:
        value = _import_module(module_name, __name__)
        globals()[name] = value
        return value

    try:
        module_name, attr_name = _LAZY_IMPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    value = getattr(_import_module(module_name, __name__), attr_name)
    if module_name == ".app":
        _set_public_module(value, __name__)
    globals()[name] = value
    return value


# Core engine API. Keep top-level exports focused on common viewer/app usage;
# heavier simulation and MimicKit APIs stay lazy via _LAZY_IMPORTS.
UpAxis = _set_public_module(_ke.UpAxis, __name__)
InteractionMode = _set_public_module(_ke.InteractionMode, __name__)
UILayoutMode = _set_public_module(_ke.UILayoutMode, __name__)
GizmoOperation = _set_public_module(_ke.GizmoOperation, __name__)
GizmoSpace = _set_public_module(_ke.GizmoSpace, __name__)
RayPickResult = _set_public_module(_ke.RayPickResult, __name__)
ColorLibrary = _set_public_module(_ke.ColorLibrary, __name__)
ColorType = _set_public_module(_ke.ColorType, __name__)
Color = _set_public_module(_ke.Color, __name__)
MotionSequencerPanel = _set_public_module(_ke.MotionSequencerPanel, __name__)
FixedStepClock = _set_public_module(_ke.FixedStepClock, __name__)
# GLM-style math types and helpers exposed by the C++ extension.
Vec3 = _set_public_module(_ke.Vec3, __name__)
Vec2 = _set_public_module(_ke.Vec2, __name__)
Vec4 = _set_public_module(_ke.Vec4, __name__)
Quat = _set_public_module(_ke.Quat, __name__)
Mat3 = _set_public_module(_ke.Mat3, __name__)
Mat4 = _set_public_module(_ke.Mat4, __name__)
translate = _set_public_module(_ke.translate, __name__)
scale = _set_public_module(_ke.scale, __name__)

imgui = _ke.imgui
keys = _ke.keys

__all__ = [
    "App",
    "adapters",
    "DebugGeometry",
    "DebugOverlay",
    "ObjImportView",
    "RenderablePrimView",
    "ScreenText",
    "SceneContext",
    "WorldText",
    "JointMapper",
    "JointSemantic",
    "COMMON",
    "DEFAULT_PROFILE_ORDER",
    "GENO",
    "JOINT_PROFILES",
    "KW",
    "KW5",
    "MIXAMO",
    "recording",
    "visual",
    "terrain",
    "utils",
    "KangEngineEngine",
    "build_mimickit_engine",
    "install_mimickit_engine_builder",
    "UpAxis",
    "InteractionMode",
    "UILayoutMode",
    "GizmoOperation",
    "GizmoSpace",
    "RayPickResult",
    "Vec3",
    "Vec2",
    "Vec4",
    "Quat",
    "Mat3",
    "Mat4",
    "translate",
    "scale",
    "scene",
    "tasks",
    "asset",
    "animation",
    "exports",
    "geometry",
    "input",
    "material",
    "motion_module",
    "physics",
    "render",
    "sim",
    "imgui",
    "keys",
    "ColorLibrary",
    "ColorType",
    "Color",
    "MotionSequencerPanel",
    "FixedStepClock",
    "SimulationPacer",
    "SimulationRunConfig",
    "SimulationRunMode",
    "SimulationTimingConfig",
    "preset_rgba",
]

del _name


def __dir__():
    # Discovery lists the complete API without importing every domain module.
    return sorted(set(globals()) | set(__all__))
