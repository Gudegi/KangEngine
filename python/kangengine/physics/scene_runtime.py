"""Explicit CPU scene simulation with optional pose publication."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from .._core import _ke
from .wrappers import PhysicsConfig, PhysicsWorld

if TYPE_CHECKING:
    from ..adapters.newton.scene_runtime import NewtonSceneRuntime
    from ..scene import Prim


class PhysXSceneRuntime:
    """Own one CPU world. Direct world stepping never traverses the scene."""

    def __init__(self, root: Prim, dt: float):
        config = PhysicsConfig.z_up()
        config.dt = dt
        self.world = PhysicsWorld(config)
        self.system = self.world.get_scene_physics_system()
        self._session = _ke.scene._ScenePhysicsSession()
        try:
            self.system.register_subtree(root)
            self._registered = self.system.registration_count
            if not self._registered:
                raise ValueError(f"{root.get_path()}: no physics bodies in this scene")
            self._session.capture_registered(root)
        except Exception:
            self.release()
            raise

    def step(self) -> None:
        self.world.step()

    def sync_after_simulation(self) -> None:
        if self.system.registration_count != self._registered:
            raise RuntimeError("Scene physics bindings changed. Recreate the runtime.")
        self.system.sync_after_simulation()

    def _inspection_motion(self, prim):
        return self.system._inspection_motion(prim)

    def _inspection_contacts(self, velocities):
        world = self.world.native
        rows, display = world._get_contact_display_data(velocities)
        return rows, world._contact_dt, display

    def get_state(self, prim: Prim) -> dict:
        return self.system.get_state(prim)

    def reset(self) -> None:
        self.system.reset()

    def release(self) -> None:
        if self.system is not None:
            self.system.clear()
            self._session.release()
            self.system = None
            self.world = None


def create_scene_runtime(
    root: Prim,
    *,
    backend: str = "physx",
    device: str = "cpu",
    dt: float = 1 / 240,
    solver_factory: Callable | None = None,
) -> PhysXSceneRuntime | NewtonSceneRuntime:
    """Create a simulation from an authored Z-up subtree in meters.

    Args:
        root: Scene prim containing the rigid bodies and free-base robots.
        backend: "physx" or "newton".
        device: Newton device. PhysX scene simulation runs on CPU.
        dt: Fixed timestep in seconds.
        solver_factory: Callable that constructs a Newton solver from its model.

    Returns:
        A runtime with step, state query, pose publication, reset, and release.

    Notes:

        Call step() per tick and sync_after_simulation() per displayed CPU
        frame. release() restores the authored transforms. Call it before
        saving, replacing or editing the scene.
    """
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if backend == "physx":
        if device != "cpu" or solver_factory is not None:
            raise ValueError("Scene PhysX requires CPU and its built-in solver")
        return PhysXSceneRuntime(root, dt)
    if backend == "newton":
        from ..adapters.newton.scene_runtime import NewtonSceneRuntime

        return NewtonSceneRuntime(root, dt, device, solver_factory)
    raise ValueError(f"Unknown scene physics backend: {backend}")
