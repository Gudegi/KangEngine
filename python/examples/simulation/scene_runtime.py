"""Run the same ball drop on PhysX or Newton. Enter plays, Space steps, R resets."""

from pathlib import Path
import sys

import kangengine as ke
from kangengine.utils._example_args import app_options, render_example_parser

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rendering"))
from view_physics_scene import PhysicsSceneViewer


def make_newton_solver(model):
    # XPBD keeps the lightweight stack stable at the same 240 Hz as PhysX.
    import newton

    return newton.solvers.SolverXPBD(model, iterations=10)


class SceneRuntimeApp(PhysicsSceneViewer):
    def __init__(self, backend: str):
        super().__init__()
        self.backend = backend
        self.runtime = None

    def setup(self):
        super().setup()
        self.configure_timing(
            ke.SimulationTimingConfig(physics_hz=240, fixed_update_hz=240)
        )
        self._start_runtime()
        print(
            f"{self.backend} (CPU) | Enter: play/pause | Space: pause/step | R: reset"
        )

    def _start_runtime(self):
        self.set_simulation_paused(True)
        self.poses_dirty = False
        if self.up_axis != ke.UpAxis.Z:
            raise ValueError("This example requires a Z-up scene")
        self.runtime = ke.physics.create_scene_runtime(
            root=self.scene.get_root_prim(),
            backend=self.backend,
            dt=self.timing_config.physics_dt,
            solver_factory=make_newton_solver if self.backend == "newton" else None,
        )
        # Show authored joint coordinates even before the first tick.
        self.runtime.sync_after_simulation()
        self.set_simulation_hotkeys_enabled(True)
        self._set_scene_inspection(
            self.runtime._inspection_contacts,
            self.backend == "physx" or self.runtime.contacts.force is not None,
            self.runtime._inspection_motion,
        )

    def _on_scene_replaced(self, up_axis):
        # File -> Open and load_scene() both detach the old physics bindings.
        super()._on_scene_replaced(up_axis)
        self.cleanup()
        try:
            self._start_runtime()
        except ValueError as error:
            self.cleanup()
            print(f"{self.backend} simulation unavailable: {error}")

    def pre_update(self):
        if self.runtime is not None and self.was_key_pressed(ke.keys.R):
            self.set_simulation_paused(True)
            self.runtime.reset()

    def fixed_update(self, fixed_dt):
        if self.runtime is not None:
            self.runtime.step()
            self.poses_dirty = True

    def pre_render(self):
        # Several physics ticks can share one displayed frame.
        if self.poses_dirty:
            self.runtime.sync_after_simulation()
            self.poses_dirty = False

    def cleanup(self):
        if self.runtime is not None:
            self._set_scene_inspection(None, True, None)
            self.set_simulation_hotkeys_enabled(False)
            self.runtime.release()
            self.runtime = None


def main():
    parser = render_example_parser(description=__doc__)
    parser.add_argument("--backend", choices=("physx", "newton"), default="physx")
    args = parser.parse_args()
    if args.renderer != "native" or args.viewer == "scene":
        parser.error("This example requires the Native renderer and local or web UI")

    app = SceneRuntimeApp(args.backend)
    app.initialize(width=1280, height=800, up_axis=ke.UpAxis.Z, **app_options(args))
    app.start()


if __name__ == "__main__":
    main()
