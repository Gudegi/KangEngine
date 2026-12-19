"""Open, edit and preview KangEngine scenes."""

from pathlib import Path

import kangengine as ke
from kangengine.utils._example_args import app_options, render_example_parser


def create_newton_preview(root, axis, dt):
    # Opening a scene does not require Newton until the first Play or Step.
    if axis != ke.UpAxis.Z:
        raise ValueError("Newton preview requires a Z-up scene")
    from scene_editor_newton import NewtonPreview

    return NewtonPreview(root, dt)


class SceneEditor(ke.App):
    """Start with an empty scene or open a .kscene or USD file."""

    def __init__(self, path: Path | None = None, *, backend: str = "physx"):
        super().__init__()
        self.path = path
        self.set_physics_preview_backend(backend)

    def set_physics_preview_backend(self, backend: str) -> None:
        """Select the CPU backend for subsequent previews, including File -> Open."""
        if backend == "physx":
            self._set_physics_preview_factory(None)
        elif backend == "newton":
            self._set_physics_preview_factory(create_newton_preview)
        else:
            raise ValueError(f"Unknown scene physics backend: {backend}")
        self.backend = backend

    def setup(self) -> None:
        self.set_ui_layout_mode(mode=ke.UILayoutMode.EDITOR)
        if self.path is None:
            self.create_scene()
        else:
            self.load_scene(path=self.path)

    def create_scene(self) -> None:
        """Override to populate a new scene when no file was supplied."""

    @classmethod
    def main(cls) -> None:
        parser = render_example_parser(description=cls.__doc__)
        parser.add_argument("path", type=Path, nargs="?", help="Scene to open on startup.")
        parser.add_argument("--backend", choices=("physx", "newton"), default="physx")
        args = parser.parse_args()
        if args.renderer != "native" or args.viewer == "scene":
            parser.error("Scene editing requires the Native renderer and local or web UI")

        app = cls(args.path, backend=args.backend)
        app.initialize(width=1280, height=800, up_axis=ke.UpAxis.Z, **app_options(args))
        app.start()


if __name__ == "__main__":
    SceneEditor.main()
