"""Open, edit and preview KangEngine scenes."""

from pathlib import Path

import kangengine as ke
from kangengine.utils._example_args import app_options, render_example_parser


def parse_scene_args(parser, argv=None):
    parser.add_argument("path", type=Path, nargs="?", help="Scene to open on startup.")
    parser.add_argument("--backend", choices=("physx", "newton"), default="physx")
    parser.set_defaults(width=None, height=None, headless=False, studio=False, y_up=False)
    args = parser.parse_args(argv)

    if args.studio and args.path is not None:
        parser.error("--studio creates a new scene. Use --workspace Animation with a scene file.")
    args.size_explicit = args.width is not None or args.height is not None
    if args.width is None:
        args.width = 1920 if args.studio else 1280
    if args.height is None:
        args.height = 1080 if args.studio else 800
    if args.viewer == "scene" or (args.renderer != "native" and not args.studio):
        parser.error("Use local or web UI for editing. External renderers require --studio.")
    if args.viewer == "web" and (args.headless or args.renderer != "native"):
        parser.error("--viewer web requires the Native renderer with UI enabled")
    return args


def run_editor(app, args) -> None:
    try:
        app.initialize(
            width=args.width,
            height=args.height,
            up_axis=ke.UpAxis.Y if args.y_up else ke.UpAxis.Z,
            hide_ui=args.headless and args.screenshot is not None,
            headless=args.headless,
            **app_options(args),
        )
        app.start()
    finally:
        app.close()


def create_newton_preview(root, axis, dt):
    # Opening a scene does not require Newton until the first Play or Step.
    if axis != ke.UpAxis.Z:
        raise ValueError("Newton preview requires a Z-up scene")
    from .scene_editor_newton import NewtonPreview

    return NewtonPreview(root, dt)


class SceneEditor(ke.App):
    """Start with an empty scene or open a .kscene or USD file."""

    def __init__(
        self, path: Path | None = None, *, backend: str = "physx", default_light: bool = True
    ):
        super().__init__()
        self._enable_scene_authoring(default_light=default_light)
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
        args = parse_scene_args(render_example_parser(description=cls.__doc__))
        run_editor(cls(args.path, backend=args.backend), args)
