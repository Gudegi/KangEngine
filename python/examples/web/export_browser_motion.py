"""Export procedural instances, skinning, and deformation for static browser playback."""

import argparse
from pathlib import Path

import kangengine as ke
from browser_dynamic_scene import DynamicSceneApp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/web/viewer/demo.kclip"))
    args = parser.parse_args()
    app: ke.App = DynamicSceneApp()
    try:
        app.initialize(viewer="scene", web_port=None)
        app.setup()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        ke.render.export_scene_clip(
            app,
            args.output,
            frame_count=240,
            fps=60,
            update=lambda time: setattr(app, "elapsed", time),
        )
        print(args.output)
    finally:
        app.close()


if __name__ == "__main__":
    main()
