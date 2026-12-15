"""Export the shared static-scene example for browser-only rendering."""

import argparse
from pathlib import Path
import sys

import kangengine as ke

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rendering"))
from static_scene_renderer import build_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("build/web/viewer/scene.kscene")
    )
    args = parser.parse_args()
    texture = Path(ke.__file__).parent / "assets/textures/awesomeface.png"
    scene, resources, material, _ = build_scene(texture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ke.render.export_scene(scene, resources, args.output, camera_path="/camera")
    print(args.output)


if __name__ == "__main__":
    main()
