"""Check the packaged guide, launch modes, licenses and demo resources."""

import hashlib
import json
import sys
from pathlib import Path


def verify(site: Path):
    guide = (site / "guide/scene_rendering/BROWSER_SCENE.html").read_text()
    if not (site / "index.html").is_file():
        raise ValueError("Missing documentation home page")
    for section in ("scene", "physics"):
        if f'<div id="kang-{section}-section">' not in guide:
            raise ValueError(f"Missing {section} demo in the browser guide")
    for name, mode in (
        ("scene", 'data-clip="demo.kclip"'),
        ("rigid-body", 'data-physics="1"'),
    ):
        folder = site / "demos" / name
        if mode not in (folder / "index.html").read_text():
            raise ValueError(f"Missing launch mode for {name}")
        files = json.loads((folder / "manifest.json").read_text())
        required = {
            "index.html",
            "scene_input.js",
            "scene_viewer.js",
            "scene_viewer.data",
            "scene_viewer.wasm",
            "LICENSE",
            "licenses/FontAwesome/LICENSE.txt",
            "licenses/IconFontCppHeaders/LICENSE",
            "licenses/ImViewGuizmo/LICENSE",
            "licenses/ufbx/LICENSE",
            "demo.kclip" if name == "scene" else "licenses/physx/LICENSE.md",
        }
        if not required.issubset(files):
            raise ValueError(f"Missing {name} artifacts: {required.difference(files)}")
        for path, expected in files.items():
            file = folder / path
            if not file.resolve().is_relative_to(folder.resolve()):
                raise ValueError(f"Invalid demo path: {path}")
            data = file.read_bytes()
            if (
                len(data) != expected["bytes"]
                or hashlib.sha256(data).hexdigest() != expected["sha256"]
            ):
                raise ValueError(f"Invalid {name} artifact: {path}")
        print(f"Verified {name} ({len(files)} files)")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
