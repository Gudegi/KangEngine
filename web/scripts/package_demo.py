"""Assemble a self-contained scene demo, optionally inside a built Sphinx site."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

VIEWER_FILES = (
    "index.html",
    "scene_input.js",
    "scene_viewer.js",
    "scene_viewer.wasm",
    "scene_viewer.data",
    "LICENSE",
    "licenses",
)
GUIDE = Path("guide/scene_rendering/BROWSER_SCENE.html")


def _copy_viewer(build: Path, demo: Path, clip: Path | None, *, physics: bool = False):
    demo.mkdir(parents=True, exist_ok=True)
    for name in VIEWER_FILES:
        source, destination = build / name, demo / name
        if source.is_dir():
            shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".*"))
        else:
            shutil.copy2(source, destination)
    if clip is not None:
        shutil.copy2(clip, demo / "demo.kclip")
    if clip is not None or physics:
        source = 'data-physics="1"' if physics else 'data-clip="demo.kclip"'
        page = demo / "index.html"
        page.write_text(page.read_text().replace('data-clip=""', source))
    manifest = {}
    for path in sorted(demo.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            manifest[str(path.relative_to(demo))] = {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
    (demo / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(demo)


def package(
    build: Path,
    clip: Path | None,
    output: Path,
    docs_html: Path | None = None,
    physics_build: Path | None = None,
):
    for root in (build, physics_build):
        if root is not None:
            for name in VIEWER_FILES:
                if not (root / name).exists():
                    raise FileNotFoundError(root / name)
    if clip is not None and not clip.is_file():
        raise FileNotFoundError(clip)
    if physics_build is not None:
        if docs_html is None:
            raise ValueError("--physics-build requires --docs-html")
        if not (physics_build / "licenses/physx/LICENSE.md").is_file():
            raise ValueError("Expected a PhysX build with the SDK license")
    if docs_html is not None:
        if clip is None:
            raise ValueError("--docs-html requires a recording")
        if not (docs_html / "index.html").is_file():
            raise FileNotFoundError(docs_html / "index.html")
        # Plain Sphinx builds have no demo files. Reveal only bundled viewers.
        guide = (docs_html / GUIDE).read_text()
        sections = ("scene", "physics") if physics_build is not None else ("scene",)
        for name in sections:
            section = f'<div id="kang-{name}-section" hidden>'
            if section not in guide:
                raise ValueError(
                    f"Rebuild the browser guide before packaging the {name} demo"
                )
            guide = guide.replace(section, f'<div id="kang-{name}-section">')

    if output.exists() and any(output.iterdir()):
        raise ValueError(
            "Choose an empty output directory to preserve existing artifacts"
        )
    output.mkdir(parents=True, exist_ok=True)
    if docs_html is not None:
        # Leave Sphinx caches and any previous demos out of the published tree.
        shutil.copytree(
            docs_html,
            output,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".*", "*.bak", "demos"),
        )
        (output / GUIDE).write_text(guide)
    (output / ".nojekyll").touch()
    _copy_viewer(
        build, output / "demos/scene" if docs_html is not None else output, clip
    )
    if physics_build is not None:
        _copy_viewer(physics_build, output / "demos/rigid-body", None, physics=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build/web/viewer"))
    parser.add_argument("--clip", type=Path, help="Open this recording on startup")
    parser.add_argument("--output", type=Path, default=Path("build/web/dist"))
    parser.add_argument("--docs-html", type=Path)
    parser.add_argument(
        "--physics-build", type=Path, help="Add a separate CPU PhysX demo to the docs"
    )
    args = parser.parse_args()
    try:
        package(args.build, args.clip, args.output, args.docs_html, args.physics_build)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
