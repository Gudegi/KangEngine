"""Check the packaged guide, launch modes, licenses and demo resources."""

import hashlib
import json
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from package_demo import GALLERY_FILES, GALLERY_LOADER, SHARED_FILES


def verify_files(folder: Path, required: set[str]):
    name = folder.name
    files = json.loads((folder / "manifest.json").read_text())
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


def verify(site: Path):
    guide = (site / "guide/scene_rendering/BROWSER_SCENE.html").read_text()
    if not (site / "index.html").is_file():
        raise ValueError("Missing documentation home page")
    examples = site / "examples/index.html"
    catalog = examples.read_text() if examples.is_file() else ""
    for section in ("scene", "physics"):
        if f'<div id="kang-{section}-section">' not in guide:
            raise ValueError(f"Missing {section} demo in the browser guide")
    # Archived editions used a separate asset package in each viewer directory.
    shared = site / "demos/shared"
    if shared.is_dir():
        assets = set(SHARED_FILES)
        if 'id="ke-gallery"' not in catalog:
            assets.discard(GALLERY_LOADER)
        verify_files(shared, assets)
    for name, mode in (
        ("scene", 'data-clip="demo.kclip"'),
        ("rigid-body", 'data-physics="1"'),
    ):
        folder = site / "demos" / name
        html = (folder / "index.html").read_text()
        if mode not in html:
            raise ValueError(f"Missing launch mode for {name}")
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
        if shared.is_dir():
            if 'src="../shared/scene_input.js"' not in html or any(
                (folder / p).exists() for p in SHARED_FILES
            ):
                raise ValueError(f"Expected shared assets for {name}")
            required.difference_update(SHARED_FILES)
        if 'id="ke-gallery"' in catalog:
            loader = (
                (shared if shared.is_dir() else folder) / "scene_input.js"
            ).read_text()
            if GALLERY_LOADER in loader and not shared.is_dir():
                required.add(GALLERY_LOADER)
            if name == "scene":
                config_path = folder / "gallery.json"
                settings = (
                    json.loads(config_path.read_text())
                    if config_path.exists()
                    else None
                )
                if settings:
                    for path, digest in settings["sources"].items():
                        if (
                            f'data-file="{Path(path).name}" data-sha256="{digest}"'
                            not in catalog
                        ):
                            raise ValueError(
                                f"Gallery data and Python listing differ for {path}. Run make docs."
                            )
                # docs_candidate verifies the previous site before rotating it.
                if "<span>Recording</span>" in catalog:
                    required.update(
                        key + ".kclip"
                        for key in (
                            "hierarchy",
                            "materials",
                            "lighting",
                            "character",
                            "multi",
                        )
                    )
                else:
                    required.update(GALLERY_FILES)
                    if (
                        not settings
                        and GALLERY_LOADER not in loader
                        and "gallery.json" not in loader
                    ):
                        required.remove("gallery.json")
                    if any(p.name != "demo.kclip" for p in folder.glob("*.kclip")):
                        raise ValueError("Unexpected recording in the live gallery")
                    with (folder / "character.kwalk").open("rb") as walk:
                        magic, frames, joints, fps = struct.unpack(
                            "<4sIIf", walk.read(16)
                        )
                        if magic != b"KWA2" or not frames or not joints or fps <= 0:
                            raise ValueError("Invalid KW walk data")
                        if settings and (frames, fps) != (
                            settings["character"]["frames"],
                            settings["character"]["fps"],
                        ):
                            raise ValueError("Stale KW walk data")
                if "<strong>Motion Matching Playback</strong>" in catalog:
                    required.add("matching.kclip")
                else:
                    required.add("matching.kmm")
                    with (folder / "matching.kmm").open("rb") as database:
                        magic, clips, rows = struct.unpack("<4sII", database.read(12))
                        if magic != b"KMM1" or not clips or not rows:
                            raise ValueError("Invalid G1 gallery database")
                        if settings and (clips, rows) != (
                            settings["matching"]["clips"],
                            settings["matching"]["candidates"],
                        ):
                            raise ValueError("Stale G1 gallery database")
                    if (folder / "matching.kclip").exists():
                        raise ValueError("Unexpected motion matching recording")
            else:
                model = "g1/g1_29dof.xml"
                required.update((model, "g1/LICENSE.txt"))
                for mesh in ET.parse(folder / model).findall("asset/mesh"):
                    required.add("g1/meshes/" + mesh.attrib["file"])
        verify_files(folder, required)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
