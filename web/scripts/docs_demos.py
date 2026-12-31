"""Refresh Python exports and thumbnails after Ninja updates the two WASM viewers."""

import argparse
import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

BUILD = Path("build/web")
GALLERY = BUILD / "gallery"
EXAMPLES = Path("python/examples")
PACKAGE = Path("python/kangengine")
SPHINX = Path("docs/sphinx")
CHARACTERS = Path("assets/characters")
STATE = BUILD / "docs-demos.json"


def fingerprint(paths):
    """Include filenames and contents so replacements and removals both count."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.as_posix().encode())
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def files(folder):
    return [
        path
        for path in folder.rglob("*")
        if path.is_file() and not path.name.startswith(".")
    ]


def gallery_inputs(catalog):
    g1 = files(CHARACTERS / "g1")
    models = PACKAGE / "assets/objects"
    assets = {
        "character": [CHARACTERS / "kw/kw.xml", CHARACTERS / "kw/motions/Walking.npy"],
        "robot": g1,
        "matching": g1,
        "drop": [models / "ball.xml"],
        "multi": [models / "box.xml"],
    }
    return {
        name: fingerprint(
            [
                EXAMPLES / demo["source"],
                *(EXAMPLES / item["source"] for item in demo.get("related", [])),
                *assets.get(name, []),
            ]
        )
        for name, demo in catalog.items()
    }


def gallery_outputs():
    # The remaining examples store their state entirely in gallery.json.
    return {
        "catalog": [GALLERY / "gallery.json"],
        "hierarchy": [GALLERY / "hierarchy.kscene"],
        "materials": [GALLERY / "materials.kscene"],
        "lighting": [GALLERY / "lighting.kscene"],
        "character": [GALLERY / "kw.xml", GALLERY / "character.kwalk"],
        "matching": [GALLERY / "matching.kmm"],
        "robot": files(GALLERY / "g1"),
    }


def current(paths, expected):
    return (
        bool(paths)
        and all(path.is_file() for path in paths)
        and fingerprint(paths) == expected
    )


def refresh(*, force, posters):
    previous = json.loads(STATE.read_text()) if STATE.exists() and not force else {}
    catalog = tomllib.loads((SPHINX / "gallery.toml").read_text())
    common = fingerprint(
        [
            *PACKAGE.rglob("*.py"),
            PACKAGE / "_kangengine.so",
            Path("python/uv.lock"),
            *files(PACKAGE / "assets/shaders"),
        ]
    )
    state = {"common": common}
    rebuild = previous.get("common") != common

    clip = BUILD / "docs-demo.kclip"
    exporter = EXAMPLES / "web/export_browser_motion.py"
    state["clip"] = fingerprint(
        [exporter, exporter.with_name("browser_dynamic_scene.py")]
    )
    if (
        rebuild
        or previous.get("clip") != state["clip"]
        or not current([clip], previous.get("recording"))
    ):
        subprocess.run([sys.executable, exporter, "--output", clip], check=True)
    state["recording"] = fingerprint([clip])

    exporter = EXAMPLES / "web/export_gallery.py"
    state["exporter"] = fingerprint([exporter])
    inputs = state["inputs"] = gallery_inputs(catalog)
    outputs = gallery_outputs()
    recorded = previous.get("outputs", {})
    if (
        rebuild
        or previous.get("exporter") != state["exporter"]
        or not current(outputs["catalog"], recorded.get("catalog"))
    ):
        changed = list(catalog)
    else:
        changed = [
            name
            for name in catalog
            if inputs[name] != previous["inputs"].get(name)
            or (name in outputs and not current(outputs[name], recorded.get(name)))
        ]
    if changed:
        print("Exporting gallery:", ", ".join(changed), flush=True)
        selection = [] if len(changed) == len(catalog) else ["--only", *changed]
        subprocess.run([sys.executable, exporter, *selection], check=True)
    else:
        print("Gallery exports are current.", flush=True)
    state["outputs"] = {
        name: fingerprint(paths) for name, paths in gallery_outputs().items()
    }

    # A standalone web build must not mark thumbnails as captured.
    state["posters"] = previous.get("posters", {}).copy()
    if posters:
        capture_posters(catalog, state, changed)

    if state != previous:
        temp = STATE.with_suffix(".tmp")
        temp.write_text(json.dumps(state, sort_keys=True, indent=2) + "\n")
        temp.replace(STATE)


def capture_posters(catalog, state, changed):
    script = Path("web/tests/gallery_posters.py")
    runtime = {}
    for kind in ("viewer", "physx"):
        folder = BUILD / "demos" / kind
        runtime[kind] = fingerprint(
            [
                script,
                *folder.glob("*.js"),
                folder / "index.html",
                folder / "scene_viewer.wasm",
                folder / "scene_viewer.data",
            ]
        )
    posters = state["posters"]
    todo = []
    images = SPHINX / "_static/gallery"
    for name, demo in catalog.items():
        kind = "physx" if demo["mode"] == "Live PhysX" else "viewer"
        key = [runtime[kind], state["common"], state["exporter"], state["inputs"][name]]
        if (
            name in changed
            or posters.get(name) != key
            or not (images / f"{name}.jpg").is_file()
        ):
            todo.append(name)
        posters[name] = key
    if todo:
        subprocess.run([sys.executable, script, "--only", *todo], check=True)
    else:
        print("Gallery thumbnails are current.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--posters", action="store_true")
    args = parser.parse_args()
    refresh(force=args.force, posters=args.posters)
