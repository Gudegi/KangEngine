"""Check the two standalone links and their gallery counterparts without rebuilding."""

import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/web"


def objects(folder, target):
    inputs = subprocess.check_output(
        ["ninja", "-t", "inputs", target], cwd=folder, text=True
    )
    return {line for line in inputs.splitlines() if line.endswith(".o")}


def entry_points(folder):
    script = (folder / "scene_viewer.js").read_text()
    return set(re.findall(r"_viewer_([a-z_]+)_start\b", script))


def main():
    catalog = tomllib.loads((ROOT / "docs/sphinx/gallery.toml").read_text())
    for runtime in ("viewer", "physx"):
        standalone = BUILD / runtime
        gallery = BUILD / "demos" / runtime
        physics = runtime == "physx"
        entries = {
            "walk" if name == "character" else name: Path(item["source"]).stem
            for name, item in catalog.items()
            if (item["mode"] == "Live PhysX") == physics
        }
        base = objects(standalone, "scene_viewer")
        demo = objects(standalone, "gallery_viewer")
        core = {p for p in base if "viewer_core.dir/" in p}
        assert core and base <= demo, runtime
        assert all("gallery_viewer.dir/" in p for p in demo - base), runtime
        assert not any("/examples/" in p for p in base), runtime
        examples = {
            Path(p).name.removesuffix(".cpp.o") for p in demo if "/examples/" in p
        }
        assert examples == set(entries.values()), (runtime, examples)
        common = {"physics"} if physics else set()
        assert entry_points(standalone) == common, runtime
        assert entry_points(gallery) == common | set(entries), runtime
        assert (gallery / "examples.js").is_file()
        assert (standalone / "scene_viewer.data").read_bytes() == (
            gallery / "scene_viewer.data"
        ).read_bytes()
        print(f"{runtime}: {len(core)} shared objects, {len(entries)} gallery examples")


if __name__ == "__main__":
    main()
