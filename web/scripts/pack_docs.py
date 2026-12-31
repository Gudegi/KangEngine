"""Combine existing Sphinx HTML, viewer builds and the example clip for Pages."""

import hashlib
import json
import tempfile
from pathlib import Path

from package_demo import GUIDE, package
from verify_site import verify


def package_site(source: Path, build: Path, html: Path, site: Path):
    """Bundle viewers built from the same Python examples as this edition."""
    clip = build / "docs-demo.kclip"
    if not (html / GUIDE).is_file():
        raise FileNotFoundError("Run make docs first to build the browser guide.")
    if not clip.is_file():
        raise FileNotFoundError("Run make docs to prepare the demos.")

    catalog = html / "examples/index.html"
    if catalog.is_file() and 'id="ke-gallery"' in catalog.read_text():
        settings = json.loads((build / "gallery/gallery.json").read_text())
        for name, digest in settings["sources"].items():
            path = source / "python/examples" / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(
                    f"Gallery is out of date for {name}. Run make docs."
                )

    demos = build / "demos"
    package(demos / "viewer", clip, site, html, demos / "physx")
    verify(site)


def pack_docs(root: Path) -> Path:
    html = root / "docs/sphinx/_build/html"
    output = root / "build/docs"
    if any((output / name).exists() for name in ("editions.json", "versions", "dev")):
        raise ValueError(f"Refusing to replace versioned documentation: {output}")
    if output.is_symlink() or (
        output.exists()
        and any(output.iterdir())
        and not (output / "demos/scene/manifest.json").is_file()
    ):
        raise ValueError(f"Refusing to replace an unrelated directory: {output}")

    # Replace the whole site so removed pages and demo files cannot linger.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        site = Path(tmp) / "site"
        package_site(root, root / "build/web", html, site)
        previous = Path(tmp) / "previous"
        if output.exists():
            output.rename(previous)
        try:
            site.rename(output)
        except OSError:
            if previous.exists():
                previous.rename(output)
            raise
    return output


if __name__ == "__main__":
    try:
        site = pack_docs(Path(__file__).resolve().parents[2])
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot package documentation: {error}") from error
    print(f"Packaged documentation in {site}")
