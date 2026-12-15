"""Combine existing Sphinx HTML, viewer builds and the example clip for Pages."""

import tempfile
from pathlib import Path

from package_demo import GUIDE, package
from verify_site import verify


def pack_docs(root: Path) -> Path:
    html = root / "docs/sphinx/_build/html"
    build = root / "build/web"
    clip = build / "docs-demo.kclip"
    output = root / "build/docs"
    if not (html / GUIDE).is_file():
        raise FileNotFoundError("Run make docs first to build the browser guide.")
    if not clip.is_file():
        raise FileNotFoundError("Run make build_web_demos first to prepare the demos.")

    if output.is_symlink() or (
        output.exists()
        and any(output.iterdir())
        and not (output / "demos/scene/manifest.json").is_file()
    ):
        raise ValueError(f"Refusing to replace an unrelated directory: {output}")

    # Replace the whole site so removed pages and demo files cannot linger.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        site = Path(tmp) / "site"
        package(build / "viewer", clip, site, html, build / "physx")
        verify(site)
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
