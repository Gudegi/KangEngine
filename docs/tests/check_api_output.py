"""Validate generated Sphinx API signatures and docstring sources."""

from __future__ import annotations

import re
import sys
from html import unescape
from pathlib import Path

# Keep this contract independent of generated files and the Sphinx toctree.
REQUIRED_PAGES = {
    "index",
    "app_controls",
    "adapters",
    "motion_data",
    "native_physics",
    "coordinates",
    "python",
    "scene",
    "geometry",
    "tasks",
    "asset",
    "animation",
    "exports",
    "motion",
    "material",
    "rendering",
    "physics",
    "simulation",
    "terrain",
    "visual",
    "utils",
}

FORBIDDEN_TEXT = {
    "verbose pybind ArrayLike annotation": "Annotated[numpy.typing.ArrayLike",
    "typing protocol scalar": "typing.SupportsFloat",
    "typing protocol integer": "typing.SupportsInt",
    "pybind implementation base": "pybind11_object",
    "object address in API output": " object at 0x",
    "internal NumPy array type": "GenericAlias",
    "empty base-class row": "<p>Bases:</p>",
}

FORBIDDEN_BY_PAGE = {
    "material.html": {"private C++ namespace": "KE::"},
    "rendering.html": {"private C++ namespace": "KE::"},
}

REQUIRED_TEXT = {
    "animation.html": {
        "stub docstring": "Shapes use V=vertices, B=skin bones, and S=skeleton nodes.",
    },
    "physics.html": {
        "native fallback": "PhysX world configuration including timestep, up axis, and reporting.",
    },
    "rendering.html": {
        "stub docstring": "Factory for backend graphics resources.",
    },
    "material.html": {
        "stub docstring": "Metallic-roughness PBR material with factors and optional textures.",
        "stub method typing": "set_metallic(metallic: float) → PBRMaterial",
    },
    "visual.html": {
        "simulation visual section": "Simulation visual sync",
        "simulation visual ownership": "simulation state remains owned by",
    },
}

REQUIRED_HTML = {
    "index.html": {
        "GitHub repository link": 'href="https://github.com/Gudegi/KangEngine"',
        "GitHub accessible label": 'aria-label="KangEngine on GitHub"',
        "View this page button": 'title="View this page"',
        "View this page icon": 'href="#svg-eye"',
    },
}


def check_api_output(api_dir: Path) -> list[str]:
    if not api_dir.is_dir():
        return [f"{api_dir}: API output directory does not exist"]
    pages = sorted(path for path in api_dir.glob("*.html") if path.is_file())
    if not pages:
        return [f"{api_dir}: no API HTML files"]
    missing = REQUIRED_PAGES - {page.stem for page in pages}
    if missing:
        return [
            f"{api_dir / name}.html: missing required API page"
            for name in sorted(missing)
        ]

    failures: list[str] = []
    for path in pages:
        html = path.read_text(encoding="utf-8")
        text = unescape(re.sub(r"<[^>]+>", "", html))
        for label, forbidden in FORBIDDEN_TEXT.items():
            if forbidden in html or forbidden in text:
                failures.append(f"{path}: {label}")
        for label, forbidden in FORBIDDEN_BY_PAGE.get(path.name, {}).items():
            if forbidden in html or forbidden in text:
                failures.append(f"{path}: {label}")
        for label, required in REQUIRED_TEXT.get(path.name, {}).items():
            if required not in text:
                failures.append(f"{path}: missing {label}")
        for label, required in REQUIRED_HTML.get(path.name, {}).items():
            if required not in html:
                failures.append(f"{path}: missing {label}")

    return failures


def main() -> int:
    default = Path(__file__).resolve().parents[1] / "sphinx/_build/html/api"
    api_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    failures = check_api_output(api_dir)
    if failures:
        print("Public API output validation failed:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1

    print("PASS: generated public API output passed signature and docstring checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
