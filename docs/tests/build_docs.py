"""Build a fresh candidate and publish only validated HTML to the local preview."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from bs4 import BeautifulSoup

from check_api_output import check_api_output
from check_inventory import compare_inventory
from check_site import SPHINX, check_site


def main():
    build = SPHINX / "_build"
    output = build / "html"
    build.mkdir(exist_ok=True)
    if output.is_symlink() or (
        output.exists()
        and any(output.iterdir())
        and not (output / ".buildinfo").is_file()
    ):
        raise SystemExit(f"Refusing to replace a non-Sphinx directory: {output}")

    # sphinx-sitemap collects only pages written during this invocation.
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        candidate = Path(tmp) / "html"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sphinx",
                "-W",
                "-b",
                "html",
                str(SPHINX),
                str(candidate),
            ],
            check=True,
        )
        errors = check_api_output(candidate / "api")
        if errors:
            raise SystemExit("\n".join(errors))
        errors, symbols, gaps = check_site(candidate)
        errors.extend(compare_inventory(symbols, gaps, build / "api-report.json"))
        if errors:
            raise SystemExit("\n".join(errors))

        # Keep absolute paths in the private build report, outside the HTML.
        from kangengine._core import _ke
        import kangengine

        home = BeautifulSoup((candidate / "index.html").read_text(), "html.parser")
        info = {
            "target": home.select_one(".ke-version summary strong").get_text(),
            "module": str(Path(kangengine.__file__).resolve()),
            "extension": str(Path(_ke.__file__).resolve()),
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=SPHINX, text=True
            ).strip(),
        }
        previous = Path(tmp) / "previous"
        if output.exists():
            output.rename(previous)
        try:
            candidate.rename(output)
        except OSError:
            if previous.exists():
                previous.rename(output)
            raise
        (build / "build-info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"PASS documentation at {output / 'index.html'}")


if __name__ == "__main__":
    main()
