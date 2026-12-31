"""Build a fresh candidate and publish only validated HTML to the local preview."""

from pathlib import Path
import subprocess
import sys
import tempfile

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

        previous = Path(tmp) / "previous"
        if output.exists():
            output.rename(previous)
        try:
            candidate.rename(output)
        except OSError:
            if previous.exists():
                previous.rename(output)
            raise
    print(f"PASS documentation at {output / 'index.html'}")


if __name__ == "__main__":
    main()
