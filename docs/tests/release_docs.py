"""Prepare verified tag editions before assembling the local Pages site."""

import argparse
import subprocess
import tempfile
import tomllib
from pathlib import Path

import tagged_docs
from docs_candidate import check_release, require_tagged_web

ROOT = tagged_docs.ROOT


def docs_pins(revision):
    # Autodoc extensions can change the public signatures even on patch updates.
    lock = subprocess.check_output(
        ["git", "show", f"{revision}:python/uv.lock"], cwd=ROOT, text=True
    )
    packages = tomllib.loads(lock)["package"]
    engine = next(p for p in packages if p["name"] == "kangengine")
    names = {d["name"] for d in engine["optional-dependencies"]["docs"]}
    return [f"{p['name']}=={p['version']}" for p in packages if p["name"] in names]


def build_edition(version, revision, uv):
    print(f"Building v{version} from the published wheel", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"ke-docs-{version}-") as temp:
        env = Path(temp) / "venv"
        python = env / "bin/python"
        subprocess.run([uv, "--no-config", "venv", "--python", "3.12", env], check=True)
        subprocess.run(
            [
                uv, "--no-config", "pip", "install", "--python", python,
                f"kangengine[docs]=={version}", *docs_pins(revision),
            ],
            check=True,
        )
        subprocess.run([python, "-I", tagged_docs.__file__, version], check=True)


def ensure_web(revision):
    try:
        require_tagged_web(revision)
    except (FileNotFoundError, ValueError):
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
        if head.strip() != revision:
            raise SystemExit("Run make validate_web on the clean release tag first.") from None
    else:
        print("Reusing verified web demos", flush=True)
        return

    subprocess.run(["make", "validate_web"], cwd=ROOT, check=True)
    require_tagged_web(revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--uv", default="uv")
    args = parser.parse_args()
    revision = tagged_docs.tag_revision(args.version)

    # The original guide predates the WASM demos and supplies the legacy bookmarks.
    archive = ROOT / "build/docs-releases/0.3.0"
    if args.version != archive.name:
        ensure_web(revision)
        if (archive / "checks.json").is_file():
            check_release(archive)
            print(f"Reusing verified v{archive.name} archive", flush=True)
        else:
            build_edition(archive.name, tagged_docs.tag_revision(archive.name), args.uv)

    build_edition(args.version, revision, args.uv)


if __name__ == "__main__":
    main()
