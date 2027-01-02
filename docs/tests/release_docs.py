"""Prepare verified tag editions before assembling the local Pages site."""

import argparse
import subprocess
import tempfile
import tomllib
from pathlib import Path

import tagged_docs
from docs_candidate import check_release, require_tagged_web, required_editions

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


def build_edition(version, revision, uv, *, archive=False):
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
        command = [python, "-I", tagged_docs.__file__, version]
        if archive:
            command.append("--archive")
        subprocess.run(command, check=True)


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


def prepare_editions(version, uv):
    revision = tagged_docs.tag_revision(version)
    for previous in sorted(required_editions(version) - {version}):
        archive = ROOT / "build/docs-releases" / previous
        if (archive / "checks.json").is_file():
            check_release(archive)
            print(f"Reusing verified v{previous} archive", flush=True)
        else:
            build_edition(previous, tagged_docs.tag_revision(previous), uv, archive=True)

    # The original guide predates the WASM demos.
    if version != "0.3.0":
        ensure_web(revision)
    build_edition(version, revision, uv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--uv", default="uv")
    args = parser.parse_args()
    prepare_editions(args.version, args.uv)


if __name__ == "__main__":
    main()
