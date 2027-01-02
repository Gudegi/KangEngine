"""Build a tagged edition in an isolated wheel environment for the local candidate."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "web/scripts"))

from docs_candidate import published_editions, require_tagged_web, site_files  # noqa: E402
from pack_docs import package_site  # noqa: E402
from package_demo import GUIDE, browser_guide  # noqa: E402
from verify_site import verify  # noqa: E402


def require_matching_source(source, installed, *, exclude=None):
    for file in sorted(source.rglob("*")):
        if file.suffix not in {".py", ".pyi"}:
            continue
        relative = file.relative_to(source)
        if relative.parts[0] == exclude:
            continue
        if file.read_bytes() != (installed / relative).read_bytes():
            raise ValueError(f"Wheel and tag disagree on {relative}")


def check_editor_files(source, package):
    editor = source / "python/tools/kangengine_editor"
    if not editor.is_dir():
        return
    require_matching_source(editor, package.parent / "kangengine_editor", exclude="addons")
    if (editor / "animation/kw_walk.py").is_file():
        for name in ("kw.xml", "motions/Walking.npy"):
            asset = Path("assets/characters/kw") / name
            if (source / asset).read_bytes() != (package / asset).read_bytes():
                raise ValueError(f"Wheel and tag disagree on {asset}")


def render(source, version, revision, output):
    import kangengine
    from kangengine._core import _ke
    from sphinx.application import Sphinx

    distribution = metadata.distribution("kangengine")
    tag_version = tomllib.loads((source / "python/pyproject.toml").read_text())[
        "project"
    ]["version"]
    if distribution.version != version or tag_version != version:
        raise ValueError(
            f"Expected {version}, got wheel {distribution.version} and tag {tag_version}"
        )
    package = Path(distribution.locate_file("kangengine")).resolve()
    module = Path(kangengine.__file__).resolve()
    native = Path(_ke.__file__).resolve()
    if (
        not package.is_relative_to(Path(sys.prefix).resolve())
        or package.is_relative_to(ROOT)
        or module.parent != package
        or native.parent != package
    ):
        raise ValueError("Use an isolated installed wheel outside the checkout")
    require_matching_source(source / "python/kangengine", package)
    check_editor_files(source, package)

    # Use this tag's docs and stubs. Only the version navigation is shared.
    sphinx = source / "docs/sphinx"
    for asset in (
        "_templates/page.html",
        "_static/ke-versions.js",
        "_static/ke-versions.css",
    ):
        shutil.copyfile(ROOT / "docs/sphinx" / asset, sphinx / asset)
    app = Sphinx(
        sphinx,
        sphinx,
        output,
        source / "doctrees",
        "html",
        freshenv=True,
        warningiserror=True,
    )
    app.config.html_context.update(
        docs_target=version,
        docs_channel="Release",
        source_version=version,
        docs_revision=revision[:12],
    )
    app.build(force_all=True)
    if app.statuscode:
        raise RuntimeError("Tagged Sphinx build failed")
    if sys.modules["kangengine"] is not kangengine or kangengine._core._ke is not _ke:
        raise ValueError("Autodoc changed the active package")
    # The installed Sphinx extensions can differ from the development lockfile.
    checks = source / "docs/tests"
    subprocess.run(
        [sys.executable, "-I", str(checks / "check_api_output.py"), str(output / "api")],
        check=True,
    )
    if (checks / "check_site.py").is_file():
        subprocess.run(
            [sys.executable, str(checks / "check_site.py"), str(output)],
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            check=True,
        )
    return {
        "version": version,
        "revision": revision,
        "module": str(module),
        "extension": str(native),
        "extension_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
    }


def extract_tree(tree, destination, *paths):
    with tempfile.TemporaryFile(dir=destination.parent) as archive:
        subprocess.run(
            ["git", "archive", tree, *paths], cwd=ROOT, stdout=archive, check=True
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive) as stream:
            stream.extractall(destination, filter="data")


def restore_demos(version, revision, site):
    # Older WASM builds belong to their own tag. Never substitute the current build.
    commit, manifest = published_editions()
    if manifest["releases"].get(version) != revision:
        raise ValueError(
            f"Missing matching v{version} demos. Fetch gh-pages and the release tags "
            f"or restore build/docs-releases/{version} from a verified build."
        )
    prefix = f"versions/{version}/demos/"
    expected = {
        path.removeprefix(prefix): digest
        for path, digest in manifest["files"].items() if path.startswith(prefix)
    }
    extract_tree(f"{commit}:versions/{version}", site, "demos")
    if not expected or site_files(site / "demos") != expected:
        raise ValueError(f"Published demos differ from the v{version} manifest")


def package_tagged_site(source, revision, html, site, *, archive_version=None):
    if not (html / GUIDE).is_file():
        html.rename(site)
    elif archive_version:
        html.rename(site)
        restore_demos(archive_version, revision, site)
        (site / GUIDE).write_text(browser_guide(site, physics=True))
        verify(site)
    else:
        require_tagged_web(revision)
        package_site(source, ROOT / "build/web", html, site)


def tag_revision(version):
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Expected a three-part release number")
    tag = "refs/tags/v" + version
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", tag + "^{commit}"], text=True, cwd=ROOT
    ).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--archive", action="store_true", help="Reuse this release's published demos")
    args = parser.parse_args()
    version = args.version
    revision = tag_revision(version)
    output = ROOT / "build/docs-releases" / version
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.is_symlink() or (
        output.exists() and not (output / "checks.json").is_file()
    ):
        raise ValueError(f"Refusing to replace an unrelated directory at {output}")

    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        extras = subprocess.check_output(
            [
                "git", "ls-tree", "--name-only", revision, "--",
                "images", "python/tools/kangengine_editor", "assets/characters/kw",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
        source = stage / "source"
        extract_tree(
            revision, source, "README.md", "docs", "python/pyproject.toml",
            "python/kangengine", "python/examples", *extras,
        )
        # Use the tagged guide and its runner together when available.
        first_run = source / "docs/tests/first_run.py"
        if not first_run.is_file():
            first_run = ROOT / "docs/tests/first_run.py"
        with tempfile.TemporaryDirectory() as cwd:
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(first_run),
                    "--wheel",
                    version,
                ],
                cwd=cwd,
                check=True,
                timeout=90,
                env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            )
        candidate = stage / "edition"
        candidate.mkdir()
        site = candidate / "site"
        html = stage / "html"
        info = render(source, version, revision, html)
        package_tagged_site(
            source, revision, html, site, archive_version=version if args.archive else None
        )
        info["files"] = site_files(site)
        info["first_run"] = True
        (candidate / "checks.json").write_text(json.dumps(info, indent=2) + "\n")
        if output.exists():
            output.rename(stage / "old")
        try:
            candidate.rename(output)
        except OSError:
            if (stage / "old").exists():
                (stage / "old").rename(output)
            raise
    print(f"PASS v{version} at {revision} in {output}")


if __name__ == "__main__":
    main()
