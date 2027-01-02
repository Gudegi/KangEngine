"""Assemble and restore local Pages candidates without publishing anything."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree

from package_demo import GALLERY_FILES, GALLERY_LOADER, GUIDE, VIEWER_FILES
from verify_site import verify

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
CURRENT = BUILD / "docs-candidate"
PREVIOUS = BUILD / "docs-previous"
BASE = "https://gudegi.github.io/KangEngine/"
MANIFEST = "editions.json"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def site_files(site):
    return {
        path.relative_to(site).as_posix(): digest(path)
        for path in site.rglob("*")
        if path.is_file() and path != site / MANIFEST
    }


def web_inputs():
    build = BUILD / "web"
    files = [build / "docs-demo.kclip"]
    files.extend(build / "gallery" / name for name in GALLERY_FILES)
    files.extend((build / "gallery/g1").rglob("*"))
    for runtime in ("viewer", "physx"):
        for folder, names in (
            (build / runtime, VIEWER_FILES),
            (build / "demos" / runtime, (*VIEWER_FILES, GALLERY_LOADER)),
        ):
            for name in names:
                path = folder / name
                files.extend(path.rglob("*") if path.is_dir() else [path])
    return {
        str(path.relative_to(build)): digest(path)
        for path in files
        if not path.is_dir()
    }


def record_web():
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    dirty = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--",
            "web",
            "src",
            "bindings",
            "python",
            "Makefile",
            "CMakeLists.txt",
        ],
        cwd=ROOT,
    )
    evidence = {"revision": revision, "dirty": bool(dirty), "files": web_inputs()}
    (BUILD / "web/validated.json").write_text(
        json.dumps(evidence, sort_keys=True, indent=2) + "\n"
    )


def require_tagged_web(revision):
    evidence = json.loads((BUILD / "web/validated.json").read_text())
    if (
        evidence["dirty"]
        or evidence["revision"] != revision
        or evidence["files"] != web_inputs()
    ):
        raise ValueError(
            "Run make validate_web on the clean release tag before bundling its demos"
        )


def check_release(folder):
    info = json.loads((folder / "checks.json").read_text())
    version = folder.name
    if not re.fullmatch(r"\d+\.\d+\.\d+", version) or info["version"] != version:
        raise ValueError(f"Invalid edition identity in {folder}")
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"refs/tags/v{version}^{{commit}}"],
        cwd=ROOT,
        text=True,
    ).strip()
    if (
        revision != info["revision"]
        or not info["first_run"]
        or not info["extension_sha256"]
    ):
        raise ValueError(f"Recheck the tag and installed wheel for {version}")
    if info["files"] != site_files(folder / "site"):
        raise ValueError(f"Rebuild changed documentation for {version}")
    return revision


def require_committed_docs(site):
    # The checkout can be clean now even if the HTML was built before a commit.
    home = (site / "index.html").read_text()
    if re.search(r"\b[0-9a-f]{12,40} \+ local changes</div>", home):
        raise ValueError(f"Uncommitted documentation in {site}. Rebuild from a clean checkout.")


def copy_edition(source, target, prefix):
    require_committed_docs(source)
    # Each edition retains its own search index, static assets and demo paths.
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(".*", "*.bak"))
    sitemap = target / "sitemap.xml"
    urls = ElementTree.parse(sitemap).findall(".//{*}loc")
    pages = {node.text.removeprefix(BASE) for node in urls}
    search = (target / "searchindex.js").read_text().strip()
    docs = json.loads(search.removeprefix("Search.setIndex(").removesuffix(")"))[
        "docnames"
    ]
    expected = {name + ".html" for name in [*docs, "search", "genindex", "py-modindex"]}
    if pages != expected or len(pages) != len(urls):
        raise ValueError(f"Wrong sitemap or search index in {source}")
    for path in pages:
        file = target / path
        html = file.read_text()
        original = f'rel="canonical" href="{BASE}{path}"'
        if original not in html:
            raise ValueError(f"Invalid canonical URL in {file}")
        if prefix:
            html = html.replace(original, f'rel="canonical" href="{BASE}{prefix}{path}"')
        else:
            # The stable root can come from either a tag or a corrected local guide.
            html = re.sub(
                r'(<span class="ke-version-channel">)(Release|Unreleased)</span>',
                r'\1Stable</span>',
                html,
            )
        file.write_text(html)
    if prefix:
        for file in (sitemap, target / "robots.txt"):
            file.write_text(file.read_text().replace(BASE, BASE + prefix))
    if (target / "guide/scene_rendering/BROWSER_SCENE.html").is_file():
        verify(target)
    return sorted(pages)


def existing_versions(site):
    if site.is_symlink() or (site.exists() and not (site / MANIFEST).is_file()):
        raise ValueError(f"Refusing to replace an unrelated directory at {site}")
    if not site.exists():
        return set()
    info = json.loads((site / MANIFEST).read_text())
    present = {folder.name for folder in (site / "versions").iterdir()}
    if present != set(info["releases"]):
        raise ValueError(f"Unexpected or missing archives in {site}")
    return present


def published_editions():
    # Pin the manifest and any restored demos to the same Pages commit.
    for ref in ("refs/remotes/origin/gh-pages", "refs/heads/gh-pages"):
        commit = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", ref],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, check=False,
        ).stdout.strip()
        if commit:
            manifest = subprocess.check_output(
                ["git", "show", f"{commit}:{MANIFEST}"], cwd=ROOT
            )
            return commit, json.loads(manifest)
    return None, {"releases": {}}


def required_editions(stable):
    _, published = published_editions()
    versions = existing_versions(CURRENT) | existing_versions(PREVIOUS)
    versions.update(published["releases"])
    # Keep the first two published editions even on a single-branch clone.
    if stable != "0.3.0":
        versions.update(("0.3.0", "0.5.0"))
    return versions | {stable}


def preserve_archives(existing, available):
    missing = existing - available
    if missing:
        raise ValueError(f"Missing previously preserved releases: {sorted(missing)}")


def verify_candidate(site):
    versions = existing_versions(site)
    info = json.loads((site / MANIFEST).read_text())
    if info["stable"] not in versions:
        raise ValueError("The stable release must also be archived")
    files = site_files(site)
    if files != info["files"]:
        raise ValueError("Candidate changed after assembly")
    verify(site / "dev")
    return info


def verify_for_publication(stable):
    """Check the exact directory intended for manual publication."""
    info = verify_candidate(CURRENT)
    if info["stable"] != stable:
        raise ValueError(f"Expected stable {stable}, found {info['stable']}")
    preserve_archives(required_editions(stable), set(info["releases"]))
    require_committed_docs(CURRENT)
    require_committed_docs(CURRENT / "dev")
    for name, revision in info["releases"].items():
        if check_release(BUILD / "docs-releases" / name) != revision:
            raise ValueError(f"Rebuild candidate for v{name}")
        folder = CURRENT / "versions" / name
        require_committed_docs(folder)
        # An older stable root may only have a redirect to the development guide.
        if (folder / GUIDE).is_file():
            verify(folder)
            if name == stable:
                verify(CURRENT)
    print(f"Verified stable {stable} for manual publication from {CURRENT}")


def prepare(stable, *, update=False):
    if not stable:
        if not (CURRENT / MANIFEST).is_file():
            raise ValueError("Choose the initial release with make deploy_docs DOCS_STABLE=x.y.z")
        stable = json.loads((CURRENT / MANIFEST).read_text())["stable"]
    assemble(stable, update=update)
    verify_for_publication(stable)


def check_update(version, revision, info, site, archive):
    if info["target"] != f"v{version}":
        raise ValueError(f"Expected documentation for v{version}, got {info['target']}")

    # Autodoc and literal includes read the checkout, even before a version bump.
    paths = ["src", "bindings", "python/kangengine", "python/examples", "python/tools"]
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", revision, "--", *paths], cwd=ROOT
    )
    added = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "--", *paths], cwd=ROOT
    )
    if changed or added:
        raise ValueError(f"Source differs from v{version}. Use make deploy_docs for development.")
    if site_files(site / "demos") != site_files(archive / "demos"):
        raise ValueError(f"Web demos differ from v{version}")


def assemble(stable, *, update=False):
    releases = {
        folder.name: folder
        for folder in (BUILD / "docs-releases").iterdir()
        if folder.is_dir() and (folder / "checks.json").is_file()
    }
    preserve_archives(required_editions(stable), set(releases))
    revisions = {name: check_release(folder) for name, folder in releases.items()}
    development = BUILD / "docs"
    info = json.loads((ROOT / "docs/sphinx/_build/build-info.json").read_text())
    html = ROOT / "docs/sphinx/_build/html"
    if (
        info["revision"]
        != subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    ):
        raise ValueError("Rebuild development docs at the current revision")
    for file in html.rglob("*"):
        if not file.is_file() or any(
            p.startswith(".") for p in file.relative_to(html).parts
        ):
            continue
        relative = file.relative_to(html)
        if relative == GUIDE:
            continue
        if digest(development / relative) != digest(file):
            raise ValueError(f"Stale development package at {relative}")

    # Keep corrections across development deployments without changing tag archives.
    corrections = releases[stable] / "corrections"
    stable_site = releases[stable] / "site"
    if update:
        check_update(stable, revisions[stable], info, development, stable_site)
        stable_site = development
    elif corrections.exists():
        stable_site = corrections / "site"
        if site_files(stable_site) != json.loads((corrections / "files.json").read_text()):
            raise ValueError(f"Rebuild changed corrections for v{stable} with make docs_update")

    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        stage = Path(temp) / "candidate"
        editions = {
            "": (f"Stable v{stable}", stable_site),
            "dev/": (f"Development {info['target']}", development),
        }
        stable_archive = f"versions/{stable}/"
        for name in sorted(
            releases, key=lambda v: tuple(map(int, v.split("."))), reverse=True
        ):
            title = f"Permalink to v{name}" if name == stable else f"Archive v{name}"
            editions[f"versions/{name}/"] = (title, releases[name] / "site")
        pages = {
            key: copy_edition(source, stage / key, key)
            for key, (_, source) in editions.items()
        }

        # Only the stable site links to its original tag archive.
        for key in editions:
            links = [
                {
                    "label": title,
                    "pages": pages[dest],
                    "prefix": os.path.relpath(stage / dest, stage / key) + "/",
                }
                for dest, (title, _) in editions.items()
                if dest != key and (dest != stable_archive or not key)
            ]
            menu = {"links": links}
            if key != "dev/":
                menu["channel"] = "Archive" if key else "Stable"
            js = stage / key / "_static/ke-versions.js"
            placeholder = "const editions = { links: [] };"
            script = js.read_text()
            if placeholder not in script:
                raise ValueError(
                    f"Rebuild the documentation with the current version menu: {js}"
                )
            js.write_text(
                script.replace(placeholder, f"const editions = {json.dumps(menu)};")
            )

        # Preserve direct bookmarks to newer pages when stable predates them.
        for path in set(pages["dev/"]) - set(pages[""]):
            file = stage / path
            file.parent.mkdir(parents=True, exist_ok=True)
            dest = os.path.relpath(stage / "dev" / path, file.parent)
            file.write_text(
                '<!doctype html><meta charset="utf-8"><title>Development documentation</title>'
                f'<a href="{dest}">Open the development guide</a>'
                f"<script>location.replace({json.dumps(dest)} + location.search + location.hash)</script>"
            )
        for path in re.findall(
            re.escape(BASE) + r"([\w./-]+\.html)", (ROOT / "README.md").read_text()
        ):
            if not (stage / path).is_file():
                raise ValueError(f"Missing README destination: {path}")
        (stage / ".nojekyll").touch()
        files = site_files(stage)
        manifest = {
            "stable": stable,
            "releases": revisions,
            "development": info["revision"],
            "files": files,
        }
        (stage / MANIFEST).write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n"
        )
        verify_candidate(stage)
        if CURRENT.exists():
            verify_candidate(CURRENT)
            if (stage / MANIFEST).read_bytes() == (CURRENT / MANIFEST).read_bytes():
                print(f"Candidate already current at {CURRENT}")
                return

        saved = Path(temp) / "corrections"
        old = Path(temp) / "old-corrections"
        if update:
            shutil.copytree(development, saved / "site")
            (saved / "files.json").write_text(json.dumps(site_files(saved / "site")))
        if CURRENT.exists():
            if PREVIOUS.exists():
                PREVIOUS.rename(Path(temp) / "older")
            CURRENT.rename(PREVIOUS)
        try:
            if update:
                if corrections.exists():
                    corrections.rename(old)
                saved.rename(corrections)
            stage.rename(CURRENT)
        except OSError:
            if update and not saved.exists():
                corrections.rename(saved)
            if old.exists():
                old.rename(corrections)
            if PREVIOUS.exists() and not CURRENT.exists():
                PREVIOUS.rename(CURRENT)
            raise
    print(f"PASS {len(files)} files in {CURRENT}")


def restore():
    verify_candidate(PREVIOUS)
    verify_candidate(CURRENT)
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        saved = Path(temp) / "saved"
        CURRENT.rename(saved)
        try:
            PREVIOUS.rename(CURRENT)
        except OSError:
            saved.rename(CURRENT)
            raise
        saved.rename(PREVIOUS)
    print(f"Restored {CURRENT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--stable", help="A locally verified release number")
    action.add_argument("--prepare", help="Assemble and check the selected or current stable release")
    action.add_argument("--update-stable", action="store_true", help="Refresh the current stable guide")
    action.add_argument("--restore", action="store_true")
    action.add_argument("--record-web", action="store_true")
    action.add_argument("--verify-stable", help="Verify the candidate for manual publication")
    args = parser.parse_args()
    if args.record_web:
        record_web()
    elif args.update_stable:
        prepare(None, update=True)
    elif args.prepare is not None:
        prepare(args.prepare)
    elif args.verify_stable:
        verify_for_publication(args.verify_stable)
    elif args.restore:
        restore()
    else:
        assemble(args.stable)
