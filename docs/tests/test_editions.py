"""Reject stale or incomplete release inputs before replacing local editions."""

import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import call, patch

import release_docs
import tagged_docs
from tagged_docs import require_matching_source

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "web/scripts"))
import docs_candidate as candidate
from pack_docs import pack_docs
from package_demo import GUIDE, SHARED_FILES, VIEWER_FILES, package

ROOT = Path(__file__).resolve().parents[2]


class EditionsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_current_installation_matches_package(self):
        project = tomllib.loads((ROOT / "python/pyproject.toml").read_text())
        version = project["project"]["version"]
        lock = tomllib.loads((ROOT / "python/uv.lock").read_text())
        local = next(p for p in lock["package"] if p["name"] == "kangengine")
        self.assertEqual(local["version"], version)
        for path in ("README.md", "docs/sphinx/index.md", "docs/getting_started/INSTALLATION.md"):
            self.assertIn("uv pip install kangengine", (ROOT / path).read_text().splitlines(), path)
        self.assertIn('uv pip install "kangengine[newton]"', (ROOT / "docs/NEWTON.md").read_text().splitlines())
        guides = ROOT / "docs/getting_started"
        self.assertIn("version('kangengine')", (guides / "VERIFY_INSTALLATION.md").read_text())
        support = (guides / "SUPPORT.md").read_text()
        self.assertIn(f"## Python wheel {version}", support)
        self.assertIn("## Source build", support)
        self.assertIn(f"## Release {version}", (ROOT / "docs/CHANGELOG.md").read_text())

    def test_tagged_gallery_uses_demo_builds(self):
        html = self.root / "html"
        (html / GUIDE).parent.mkdir(parents=True)
        (html / GUIDE).touch()
        site = self.root / "site"
        web = self.root / "build/web"
        web.mkdir(parents=True)
        (web / "docs-demo.kclip").touch()
        with (
            patch.object(tagged_docs, "ROOT", self.root),
            patch.object(tagged_docs, "require_tagged_web") as guard,
            patch("pack_docs.package") as bundle,
            patch("pack_docs.verify") as check,
        ):
            tagged_docs.package_tagged_site(self.root, "tag", html, site)
        guard.assert_called_once_with("tag")
        bundle.assert_called_once_with(
            web / "demos/viewer", web / "docs-demo.kclip", site, html, web / "demos/physx"
        )
        check.assert_called_once_with(site)

    def test_release_reuses_verified_web_build(self):
        with (
            patch.object(release_docs, "require_tagged_web") as verify,
            patch("subprocess.run") as run,
        ):
            release_docs.ensure_web("tag")
        verify.assert_called_once_with("tag")
        run.assert_not_called()

    def test_fresh_release_restores_archives_before_building_current_demos(self):
        published = {"releases": {"0.3.0": "old", "0.5.0": "prior", "0.5.1": "latest"}}
        with (
            patch.object(candidate, "CURRENT", self.root / "current"),
            patch.object(candidate, "PREVIOUS", self.root / "previous"),
            patch.object(candidate, "published_editions", return_value=("pages", published)),
            patch.object(release_docs, "ROOT", self.root),
            patch.object(tagged_docs, "tag_revision", side_effect=lambda version: "v" + version),
            patch.object(release_docs, "ensure_web") as web,
            patch.object(release_docs, "build_edition") as build,
        ):
            release_docs.prepare_editions("0.5.2", "uv")
        web.assert_called_once_with("v0.5.2")
        self.assertEqual(build.call_args_list, [
            call("0.3.0", "v0.3.0", "uv", archive=True),
            call("0.5.0", "v0.5.0", "uv", archive=True),
            call("0.5.1", "v0.5.1", "uv", archive=True),
            call("0.5.2", "v0.5.2", "uv"),
        ])

    def test_verified_archives_are_reused_without_pages_branch(self):
        for version in ("0.3.0", "0.5.0"):
            archive = self.root / "build/docs-releases" / version
            archive.mkdir(parents=True)
            (archive / "checks.json").touch()
        with (
            patch.object(candidate, "CURRENT", self.root / "current"),
            patch.object(candidate, "PREVIOUS", self.root / "previous"),
            patch.object(candidate, "published_editions", return_value=(None, {"releases": {}})),
            patch.object(release_docs, "ROOT", self.root),
            patch.object(tagged_docs, "tag_revision", return_value="tag"),
            patch.object(release_docs, "ensure_web"),
            patch.object(release_docs, "check_release") as check,
            patch.object(release_docs, "build_edition") as build,
        ):
            release_docs.prepare_editions("0.5.1", "uv")
            with self.assertRaisesRegex(ValueError, "0.5.0"):
                candidate.preserve_archives(candidate.required_editions("0.5.1"), {"0.3.0", "0.5.1"})
        self.assertEqual([args.args[0].name for args in check.call_args_list], ["0.3.0", "0.5.0"])
        build.assert_called_once_with("0.5.1", "tag", "uv")

    def test_archived_demos_require_matching_release_and_files(self):
        demo = self.root / "viewer.wasm"
        demo.write_bytes(b"archived")
        path = "versions/0.5.0/demos/viewer.wasm"
        manifest = {"releases": {"0.5.0": "tag"}, "files": {path: candidate.digest(demo)}}

        def export(tree, site, directory):
            self.assertEqual((tree, directory), ("pages:versions/0.5.0", "demos"))
            (site / directory).mkdir(parents=True)
            (site / directory / demo.name).write_bytes(demo.read_bytes())

        with (
            patch.object(tagged_docs, "published_editions", return_value=("pages", manifest)),
            patch.object(tagged_docs, "extract_tree", side_effect=export) as run,
        ):
            with self.assertRaisesRegex(ValueError, "Missing matching"):
                tagged_docs.restore_demos("0.5.0", "other", self.root / "wrong")
            run.assert_not_called()
            tagged_docs.restore_demos("0.5.0", "tag", self.root / "valid")
            self.assertEqual((self.root / "valid/demos/viewer.wasm").read_bytes(), b"archived")
            demo.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "manifest"):
                tagged_docs.restore_demos("0.5.0", "tag", self.root / "invalid")

    def test_release_rechecks_web_build_after_validation(self):
        with (
            patch.object(
                release_docs,
                "require_tagged_web",
                side_effect=[FileNotFoundError(), ValueError("dirty")],
            ),
            patch("subprocess.check_output", return_value="tag\n"),
            patch("subprocess.run") as run,
            self.assertRaisesRegex(ValueError, "dirty"),
        ):
            release_docs.ensure_web("tag")
        run.assert_called_once_with(["make", "validate_web"], cwd=ROOT, check=True)

    def test_dirty_preview_cannot_become_a_release_or_development_edition(self):
        home = self.root / "index.html"
        revision = '<div class="ke-version-source">Current source<br>0123456789ab'
        home.write_text(revision + "</div>")
        candidate.require_committed_docs(self.root)
        home.write_text(revision + " + local changes</div>")
        for prefix in ("", "dev/", "versions/0.5.1/"):
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, "clean checkout"):
                candidate.copy_edition(self.root, self.root / "output", prefix)

    def test_publication_rejects_wrong_stable_version(self):
        with (
            patch.object(candidate, "verify_candidate", return_value={"stable": "0.3.0"}),
            self.assertRaisesRegex(ValueError, "Expected stable"),
        ):
            candidate.verify_for_publication("0.5.0")

    def test_prepare_requires_initial_release_and_preserves_selection(self):
        with (
            patch.object(candidate, "CURRENT", self.root),
            patch.object(candidate, "assemble") as assemble,
            patch.object(candidate, "verify_for_publication") as verify,
        ):
            with self.assertRaisesRegex(ValueError, "DOCS_STABLE"):
                candidate.prepare("")
            assemble.assert_not_called()
            (self.root / candidate.MANIFEST).write_text('{"stable":"0.3.0"}')
            candidate.prepare("")
            assemble.assert_called_once_with("0.3.0", update=False)
            verify.assert_called_once_with("0.3.0")
            candidate.prepare(None, update=True)
            assemble.assert_called_with("0.3.0", update=True)
            candidate.prepare("0.5.0")
            assemble.assert_called_with("0.5.0", update=False)
            verify.assert_called_with("0.5.0")

    def test_stable_update_requires_matching_version_source_and_demos(self):
        site, archive = self.root / "site", self.root / "archive"
        for folder in (site, archive):
            (folder / "demos").mkdir(parents=True)
            (folder / "demos/viewer.wasm").write_bytes(b"verified")
        (site / "guide.html").write_text("Updated guide")
        info = {"target": "v0.5.0"}
        with patch.object(candidate.subprocess, "check_output", return_value=b""):
            candidate.check_update("0.5.0", "tag", info, site, archive)
            with self.assertRaisesRegex(ValueError, "Expected documentation"):
                candidate.check_update("0.3.0", "tag", info, site, archive)
            (site / "demos/viewer.wasm").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Web demos differ"):
                candidate.check_update("0.5.0", "tag", info, site, archive)
        for changes in ([b"bindings/api.cpp", b""], [b"", b"python/kangengine/new.py"]):
            with (
                patch.object(candidate.subprocess, "check_output", side_effect=changes),
                self.assertRaisesRegex(ValueError, "Source differs"),
            ):
                candidate.check_update("0.5.0", "tag", info, site, archive)

    def test_gallery_requires_identical_shared_assets(self):
        html = self.root / "html"
        (html / GUIDE).parent.mkdir(parents=True)
        (html / GUIDE).write_text(
            '<div id="kang-scene-section" hidden><div id="kang-physics-section" hidden>'
        )
        (html / "index.html").touch()
        (html / "examples").mkdir()
        (html / "examples/index.html").write_text('<div id="ke-gallery"></div>')
        clip = self.root / "demo.kclip"
        clip.touch()
        scene, physics = self.root / "scene", self.root / "physics"
        for folder in (scene, physics):
            (folder / "licenses/physx").mkdir(parents=True)
            (folder / "licenses/physx/LICENSE.md").touch()
            for name in set(VIEWER_FILES).union(SHARED_FILES) - {"licenses"}:
                (folder / name).touch()

        output = self.root / "site"
        for name in SHARED_FILES:
            with self.subTest(asset=name):
                (physics / name).write_bytes(b"stale")
                with self.assertRaisesRegex(ValueError, name):
                    package(scene, clip, output, html, physics)
                self.assertFalse(output.exists())
                (physics / name).write_bytes(b"")

    def test_tags_and_stubs_must_match(self):
        source = self.root / "source"
        wheel = self.root / "wheel"
        for path in (source, wheel):
            path.mkdir()
            (path / "api.pyi").write_text("def position() -> float: ...")
        require_matching_source(source, wheel)
        (wheel / "api.pyi").write_text("def position() -> int: ...")
        with self.assertRaisesRegex(ValueError, "api.pyi"):
            require_matching_source(source, wheel)

    def test_tagged_editor_and_bundled_walk_match_the_wheel(self):
        source = self.root / "source"
        package = self.root / "installed/kangengine"
        editor = source / "python/tools/kangengine_editor"
        example = editor / "addons/local.py"
        example.parent.mkdir(parents=True)
        example.touch()
        for root in (editor, package.parent / "kangengine_editor"):
            (root / "animation").mkdir(parents=True)
            (root / "animation/kw_walk.py").write_text("frames = 211")
        for root in (source, package):
            folder = root / "assets/characters/kw"
            (folder / "motions").mkdir(parents=True)
            (folder / "kw.xml").write_bytes(b"rig")
            (folder / "motions/Walking.npy").write_bytes(b"clip")
        tagged_docs.check_editor_files(source, package)
        for path in (
            package.parent / "kangengine_editor/animation/kw_walk.py",
            package / "assets/characters/kw/kw.xml",
            package / "assets/characters/kw/motions/Walking.npy",
        ):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(b"stale")
                with self.assertRaisesRegex(ValueError, path.name):
                    tagged_docs.check_editor_files(source, package)
                path.write_bytes(original)

    def test_tag_must_match_release(self):
        folder = self.root / "0.5.0"
        folder.mkdir()
        info = {"version": "0.5.0", "revision": "old"}
        (folder / "checks.json").write_text(json.dumps(info))
        with (
            patch.object(candidate.subprocess, "check_output", return_value="new"),
            self.assertRaisesRegex(ValueError, "Recheck"),
        ):
            candidate.check_release(folder)

    def test_release_rejects_changed_web_artifacts(self):
        (self.root / "web").mkdir()
        evidence = {"revision": "tag", "dirty": False, "files": {"demo": "original"}}
        (self.root / "web/validated.json").write_text(json.dumps(evidence))
        with (
            patch.object(candidate, "BUILD", self.root),
            patch.object(candidate, "web_inputs", return_value={"demo": "changed"}),
            self.assertRaisesRegex(ValueError, "validate_web"),
        ):
            candidate.require_tagged_web("tag")

    def test_keep_archives(self):
        with self.assertRaisesRegex(ValueError, "0.3.0"):
            candidate.preserve_archives({"0.3.0"}, {"0.5.0"})

    def test_gallery_rejects_python_changes_after_export(self):
        html = self.root / "docs/sphinx/_build/html"
        web = self.root / "build/web"
        for path in (html / GUIDE, web / "docs-demo.kclip"):
            path.parent.mkdir(parents=True)
            path.touch()
        (html / "examples").mkdir()
        (html / "examples/index.html").write_text('<div id="ke-gallery"></div>')
        source = self.root / "python/examples/sim_world_minimal.py"
        source.parent.mkdir(parents=True)
        source.write_text("SPAWN_POS = [0, 0, 1.8]")
        (web / "gallery").mkdir()
        (web / "gallery/gallery.json").write_text(
            json.dumps({"sources": {source.name: candidate.digest(source)}})
        )
        source.write_text("SPAWN_POS = [0, 0, 3.0]")
        with self.assertRaisesRegex(ValueError, "sim_world_minimal.py"):
            pack_docs(self.root)

    def test_single_edition_packer_preserves_versions(self):
        for relative in [
            Path("docs/sphinx/_build/html") / GUIDE,
            Path("build/web/docs-demo.kclip"),
            Path("build/docs/demos/scene/manifest.json"),
            Path("build/docs/versions/0.3.0/index.html"),
        ]:
            path = self.root / relative
            path.parent.mkdir(parents=True)
            path.touch()
        with self.assertRaisesRegex(ValueError, "versioned"):
            pack_docs(self.root)
        self.assertTrue(path.is_file())
