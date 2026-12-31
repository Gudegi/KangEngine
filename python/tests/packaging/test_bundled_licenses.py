"""Check selected-build staging and bundled dependency notices."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/wheel"))
from pack_wheel import stage_project
from wheel_licenses import (
    BUNDLE, INVENTORY, LIBRARY_PROJECTS, inspect_license_bundle, write_license_bundle,
)


class BundledLicenseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # The selected build here is a byte fixture, not a Mach-O binary.
        self.enterContext(patch("pack_wheel.relocate_macos_extension"))
        self.source = self.root / "source"
        self.compiled = self.root / "build/kangengine"
        self.destination = self.root / "stage"
        for directory in (self.source / "kangengine/licenses",
                          self.compiled / "licenses", self.destination):
            directory.mkdir(parents=True)
        for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "README.md"):
            (self.source / name).write_text("source metadata")
        (self.root / "LICENSE").write_bytes(b"project license\n")
        (self.source / "kangengine/__init__.py").write_text("")
        editor = self.source / "tools/kangengine_editor"
        (editor / "addons").mkdir(parents=True)
        (editor / "addons/local.py").touch()
        (editor / "editor.py").touch()
        (self.source / "kangengine/licenses/ufbx.txt").write_text("wrong build")
        (self.source / "kangengine/_build_config.json").write_text(
            '{"webgpu_backend": "vulkan"}'
        )
        (self.compiled / "_kangengine.so").write_bytes(b"selected extension")
        (self.compiled / "_build_config.json").write_text('{"webgpu_backend": ""}')
        branding = self.compiled / "assets/branding"
        branding.mkdir(parents=True)
        for name in ("favicon-512.png", "KangEngine.desktop"):
            (branding / name).write_bytes(b"selected build asset")
        self.notices = {
            "ufbx/LICENSE": b"selected ufbx notice \n",
            "tbb/LICENSE": b"selected TBB notice\n",
            "tbb/NOTICE": b"upstream attribution\n",
        }
        for name, content in self.notices.items():
            path = self.compiled / "licenses" / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)
        (self.compiled / "licenses/manifest.txt").write_text("\n".join(self.notices) + "\n")
        (self.compiled / "licenses/versions.json").write_text(
            json.dumps({"ufbx": "1", "tbb": "2"})
        )
        (self.compiled / "licenses/stale.txt").write_text("not selected")

    def test_project_license_and_pypi_readme_are_staged_from_repository(self):
        (self.source / "README.md").unlink()
        readme = self.root / "README.md"
        readme.write_text(
            '<source srcset="docs/images/dark.svg">\n'
            '<img src="docs/images/light.svg">\n'
            '![Demo](docs/images/demo.png)\n'
            '[License](LICENSE) [Examples](python/examples)\n'
            '[Install](docs/setup.md#build) [Here](#here) [PyPI](https://pypi.org/)\n'
        )
        (self.root / "python/examples").mkdir(parents=True)
        original = readme.read_bytes()
        with patch("pack_wheel.sys.platform", "darwin"):
            stage_project(self.source, self.destination,
                          extension=self.compiled / "_kangengine.so")
        self.assertEqual(readme.read_bytes(), original)
        self.assertEqual((self.destination / "LICENSE").read_bytes(), b"project license\n")
        staged = (self.destination / "README.md").read_text()
        raw = "https://raw.githubusercontent.com/Gudegi/KangEngine/main/docs/images"
        repo = "https://github.com/Gudegi/KangEngine"
        self.assertIn(f'srcset="{raw}/dark.svg"', staged)
        self.assertIn(f'src="{raw}/light.svg"', staged)
        self.assertIn(f"![Demo]({raw}/demo.png)", staged)
        self.assertIn(f"[License]({repo}/blob/main/LICENSE)", staged)
        self.assertIn(f"[Examples]({repo}/tree/main/python/examples)", staged)
        self.assertIn(f"[Install]({repo}/blob/main/docs/setup.md#build)", staged)
        self.assertIn("[Here](#here) [PyPI](https://pypi.org/)", staged)

    def test_selected_build_preserves_license_and_notice_bytes(self):
        with patch("pack_wheel.sys.platform", "darwin"):
            stage_project(self.source, self.destination,
                          extension=self.compiled / "_kangengine.so")
        licenses = self.destination / "kangengine/licenses"
        editor = self.destination / "tools/kangengine_editor"
        self.assertTrue((editor / "editor.py").is_file())
        self.assertFalse((editor / "addons").exists())
        self.assertEqual(
            json.loads((self.destination / "kangengine/_build_config.json").read_text()),
            {"webgpu_backend": ""},
        )
        self.assertEqual({p.name for p in licenses.iterdir()}, {INVENTORY, BUNDLE})
        with zipfile.ZipFile(licenses / BUNDLE) as archive:
            self.assertEqual(set(archive.namelist()), set(self.notices))
            for name, content in self.notices.items():
                self.assertEqual(archive.read(name), content)
        self.assertIn("tbb\t2\ttbb/NOTICE", (licenses / INVENTORY).read_text())

    def test_missing_build_notice_does_not_fall_back_to_source(self):
        (self.compiled / "licenses/ufbx/LICENSE").unlink()
        with patch("pack_wheel.sys.platform", "darwin"), self.assertRaises(FileNotFoundError):
            stage_project(self.source, self.destination,
                          extension=self.compiled / "_kangengine.so")

    def test_assets_are_staged_without_a_development_build(self):
        external = self.compiled / "assets/external"
        external.mkdir()
        (external / "large_asset.bin").write_bytes(b"excluded")
        with patch("pack_wheel.sys.platform", "darwin"):
            stage_project(self.source, self.destination,
                          extension=self.compiled / "_kangengine.so")
        assets = self.destination / "kangengine/assets"
        for name in ("favicon-512.png", "KangEngine.desktop"):
            self.assertEqual((assets / "branding" / name).read_bytes(),
                             b"selected build asset")
        self.assertFalse((assets / "external").exists())

    def test_stale_development_assets_are_not_merged(self):
        assets = self.source / "kangengine/assets"
        (assets / "branding").mkdir(parents=True)
        (assets / "branding/favicon-512.png").write_bytes(b"old icon")
        (assets / "stale.txt").write_text("development only")
        with patch("pack_wheel.sys.platform", "darwin"):
            stage_project(self.source, self.destination,
                          extension=self.compiled / "_kangengine.so")
        staged = self.destination / "kangengine/assets"
        self.assertEqual((staged / "branding/favicon-512.png").read_bytes(),
                         b"selected build asset")
        self.assertFalse((staged / "stale.txt").exists())

    def test_missing_build_assets_do_not_fall_back_to_source(self):
        shutil.copytree(self.compiled / "assets", self.source / "kangengine/assets")
        shutil.rmtree(self.compiled / "assets")
        with patch("pack_wheel.sys.platform", "darwin"), self.assertRaises(FileNotFoundError):
            stage_project(self.source, self.destination,
                          extension=self.compiled / "_kangengine.so")

    def wheel(self, projects, binaries=(), *, damaged=None, backend=""):
        sources = {}
        for project in projects:
            path = self.root / f"{project}.txt"
            path.write_text(f"{project} upstream license")
            sources[f"{project}/LICENSE"] = path
        bundle = self.root / "bundle"
        write_license_bundle(bundle, sources, {p: "1" for p in projects})
        if damaged is not None:
            with zipfile.ZipFile(bundle / BUNDLE, "w") as archive:
                for name, content in damaged.items():
                    archive.writestr(name, content)
        wheel = self.root / "fixture.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("kangengine/_build_config.json",
                             json.dumps({"webgpu_backend": backend}))
            for name in (INVENTORY, BUNDLE):
                archive.write(bundle / name, f"kangengine/licenses/{name}")
            for binary in binaries:
                archive.writestr(binary, b"native fixture")
        return wheel

    def test_missing_or_empty_zipped_notice_fails(self):
        for damaged in ({}, {"ufbx/LICENSE": " \n"}):
            with self.subTest(damaged=damaged):
                wheel = self.wheel({"ufbx"}, damaged=damaged)
                with zipfile.ZipFile(wheel) as archive, self.assertRaises(AssertionError):
                    inspect_license_bundle(archive, "kangengine")

    def test_auditwheel_renamed_library_requires_its_notice(self):
        binary = "kangengine.libs/libtbb-01234567.so.12"
        wheel = self.wheel({"ufbx"}, [binary])
        with zipfile.ZipFile(wheel) as archive, self.assertRaisesRegex(AssertionError, "tbb"):
            inspect_license_bundle(archive, "kangengine")
        wheel = self.wheel({"ufbx", "tbb"}, [binary])
        with zipfile.ZipFile(wheel) as archive:
            inspect_license_bundle(archive, "kangengine")

    def test_unknown_bundled_library_fails(self):
        wheel = self.wheel({"ufbx"}, ["kangengine.libs/libunknown-abc.so.1"])
        with zipfile.ZipFile(wheel) as archive, self.assertRaisesRegex(AssertionError, "No license mapping"):
            inspect_license_bundle(archive, "kangengine")

    def test_static_dependency_requires_notice_without_separate_library(self):
        projects = LIBRARY_PROJECTS["_kangengine.so"] - {"ufbx"}
        wheel = self.wheel(projects, ["kangengine/_kangengine.so"])
        with zipfile.ZipFile(wheel) as archive, self.assertRaisesRegex(AssertionError, "ufbx"):
            inspect_license_bundle(archive, "kangengine")

    def test_usd_requires_its_embedded_dependencies(self):
        wheel = self.wheel({"OpenUSD"}, ["kangengine/_native/lib/libusd_usd.so"])
        with zipfile.ZipFile(wheel) as archive, self.assertRaisesRegex(AssertionError, "tbb"):
            inspect_license_bundle(archive, "kangengine")

    def test_webgpu_static_notices_are_required_by_build_config(self):
        for backend in ("metal", "vulkan"):
            with self.subTest(backend=backend):
                wheel = self.wheel({"ufbx"}, backend=backend)
                with zipfile.ZipFile(wheel) as archive, self.assertRaisesRegex(
                    AssertionError, "Dawn"
                ):
                    inspect_license_bundle(archive, "kangengine")
                wheel = self.wheel({"dawn"}, backend=backend)
                with zipfile.ZipFile(wheel) as archive:
                    inspect_license_bundle(archive, "kangengine")


if __name__ == "__main__":
    unittest.main()
