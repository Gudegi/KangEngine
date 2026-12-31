"""Check wheel resources and keep display-dependent validation opt-in."""

from contextlib import redirect_stdout
import io
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/wheel"))
import pack_wheel
import validate_wheel

DIST_INFO = "kangengine-0.3.0.dist-info"
LICENSE = (Path(__file__).resolve().parents[3] / "LICENSE").read_bytes()


def write_metadata(archive, *, license_text=LICENSE, expression="MIT", readme="# KangEngine"):
    archive.writestr(
        f"{DIST_INFO}/METADATA",
        f"License-Expression: {expression}\nLicense-File: LICENSE\n\n{readme}\n",
    )
    if license_text is not None:
        archive.writestr(f"{DIST_INFO}/licenses/LICENSE", license_text)


class UIAssetTests(unittest.TestCase):
    def test_incremental_build_mirrors_only_ui_resources(self):
        script = Path(__file__).resolve().parents[2] / "scripts/sync_ui_assets.py"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source assets"
            package = Path(directory) / "package assets"
            for folder in ("shaders/gl", "fonts", "branding"):
                (source / folder).mkdir(parents=True)
            shader = source / "shaders/gl/old.fs"
            shader.write_bytes(b"old")
            font = source / "fonts/label.ttf"
            font.write_bytes(b"regular")
            logo = source / "branding/logo.png"
            logo.write_bytes(b"logo")
            command = [sys.executable, script, source, package]
            subprocess.run(command, check=True)
            self.assertEqual((package / "shaders/gl/old.fs").read_bytes(), b"old")
            self.assertEqual((package / "branding/logo.png").read_bytes(), b"logo")

            # A rename, removal, addition and same-size edit in a single rebuild.
            shader.rename(shader.with_name("new.fs"))
            logo.unlink()
            (source / "branding/icon.png").write_bytes(b"icon")
            old_time = font.stat().st_mtime_ns
            font.write_bytes(b"another")
            os.utime(font, ns=(old_time, old_time))
            other = package / "characters/robot.xml"
            other.parent.mkdir()
            other.write_bytes(b"robot")
            subprocess.run(command, check=True)
            self.assertFalse((package / "shaders/gl/old.fs").exists())
            self.assertFalse((package / "branding/logo.png").exists())
            self.assertEqual((package / "branding/icon.png").read_bytes(), b"icon")
            self.assertEqual((package / "fonts/label.ttf").read_bytes(), b"another")
            self.assertEqual(other.read_bytes(), b"robot")

            # An untouched output keeps its timestamp even if the source time differs.
            output = package / "shaders/gl/new.fs"
            self.assertEqual(output.read_bytes(), b"old")
            os.utime(output, (100, 100))
            (source / "fonts").rename(source / "fonts-before")
            (source / "fonts").mkdir()
            subprocess.run(command, check=True)
            self.assertEqual(output.stat().st_mtime, 100)
            self.assertEqual(list((package / "fonts").iterdir()), [])


class WheelValidationTests(unittest.TestCase):
    def test_rejects_incomplete_project_license_and_relative_pypi_links(self):
        for invalid, error in (
            ({"license_text": None}, "LICENSE"),
            ({"license_text": b"truncated"}, "LICENSE"),
            ({"expression": "other"}, "MIT"),
            ({"readme": "[License](LICENSE)"}, "LICENSE"),
            ({"readme": '<img src="docs/logo.svg">'}, "docs/logo.svg"),
        ):
            with self.subTest(invalid=invalid), zipfile.ZipFile(io.BytesIO(), "w") as archive:
                write_metadata(archive, **invalid)
                with self.assertRaisesRegex(AssertionError, error):
                    validate_wheel.inspect_project_metadata(archive)

    @unittest.skipUnless(sys.platform == "darwin", "requires Mach-O tools")
    def test_macos_extension_keeps_only_the_bundled_usd_search_path(self):
        with tempfile.TemporaryDirectory() as directory:
            extension = Path(directory) / "_kangengine.so"
            subprocess.run(
                ["cc", "-dynamiclib", "-x", "c", "-", "-o", extension,
                 "-Wl,-rpath,/local/PhysX SDK/lib", "-Wl,-rpath,/local/vcpkg/lib"],
                input=b"int example(void) { return 1; }", check=True,
            )
            pack_wheel.relocate_macos_extension(extension, bundled_usd=True)
            self.assertEqual(validate_wheel.macos_rpaths(extension), ["@loader_path/_native/lib"])
            subprocess.run(["codesign", "--verify", extension], check=True)

    def test_wheel_requires_editor_and_sample_assets(self):
        icons = ("favicon-512.png", "KangEngine.desktop")
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "kangengine-0.3.0-cp312-cp312-linux_x86_64.whl"
            for missing in (
                None, *icons, "kangengine_editor/editor.py",
                "kangengine_editor/animation/kw_walk.py",
                "kangengine/assets/characters/kw/kw.xml",
                "kangengine/assets/characters/kw/motions/Walking.npy",
            ):
                with self.subTest(missing=missing):
                    with zipfile.ZipFile(wheel, "w") as archive:
                        write_metadata(archive)
                        archive.writestr("kangengine/_kangengine.so", b"native fixture")
                        for name in validate_wheel.EDITOR_FILES - {missing}:
                            archive.writestr(name, b"")
                        for name in icons:
                            if name != missing:
                                archive.writestr(f"kangengine/assets/branding/{name}",
                                                 b"icon fixture")
                    with patch.object(validate_wheel, "inspect_license_bundle",
                                      return_value=set()):
                        if missing is None:
                            validate_wheel.inspect_wheel(wheel, expect_usd=False)
                            with zipfile.ZipFile(wheel, "a") as archive:
                                archive.writestr("kangengine_editor/addons/local.py", b"")
                            with self.assertRaisesRegex(AssertionError, "local.py"):
                                validate_wheel.inspect_wheel(wheel, expect_usd=False)
                        else:
                            with self.assertRaisesRegex(AssertionError, missing):
                                validate_wheel.inspect_wheel(wheel, expect_usd=False)

    def test_display_checks_require_render_option(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wheel = "kangengine-0.3.0-cp312-cp312-linux_x86_64.whl"
            runtime = "kangengine_physx_gpu-5.8.0-py3-none-linux_x86_64.whl"
            (root / "wheel-manifest.json").write_text(json.dumps({
                "platform": "linux", "wheels": [wheel, runtime],
            }))
            with zipfile.ZipFile(root / wheel, "w") as archive:
                archive.writestr("kangengine/_build_config.json",
                                 '{"webgpu_backend": "vulkan"}')
                archive.writestr(
                    "kangengine-0.3.0.dist-info/METADATA",
                    "Requires-Dist: nvidia-cuda-runtime==13.0.0\n",
                )

            for gpu, render, webgpu in product((False, True), repeat=3):
                args = ["validate_wheel.py", "--wheel-dir", directory]
                if gpu:
                    args.append("--gpu-smoke")
                if render:
                    args.append("--render-smoke")
                if webgpu:
                    args.append("--webgpu-smoke")
                with self.subTest(gpu=gpu, render=render, webgpu=webgpu), \
                        patch.object(sys, "argv", args), \
                        patch.object(sys, "platform", "linux"), \
                        patch.object(validate_wheel, "inspect_wheel"), \
                        patch.object(validate_wheel, "create_validation_environment",
                                     return_value=(sys.executable, {"DISPLAY": ":1"})), \
                        patch.object(validate_wheel, "run") as run, \
                        redirect_stdout(io.StringIO()) as output:
                    validate_wheel.main()
                    scripts = {Path(call.args[2]).name for call in run.call_args_list}
                    for call in run.call_args_list:
                        if call.args[2].endswith(".py"):
                            self.assertTrue(Path(call.args[2]).is_file(), call.args[2])
                    for name in (
                        "scene_data_smoke.py",
                        "animation_sim_roundtrip_smoke.py",
                        "scene_resource_manager_smoke.py",
                        "render_component_lifecycle_smoke.py",
                        "sim_visual_batch_smoke.py",
                    ):
                        self.assertIn(name, scripts)
                    for name in (
                        "scene_renderer_boundary_smoke.py",
                        "scene_render_system_smoke.py",
                    ):
                        self.assertEqual(name in scripts, render, name)
                    self.assertEqual("mimickit_engine_gpu_reset_smoke.py" in scripts, gpu)
                    self.assertEqual("cuda_gl_visual_smoke.py" in scripts, gpu and render)
                    self.assertEqual("webgpu_app_smoke.py" in scripts, render or webgpu)
                    for call in run.call_args_list:
                        if call.args[2].endswith("webgpu_app_smoke.py"):
                            self.assertIn("--headless-only", call.args)
                            self.assertNotIn("DISPLAY", call.kwargs["env"])
                    self.assertEqual("SKIP: rendering checks" in output.getvalue(), not render)


if __name__ == "__main__":
    unittest.main()
