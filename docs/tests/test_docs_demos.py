"""Exercise incremental gallery builds without a GPU, compiler or browser."""

import sys
import tempfile
import tomllib
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "web/scripts"))
import docs_demos as demos  # noqa: E402


def write(path, value="original"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)


class DocsDemosTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        write(
            demos.SPHINX / "gallery.toml",
            (ROOT / demos.SPHINX / "gallery.toml").read_text(),
        )
        catalog = tomllib.loads((demos.SPHINX / "gallery.toml").read_text())
        for demo in catalog.values():
            for item in [demo, *demo.get("related", [])]:
                write(demos.EXAMPLES / item["source"])
        for name in (
            "export_browser_motion.py",
            "browser_dynamic_scene.py",
            "export_gallery.py",
        ):
            write(demos.EXAMPLES / "web" / name)
        for name in (
            "_kangengine.so",
            "assets/objects/ball.xml",
            "assets/objects/box.xml",
        ):
            write(demos.PACKAGE / name)
        write(Path("python/uv.lock"))
        for name in ("kw/kw.xml", "kw/motions/Walking.npy", "g1/g1_29dof.xml"):
            write(demos.CHARACTERS / name)
        for kind in ("viewer", "physx"):
            for name in (
                "index.html",
                "scene_viewer.wasm",
                "scene_viewer.data",
                "examples.js",
            ):
                write(demos.BUILD / "demos" / kind / name)
        write(Path("web/tests/gallery_posters.py"))
        self.run_step = self.enterContext(
            patch.object(demos.subprocess, "run", side_effect=self.build)
        )
        self.refresh()

    def build(self, command, check):
        self.assertTrue(check)
        if command[1].name == "export_browser_motion.py":
            write(demos.BUILD / "docs-demo.kclip")
        elif command[1].name == "export_gallery.py":
            write(demos.GALLERY / "g1/g1_29dof.xml")
            for group in demos.gallery_outputs().values():
                for output in group:
                    write(output)
        else:
            self.assertEqual(command[1].name, "gallery_posters.py")
            for name in command[3:]:
                write(demos.SPHINX / "_static/gallery" / f"{name}.jpg")

    def refresh(self, *, posters=True, force=False):
        self.run_step.reset_mock()
        demos.refresh(force=force, posters=posters)
        return [(cmd[1].name, cmd[3:]) for (cmd,), _ in self.run_step.call_args_list]

    def test_text_edit_and_single_python_change(self):
        write(demos.SPHINX / "index.md", "Updated guide")
        self.assertEqual(self.refresh(), [])
        write(demos.EXAMPLES / "animation/motion_matching_common.py", "updated")
        self.assertEqual(
            self.refresh(),
            [
                ("export_gallery.py", ["matching"]),
                ("gallery_posters.py", ["matching"]),
            ],
        )
        self.assertEqual(self.refresh(), [])

    def test_backend_change_and_independent_recording(self):
        write(demos.BUILD / "demos/physx/scene_viewer.wasm", "changed")
        self.assertEqual(
            self.refresh(), [("gallery_posters.py", ["drop", "robot", "multi"])]
        )
        write(demos.EXAMPLES / "web/browser_dynamic_scene.py", "changed")
        self.assertEqual(
            self.refresh(),
            [("export_browser_motion.py", [demos.BUILD / "docs-demo.kclip"])],
        )

    def test_web_build_leaves_thumbnails_pending(self):
        write(demos.CHARACTERS / "kw/motions/Walking.npy", "new walk")
        self.assertEqual(
            self.refresh(posters=False), [("export_gallery.py", ["character"])]
        )
        self.assertEqual(self.refresh(), [("gallery_posters.py", ["character"])])

    def test_missing_file_and_failed_export_are_retried(self):
        (demos.GALLERY / "materials.kscene").unlink()
        before = demos.STATE.read_bytes()
        self.run_step.side_effect = RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.refresh()
        self.assertEqual(demos.STATE.read_bytes(), before)
        self.run_step.side_effect = self.build
        self.assertEqual(
            self.refresh(),
            [
                ("export_gallery.py", ["materials"]),
                ("gallery_posters.py", ["materials"]),
            ],
        )
        (demos.SPHINX / "_static/gallery/robot.jpg").unlink()
        self.assertEqual(self.refresh(), [("gallery_posters.py", ["robot"])])

    def test_force_refreshes_all_stages(self):
        self.assertEqual(
            [step for step, _ in self.refresh(force=True)],
            [
                "export_browser_motion.py",
                "export_gallery.py",
                "gallery_posters.py",
            ],
        )
