"""Exercise documentation regressions on disposable copies of the real inputs."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit
from xml.etree import ElementTree

from bs4 import BeautifulSoup
from check_api_output import REQUIRED_TEXT
from check_examples import DIRECT, DOCS, SELECTED, read_examples, run_cpu, sources
from check_inventory import compare_inventory
from check_site import SPHINX, check_indexes, check_site, read_api, source_pages
from first_user import LIMITS, assess
from kangengine.adapters.mcp.documentation import get_doc, search_docs

HTML = SPHINX / "_build/html"


class ApiOutputTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.api = Path(temporary.name) / "api"

    def check_cli(self, code, message):
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("check_api_output.py")),
                str(self.api),
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, code, result.stderr)
        self.assertIn(message, result.stderr if code else result.stdout)

    def test_missing_directory(self):
        self.check_cli(1, "directory does not exist")

    def test_empty(self):
        self.api.mkdir()
        self.check_cli(1, "no API HTML files")

    def test_missing_page_without_phrase_checks(self):
        shutil.copytree(
            HTML / "api", self.api, ignore=shutil.ignore_patterns("simulation.html")
        )
        self.check_cli(1, "simulation.html: missing required API page")

    def test_missing_phrase(self):
        shutil.copytree(HTML / "api", self.api)
        page = self.api / "animation.html"
        phrase = REQUIRED_TEXT[page.name]["stub docstring"]
        page.write_text(page.read_text().replace(phrase, ""))
        self.check_cli(1, "animation.html: missing stub docstring")

    def test_valid(self):
        shutil.copytree(HTML / "api", self.api)
        self.check_cli(0, "PASS")

    def test_sensor_field_links_need_their_own_descriptions(self):
        page = "api/simulation.html"
        soup = BeautifulSoup((HTML / page).read_text(), "html.parser")
        impulse = "kangengine.sim.ContactSensorData.normal_impulse"
        torque = "kangengine.sim.JointWrenchSensorData.torque"
        soup.find("dt", id=impulse).find_next_sibling("dd").clear()
        soup.find("dt", id=torque).parent.decompose()
        gaps = defaultdict(set)
        read_api(page, soup, {}, gaps)
        self.assertEqual(gaps["empty"], {impulse, torque})


class ExampleTest(unittest.TestCase):
    def test_missing_example(self):
        documents = list(sources(DOCS))
        documents.append((DOCS / "guide.md", "python python/examples/gone.py\n"))
        with (
            patch("check_examples.sources", return_value=documents),
            self.assertRaisesRegex(
                SystemExit, "guide.md:1: missing example python/examples/gone.py"
            ),
        ):
            read_examples(DOCS)

    def check_reset_fails(self, old, new, key=DIRECT):
        blocks, _, _ = read_examples(DOCS)
        path, line, code = blocks[key]
        self.assertIn(old, code)
        blocks[key] = path, line, code.replace(old, new)
        with (
            tempfile.TemporaryDirectory() as tmp,
            chdir(tmp),
            self.assertRaises(AssertionError),
        ):
            run_cpu("reset", blocks)

    def test_stale_position_before_refresh(self):
        self.check_reset_fails(
            "root_pos, _ = boxes.get_root_pose()",
            "root_pos = boxes.get_root_pos().clone()",
        )

    def test_before_snapshot_includes_every_environment(self):
        self.check_reset_fails(
            "before = boxes.get_root_pos().clone()",
            "before = boxes.get_root_pos().clone()\nbefore[15, 2] = 0.8",
        )

    def test_wrong_coordinate_even_when_in_guide_assertion_passes(self):
        self.check_reset_fails(
            "rotations = torch.zeros", "positions[15, 0] += 1\nrotations = torch.zeros"
        )

    def test_unselected_environment_must_stay_unchanged(self):
        self.check_reset_fails("env_ids=[1]", "env_ids=[15]", SELECTED)


class StudyTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "participant": str(i),
                "task": task,
                "result": "unaided",
                "seconds": limit,
                "stuck_at": "",
            }
            for task, limit in LIMITS.items()
            for i in range(5)
        ]

    def test_incomplete_or_repeated_tasks(self):
        for incomplete in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                assess(incomplete)

    def test_blank_study_reports_participant_and_task(self):
        self.rows[0].update(participant="P01", seconds="", result="")
        with self.assertRaisesRegex(ValueError, "P01 / cube"):
            assess(self.rows)

    def test_time_help_and_repeated_obstruction(self):
        self.rows[0].update(result="assisted", stuck_at="install")
        self.rows[1].update(seconds=601, stuck_at="install")
        self.rows[-1].update(result="failed")
        counts, repeated = assess(self.rows)
        self.assertEqual(counts, {"cube": 3, "reset": 5, "walk": 4})
        self.assertEqual(repeated, [("cube", "install")])


class EditorManualTest(unittest.TestCase):
    def test_bookmarks(self):
        soup = BeautifulSoup(
            (HTML / "guide/tools/SCENE_EDITOR.html").read_text(), "html.parser"
        )
        # Keep the public section URLs valid across the split into task guides.
        bookmarks = [
            "scene-editor",
            "save-a-project-or-export-a-scene",
            "select-and-edit-objects",
            "animate-a-scene-object",
            "build-a-physics-test-scene",
            "resize-a-collider",
            "frame-a-scene-and-preview-lighting",
            "undo-and-save-status",
            "switch-workspaces",
            "preview-and-compare-motions",
            "mirror-a-whole-motion",
            "review-foot-contacts",
            "navigate-the-timeline",
            "edit-individual-channels-and-curves",
            "work-in-the-graph-editor",
            "reuse-and-align-keys",
            "find-and-compare-channels",
            "choose-what-to-preserve",
            "shape-a-curve",
            "transform-selected-keys",
            "edit-or-retarget-a-motion",
            "review-a-change",
            "save-and-resume",
            "retarget-a-motion",
            "preview-in-a-y-up-studio",
            "use-editor-add-ons",
            "add-a-folder-or-install-a-package",
            "disable-or-remove-an-add-on",
            "frame-and-save-a-render",
            "render-a-motion",
            "compare-saved-renders",
            "record-live-video",
            "set-personal-preferences",
            "preview-physics",
        ]
        for anchor in bookmarks:
            with self.subTest(anchor=anchor):
                self.assertEqual(len(soup.find_all(id=anchor)), 1)

    def test_mcp_reads_and_searches_editor_guides(self):
        paths = sorted((DOCS / "tools/editor").glob("*.md"))
        self.assertGreaterEqual(len(paths), 9)
        for path in paths:
            with self.subTest(path=path):
                relative = path.relative_to(DOCS).as_posix()
                title = path.read_text().splitlines()[0]
                page = get_doc(path=relative)
                # Preserve a blank line at the end of the requested page.
                expected = "\n".join(path.read_text().splitlines()[:80])
                self.assertEqual(page["text"], expected)
                hits = search_docs(query=title, max_results=30)["results"]
                self.assertIn(relative, {hit["path"] for hit in hits})


class TroubleshootingTest(unittest.TestCase):
    def test_every_symptom_has_a_recovery_check_and_next_step(self):
        folder = HTML / "guide/troubleshooting"
        index = BeautifulSoup((folder / "INDEX.html").read_text(), "html.parser")
        links = index.select_one("article ul").select("li a")
        self.assertGreaterEqual(len({a["href"] for a in links}), 13)
        for link in links:
            with self.subTest(symptom=link.text):
                url = urlsplit(link["href"])
                page = BeautifulSoup((folder / url.path).read_text(), "html.parser")
                section = (
                    page.find(id=url.fragment)
                    if url.fragment
                    else page.select_one("article section")
                )
                for nested in section.find_all("section"):
                    nested.decompose()
                self.assertIn("Check the fix", section.text)
                self.assertIsNotNone(section.select_one("a.reference"))


class SiteTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.site = Path(temporary.name)

    def test_sidebar_hierarchy(self):
        home = BeautifulSoup((HTML / "index.html").read_text(), "html.parser")
        tree = home.select_one(".sidebar-tree")
        self.assertEqual(
            [item.get_text(strip=True) for item in tree.select(".sidebar-group")],
            ["Basics", "Joints", "Running simulations", "Sensors and terrain", "Namespaces", "Topics"],
        )
        links = [link["href"] for link in tree.select("li > a")]
        self.assertCountEqual(
            links, [f"{doc}.html" for doc in source_pages() - {"index", "guide/utils/INDEX"}]
        )

        parents = {
            "guide/getting_started/VERIFY_INSTALLATION": "guide/getting_started/INSTALLATION",
            "guide/getting_started/HELLO_APP": "guide/getting_started/index",
            "guide/simulation/CONTACT_SENSORS": "guide/simulation/INDEX",
            "guide/utils/BATCH_FSM": "guide/advanced/INDEX",
            "guide/scene_rendering/KSCENE": "guide/scene_rendering/INDEX",
            "guide/tools/editor/TIMELINE": "guide/tools/SCENE_EDITOR",
            "guide/tools/EDITOR_PROJECT_DATA": "guide/tools/EDITOR_ADDONS",
            "guide/KELAB": "guide/integrations/INDEX",
            "guide/integrations/mcp/REFERENCE": "guide/integrations/MCP",
            "api/simulation": "api/index",
        }
        for child, parent in parents.items():
            with self.subTest(child=child):
                link = tree.find("a", href=f"{child}.html")
                group = link.find_parent("ul").find_parent("li")
                self.assertEqual(
                    group.find("a", recursive=False)["href"], f"{parent}.html"
                )

    def test_quickstart_title_and_bookmark(self):
        path = "guide/getting_started/index.html"
        home = BeautifulSoup((HTML / "index.html").read_text(), "html.parser")
        self.assertEqual(
            [link.get_text(strip=True) for link in home.select(".home-links a")],
            ["Installation", "Quickstart", "API Reference"],
        )
        for area in (".sidebar-tree", ".home-links"):
            link = home.select_one(f'{area} a[href="{path}"]')
            self.assertEqual(link.get_text(strip=True), "Quickstart")

        page = BeautifulSoup((HTML / path).read_text(), "html.parser")
        self.assertEqual(
            page.select_one("article h1").get_text(strip=True).rstrip("¶"), "Quickstart"
        )
        self.assertEqual(len(page.select("article #getting-started")), 1)

    def test_unavailable_api_is_not_a_resolution(self):
        report = self.site / "report.json"
        report.write_text(
            json.dumps(
                {
                    "gaps": [
                        "empty kangengine.App.start",
                        "missing_method kangengine.scene.USDScene.load_mesh",
                    ]
                }
            )
        )
        inventory = {
            "counts": {},
            "skipped": {"kangengine.scene.USDScene": "requires USD"},
        }
        with patch("check_inventory.collect_inventory", return_value=inventory):
            failures = compare_inventory(
                {}, {"empty": {"kangengine.App.close"}}, report
            )
        current = json.loads(report.read_text())
        self.assertEqual(current["resolved"], ["empty kangengine.App.start"])
        self.assertEqual(
            current["unverified"],
            ["missing_method kangengine.scene.USDScene.load_mesh"],
        )
        self.assertEqual(current["new"], ["empty kangengine.App.close"])
        self.assertEqual(failures, ["API gap: empty kangengine.App.close"])

    def test_missing_search_page(self):
        shutil.copy(HTML / "sitemap.xml", self.site)
        content = (HTML / "searchindex.js").read_text().strip()
        index = json.loads(content.removeprefix("Search.setIndex(").removesuffix(")"))
        index["docnames"].remove("api/simulation")
        (self.site / "searchindex.js").write_text(
            f"Search.setIndex({json.dumps(index)})"
        )
        self.assertEqual(
            check_indexes(self.site, source_pages()),
            ["searchindex.js: missing api/simulation"],
        )

    def test_partial_sitemap(self):
        shutil.copy(HTML / "searchindex.js", self.site)
        tree = ElementTree.parse(HTML / "sitemap.xml")
        del tree.getroot()[5:]
        tree.write(self.site / "sitemap.xml")
        errors = check_indexes(self.site, source_pages())
        self.assertEqual(len(errors), len(source_pages()) + 3 - 5)
        self.assertTrue(all("sitemap.xml: missing" in error for error in errors))

    def test_broken_anchor_and_image(self):
        shutil.copytree(
            HTML,
            self.site,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".doctrees"),
        )
        target = self.site / "guide/simulation/STATE_AND_RESET.html"
        target.write_text(
            target.read_text().replace(
                "MULTI_ENV.html#reset-and-read-all-16-positions", "MULTI_ENV.html#gone"
            )
            + '<img src="missing-image.png">'
        )
        errors, _, _ = check_site(self.site)
        self.assertTrue(any("MULTI_ENV.html#gone" in error for error in errors), errors)
        self.assertTrue(any("missing-image.png" in error for error in errors), errors)

    def test_missing_reference_and_wrong_summary(self):
        shutil.copytree(
            HTML,
            self.site,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".doctrees"),
        )
        detail = self.site / "api/simulation.html"
        detail.write_text(
            detail.read_text().replace(
                'id="kangengine.sim.KangSimWorld"', 'id="removed"'
            )
        )
        summary = self.site / "api/index.html"
        summary.write_text(
            summary.read_text()
            .replace(
                'href="simulation.html#kangengine.sim.KangSimWorld"',
                'href="simulation.html#kangengine.sim.SimRigidBatch"',
            )
            .replace("Base class for Python KangEngine apps.", "")
        )
        _, symbols, gaps = check_site(self.site)
        failures = compare_inventory(symbols, gaps, self.site / "report.json")
        self.assertIn("API gap: missing_export kangengine.sim.KangSimWorld", failures)
        self.assertIn("API gap: empty_summary api/index.html#App", failures)
        self.assertTrue(
            any("wrong_summary api/index.html#KangSimWorld" in f for f in failures)
        )
