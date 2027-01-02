"""Check stable, archive and development URLs before or after publication."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from docs_navigation_smoke import key, keyboard, visit
from smoke import run_chrome, run_site

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from docs_candidate import BASE, CURRENT, MANIFEST, verify_candidate  # noqa: E402


def check_bookmarks(page, root, switch, label, prefix):
    # These 0.3.0 section and symbol links predate the current headings and API.
    bookmarks = {
        "index": ["kangengine-character-animation-and-gpu-parallel-physics-simulation"],
        "guide/CHANGELOG": ["id1", "added", "changed", "upgrade-notes", "id2", "id3", "id4", "id6"],
        "guide/advanced/PHYSX_GPU": ["examples-and-validation"],
        "guide/advanced/RUNTIME_ARCHITECTURE": ["simulation-track-externalbuffer"],
        "guide/scene_rendering/LOAD_ASSETS": ["usd-scenes"],
        "guide/scene_rendering/MATERIALS_TEXTURES": [
            "asset-source-materials", "vertex-color-styles", "shader-and-pipeline-sharing"
        ],
        "api/material": [
            "kangengine.material.VertexColorMaterial" + suffix
            for suffix in ("", ".style", ".set_style")
        ],
        "api/simulation": [
            "kangengine.sim.ForceSensor",
            "kangengine.sim.ForceSensor.force",
            "kangengine.sim.ForceSensor.impulse",
            *(f"kangengine.sim.{owner}.add_force_sensor" for owner in (
                "KangSimWorld", "SimArticulation", "SimArticulationBatch", "SimRigid", "SimRigidBatch"
            )),
        ],
    }
    checked = 0
    for doc, ids in bookmarks.items():
        for anchor in ids:
            path = f"{doc}.html#{anchor}"
            visit(page, root + "versions/0.3.0/" + path)
            assert page.evaluate("!!document.getElementById(location.hash.slice(1))"), path
            switch(label, prefix + path)
            page.wait("!!document.getElementById(location.hash.slice(1))")
            assert page.evaluate("""(() => {
                const id = location.hash.slice(1);
                const nodes = document.querySelectorAll('#' + CSS.escape(id));
                const note = document.getElementById('ke-version-note');
                if (nodes.length !== 1 || note?.innerText.includes('unavailable')) return false;
                const target = nodes[0];
                const details = target.closest('details');
                if (details) return details.open && target.getClientRects().length > 0;
                if (!id.startsWith('kangengine.')) return !!target.closest('section');
                const current = target.closest('dt.sig')?.id;
                const expected = id.replace('VertexColorMaterial', 'ColorMaterial')
                    .replace('ForceSensor.force', 'ContactSensorData.normal_force')
                    .replace('ForceSensor.impulse', 'ContactSensor.normal_impulse')
                    .replace('ForceSensor', 'ContactSensor')
                    .replace('add_force_sensor', 'add_contact_sensor');
                return current === expected && !!note?.offsetHeight;
            })()"""), path
            checked += 1
    return checked


def check_version_menu(page, output, root):
    layouts = []
    for width, height in ((195, 422), (390, 844), (720, 320), (1280, 850)):
        page.call(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=height,
            deviceScaleFactor=1,
            mobile=False,
        )
        visit(page, root + "dev/index.html")
        if page.evaluate("document.querySelector('.nav-overlay-icon').offsetWidth"):
            page.evaluate("document.querySelector('.nav-overlay-icon').click()")
            page.wait(
                "document.querySelector('.sidebar-drawer').getBoundingClientRect().left === 0"
            )
        assert page.evaluate("document.querySelectorAll('.ke-version').length === 1")
        page.evaluate("""(() => {
            const tree = document.querySelector('.sidebar-scroll');
            tree.scrollTo({top:tree.scrollHeight, behavior:'instant'});
            if (innerWidth === 1280) window.scrollTo({top:document.body.scrollHeight, behavior:'instant'});
        })()""")
        assert page.evaluate("""(() => {
            const button = document.querySelector('.sidebar-drawer .ke-version summary');
            const rect = button.getBoundingClientRect();
            const tree = document.querySelector('.sidebar-scroll');
            return Math.abs(rect.bottom - innerHeight) < 2 && rect.height >= 44
                && tree.getBoundingClientRect().bottom <= rect.top
                && button.contains(document.elementFromPoint(rect.left + 15, rect.top + 15))
                && button.innerText.includes('Unreleased');
        })()"""), width
        for theme in ("light", "dark"):
            page.evaluate(f"document.body.dataset.theme = '{theme}'")
            page.evaluate("document.querySelector('.ke-version summary').click()")
            assert page.evaluate("""(() => {
                const panel = document.querySelector('.ke-version-panel').getBoundingClientRect();
                const trigger = document.querySelector('.ke-version summary').getBoundingClientRect();
                return panel.top >= 0 && panel.left >= 0 && panel.bottom <= trigger.top
                    && panel.right <= innerWidth && panel.height > 0
                    && document.querySelector('.ke-version-source').innerText.includes('Current source');
            })()"""), (width, theme)
            page.screenshot(output / f"versions-{width}-{theme}.png")
            page.evaluate("document.querySelector('.sidebar-search').click()")
            assert page.evaluate("!document.querySelector('.ke-version').open")
            layouts.append([width, height, theme])

    visit(page, root + "dev/guide/getting_started/INSTALLATION.html")
    keyboard(page, ".ke-version summary")
    key(page, "Enter")
    keyboard(page, "#ke-versions a")
    key(page, "Escape")
    assert page.evaluate(
        "document.activeElement.matches('.ke-version:not([open]) summary')"
    )
    key(page, "Space")
    keyboard(page, "#ke-versions a")
    destination = page.evaluate("document.activeElement.href")
    key(page, "Enter")
    page.wait(
        f"location.href === {json.dumps(destination)} && document.readyState === 'complete'"
    )
    return layouts


def check_demos(page, site, root):
    visit(page, root + "examples/index.html")
    settings = json.loads((site / "demos/scene/gallery.json").read_text())
    for name, ready in (
        ("character", f"walk?.count === {settings['character']['frames']}"),
        ("robot", f"physics?.dofs === {len(settings['robot']['names'])}"),
        ("matching", f"matching?.candidates === {settings['matching']['candidates']}"),
    ):
        page.evaluate(f"document.querySelector('[data-example={name}] .ke-launch').click()")
        frame = "document.querySelector('#ke-gallery iframe')"
        page.wait(f"{frame}?.contentWindow.viewer?.{ready}", timeout=30)
        assert page.evaluate(f"{frame}.src").startswith(root + "demos/")
        page.evaluate("document.querySelector('#ke-gallery [data-action=close]').click()")
        page.wait(f"!{frame}")
    visit(page, root + "guide/scene_rendering/BROWSER_SCENE.html")
    for demo in ("scene", "physics"):
        page.evaluate(f"document.querySelector('#kang-{demo}-section button').click()")
        frame = f"document.getElementById('kang-{demo}-demo')"
        page.evaluate(f"{frame}.scrollIntoView({{block:'center', behavior:'instant'}})")
        ready = "clip?.count === 240" if demo == "scene" else "physics?.steps > 12"
        page.wait(f"{frame}.contentWindow.viewer?.{ready}", timeout=15)


def check_release_pages(page, root, stable):
    # Older archived guides pin the wheel to the matching release.
    installs = {"uv pip install kangengine", f"python -m pip install kangengine=={stable}"}
    for path in ("index.html", "guide/getting_started/INSTALLATION.html"):
        visit(page, root + path)
        commands = page.evaluate(
            "[...document.querySelectorAll('article pre')].map(el => el.textContent.trim())"
        )
        assert installs.intersection(commands), f"Missing KangEngine install command at {root}{path}"
    visit(page, root + "guide/tools/editor/TIMELINE.html#navigate-the-timeline")
    assert page.evaluate("!!document.querySelector('article #navigate-the-timeline')")


def validate(page, output, site, root):
    info = json.loads((site / "editions.json").read_text())
    stable = info["stable"]
    archive = f"versions/{stable}/"
    shared = "api/python.html#kangengine.App"
    page.call("Page.enable")
    page.call("Runtime.enable")
    layouts = check_version_menu(page, output, root)

    def switch(label, destination):
        page.evaluate("document.querySelector('.ke-version summary').click()")
        page.wait(
            f"""[...document.querySelectorAll('#ke-versions a')].some(a =>
                a.textContent.startsWith({json.dumps(label)}) && a.offsetHeight > 0)""",
            timeout=6,
        )
        page.evaluate(f"""[...document.querySelectorAll('#ke-versions a')]
          .find(a => a.textContent.startsWith({json.dumps(label)})).click()""")
        page.wait(
            f"location.href === {json.dumps(root + destination)} && document.readyState === 'complete'",
            timeout=8,
        )

    bookmarks = 0
    stable_bookmarks = 0
    if "0.3.0" in info["releases"]:
        bookmarks = check_bookmarks(page, root, switch, "Development", "dev/")
        if stable != "0.3.0":
            stable_bookmarks = check_bookmarks(page, root, switch, "Stable", "")
    visit(page, root + shared)
    assert (
        page.evaluate("document.querySelector('.ke-version-channel').innerText")
        == "Stable"
    )
    switch("Development v", "dev/" + shared)
    labels = page.evaluate(
        "[...document.querySelectorAll('#ke-versions a')].map(a => a.textContent)"
    )
    assert [label for label in labels if label.endswith(f" v{stable}")] == [
        f"Stable v{stable}"
    ]
    switch("Stable v" + stable, shared)
    switch("Permalink to v" + stable, archive + shared)
    assert (
        page.evaluate("document.querySelector('.ke-version-channel').innerText")
        == "Archive"
    )
    switch("Stable", shared)
    assert page.evaluate("!!document.getElementById('kangengine.App')")
    unique = "guide/tools/editor/TIMELINE.html"
    if not (site / archive / unique).exists():
        visit(page, root + "dev/" + unique)
        switch("Stable", "index.html?missing=1")
        page.wait(
            "document.querySelector('article #ke-version-note').innerText.includes('unavailable')"
        )
        page.call("Page.navigate", url=root + unique + "#navigate-the-timeline")
        page.wait(
            f"location.href === {json.dumps(root + 'dev/' + unique + '#navigate-the-timeline')}"
        )

    if "kangengine.sim.GridCloner" not in (site / "api/simulation.html").read_text():
        symbol = "api/simulation.html#kangengine.sim.GridCloner"
        visit(page, root + "dev/" + symbol)
        switch("Stable", symbol)
        page.wait(
            "document.querySelector('article #ke-version-note').innerText.includes('section is unavailable')"
        )
        switch("Development", "dev/" + symbol)
        assert page.evaluate("!!document.getElementById(location.hash.slice(1))")
    visit(page, root + "dev/search.html?q=KangSimWorld")
    switch("Stable", "search.html?q=KangSimWorld")

    for prefix in ("", archive, "dev/"):
        visit(page, root + prefix + "search.html?q=KangSimWorld")
        page.wait("!!document.querySelector('#search-results a[data-score]')")
        hit = page.evaluate(
            "document.querySelector('#search-results a[data-score]').href"
        )
        assert hit.startswith(root + prefix + "api/"), hit
        visit(page, hit)
        assert page.evaluate("!!document.getElementById(location.hash.slice(1))"), hit
        expected = "https://gudegi.github.io/KangEngine/" + prefix
        canonical = page.evaluate("document.querySelector('link[rel=canonical]').href")
        assert canonical == expected + hit.split(root + prefix, 1)[1].split("#")[0], (
            canonical
        )
    demo_editions = ["dev/"]
    if (site / archive / "demos/scene/gallery.json").is_file():
        demo_editions.extend(["", archive])
        for prefix in ("", archive):
            check_release_pages(page, root + prefix, stable)
    for prefix in demo_editions:
        check_demos(page, site / prefix, root + prefix)
    assert not page.errors, page.errors
    return {
        "root": root,
        "bookmarks": bookmarks,
        "stable_bookmarks": stable_bookmarks,
        "demo_editions": demo_editions,
        "version_menu": layouts,
        "stable": stable,
        "shared": shared,
        "fallback": unique,
        "search": ["stable", archive, "dev/"],
        "demos": ["scene", "physics", "character", "robot", "matching"],
    }


def check_publication(site, root):
    info = verify_candidate(site)
    # Check actual files as well as the manifest to catch partial or cached deployments.
    expected = {MANIFEST: hashlib.sha256((site / MANIFEST).read_bytes()).hexdigest()}
    for path in (
        "index.html", "guide/getting_started/INSTALLATION.html", "api/python.html",
        "guide/tools/editor/TIMELINE.html", "searchindex.js", "_static/ke-versions.js",
    ):
        expected[path] = info["files"][path]
    for path, digest in expected.items():
        with urlopen(root + path, timeout=30) as response:
            if response.url != root + path or hashlib.sha256(response.read()).hexdigest() != digest:
                raise ValueError(f"Published file does not match the local candidate: {path}")


def check_published():
    check_publication(CURRENT, BASE)
    output = CURRENT.parent / "web/docs-published"
    output.mkdir(parents=True, exist_ok=True)
    chrome = shutil.which("google-chrome") or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    with TemporaryDirectory(prefix="kang-published-") as profile:
        run_chrome(chrome, Path(profile), output, lambda page: validate(page, output, CURRENT, BASE))


if __name__ == "__main__":
    if sys.argv[1:] == ["--published"]:
        check_published()
    else:
        run_site(validate, "docs-editions", directory="docs-candidate")
