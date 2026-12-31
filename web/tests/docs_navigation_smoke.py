"""Exercise the packaged documentation through Chrome's normal search and keyboard UI."""

import json
import tomllib
from pathlib import Path
from urllib.parse import quote

from smoke import run_site

SEARCH = {
    "GridCloner": ".GridCloner",
    "set_root_state": ".set_root_state",
    "get_root_pose": ".get_root_pose",
    "Quat": ".Quat",
    "AngleRetargetProcessor": ".AngleRetargetProcessor",
    "no matching distribution": "/NO_MATCHING_DISTRIBUTION.html",
    "blank viewport": "/BLANK_VIEWPORT.html",
    "FBX scale": "/FBX_SCALE.html",
    "reset position": "/RESET_POSITION.html",
    "export BVH": "#export-bvh",
    "0.5.0": "/guide/CHANGELOG.html#release-0-5-0",
    "install editor": "/guide/getting_started/INSTALLATION.html#install-the-editor",
    "move key": "/guide/tools/editor/TIMELINE.html#move-a-pose-key-and-reopen-the-project",
}
PATHS = {
    "index": "guide/getting_started/index.html",
    "guide/getting_started/INSTALLATION": "VERIFY_INSTALLATION.html",
    "api/simulation": "#kangengine.sim.GridCloner",
    "guide/tools/SCENE_EDITOR": "editor/TIMELINE.html",
    "guide/troubleshooting/INDEX": "RESET_POSITION.html",
    "guide/getting_started/FIRST_SIMULATION": "../simulation/STATE_AND_RESET.html",
}


def visit(page, url):
    page.call("Page.navigate", url=url)
    page.wait(
        f"location.href === {json.dumps(url)} && document.readyState === 'complete'"
    )
    page.wait(
        "document.fonts.status === 'loaded' && document.querySelector('article') !== null"
    )


def key(page, name):
    for kind in ("keyDown", "keyUp"):
        page.call(
            "Input.dispatchKeyEvent",
            type=kind,
            key=" " if name == "Space" else name,
            code=name,
            windowsVirtualKeyCode={"Tab": 9, "Enter": 13, "Escape": 27, "Space": 32}[
                name
            ],
            text={"Enter": "\r", "Space": " "}.get(name, "")
            if kind == "keyDown"
            else "",
        )


def keyboard(page, selector):
    for _ in range(100):
        key(page, "Tab")
        if page.evaluate(f"document.activeElement.matches({json.dumps(selector)})"):
            assert page.evaluate("""(() => {
                const element = document.activeElement;
                const style = getComputedStyle(element);
                return element.matches(':focus-visible') && style.outlineStyle !== 'none'
                    && style.opacity !== '0' && element.getClientRects().length > 0;
            })()"""), selector
            return
    raise AssertionError(f"Cannot reach {selector} from the keyboard")


def check_search(page, root):
    results = {}
    for query in SEARCH:
        visit(page, root + "search.html?q=" + quote(query))
        page.wait(
            "document.querySelectorAll('#search-results a[data-score]').length >= 3 || Search.status?.innerText.includes('finished')"
        )
        hits = page.evaluate("""[...document.querySelectorAll('#search-results a[data-score]')]
            .slice(0, 3).map(a => a.pathname + a.hash)""")
        print(query, hits, flush=True)
        results[query] = hits
    return results


def check_reset_reads(page, root):
    visit(page, root + "guide/simulation/MULTI_ENV.html#compare-reset-reads")
    for i, measured in enumerate(("1.8", "0.8", "0.8")):
        page.evaluate(f"""(() => {{
            const order = document.querySelector(".reset-reads select");
            order.selectedIndex = {i};
            order.dispatchEvent(new Event("change"));
        }})()""")
        assert (
            page.evaluate("document.querySelector('.active-read').sectionRowIndex") == i
        )
        assert f"Measured {measured} m" in page.evaluate(
            "document.querySelector('.reset-reads output').value"
        )


def check_home(page, root):
    gallery = tomllib.loads(Path("docs/sphinx/gallery.toml").read_text())
    visit(page, root + "examples/index.html")
    catalog = page.evaluate("""[...document.querySelectorAll('.ke-catalog .ke-card')]
        .map(card => card.dataset.example)""")
    assert catalog == list(gallery), catalog

    home_order = [
        "matching", "robot", "character", "multi",
        "drop", "materials", "lighting", "hierarchy",
    ]
    visit(page, root + "index.html")
    cards = page.evaluate("""[...document.querySelectorAll('.ke-home .ke-card')].map(card =>
        [card.dataset.example, card.querySelector('.ke-launch strong').textContent])""")
    assert cards == [[name, gallery[name]["title"]] for name in home_order], cards
    assert page.evaluate("""[...document.querySelectorAll('.ke-home .ke-card')].every(card =>
        card.querySelector('img').naturalWidth > 0 && !card.querySelector('.ke-links'))""")
    assert page.evaluate("""!document.querySelector('#ke-gallery iframe, #ke-try') &&
        !performance.getEntriesByType('resource').some(e => e.name.includes('/demos/') || e.name.endsWith('.wasm'))""")

    frame = "document.querySelector('#ke-gallery iframe')"
    for name in home_order:
        demo = gallery[name]
        print("Opening home example", name, flush=True)
        selector = f".ke-home [data-example={name}] .ke-launch"
        keyboard(page, selector)
        key(page, "Enter")
        page.wait(f"{frame}?.style.visibility === 'visible'", timeout=30)
        page.wait(f"{frame}.contentWindow.viewer.frames > 3")
        assert (
            page.evaluate(f"new URL({frame}.src).searchParams.get('gallery')") == name
        )
        assert (
            page.evaluate("document.querySelector('#ke-demo-title').textContent")
            == demo["title"]
        )
        assert (
            page.evaluate("document.querySelector('.ke-code pre').textContent")
            == (Path("python/examples") / demo["source"]).read_text()
        )
        key(page, "Escape")
        page.wait(
            "!document.querySelector('#ke-gallery dialog[open], #ke-gallery iframe')"
        )
        assert page.evaluate(f"document.activeElement.matches({json.dumps(selector)})")

    # Even without WebGPU, the home cards should still open their Python source.
    page.evaluate("Object.defineProperty(navigator, 'gpu', {value: undefined})")
    page.evaluate("document.querySelector('.ke-launch').click()")
    page.wait(
        "document.querySelector('dialog [role=status]').textContent.includes('WebGPU')"
    )
    assert page.evaluate("!document.querySelector('#ke-gallery iframe')")
    assert (
        page.evaluate("document.querySelector('.ke-code pre').textContent")
        == (Path("python/examples") / gallery[home_order[0]]["source"]).read_text()
    )
    key(page, "Escape")
    page.wait("!document.querySelector('#ke-gallery dialog[open]')")
    return home_order


def validate(page, output, site, root):
    page.call("Page.enable")
    page.call("Runtime.enable")
    # Capture the browser's selection without touching the desktop clipboard.
    page.call(
        "Page.addScriptToEvaluateOnNewDocument",
        source="""
      document.addEventListener('copy', event => {
        event.preventDefault();
        const active = document.activeElement;
        window.copied = active.tagName === 'TEXTAREA'
          ? active.value.slice(active.selectionStart, active.selectionEnd)
          : getSelection().toString();
      });
    """,
    )
    page.call(
        "Emulation.setDeviceMetricsOverride",
        width=1440,
        height=970,
        deviceScaleFactor=1,
        mobile=False,
    )
    check_reset_reads(page, root)
    home = check_home(page, root)
    results = check_search(page, root)
    layouts = []
    for path, target in PATHS.items():
        visit(page, root + path + ".html")
        if path == "index":
            # A search for "key" also matches embedded font data in the SVGs.
            assert page.evaluate("!document.querySelector('article svg style tspan')")
        for width in (390, 768, 1280, 1920):
            for theme in ("light", "dark"):
                page.evaluate(f"document.body.dataset.theme = '{theme}'")
                for zoom in (1, 2):
                    # Browser zoom reduces the CSS viewport and raises the device
                    # pixel ratio. CSS zoom alone leaves media queries unchanged.
                    page.call(
                        "Emulation.setDeviceMetricsOverride",
                        width=width // zoom,
                        height=850 // zoom,
                        deviceScaleFactor=zoom,
                        mobile=False,
                    )
                    if path == "index" and zoom == 1 and width in (390, 1280):
                        grid = page.evaluate("""(() => {
                            const cards = [...document.querySelectorAll('.ke-home .ke-card')];
                            return [new Set(cards.map(c => c.offsetLeft)).size,
                                    new Set(cards.map(c => c.offsetTop)).size];
                        })()""")
                        assert grid == ([2, 4] if width == 390 else [4, 2]), (
                            width,
                            grid,
                        )
                    overflow = page.evaluate(
                        "document.documentElement.scrollWidth - innerWidth"
                    )
                    if overflow > 1:
                        print(
                            "Overflow", path, width, theme, zoom, overflow, flush=True
                        )
                    layouts.append([path, width, theme, zoom, overflow])
                    if zoom == 1 and width in (390, 1280):
                        page.screenshot(
                            output / f"{path.replace('/', '-')}-{width}-{theme}.png"
                        )
        page.call(
            "Emulation.setDeviceMetricsOverride",
            width=1280,
            height=850,
            deviceScaleFactor=1,
            mobile=False,
        )
        keyboard(page, f'article a.reference[href="{target}"]')
        destination = page.evaluate("document.activeElement.href")
        key(page, "Enter")
        page.wait(
            f"location.href === {json.dumps(destination)} && document.readyState === 'complete'",
            timeout=10,
        )
    visit(page, root + "guide/getting_started/FIRST_SIMULATION.html")
    keyboard(page, "article details summary")
    if page.evaluate("document.activeElement.parentElement.open"):
        key(page, "Space")
    page.wait("!document.querySelector('article details').open", timeout=3)
    key(page, "Space")
    page.wait("!!document.querySelector('article details[open] .copybtn')", timeout=4)
    keyboard(page, "article details[open] .copybtn")
    key(page, "Enter")
    page.wait("window.copied?.includes('import kangengine')", timeout=5)
    misses = [
        q
        for q, suffix in SEARCH.items()
        if not any(
            hit.endswith(suffix)
            for hit in (
                results[q][:1]
                if q in {"0.5.0", "install editor", "move key"}
                else results[q]
            )
        )
    ]
    assert not misses, misses
    assert all(row[-1] <= 1 for row in layouts)
    assert not page.errors, page.errors
    return {
        "search": results,
        "layouts": layouts,
        "keyboard": PATHS,
        "copy": True,
        "lessons": ["reset reads", "no WebGPU"],
        "home_examples": home,
    }


if __name__ == "__main__":
    run_site(validate, "docs-navigation")
