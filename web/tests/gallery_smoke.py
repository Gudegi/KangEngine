"""Run every gallery example from the packaged site and check the linked guides."""

import tomllib
from pathlib import Path

import numpy as np
from docs_navigation_smoke import key, visit
from smoke import run_site


def validate(page, output, site, root):
    gallery = tomllib.loads(Path("docs/sphinx/gallery.toml").read_text())
    data_path = "demos/shared/scene_viewer.data"
    data_bytes = (site / data_path).stat().st_size
    transfers = []

    def settle():
        page.wait(
            f"demo.viewer.frames > {page.evaluate('demo.viewer.frames') + 3}", timeout=5
        )

    def resize(width, height):
        page.call(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=height,
            deviceScaleFactor=1,
            mobile=False,
        )

    def launch(name):
        page.evaluate(
            f"document.querySelector('[data-example={name}] .ke-launch').click()"
        )
        page.wait("!controls.hidden || !statusText.textContent.startsWith('Loading')")
        assert page.evaluate("!controls.hidden"), page.evaluate(
            "statusText.textContent"
        )
        page.evaluate(
            "window.demo = document.querySelector('dialog iframe').contentWindow; true"
        )
        page.wait(f"demo.viewer.frames > {page.evaluate('demo.viewer.frames') + 4}")
        assert page.evaluate("!demo.viewer.error && !demo.viewer.inputError")
        resources = page.evaluate("""demo.performance.getEntriesByType('resource')
            .filter(e => e.name.endsWith('/scene_viewer.data'))
            .map(e => [e.name, e.decodedBodySize, e.transferSize])""")
        assert len(resources) == 1, (name, resources)
        url, size, transferred = resources[0]
        assert (url, size) == (root + data_path, data_bytes), (name, resources)
        transfers.append(transferred)
        assert page.evaluate("""!demo.viewer.clip &&
             !demo.performance.getEntriesByType('resource').some(e => e.name.includes('.kclip'))"""), (
            name
        )
        assert page.evaluate("dialog.scrollWidth <= dialog.clientWidth + 1")

    def action(name):
        page.evaluate(f"dialog.querySelector('[data-action={name}]').click()")

    def adjust(idx, value):
        page.evaluate(f"""(() => {{
            const input = controls.querySelectorAll('input')[{idx}];
            input.value = {value};
            input.dispatchEvent(new Event('input'));
        }})()""")
        assert not page.evaluate("statusText.textContent"), page.evaluate(
            "statusText.textContent"
        )

    def scene(name):
        bounds = page.evaluate("""(() => {
            const {x, y, width, height} = dialog.querySelector('iframe').getBoundingClientRect();
            return [x, y, x+width, y+height];
        })()""")
        image = page.screenshot(output / f"{name}.png")
        return np.asarray(image.crop(bounds))

    page.call("Runtime.enable")
    page.call("Page.enable")
    resize(1280, 960)
    catalog = root + "examples/index.html"
    visit(page, catalog)
    page.evaluate("document.body.dataset.theme = 'light'")
    cards = page.evaluate("""Array.from(document.querySelectorAll('.ke-card'),
          card => [card.dataset.example, card.querySelector('a').href])""")
    assert len(cards) == len(dict(cards)) == 8, cards
    assert page.evaluate("""[...document.querySelectorAll('.ke-card img')].every(
        image => image.complete && image.naturalWidth === 800)""")
    assert page.evaluate("""!document.querySelector('#ke-gallery iframe') &&
        !performance.getEntriesByType('resource').some(r => r.name.includes('/demos/'))""")
    page.evaluate("""window.dialog = document.querySelector('#ke-gallery dialog');
        window.controls = dialog.querySelector('.ke-controls');
        window.statusText = dialog.querySelector('[role=status]'); true""")
    page.screenshot(output / "catalog.png")
    # Intercept copies within this page without overwriting the desktop clipboard.
    page.evaluate(
        "navigator.clipboard.writeText = async text => { window.copied = text; }; true"
    )

    page.evaluate("document.querySelector('.ke-view-code').click()")
    assert page.evaluate("dialog.open && !dialog.querySelector('iframe')")
    assert page.evaluate(
        "!performance.getEntriesByType('resource').some(r => r.name.includes('/demos/'))"
    )
    action("close")
    page.wait("!dialog.open && !dialog.querySelector('iframe')")
    sources = {}
    for name, _ in cards:
        print("Testing", name, flush=True)
        launch(name)
        filename = page.evaluate("dialog.querySelector('.ke-source a').download")
        code = page.evaluate("dialog.querySelector('.ke-code pre').textContent")
        config = page.evaluate("demo.viewer.config")
        camera = page.evaluate("demo.viewer.getCamera()")
        if name != "matching":
            np.testing.assert_allclose(camera["position"], config["eye"], atol=1e-5)
            np.testing.assert_allclose(camera["target"], config["target"], atol=1e-5)
        source = Path("python/examples") / gallery[name]["source"]
        implementation = Path("web/examples") / source.with_suffix(".cpp").name
        assert implementation.is_file(), implementation
        assert filename == source.name
        assert code == source.read_text(), name
        action("copy")
        assert page.evaluate("window.copied") == code
        page.evaluate("""window.downloaded = null;
            fetch(dialog.querySelector('.ke-source a').href)
            .then(r => r.text()).then(text => { window.downloaded = text; }); true""")
        page.wait("window.downloaded !== null", timeout=3)
        assert page.evaluate("window.downloaded") == code
        sources[name] = code
        if name == "matching":
            assert page.evaluate("demo.viewer.matching.clips") == config["clips"]
            assert (
                page.evaluate("demo.viewer.matching.candidates") == config["candidates"]
            )
            for idx, extra in enumerate(
                ("motion_matching_common.py", "motion_matching_gallery.py"), 1
            ):
                page.evaluate(f"""(() => {{
                  const select = dialog.querySelector('select');
                  select.selectedIndex = {idx};
                  select.dispatchEvent(new Event('change'));
                }})()""")
                assert (
                    page.evaluate("dialog.querySelector('.ke-code pre').textContent")
                    == (source.parent / extra).read_text()
                )
                action("copy")
                assert (
                    page.evaluate("window.copied")
                    == (source.parent / extra).read_text()
                )
            before = scene(name)
            page.evaluate("demo.document.querySelector('canvas').focus()")

            def press(code, down):
                page.call(
                    "Input.dispatchKeyEvent",
                    type="keyDown" if down else "keyUp",
                    code=code,
                )

            press("KeyW", True)
            page.wait(
                "demo.viewer.matching.name === 'Walk' && demo.viewer.matching.x > 0.6"
            )
            press("ShiftLeft", True)
            page.wait(
                "demo.viewer.matching.name === 'Run' && Math.abs(demo.viewer.matching.speed - demo.viewer.config.run) < 1e-5"
            )
            assert np.count_nonzero(before != scene("running")) > 2000
            press("ShiftLeft", False)
            press("KeyW", False)
            press("KeyA", True)
            page.wait(
                "demo.viewer.matching.y > 0.5 && demo.viewer.matching.transitions > 2"
            )
            press("KeyA", False)
            page.wait("demo.viewer.matching.speed === 0")
            assert page.evaluate(
                "controls.querySelector('output').textContent.includes('Cost')"
            )
            action("reset")
            page.wait("demo.viewer.matching.steps === 0 && demo.viewer.matching.paused")
            action("step")
            page.wait("demo.viewer.matching.steps === 1 && demo.viewer.matching.paused")
            action("view")
            action("play")
            page.wait("!demo.viewer.matching.paused")
            resize(390, 844)
            page.wait("dialog.scrollWidth <= dialog.clientWidth + 1")
            assert page.evaluate("""(() => {
                const bar = dialog.querySelector('.ke-source-heading');
                return bar.scrollWidth <= bar.clientWidth + 1;
            })()""")
            page.evaluate(
                "controls.querySelector('.ke-movement button:last-of-type').click()"
            )
            x, y = page.evaluate("""(() => {
                const button = controls.querySelector('[data-key=KeyD]');
                button.scrollIntoView({block:'center'});
                const box = button.getBoundingClientRect();
                return [box.x+box.width/2, box.y+box.height/2];
            })()""")
            page.call(
                "Input.dispatchMouseEvent",
                type="mousePressed",
                button="left",
                x=x,
                y=y,
                clickCount=1,
            )
            page.wait(
                "Math.abs(demo.viewer.matching.speed - demo.viewer.config.run) < 1e-5 && demo.viewer.matching.y < -0.3",
                timeout=8,
            )
            page.screenshot(output / "matching-mobile.png")
            page.call(
                "Input.dispatchMouseEvent",
                type="mouseReleased",
                button="left",
                x=x,
                y=y,
                clickCount=1,
            )
            page.wait("demo.viewer.matching.speed === 0")
            action("close")
            page.wait("!dialog.open && !dialog.querySelector('iframe')")
            resize(1280, 960)
            continue
        before = scene(name)
        if name in ("hierarchy", "materials", "lighting"):
            if name == "hierarchy":
                child_before = page.evaluate("demo.viewer.child")
                adjust(0, 1)
                adjust(1, 90)
                adjust(2, 0.5)
                child = page.evaluate("demo.viewer.child")
                np.testing.assert_allclose(child["local"], child_before["local"])
                assert not np.allclose(child["world"], child_before["world"])
            elif name == "materials":
                page.evaluate("controls.querySelector('input[type=checkbox]').click()")
            else:
                adjust(0, 0.3)
                settle()
                assert np.count_nonzero(before != scene("exposure")) > 2000
                page.evaluate("controls.querySelector('input[type=checkbox]').click()")
            settle()
            assert np.count_nonzero(before != scene(name + "-changed")) > 2000, name
            action("reset")
            action("view")
            settle()
            assert np.abs(before.astype(float) - scene(name + "-reset")).mean() < 1, (
                name
            )
            action("close")
            page.wait("!dialog.open && !dialog.querySelector('iframe')")
            continue

        live = name != "character"
        state = "demo.viewer.physics" if live else "demo.viewer.walk"
        tick = state + (".steps" if live else ".frame")
        paused = state + ".paused" if live else "!" + state + ".playing"
        assert page.evaluate(paused)
        if name == "robot":
            assert page.evaluate(
                "demo.viewer.physics.dofs === demo.viewer.config.names.length && demo.viewer.physics.fixedBase && demo.viewer.physics.hz === demo.viewer.config.hz"
            )
        elif name == "drop":
            assert page.evaluate(
                "demo.viewer.physics.boxes === 1 && Math.abs(demo.viewer.physics.z - demo.viewer.config.positions[0][2]) < 1e-5"
            )
        elif name == "multi":
            assert page.evaluate(
                "demo.viewer.physics.boxes === demo.viewer.config.positions.length && demo.viewer.physics.hz === demo.viewer.config.hz"
            )
        else:
            assert page.evaluate(
                "demo.viewer.walk.count === demo.viewer.config.frames && demo.viewer.walk.fps === demo.viewer.config.fps && Math.abs(demo.viewer.walk.speed - demo.viewer.config.speed) < 1e-5"
            )
        page.wait(f"{tick} === 0 && {paused}")
        if live:
            page.evaluate("""dialog.querySelector('[data-action=reset]').click();
                dialog.querySelector('[data-action=step]').click()""")
        else:
            action("step")
        page.wait(f"{tick} === 1 && {paused}", timeout=5)
        action("play")
        page.wait(f"{tick} > 3 && !({paused})")
        if name == "multi":
            page.wait(
                "demo.viewer.physics.switched && demo.viewer.physics.steps >= (demo.viewer.config.switchTime + 0.6) * demo.viewer.config.hz",
                timeout=10,
            )
        if name == "drop":
            page.wait("demo.viewer.physics.steps >= demo.viewer.config.hz", timeout=8)
        action("play")
        page.wait(paused)
        if name == "robot":
            for idx, value in enumerate((-1.1, 1.25)):
                start = page.evaluate(tick)
                adjust(idx, value)
                page.wait(f"{tick} > {start + 55}")
                action("play")
                page.wait(paused)
                after = scene(f"robot-{idx}")
                assert np.count_nonzero(before != after) > 100, name
                before = after
        else:
            if name == "character":
                sample = min(132, config["frames"] - 1)
                adjust(0, sample)
                adjust(1, 1.5)
                page.wait(
                    f"{tick} === {sample} && {paused} && demo.viewer.walk.speed === 1.5"
                )
                assert abs(page.evaluate("demo.viewer.walk.root[0]")) > 0.3
                page.evaluate("controls.querySelector('input[type=checkbox]').click()")
                page.wait("demo.viewer.walk.inPlace && demo.viewer.walk.root[0] === 0")
                settle()
                no_bones = scene("stationary")
                page.evaluate(
                    "controls.querySelectorAll('input[type=checkbox]')[1].click()"
                )
                page.wait("demo.viewer.walk.skeleton")
                settle()
                assert np.count_nonzero(no_bones != scene("skeleton")) > 100
                adjust(0, config["frames"] - 1)
            if name == "multi":
                assert page.evaluate(
                    "demo.viewer.physics.low > demo.viewer.physics.high + 1"
                ), page.evaluate(state)
            if name == "drop":
                assert (
                    abs(page.evaluate("demo.viewer.physics.z") - config["size"][0])
                    < 0.01
                )
            settle()
            assert np.count_nonzero(before != scene(name + "-changed")) > 100, name
        action("reset")
        page.wait(f"{tick} === 0 && {paused}")
        action("view")
        action("full")
        assert page.evaluate("dialog.classList.contains('expanded')")
        if name == "robot":
            action("full")
            resize(390, 844)
            page.evaluate("document.body.dataset.theme='dark'")
            page.wait("dialog.scrollWidth <= dialog.clientWidth + 1")
            page.screenshot(output / "robot-mobile.png")
            resize(1280, 960)
            key(page, "Escape")
        else:
            action("close")
        page.wait("!dialog.open && !dialog.querySelector('iframe')")
    # The local server sends uncompressed data. A cache revalidation has headers only.
    assert sum(size >= data_bytes for size in transfers) == 1, transfers
    resize(390, 844)
    for name, url in cards:
        visit(page, url)
        assert page.evaluate("""[...document.querySelectorAll('.ke-card')].map(
            card => card.dataset.example)""") == [name]
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
        assert page.evaluate("!document.querySelector('#ke-gallery iframe')")
        page.evaluate("document.querySelector('.ke-view-code').click()")
        assert (
            page.evaluate("document.querySelector('.ke-code pre').textContent")
            == sources[name]
        )
        assert page.evaluate("!document.querySelector('dialog iframe')")
        if name == "hierarchy":
            assert page.evaluate("""[...document.querySelectorAll('article .highlight-python pre')]
                  .some(pre => pre.textContent.includes('self.debug.geometry.add_axes('))""")
            page.screenshot(output / "hierarchy-code-mobile.png")
        page.evaluate("document.querySelector('dialog [data-action=close]').click()")
        page.wait("!document.querySelector('dialog').open")
        if name == "character":
            page.screenshot(output / "guide-mobile.png")
            page.evaluate("document.querySelector('.ke-launch').click()")
            page.wait(
                "document.querySelector('dialog iframe')?.contentWindow.viewer?.walk?.count > 0"
            )
            page.evaluate(
                "document.querySelector('dialog [data-action=close]').click()"
            )

    # Keep the guide and source accessible when the browser cannot start WebGPU.
    page.call(
        "Page.addScriptToEvaluateOnNewDocument",
        source="Object.defineProperty(navigator, 'gpu', {value: undefined})",
    )
    visit(page, catalog)
    page.evaluate("document.querySelector('.ke-launch').click()")
    page.wait(
        "document.querySelector('dialog [role=status]').textContent.includes('WebGPU')"
    )
    assert page.evaluate("!document.querySelector('#ke-gallery iframe')")
    assert (
        page.evaluate("document.querySelector('.ke-code pre').textContent")
        == sources["hierarchy"]
    )
    key(page, "Escape")
    page.wait("!document.querySelector('dialog').open")
    assert not page.errors, page.errors
    return {
        "examples": list(dict(cards)),
        "guides": len(cards),
        "data_transfers": transfers,
    }


if __name__ == "__main__":
    run_site(validate, "gallery-smoke")
