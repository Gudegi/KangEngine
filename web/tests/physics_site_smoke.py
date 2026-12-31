"""Exercise the optional physics site and its click-to-start iframe."""

import hashlib
import json
import time

from smoke import run_site


def validate(page, output, site, root):
    for name in ("scene", "rigid-body"):
        demo = site / "demos" / name
        manifest = json.loads((demo / "manifest.json").read_text())
        assert "licenses/FontAwesome/LICENSE.txt" in manifest
        assert "licenses/Roboto/LICENSE.txt" in manifest
        assert "licenses/IconFontCppHeaders/LICENSE" in manifest
        assert "licenses/ufbx/LICENSE" in manifest
        assert ("licenses/physx/LICENSE.md" in manifest) == (name == "rigid-body")
        assert ("demo.kclip" in manifest) == (name == "scene")
        for path, expected in manifest.items():
            data = (demo / path).read_bytes()
            assert len(data) == expected["bytes"]
            assert hashlib.sha256(data).hexdigest() == expected["sha256"]

    page.call("Runtime.enable")
    page.call("Page.enable")
    page.call(
        "Emulation.setDeviceMetricsOverride",
        width=1200,
        height=950,
        deviceScaleFactor=1,
        mobile=False,
    )
    page.call(
        "Page.addScriptToEvaluateOnNewDocument",
        source="""
        window.sockets = 0;
        window.WebSocket = class { constructor() { sockets++; throw Error('Unexpected WebSocket'); } };
    """,
    )
    page.call("Page.navigate", url=root + "demos/rigid-body/")
    page.wait("window.viewer?.physics?.steps > 12", timeout=12)
    assert page.evaluate("!viewer.clip && !sockets && viewer.physics.boxes === 10")
    assert page.evaluate("""!performance.getEntriesByType('resource').some(
        r => r.name.endsWith('/examples.js') || r.name.endsWith('/gallery.json'))""")
    page.screenshot(output / "standalone.png")
    adapter = page.evaluate("viewer.adapter")

    page.call("Page.navigate", url=root + "guide/scene_rendering/BROWSER_SCENE.html")
    frame = 'document.getElementById("kang-physics-demo")'
    page.wait(f"!!{frame}")
    assert page.evaluate(f'{frame}.hidden && !{frame}.hasAttribute("src")')
    assert page.evaluate(
        '!performance.getEntriesByType("resource").some(r => r.name.endsWith(".wasm"))'
    )
    page.evaluate("""document.querySelector('#kang-physics-section button').click()""")
    page.evaluate(f"{frame}.scrollIntoView({{block: 'center', behavior: 'instant'}})")
    embedded = f"{frame}.contentWindow"
    page.wait(f"{embedded}.viewer?.physics?.steps >= 5", timeout=12)
    assert page.evaluate(f"!{embedded}.sockets && !{embedded}.viewer.error")
    page.screenshot(output / "embedded.png")

    page.evaluate("window.scrollTo({top: 0, behavior: 'instant'})")
    time.sleep(0.5)
    page.evaluate(f"{frame}.scrollIntoView({{block: 'center', behavior: 'instant'}})")
    page.wait(f"{embedded}.viewer.physics.paused", timeout=5)
    steps = page.evaluate(f"{embedded}.viewer.physics.steps")
    time.sleep(0.2)
    assert page.evaluate(f"{embedded}.viewer.physics.steps") == steps
    assert not page.errors, page.errors
    return {
        "adapter": adapter,
        "checks": [
            "separate manifests",
            "standalone subpath",
            "no gallery downloads in standalone mode",
            "lazy iframe",
            "offscreen pause",
            "zero WebSockets",
        ],
    }


if __name__ == "__main__":
    run_site(validate, "physics-site-smoke")
