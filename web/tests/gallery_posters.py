"""Capture documentation thumbnails directly from the two local WASM builds."""

import argparse
import base64
import json
import tomllib
from functools import partial
from pathlib import Path
from urllib.parse import urljoin

from smoke import main

DOCS = Path(__file__).resolve().parents[2] / "docs/sphinx"
GALLERY = tomllib.loads((DOCS / "gallery.toml").read_text())
POSTERS = DOCS / "_static/gallery"


def configure(page):
    page.call("Page.enable")
    page.call("Runtime.enable")
    page.call(
        "Emulation.setDeviceMetricsOverride",
        width=800,
        height=450,
        deviceScaleFactor=1,
        mobile=False,
    )


def open_example(page, name, url):
    physics = GALLERY[name]["mode"] == "Live PhysX"
    runtime = "physx/?physics=1&" if physics else "viewer/?"
    route = f"demos/{runtime}gallery={name}"
    target = urljoin(url, route + "&ui=0")
    page.call("Page.navigate", url=target)
    page.wait(f"location.href === {json.dumps(target)} && window.viewer?.frames > 2")
    ready = {
        "matching": "viewer.matching",
        "character": "viewer.walk",
        "robot": "viewer.physics?.dofs === 29",
    }.get(name, "viewer.physics" if physics else f"viewer.gallery === '{name}'")
    page.wait(f"viewer.error || viewer.inputError || ({ready})")
    assert not page.evaluate("viewer.error || viewer.inputError"), page.evaluate(
        "viewer.error || viewer.inputError"
    )
    if name == "matching":
        page.evaluate("Module._viewer_playback(3,0)")
        page.wait("viewer.matching.steps === 0")
    page.wait(f"viewer.frames > {page.evaluate('viewer.frames') + 4}")
    assert not page.evaluate("viewer.error || viewer.inputError")


def capture(page, output, url, *, names):
    configure(page)
    POSTERS.mkdir(parents=True, exist_ok=True)
    for name in names:
        open_example(page, name, url)
        page.screenshot(output / f"{name}.png")
        data = page.call("Page.captureScreenshot", format="jpeg", quality=91)
        (POSTERS / f"{name}.jpg").write_bytes(base64.b64decode(data["data"]))
        print("Captured", name, flush=True)
    return {"posters": names}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--only", nargs="+", choices=GALLERY)
    args, rest = parser.parse_known_args()
    main(
        partial(capture, names=args.only or list(GALLERY)),
        "gallery-posters",
        default_build="build/web",
        argv=rest,
    )
