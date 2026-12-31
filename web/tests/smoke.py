"""Exercise the WASM renderer in Chrome using a disposable browser profile."""

import argparse
import base64
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urljoin
from urllib.request import urlopen

from PIL import Image
from websockets.sync.client import connect


class Page:
    def __init__(self, socket):
        self.socket = socket
        self.request_id = 0
        self.errors = []

    def call(self, method, **params):
        self.request_id += 1
        self.socket.send(
            json.dumps({"id": self.request_id, "method": method, "params": params})
        )
        while True:
            response = json.loads(self.socket.recv(timeout=20))
            if response.get("method") == "Runtime.exceptionThrown":
                self.errors.append(response["params"])
            if response.get("id") == self.request_id:
                if "error" in response:
                    raise RuntimeError(response["error"])
                return response.get("result", {})

    def evaluate(self, expression):
        result = self.call(
            "Runtime.evaluate", expression=expression, returnByValue=True
        )
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result.get("result", {}).get("value")

    def wait(self, expression, timeout=45, *, allow_failure=False):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = self.evaluate(expression)
            if value:
                return value
            failure = self.evaluate("window.viewer?.error || window.viewer?.inputError")
            if (failure and not allow_failure) or self.errors:
                raise AssertionError(failure or self.errors)
            time.sleep(0.1)
        raise TimeoutError(expression)

    def settle(self):
        self.wait(f"viewer.frames > {self.evaluate('viewer.frames') + 3}", timeout=5)

    def camera(self):
        camera = self.evaluate("viewer.getCamera()")
        return camera["position"] + camera["target"]

    def gesture(self, x, y, dx=0, dy=0):
        self.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        self.settle()
        self.call(
            "Input.dispatchMouseEvent",
            type="mousePressed",
            x=x,
            y=y,
            button="left",
            clickCount=1,
        )
        self.settle()
        if dx or dy:
            for step in range(1, 6):
                self.call(
                    "Input.dispatchMouseEvent",
                    type="mouseMoved",
                    x=x + dx * step / 5,
                    y=y + dy * step / 5,
                    buttons=1,
                )
                self.settle()
        self.call(
            "Input.dispatchMouseEvent",
            type="mouseReleased",
            x=x + dx,
            y=y + dy,
            button="left",
            clickCount=1,
        )
        self.settle()

    def scroll(self, x, y, delta):
        self.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        self.settle()
        self.call("Input.dispatchMouseEvent", type="mouseWheel", x=x, y=y, deltaX=0, deltaY=delta)
        self.settle()

    def layout(self, mode):
        # The layout selector sits to the left of the three dock buttons.
        x = self.evaluate("canvas.clientWidth") - 158
        self.gesture(x, 17)
        self.gesture(x, {"Viewer": 51, "Editor": 71, "Overlay": 91}[mode])

    def type_text(self, text):
        for char in text:
            code = "Key" + char.upper()
            self.call("Input.dispatchKeyEvent", type="keyDown", key=char, code=code, text=char)
            self.call("Input.dispatchKeyEvent", type="keyUp", key=char, code=code)
        self.settle()

    def menu(self, name, item=None):
        self.gesture(32, 17)
        self.gesture(57, {"File": 56, "Add": 76, "View": 96, "Timeline": 116}[name])
        if item is not None:
            self.gesture(210, item)

    def screenshot(self, path):
        result = self.call("Page.captureScreenshot", format="png")
        data = base64.b64decode(result["data"])
        path.write_bytes(data)
        return Image.open(io.BytesIO(data)).convert("RGB")


def wait_file(path):
    for _ in range(100):
        if path.is_file() and path.stat().st_size > 0:
            return path
        time.sleep(0.1)
    raise TimeoutError(path.name)


def read_json(port, path):
    with urlopen(f"http://127.0.0.1:{port}/{path}", timeout=5) as response:
        return json.load(response)


# Observe actual GPU calls without providing a rendering implementation.
INSTRUMENT = """
window.gpuDraws = {indexed: 0, instanced: 0, depth: 0};
const requestDevice = GPUAdapter.prototype.requestDevice;
GPUAdapter.prototype.requestDevice = async function(...args) {
    const device = await requestDevice.apply(this, args);
    window.testDevice = device;
    return device;
};
const drawIndexed = GPURenderPassEncoder.prototype.drawIndexed;
GPURenderPassEncoder.prototype.drawIndexed = function(...args) {
    gpuDraws.indexed++;
    if (args[0] === 36 && args[1] === 2) gpuDraws.instanced++;
    return drawIndexed.apply(this, args);
};
const createPipeline = GPUDevice.prototype.createRenderPipeline;
GPUDevice.prototype.createRenderPipeline = function(desc) {
    if (desc.depthStencil?.depthWriteEnabled) gpuDraws.depth++;
    return createPipeline.call(this, desc);
};
"""


def visible_colors(image):
    colors = list(image.getdata())
    return {
        "pink": sum(r > g + 8 and r > b + 4 for r, g, b in colors),
        "green": sum(g > r + 8 and g > b + 4 for r, g, b in colors),
    }


def check(page, output, url):
    page.call("Runtime.enable")
    page.call("Page.enable")
    page.call("Page.addScriptToEvaluateOnNewDocument", source=INSTRUMENT)
    page.call("Page.navigate", url=url + "?ui=0")
    page.wait(
        "window.gpuDraws && window.viewer?.state === 'ready' && viewer.frames >= 8"
    )
    initial = page.evaluate("({...viewer, draws: gpuDraws})")
    assert initial["draws"]["instanced"] > 0, initial
    assert initial["draws"]["depth"] > 0, initial
    image = page.screenshot(output / "initial.png")
    # Both differently colored instances must occupy visible canvas pixels.
    colors = visible_colors(image)
    assert colors["pink"] > 100 and colors["green"] > 100, colors

    # Align the two cube centers with the camera. The near green cube must
    # occlude pink even though pink is the second instance in the draw.
    angle = math.atan2(-1.1, 1.0)
    page.evaluate(f"Module._viewer_camera({angle}, 0, 5.0)")
    previous = page.evaluate("viewer.frames")
    page.wait(f"viewer.frames > {previous + 3}")
    rotated = page.screenshot(output / "camera.png")
    assert image.tobytes() != rotated.tobytes(), "Camera did not change the image"
    occluded = visible_colors(rotated)
    assert occluded["green"] > 100 and occluded["pink"] < 100, occluded
    page.evaluate("Module._viewer_pick(canvas.width / 2, canvas.height / 2)")
    page.wait("viewer.pickCompleted > 0")
    assert page.evaluate("viewer.selectionVisible"), "Fixture cannot be selected"
    page.evaluate("Module._viewer_pick(0, 0)")
    page.wait("viewer.pickCompleted > 1")
    assert not page.evaluate("viewer.selectionVisible")

    page.evaluate("document.getElementById('canvas').style.height = '0px'")
    page.wait("document.getElementById('canvas').height === 0")
    paused = page.evaluate("viewer.frames")
    time.sleep(0.3)
    assert page.evaluate("viewer.frames") == paused, "Zero extent still submits frames"
    page.evaluate("document.getElementById('canvas').style.height = '320px'")
    page.wait(f"viewer.frames > {paused + 4}")
    assert page.evaluate("document.getElementById('canvas').height") == 320
    page.screenshot(output / "resized.png")

    page.evaluate("testDevice.destroy()")
    page.wait("viewer.state === 'failed'", allow_failure=True)
    assert "device lost" in page.evaluate("viewer.error"), page.evaluate("viewer.error")
    stopped = page.evaluate("viewer.frames")
    time.sleep(0.2)
    assert page.evaluate("viewer.frames") == stopped
    page.evaluate("Module._viewer_stop()")
    assert not page.errors, page.errors

    # The host must report an unavailable adapter without starting the loop.
    page.call(
        "Page.addScriptToEvaluateOnNewDocument",
        source="navigator.gpu.requestAdapter = async () => null;",
    )
    page.call("Page.navigate", url=url + "?no-adapter&ui=0")
    page.wait(
        "window.viewer?.error?.startsWith('Adapter request failed:')",
        allow_failure=True,
    )
    assert page.evaluate("viewer.frames") == 0
    return {
        "adapter": initial["adapter"],
        "draws": initial["draws"],
        "visible_pixels": colors,
        "occluded_pixels": occluded,
        "checks": [
            "instanced cubes",
            "depth occlusion",
            "camera",
            "zero extent",
            "resize recovery",
            "fixture selection",
            "device loss",
            "shutdown",
            "unavailable adapter",
        ],
    }


def run_chrome(executable, profile, output, validate):
    command = [
        executable,
        f"--user-data-dir={profile}",
        "--remote-debugging-port=0",
        "--no-first-run",
        "--disable-software-rasterizer",
        "--window-size=800,600",
    ]
    linux = sys.platform == "linux"
    if linux:
        command += [
            "--enable-features=Vulkan",
            "--force-device-scale-factor=1",
            "--force-color-profile=srgb",
            "--disable-lcd-text",
        ]
    # Prefer the display on Linux, where headless Vulkan can fail to present.
    if not linux or not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        command.append("--headless=new")
    command.append("about:blank")

    with (
        (output / "chrome.log").open("wb") as log,
        subprocess.Popen(command, stderr=log) as chrome,
    ):
        try:
            port_file = profile / "DevToolsActivePort"
            deadline = time.monotonic() + 15
            while not port_file.exists():
                if time.monotonic() > deadline or chrome.poll() is not None:
                    raise RuntimeError(
                        f"Chrome did not start. See {output / 'chrome.log'}"
                    )
                time.sleep(0.1)
            port = int(port_file.read_text().splitlines()[0])
            target = next(
                item for item in read_json(port, "json/list") if item["type"] == "page"
            )
            with connect(target["webSocketDebuggerUrl"], proxy=None) as socket:
                page = Page(socket)
                # Keep the browser viewport fixed for the input and pixel checks.
                page.call(
                    "Emulation.setDeviceMetricsOverride",
                    width=800,
                    height=513,
                    deviceScaleFactor=1,
                    mobile=False,
                )
                report = validate(page)
                report["browser"] = read_json(port, "json/version")["Browser"]
                # Finish profile writes before removing the temporary directory.
                page.call("Browser.close")
                chrome.wait(timeout=10)
        finally:
            if chrome.poll() is None:
                chrome.terminate()
                chrome.wait(timeout=10)

    result = json.dumps(report, indent=2)
    (output / "result.json").write_text(result + "\n")
    print(result)


def run_site(validate, output_name, *, directory="docs"):
    def check_package(page, output, url):
        # Serve the exact deployment directory under a Pages project path.
        with TemporaryDirectory(dir=output) as tmp:
            site = Path(tmp) / "KangEngine"
            site.symlink_to(output.parent.parent / directory, target_is_directory=True)
            root = urljoin(url, site.relative_to(output.parent).as_posix() + "/")
            return validate(page, output, site, root)

    main(check_package, output_name, default_build="build/web")


def main(validate=check, output_name="smoke", *, default_build="build/web/viewer", argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path(default_build))
    parser.add_argument(
        "--chrome",
        default=shutil.which("google-chrome")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    )
    args = parser.parse_args(argv)
    root = args.build.resolve()
    output = root / output_name
    output.mkdir(exist_ok=True)
    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), handler) as server,
        TemporaryDirectory(prefix="kang-web-") as profile,
    ):
        Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/index.html"
        try:
            run_chrome(
                args.chrome,
                Path(profile),
                output,
                lambda page: validate(page, output, url),
            )
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
