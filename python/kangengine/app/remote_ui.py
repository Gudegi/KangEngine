"""Stream ImGui panels with pointer input and optional keyboard control."""

from collections import deque
from http import HTTPStatus
from io import BytesIO
import json
import math
from pathlib import Path
import threading
import time

from PIL import Image
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

MAX_WIDTH = 3840
MAX_HEIGHT = 2160
PREVIEW_FPS = 60
# Browser KeyboardEvent.code -> GLFW values used by ke.keys.
KEYS = {
    "Space": 32, "Quote": 39, "Comma": 44, "Minus": 45, "Period": 46,
    "Slash": 47, "Semicolon": 59, "Equal": 61, "BracketLeft": 91,
    "Backslash": 92, "BracketRight": 93, "Backquote": 96,
    "Escape": 256, "Enter": 257, "Tab": 258, "Backspace": 259,
    "Insert": 260, "Delete": 261, "ArrowRight": 262, "ArrowLeft": 263,
    "ArrowDown": 264, "ArrowUp": 265, "PageUp": 266, "PageDown": 267,
    "Home": 268, "End": 269, "NumpadDecimal": 330, "NumpadDivide": 331,
    "NumpadMultiply": 332, "NumpadSubtract": 333, "NumpadAdd": 334,
    "NumpadEnter": 335, "NumpadEqual": 336,
    "ShiftLeft": 340, "ControlLeft": 341, "AltLeft": 342, "MetaLeft": 343,
    "ShiftRight": 344, "ControlRight": 345, "AltRight": 346, "MetaRight": 347,
}
KEYS.update({f"Key{chr(code)}": code for code in range(65, 91)})
KEYS.update({f"Digit{i}": 48 + i for i in range(10)})
KEYS.update({f"Numpad{i}": 320 + i for i in range(10)})
KEYS.update({f"F{i}": 289 + i for i in range(1, 25)})


class RemoteUIServer:
    """Keep network and encoding work off the App thread; retain only the latest image."""

    def __init__(self, host, port, size):
        self.condition = threading.Condition()
        self.client = None
        self.generation = 0
        self.events = deque()
        self.size = size
        self.pending = None
        self.ready = False
        self.stopped = False
        self.error = None
        self.page = Path(__file__).with_suffix(".html").read_text()
        self.server = serve(
            self.connect, host, port, process_request=self.http_request,
            compression=None, max_size=4096, max_queue=16, close_timeout=1,
        )
        self.listener = threading.Thread(target=self.server.serve_forever, name="remote-ui-server")
        self.encoder = threading.Thread(target=self.send_images, name="remote-ui-encoder")
        self.listener.start()
        self.encoder.start()

    def http_request(self, connection, request):
        if request.path == "/ws":
            return None
        response = connection.respond(
            HTTPStatus.OK if request.path == "/" else HTTPStatus.NOT_FOUND,
            self.page if request.path == "/" else "Not found",
        )
        response.headers["Content-Type"] = "text/html; charset=utf-8"
        return response

    def connect(self, client):
        with self.condition:
            busy = self.client is not None
            if not busy:
                self.client = client
                self.generation += 1
                self.events.clear()
                self.pending = None
                self.ready = True
                self.condition.notify_all()
        if busy:
            client.close(1013, "Preview is in use")
            return
        try:
            keyboard_enabled = False
            for raw in client:
                event = json.loads(raw)
                with self.condition:
                    if event["type"] == "frame":
                        self.ready = True
                        self.condition.notify_all()
                    elif event["type"] == "resize":
                        width = max(320, min(MAX_WIDTH, int(event["width"])))
                        height = max(240, min(MAX_HEIGHT, int(event["height"])))
                        self.size = (width, height)
                    elif event["type"] == "reset":
                        keyboard_enabled = False
                        self.events.clear()
                        self.events.append(event)
                    elif event["type"] == "keyboard":
                        keyboard_enabled = event["enabled"] is True
                        self.events.clear()
                        self.events.append({"type": "reset"})
                    elif event["type"] == "key" and keyboard_enabled:
                        key = KEYS.get(event["code"])
                        if key is not None:
                            self.events.append(dict(type="key", key=key, down=event["down"] is True))
                    elif event["type"] == "text" and keyboard_enabled:
                        text = event["text"]
                        if not isinstance(text, str) or len(text) != 1 or ord(text) < 32:
                            raise ValueError("Expected one printable character")
                        self.events.append(dict(type="text", text=text))
                    elif event["type"] == "pointer":
                        x, y = float(event["x"]), float(event["y"])
                        wheel = float(event.get("wheel", 0))
                        buttons = int(event["buttons"])
                        if (not all(math.isfinite(v) for v in (x, y, wheel)) or
                                not -1 <= x <= 2 or not -1 <= y <= 2 or
                                not 0 <= buttons <= 7 or abs(wheel) > 10):
                            raise ValueError("Invalid pointer state")
                        event = dict(event, x=x, y=y, wheel=wheel, buttons=buttons)
                        # Collapse motion, but retain every button transition and wheel event.
                        if (self.events and event.get("motion") and
                                self.events[-1].get("motion") and
                                self.events[-1]["buttons"] == event["buttons"]):
                            self.events[-1] = event
                        else:
                            self.events.append(event)
                    if len(self.events) > 256:
                        raise ValueError("Too many pending input events")
        except (ConnectionClosed, ValueError, KeyError, TypeError, OverflowError):
            pass
        finally:
            with self.condition:
                self.client = None
                self.generation += 1
                self.pending = None
                self.events.clear()
                self.condition.notify_all()
            client.close()

    def send_images(self):
        while True:
            with self.condition:
                self.condition.wait_for(
                    lambda: self.stopped or (self.pending is not None and self.ready))
                if self.stopped:
                    return
                client, pixels = self.pending
                self.pending = None
                self.ready = False
            try:
                encoded = BytesIO()
                Image.fromarray(pixels).save(encoded, format="JPEG", quality=85)
                client.send(encoded.getvalue())
            except ConnectionClosed:
                pass
            except Exception as error:
                with self.condition:
                    self.error = error
                return
            del client, pixels, encoded

    def snapshot(self):
        with self.condition:
            if self.error is not None:
                raise self.error
            events = list(self.events)
            self.events.clear()
            return self.client, self.generation, self.size, events

    def publish(self, client, pixels):
        with self.condition:
            if client is self.client:
                self.pending = (client, pixels)
                self.condition.notify_all()

    def close(self):
        with self.condition:
            self.stopped = True
            client = self.client
            self.pending = None
            self.condition.notify_all()
        if client is not None:
            client.close()
        self.server.shutdown()
        self.listener.join()
        self.encoder.join()


class RemoteUISession:
    """Pump remote input and captures on the App thread, including external loops."""

    def __init__(self, app, host, port):
        self.app = app
        self.server = RemoteUIServer(host, port, (app.initial_width, app.initial_height))
        self.generation = -1
        self.requests = {}
        print(f"KangEngine panels: http://localhost:{port} (listening {host}:{port})", flush=True)

    def before_frame(self):
        app = self.app
        while not app.should_close():
            client, current, size, events = self.server.snapshot()
            if current != self.generation:
                app.reset_remote_input()
                self.generation = current
            while (capture := app.poll_ui_image()) is not None:
                request_id, pixels = capture
                owner = self.requests.pop(request_id, None)
                if owner == current and client is not None and pixels.shape[:2] == size[::-1]:
                    self.server.publish(client, pixels)
            if client is None:
                time.sleep(0.05)
                continue
            app.resize_headless(width=size[0], height=size[1])
            for event in events:
                if event["type"] == "reset":
                    app.reset_remote_input()
                elif event["type"] == "key":
                    app.send_key_event(key=event["key"], down=event["down"])
                elif event["type"] == "text":
                    app.send_text_input(text=event["text"])
                else:
                    app.send_pointer_event(
                        event["x"] * size[0], event["y"] * size[1],
                        event["buttons"], wheel_y=event["wheel"],
                    )
            return

    def after_frame(self):
        request_id = self.app.request_ui_image()
        if request_id is not None:
            self.requests[request_id] = self.generation

    def close(self):
        self.server.close()


def run(app, host, port):
    server = None
    try:
        app.setup()
        server = RemoteUISession(app, host, port)
        while not app.should_close():
            started = time.monotonic()
            server.before_frame()
            if app.should_close():
                break
            app.update_and_draw()
            server.after_frame()
            render_hz = app.get_render_hz()
            fps = min(PREVIEW_FPS, render_hz) if render_hz > 0 else PREVIEW_FPS
            time.sleep(max(0, 1 / fps - (time.monotonic() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.close()
