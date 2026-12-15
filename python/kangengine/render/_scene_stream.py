"""Static files and acknowledged scene updates without a server graphics context."""

from http import HTTPStatus
import mimetypes
from pathlib import Path
import struct
import threading
from urllib.parse import urlsplit

from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response
from websockets.protocol import State
from websockets.sync.server import serve

from ._scene_packet import ScenePacketState, encode_packet

_VIEWER_FILES = (
    "index.html",
    "scene_input.js",
    "scene_viewer.js",
    "scene_viewer.wasm",
    "scene_viewer.data",
)


class SceneStreamServer:
    def __init__(self, host, port, root, controls):
        self.controls = controls
        self.root = Path(root).resolve()
        for name in _VIEWER_FILES:
            if not (self.root / name).is_file():
                raise FileNotFoundError(
                    f"Build the WASM viewer first: missing {self.root / name}"
                )
        self.condition = threading.Condition()
        self.snapshot = None
        self.stopped = False
        self.clients = set()
        self.server = serve(
            self.connect,
            host,
            port,
            process_request=self.http_request,
            compression=None,
            max_size=8192,
            max_queue=1,
            close_timeout=1,
        )
        self.port = self.server.socket.getsockname()[1]
        self.listener = threading.Thread(
            target=self.server.serve_forever, name="scene-stream"
        )
        self.listener.start()

    def http_request(self, connection, request):
        path = urlsplit(request.path).path
        if path in ("/ws", "/control"):
            origin = request.headers.get("Origin")
            if origin and urlsplit(origin).netloc != request.headers.get("Host"):
                return connection.respond(
                    HTTPStatus.FORBIDDEN, "Origin must match this viewer"
                )
            return None
        name = "index.html" if path == "/" else path.removeprefix("/")
        if name not in _VIEWER_FILES:
            return connection.respond(HTTPStatus.NOT_FOUND, "Not found")
        data = (self.root / name).read_bytes()
        kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
        return Response(
            200,
            "OK",
            Headers({"Content-Type": kind, "Content-Length": str(len(data))}),
            data,
        )

    def publish(self, snapshot):
        with self.condition:
            self.snapshot = snapshot
            self.condition.notify_all()

    def connect(self, client):
        if urlsplit(client.request.path).path == "/control":
            return self.controls.connect(client)
        with self.condition:
            busy = self.stopped or len(self.clients) >= 4
            if not busy:
                self.clients.add(client)
        if busy:
            client.close(1013, "Scene viewer is busy")
            return
        baseline = None
        try:
            while client.state == State.OPEN:
                with self.condition:
                    self.condition.wait_for(
                        lambda: self.stopped or self.snapshot is not baseline, timeout=1
                    )
                    if self.stopped:
                        return
                    snapshot = self.snapshot
                if snapshot is None or snapshot is baseline:
                    continue
                # One outstanding update per connection. Only immutable bytes
                # leave the scene thread; intermediate states may be superseded.
                client.send(encode_packet(snapshot, baseline))
                if client.recv(timeout=10) != struct.pack("<Q", snapshot.sequence):
                    client.close(1002, "Invalid scene acknowledgement")
                    return
                baseline = snapshot
        except (ConnectionClosed, TimeoutError):
            pass
        finally:
            with self.condition:
                self.clients.discard(client)
            client.close()

    def close(self):
        self.controls.close()
        with self.condition:
            if self.stopped:
                return
            self.stopped = True
            clients = tuple(self.clients)
            self.condition.notify_all()
        for client in clients:
            client.close()
        self.server.shutdown()
        self.listener.join()


class SceneStreamAdapter:
    def __init__(self, app, host, port, root):
        from ._scene_control import SceneControls

        self.controls = SceneControls(app)
        self._owner = threading.get_ident()
        self._state = ScenePacketState()
        self._background = (0.2, 0.3, 0.3, 1)
        self._exposure = 1
        if root is None:
            root = Path(__file__).resolve().parents[3] / "build/web/viewer"
        self.server = (
            None if port is None else SceneStreamServer(host, port, root, self.controls)
        )
        if self.server is not None:
            print(
                f"KangEngine scene: http://localhost:{self.server.port}/?stream=ws "
                f"(listening {host}:{self.server.port})",
                flush=True,
            )

    def publish(self, frame):
        if threading.get_ident() != self._owner:
            raise RuntimeError("Scene snapshots must be created on the App thread")
        snapshot = self._state.update(
            frame, background=self._background, exposure=self._exposure
        )
        if self.server is not None:
            self.server.publish(snapshot)

    def set_background_color(self, color):
        self._background = tuple(color)

    def set_exposure(self, exposure):
        self._exposure = exposure

    def resize(self, width, height):
        # Each browser sizes its own canvas; no server image is allocated.
        pass

    def close(self):
        if self.server is not None:
            self.server.close()
        else:
            self.controls.close()
