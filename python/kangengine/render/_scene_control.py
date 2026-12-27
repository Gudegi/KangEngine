"""Bounded ImGui panel requests executed at the App's owner-thread frame boundary."""

from collections import deque
from concurrent.futures import Future, TimeoutError, CancelledError
from enum import IntEnum
import json
import threading
import time
import weakref
import numpy as np

from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

from ..app.mcp.inspection import _inspect_prims, _resolve_prim
from ..app.mcp.control import scene_set_visibility
from .._core import _ke


class _ControlState(IntEnum):
    """Control lease values shared with ViewerPanels::ControlState."""

    READ_ONLY = 0
    AVAILABLE = 1
    OWNED = 2
    BUSY = 3


def _gizmo_target(prim):
    target = prim.resolve_manipulation_target()
    if target is None:
        return None
    for subject in (prim, target):
        path = subject.get_path()
        if (
            path in ("/", "/.Resources")
            or path.startswith("/.Resources/")
            or not subject.is_active_in_hierarchy()
            or not subject._is_manipulatable()
        ):
            return None
        component = subject.get_render_component()
        if (
            component is not None
            and component.transform_source == _ke.TransformSource.EXTERNAL_BUFFER
        ):
            return None
    return target


class SceneControls:
    def __init__(self, app):
        self._app = weakref.ref(app)
        self._lock = threading.Lock()
        self._clients = set()
        self._queue = deque()
        self._controller = None
        self._enabled = False
        self._reset = None
        self._closed = False
        # A path can be reused by the App. Keep an attachment, never a borrowed Prim.
        self._created = {}

    def enable(self, reset):
        self._app()._check_owner_thread()
        if reset is not None and not callable(reset):
            raise TypeError("reset must be callable or None")
        self._reset = reset
        self._enabled = True

    def connect(self, client):
        with self._lock:
            busy = self._closed or len(self._clients) >= 4
            if not busy:
                self._clients.add(client)
        if busy:
            client.close(1013, "Panel connections are full")
            return
        try:
            for message in client:
                try:
                    request = json.loads(message)
                    if (
                        not isinstance(message, str)
                        or not isinstance(request, dict)
                        or type(request.get("id")) is not int
                        or not 0 <= request["id"] < 2**31
                    ):
                        raise ValueError(
                            "Expected a JSON command with an integer request ID"
                        )
                    future = Future()
                    with self._lock:
                        if self._closed or len(self._queue) >= 16:
                            raise ValueError("Panel request queue is full")
                        self._queue.append(
                            (client, request, future, time.monotonic() + 10)
                        )
                    # This native signal is thread-safe; scene access stays in before_frame.
                    app = self._app()
                    if app is None:
                        return
                    app._request_automation_frame()
                    try:
                        reply = future.result(timeout=10)
                    except TimeoutError:
                        future.cancel()
                        reply = json.dumps(
                            {
                                "id": request["id"],
                                "ok": False,
                                "error": "App did not process the command before its deadline",
                            }
                        )
                    client.send(reply)
                except (ValueError, TypeError) as error:
                    client.send(
                        json.dumps({"id": None, "ok": False, "error": str(error)})
                    )
        except (ConnectionClosed, CancelledError):
            pass
        finally:
            with self._lock:
                self._clients.discard(client)
                if self._controller is client:
                    self._controller = None
                for owner, _, future, _ in self._queue:
                    if owner is client:
                        future.cancel()

    def before_frame(self, app):
        app._check_owner_thread()
        for _ in range(4):
            with self._lock:
                if not self._queue:
                    break
                client, request, future, deadline = self._queue.popleft()
                valid = (
                    not self._closed
                    and client in self._clients
                    and client.state == State.OPEN
                    and time.monotonic() < deadline
                )
            if not valid:
                future.cancel()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                self._execute(app, client, request)
                reply = json.dumps(
                    {
                        "id": request["id"],
                        "ok": True,
                        "state": self._state(app, client),
                    },
                    allow_nan=False,
                )
            except Exception as error:
                # User reset callbacks can fail; report them without killing the socket worker.
                reply = json.dumps(
                    {"id": request["id"], "ok": False, "error": str(error)}
                )
            future.set_result(reply)
        with self._lock:
            pending = bool(self._queue)
        if pending:
            app._request_automation_frame()

    def _execute(self, app, client, request):
        command = request.get("command")
        if command == "status":
            return
        with self._lock:
            if client not in self._clients or client.state != State.OPEN:
                raise ValueError("Panel session disconnected")
            if not self._enabled:
                raise ValueError("Scene controls are disabled by this App")
            if self._controller is not None and self._controller.state != State.OPEN:
                self._controller = None
            if command == "claim":
                if self._controller not in (None, client):
                    raise ValueError("Another viewer owns scene controls")
                self._controller = client
                return
            if self._controller is not client:
                raise ValueError("Take control before changing the scene")
            if command == "release":
                self._controller = None
                return
        if command == "add":
            path = app._add_scene_prim(request["path"])
            if not path:
                raise ValueError("Could not create scene object")
            prim = _resolve_prim(app, path)
            self._created[path] = (
                prim.get_camera_component() or prim.get_light_component()
            )
        elif command == "delete":
            path = request.get("path")
            prim = _resolve_prim(app, path)
            if not self._can_delete(prim) or app.get_selection().prim != prim:
                raise ValueError(
                    "Select a childless camera or light created by the browser"
                )
            if not app.remove_prim(path):
                raise ValueError("Scene object could not be removed")
            del self._created[path]
        elif command in ("casts_shadow", "double_sided"):
            prim = _resolve_prim(app, request.get("path"))
            component = prim.get_render_component()
            enabled = request.get("visible")
            if (
                component is None
                or component.transform_source == _ke.TransformSource.EXTERNAL_BUFFER
                or not isinstance(enabled, bool)
                or app.get_selection().prim != prim
            ):
                raise ValueError("Select an editable SceneGraph mesh")
            setattr(component, command, enabled)
        elif command == "pause":
            app.playback_controller.set_playing(False)
        elif command == "resume":
            app.playback_controller.set_playing(True)
        elif command in ("step", "pause_step"):
            if command == "pause_step":
                app.playback_controller.set_playing(False)
            if not app.is_simulation_paused():
                raise ValueError("Pause before requesting a single step")
            app.request_simulation_step()
        elif command in ("reset", "restart"):
            if self._reset is None:
                raise ValueError("This App has no scene reset callback")
            if command == "reset":
                app.playback_controller.set_playing(False)
            app.consume_simulation_step()
            self._reset()
        elif command in (
            "select",
            "visibility",
            "transform",
            "gizmo",
            "material",
            "light",
            "camera",
        ):
            path = request.get("path")
            if command == "select" and path == "":
                app.clear_selection()
                return
            prim = _resolve_prim(app, path)
            if path == "/" or path == "/.Resources" or path.startswith("/.Resources/"):
                raise ValueError("Engine resource rows are read-only")
            if command == "select":
                app.select_prim(prim)
            elif command == "visibility":
                scene_set_visibility(app, path=path, visible=request.get("visible"))
            elif command == "gizmo":
                target = _gizmo_target(prim)
                if (
                    target is None
                    or target.get_path() != request.get("target")
                    or app.get_selection().prim != prim
                ):
                    raise ValueError(
                        "The selected manipulation target is no longer editable"
                    )
                self._edit(target, command, request.get("values"))
            else:
                self._edit(prim, command, request.get("values"))
        else:
            raise ValueError("Unknown scene control command")

    def _edit(self, prim, command, values):
        # Network input reaches float32 native transforms and shader uniforms here.
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(values, dtype=np.float32)
        count = {"transform": 16, "gizmo": 16, "material": 9, "light": 4, "camera": 3}[
            command
        ]
        if values.shape != (count,) or not np.isfinite(values).all():
            raise ValueError(f"{command} requires {count} finite values")
        if command in ("transform", "gizmo"):
            component = prim.get_render_component()
            if (
                component is not None
                and component.transform_source == _ke.TransformSource.EXTERNAL_BUFFER
            ):
                raise ValueError("ExternalBuffer transforms belong to their producer")
            matrix = values.reshape(4, 4).T.copy()
            if not np.array_equal(matrix[3], [0, 0, 0, 1]):
                raise ValueError("Transform must be affine")
            # Mat4's constructor consumes GLM column storage; its NumPy view exposes rows.
            if command == "gizmo":
                parent = prim.get_parent()
                if (
                    parent is not None
                    and np.linalg.slogdet(np.asarray(parent.compute_world_matrix()))[0]
                    == 0
                ):
                    raise ValueError(
                        "Cannot manipulate under a singular parent transform"
                    )
                prim.set_world_matrix(_ke.Mat4(values))
            else:
                prim.set_local_matrix(_ke.Mat4(values))
        elif command == "camera":
            camera = prim.get_camera_component()
            if camera is None or not 0 < values[1] < values[2] or values[0] <= 0:
                raise ValueError(
                    "Camera requires a positive size and ordered clipping planes"
                )
            if camera.projection_type.name == "PERSPECTIVE":
                if values[0] >= 180:
                    raise ValueError("Field of view must be below 180 degrees")
                camera.set_perspective(*values)
            else:
                camera.set_orthographic(*values)
        elif command == "material":
            material = prim.get_material()
            if not isinstance(material, _ke.PBRMaterial):
                raise ValueError("This Prim does not have a PBR material")
            if np.any(values < 0) or np.any(values[:6] > 1) or values[3] != 1:
                raise ValueError(
                    "Material requires opaque color and metallic/roughness in 0..1"
                )
            material.base_color = _ke.Vec4(*values[:4])
            material.metallic, material.roughness = float(values[4]), float(values[5])
            material.emissive_color = _ke.Vec3(*values[6:])
            material.emissive_strength = 1
        else:
            if prim.get_light_component() is None or np.any(values < 0):
                raise ValueError(
                    "Light edit requires a light Prim and nonnegative values"
                )
            kind = prim.get_light_type().name.lower()
            light = getattr(prim, f"get_{kind}_light")()
            light.color = _ke.Vec3(*values[:3])
            light.intensity = float(values[3])
            getattr(prim, f"set_{kind}_light")(light)

    def _can_delete(self, prim):
        created = self._created.get(prim.get_path())
        return bool(
            created
            and created.attached
            and created.owner == prim
            and not prim.get_children()
            and prim.get_render_component() is None
        )

    def _state(self, app, client):
        system = app.get_scene_render_system()
        renderer = app.get_renderer()

        def panel_fields(prim, node):
            component = prim.get_render_component()
            handle = (
                system._handle(component, required=False)
                if component is not None
                else None
            )
            # Keep 64-bit render identities out of JavaScript Number conversions.
            node["batch_id"] = str(handle + 1) if handle is not None else "0"
            node["instance_id"] = (
                str(renderer._scene_instance_id(prim)) if handle is not None else "0"
            )
            node["removable"] = self._can_delete(prim)
            node["manipulation"] = int(prim.get_manipulation_policy())
            node["role"] = _ke._scene_role(prim)
            if node["resource"] is not None:
                node["resource"]["usage_count"] = app.resources.usage_count(
                    node["resource"]["handle"]
                )
            node["render"] = (
                {
                    "double_sided": component.double_sided,
                    "casts_shadow": component.casts_shadow,
                }
                if component is not None
                else None
            )
            node["physics"] = [
                name
                for name, present in (
                    ("Articulation", prim.has_articulation_component()),
                    ("Articulation binding", prim.has_articulation_binding_component()),
                    ("Collision shape", prim.has_collision_shape_component()),
                )
                if present
            ]
            camera = prim.get_camera_component()
            if camera is not None:
                perspective = camera.projection_type.name == "PERSPECTIVE"
                node["camera"] = [
                    camera.vertical_fov_degrees()
                    if perspective
                    else camera.orthographic_size(),
                    camera.near_plane(),
                    camera.far_plane(),
                ]
                node["orthographic"] = not perspective
            material = prim.get_material()
            node["material"] = (
                [
                    *np.asarray(material.base_color).tolist(),
                    material.metallic,
                    material.roughness,
                    *(
                        np.asarray(material.emissive_color) * material.emissive_strength
                    ).tolist(),
                ]
                if isinstance(material, _ke.PBRMaterial)
                else None
            )
            node["light"] = None
            if prim.get_light_component() is not None:
                light = getattr(
                    prim, f"get_{prim.get_light_type().name.lower()}_light"
                )()
                node["light"] = [*np.asarray(light.color).tolist(), light.intensity]

        prims, truncated = _inspect_prims(
            app, _resolve_prim(app, "/"), max_depth=16, max_prims=200, extend=panel_fields
        )
        selection = app.get_selection()
        selected = selection.prim.get_path() if selection.prim is not None else ""
        target = _gizmo_target(selection.prim) if selection.prim is not None else None
        with self._lock:
            if not self._enabled:
                mode = _ControlState.READ_ONLY
            elif self._controller is client:
                mode = _ControlState.OWNED
            elif self._controller is None:
                mode = _ControlState.AVAILABLE
            else:
                mode = _ControlState.BUSY
        return {
            "mode": mode,
            "paused": app.is_simulation_paused(),
            "reset": self._reset is not None,
            "hotkeys": app.get_simulation_hotkeys_enabled(),
            "selected": selected,
            "target": target.get_path() if target is not None else "",
            "frame": app.frame_index,
            "prims": prims,
            "truncated": truncated,
        }

    def close(self):
        with self._lock:
            self._closed = True
            clients = tuple(self._clients)
            for _, _, future, _ in self._queue:
                future.cancel()
            self._queue.clear()
            self._controller = None
        for client in clients:
            client.close()
        self._reset = None
