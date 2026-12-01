"""Browse the renderer comparison scene through a Native WebGPU viser preview."""

import argparse
from dataclasses import dataclass
import math
import threading
import time

import numpy as np
import viser
import viser.transforms as vt

import kangengine as ke
from view_scene_renderer import SceneRendererApp


MAX_WIDTH = 1920
MAX_HEIGHT = 1080
# None leaves the preview uncapped.
PREVIEW_FPS = 60
JPEG_QUALITY = 85
CAMERA_VIEWS = {
    "Overview": ((18, 16, 24), (0, 1, 0)),
    "PBR spheres": ((5, 7, 10), (0, 0.5, -0.7)),
    "Skinning": ((-6, 4.5, 3), (-7, 1.5, -5)),
    "Deformation": ((-7, 4, 8), (-8, 1, 0)),
    "CPU instances": ((-7, 5, 13), (-8, 0.5, 5)),
    "Color / Phong / PBR": ((9, 4, 3), (8, 1, -5)),
    "Mask / normals": ((9, 4, 8), (8, 1, 0)),
}


class RemoteSceneApp(SceneRendererApp):
    """Reuse the comparison scene and motion updates without its ImGui panel."""

    def setup(self):
        super().setup()
        self.remote_camera = self.scene.define_prim(
            "/remote_camera", ke.scene.PrimType.CAMERA
        )
        self.remote_camera.add_camera_component()
        self.set_active_scene_camera(prim=self.remote_camera)

    def pre_render(self):
        if self.samples_dirty:
            self.update_motion_samples()


@dataclass(frozen=True)
class CameraState:
    """Snapshot browser camera input for the App thread; fov is in radians."""

    client_id: int
    position: tuple
    wxyz: tuple
    fov: float
    near: float
    far: float
    width: int
    height: int


class RemotePreview:
    """One active viewer, with one pending CPU image and one encoding worker."""

    def __init__(self, server, app):
        self.app = app
        self.renderer = app.get_renderer()
        self.condition = threading.Condition()
        self.client = None
        self.camera = None
        self.applied_camera = None
        self.pending = None
        self.stopped = False
        self.error = None
        # Associate pending captures with their viewer across reconnects.
        self.requests = {}
        self.format = server.gui.add_dropdown(
            "Image format", options=("jpeg", "png"), initial_value="jpeg"
        )
        self.animate = server.gui.add_checkbox("Animate", initial_value=True)
        server.gui.add_markdown(
            "Renderer comparison gallery: PBR materials, texture maps, "
            "skinning, deformation, and CPU instances. "
            "Choose a view, or orbit, pan, and zoom. "
            "One browser controls the preview at a time."
        )
        server.on_client_connect(self.connect)
        server.on_client_disconnect(self.disconnect)
        self.worker = threading.Thread(target=self.send_images, name="preview-encoder")
        self.worker.start()

    async def connect(self, client):
        with self.condition:
            if self.client is not None:
                client.gui.add_markdown("Preview is in use. Reload after the other viewer leaves.")
                return
            self.client = client
        client.camera.on_update(self.update_camera)
        await self.update_camera(client.camera)
        view = client.gui.add_dropdown(
            "View", options=tuple(CAMERA_VIEWS), initial_value="Overview"
        )

        @view.on_update
        async def focus(event):
            position, target = CAMERA_VIEWS[event.target.value]
            with client.atomic():
                client.camera.position = position
                client.camera.look_at = target

    async def update_camera(self, camera):
        # Viser callbacks never touch App or GPU resources.
        width, height = camera.image_width, camera.image_height
        if width <= 0 or height <= 0:
            return
        scale = min(1.0, MAX_WIDTH / width, MAX_HEIGHT / height)
        state = CameraState(
            camera.client.client_id, tuple(camera.position), tuple(camera.wxyz),
            camera.fov, camera.near, camera.far,
            max(1, round(width * scale)), max(1, round(height * scale)),
        )
        with self.condition:
            if self.client is not None and state.client_id == self.client.client_id:
                self.camera = state

    async def disconnect(self, client):
        with self.condition:
            if self.client is not None and client.client_id == self.client.client_id:
                self.client = None
                self.camera = None
                self.pending = None

    def send_images(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.pending is not None)
                    if self.stopped:
                        return
                    client, image, image_format = self.pending
                    self.pending = None
                    if client is not self.client:
                        continue
                # Encoding and network queueing use only independently owned CPU data.
                client.scene.set_background_image(
                    image, format=image_format, jpeg_quality=JPEG_QUALITY
                )
                client.flush()
                # Do not retain the last client/image while waiting for more work.
                del client, image
        except Exception as error:
            with self.condition:
                self.error = error

    def step(self, angle):
        with self.condition:
            state = self.camera
            error = self.error
        if error is not None:
            raise error

        # Drain old GPU results even after disconnect, releasing every slot.
        latest = None
        while (capture := self.renderer.poll_image()) is not None:
            request_id, image = capture
            client_id = self.requests.pop(request_id)
            if state is not None and client_id == state.client_id:
                if image.shape[:2] == (state.height, state.width):
                    latest = image
        if latest is not None:
            with self.condition:
                if self.client is not None and state.client_id == self.client.client_id:
                    # Replace unsent frames so a slow encoder does not build a backlog.
                    self.pending = (self.client, latest, self.format.value)
                    self.condition.notify()
        if state is None:
            # Avoid spinning while no viewer has supplied a camera.
            time.sleep(0.05)
            return

        # Avoid marking scene state dirty when the browser camera is unchanged.
        if state != self.applied_camera:
            self.app.resize_headless(width=state.width, height=state.height)
            camera_prim = self.app.remote_camera
            camera_prim.set_local_translation(ke.Vec3(*state.position))
            # Viser camera: +Z forward, -Y up. Engine camera: -Z forward, +Y up.
            rotation = vt.SO3(np.array(state.wxyz)) @ vt.SO3.from_x_radians(math.pi)
            camera_prim.set_local_quat_wxyz(ke.Quat(rotation.wxyz))
            camera_prim.get_camera_component().set_perspective(
                vertical_fov_degrees=math.degrees(state.fov),
                near_plane=state.near, far_plane=state.far,
            )
            self.applied_camera = state
        if self.animate.value:
            self.app.angle = angle
            self.app.samples_dirty = True
        self.app.draw_frame()
        request_id = self.renderer.request_image()
        if request_id is not None:
            self.requests[request_id] = state.client_id

    def close(self):
        with self.condition:
            self.stopped = True
            self.pending = None
            self.condition.notify()
        self.worker.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    app = RemoteSceneApp()
    server = None
    preview = None
    try:
        app.initialize(width=MAX_WIDTH, height=MAX_HEIGHT, hide_ui=True, headless=True,
                       graphics_backend_type=ke.render.BackendType.WEBGPU)
        app.setup()
        server = viser.ViserServer(host=args.host, port=args.port)
        server.scene.set_up_direction("+y")
        position, target = CAMERA_VIEWS["Overview"]
        server.initial_camera.position = position
        server.initial_camera.look_at = target
        server.initial_camera.fov = math.radians(45)
        server.gui.configure_theme(show_share_button=False)
        preview = RemotePreview(server, app)
        started = time.monotonic()
        while not app.should_close():
            frame_start = time.monotonic()
            preview.step((frame_start - started) * 0.4)
            if PREVIEW_FPS is not None:
                time.sleep(max(0, 1 / PREVIEW_FPS - (time.monotonic() - frame_start)))
    except KeyboardInterrupt:
        pass
    finally:
        if preview is not None:
            preview.close()
        if server is not None:
            server.stop()
        app.close()


if __name__ == "__main__":
    main()
