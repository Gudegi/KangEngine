"""Frame the integrated editor's navigation camera and preview scene lighting."""

import math

import numpy as np

import kangengine as ke
from kangengine import imgui

from ..animation.preview_stage import stage_vector, studio_key, studio_points


_LIGHTING = ("Auto", "Scene", "Environment", "Studio")


def _environment(up_axis):
    key = ke.scene.DirectionalLight()
    # Light the front and side of the subject from above the navigation camera.
    key.direction = ke.Vec3(*stage_vector(up_axis, -0.50, -1.0, -0.78))
    key.color = ke.Vec3(1.0, 0.97, 0.94)
    key.ambient = ke.Vec3(0.19, 0.20, 0.22)
    key.intensity = 2.5
    return key


class ViewportStage:
    """Keep preview preferences across documents without retaining scene handles."""

    def __init__(self, *, studio=False):
        self.mode = "Studio" if studio else "Auto"

    def install(self, app):
        """Run once after the native scene and any saved view have been installed."""
        meters_per_unit, saved = app._scene_viewport_info()
        self.units_per_meter = 1.0 / meters_per_unit
        bounds = app._scene_bounds()
        if bounds is None:
            self.center = np.zeros(3)
            self.size = 2.0 * self.units_per_meter
            radius = self.size
        else:
            radius = self._measure(bounds)

        if not saved:
            self._fit(app, radius)
        self.set_lighting(app, self.mode)

    def _measure(self, bounds):
        lower, upper = (np.asarray(point, dtype=float) for point in bounds)
        span = upper - lower
        self.center = (lower + upper) * 0.5
        self.size = max(float(span.max()), 0.01 * self.units_per_meter)
        return max(float(np.linalg.norm(span)) * 0.5, self.size * 0.5)

    def frame(self, app, *, selection=False):
        if app.has_active_scene_camera():
            return
        bounds = app._selection_bounds() if selection else app._scene_bounds()
        if bounds is None:
            return
        if selection and np.array_equal(*bounds):
            camera = app.get_camera()
            offset = np.asarray(camera.get_camera_pos()) - np.asarray(camera.get_target_pos())
            center = np.asarray(bounds[0])
            app.set_camera_view(position=center + offset, target=center)
            return
        radius = self._measure(bounds)
        self._fit(app, radius, keep_direction=selection)
        if self.mode == "Studio":
            self.set_lighting(app, self.mode)

    def _fit(self, app, radius, *, keep_direction=False):
        # Fit a bounding sphere against the narrower viewport dimension.
        camera = app.get_camera()
        fov = camera.get_fov()
        aspect = app.get_render_width() / max(1, app.get_render_height())
        half_angle = math.atan(math.tan(math.radians(fov) * 0.5) * min(1.0, aspect))
        distance = 1.05 * radius / math.sin(half_angle)
        offset = (
            -np.asarray(camera.get_camera_look_dir()) if keep_direction
            else np.asarray(stage_vector(app.up_axis, 0.45, 0.35, 1.0))
        )
        position = self.center + offset * (distance / np.linalg.norm(offset))

        # Reset an orthographic camera copy before framing in perspective.
        app._set_viewport_pose(ke.Vec3(*position), ke.Vec3(*self.center))
        camera.set_fov(fov)
        camera.set_near_plane(min(0.02 * self.units_per_meter, radius * 0.01))
        camera.set_far_plane(distance + max(4 * radius, 100 * self.units_per_meter))

    def set_lighting(self, app, mode):
        """Replace the render-only light set. Auto rechecks authored lights each frame."""
        key = None
        points = []
        if mode in ("Auto", "Environment"):
            key = _environment(app.up_axis)
        elif mode == "Studio":
            key = studio_key(app.up_axis)
            points = studio_points(self.center, self.size, app.up_axis)
        app._set_viewport_lighting(mode == "Auto", key, points)
        self.mode = mode

    def draw(self, app):
        mode = _LIGHTING[
            imgui._combo("Lighting", _LIGHTING.index(self.mode), _LIGHTING)
        ]
        if mode != self.mode:
            self.set_lighting(app, mode)

        if not app.has_active_scene_camera():
            if imgui._menu_item("Frame Scene", True):
                self.frame(app)
            if imgui._menu_item("Focus on Selected", app._can_frame_selection(), "F"):
                self.frame(app, selection=True)
            paths = app._viewport_cameras()
            if paths:
                idx = imgui._combo("Camera", 0, ["Copy view from...", *paths])
                if idx:
                    app._view_scene_camera(paths[idx - 1])
        imgui.separator()
