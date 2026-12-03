"""Debug geometry, overlay, and text in one scene."""

import math

import numpy as np

import kangengine as ke
from kangengine.utils._example_args import app_options, render_example_parser


class DebugVisualizationApp(ke.App):
    def setup(self):
        self.count = 0
        self.orbit_angle = 0.0
        materials = self.create_standard_materials()
        self.scene.add_ground("/ground", scale=20.0)

        self.box = self.scene.add_mesh(
            "/box",
            ke.geometry.create_cube_data(1.0),
            materials.common,
            color=ke.Vec4(0.8, 0.3, 0.05, 1.0),
        )
        self.box.set_local_translation(ke.Vec3(0.0, 0.5, 0.0))

        # Lightweight overlay: no SceneGraph prims are created.
        self.debug.overlay.lines(
            "/overlay/lines",
            np.array([[-3.0, 0.05, -1.0], [-3.0, 0.05, 0.0]]),
            np.array([[-1.5, 1.0, -1.0], [-1.5, 1.0, 0.0]]),
            np.array(
                [
                    [1.0, 0.25, 0.2, 1.0],
                    [0.2, 0.9, 0.35, 1.0],
                ]
            ),
            width=3.0,
        )
        self.debug.overlay.points(
            "/overlay/points",
            np.array([[-3.0, 0.1, 1.0], [-2.5, 0.5, 1.0], [-2.0, 0.9, 1.0]]),
            np.array(
                [
                    [1.0, 0.3, 0.3, 1.0],
                    [0.3, 1.0, 0.3, 1.0],
                    [0.3, 0.5, 1.0, 1.0],
                ]
            ),
            size=10.0,
        )
        self.debug.overlay.axes(
            "/overlay/axes",
            origin=np.array([-2.0, 0.05, 2.0]),
            rotation=np.eye(3),
            length=1.0,
            width=3.0,
        )
        # Mesh-based debug geometry: visible as ordinary SceneGraph objects.
        self.debug.geometry.add_lines(
            "/debug_geometry/lines",
            np.array([[1.5, 0.05, -1.0], [1.5, 0.05, 0.0]]),
            np.array([[3.0, 1.0, -1.0], [3.0, 1.0, 0.0]]),
            np.array(
                [
                    [1.0, 0.6, 0.15, 1.0],
                    [0.2, 0.75, 1.0, 1.0],
                ]
            ),
            material=materials.debug,
            radius=0.025,
        )
        self.debug.geometry.add_arrows(
            "/debug_geometry/arrows",
            np.array([[1.5, 0.05, 1.0], [1.5, 0.05, 2.0]]),
            np.array([[3.0, 1.0, 1.0], [3.0, 1.0, 2.0]]),
            np.array(
                [
                    [0.95, 0.35, 0.75, 1.0],
                    [0.45, 0.95, 0.35, 1.0],
                ]
            ),
            material=materials.debug,
            radius=0.04,
        )
        self.debug.geometry.add_axes(
            "/debug_geometry/axes",
            origin=np.array([2.0, 0.05, 3.0]),
            rotation=np.eye(3),
            material=materials.debug,
            length=1.0,
            radius=0.02,
        )
        self.debug_sphere_centers = np.array(
            [
                [0.5, 0.4, 4.5],
                [1.5, 0.6, 4.5],
                [2.9, 0.8, 4.5],
            ],
            dtype=np.float32,
        )
        self.debug_sphere_radii = np.array([0.35, 0.55, 0.75])
        self.debug_sphere_colors = np.array(
            [
                [1.0, 0.35, 0.25, 1.0],
                [0.3, 0.8, 1.0, 1.0],
                [0.5, 1.0, 0.35, 1.0],
            ]
        )
        self.debug_spheres = self.debug.geometry.add_spheres(
            "/debug_geometry/spheres",
            centers=self.debug_sphere_centers,
            radii=self.debug_sphere_radii,
            colors=self.debug_sphere_colors,
            material=materials.debug,
        )

        self.debug.world_text.set(
            "/labels/overlay",
            "Debug overlay",
            ke.Vec3(-2.3, 1.5, 0.0),
            pixel_size=24.0,
            depth_test=False,
        )
        self.debug.world_text.set(
            "/labels/geometry",
            "Scene debug geometry",
            ke.Vec3(2.3, 1.5, 0.0),
            pixel_size=24.0,
        )
        self.debug.world_text.set(
            "/labels/box",
            "Moving box",
            ke.Vec3(0.0, 1.7, 0.0),
            pixel_size=24.0,
        )
        self.debug.screen_text.set(
            "/screen/title",
            "Debug Visualization {}".format(self.count),
            ke.Vec2(30.0, 30.0),
            pixel_size=28.0,
        )
        self.debug.screen_text.set(
            "/screen/anchor",
            "TopCenter",
            ke.Vec2(30.0, 30.0),
            alignment=ke.render.TextAlignment.CENTER,
            anchor=ke.render.ScreenAnchor.TOP_CENTER,
            color=ke.Vec4(0.3, 0.9, 1.0, 1.0),
            pixel_size=25.0,
        )
        self.debug.screen_text.set(
            "/screen/anchor2",
            "CenterLeft",
            ke.Vec2(0.0, 0.0),
            anchor=ke.render.ScreenAnchor.CENTER_LEFT,
            color=ke.Vec4(0.3, 0.9, 1.0, 1.0),
            pixel_size=25.0,
        )

        # self.set_camera_view([7.0, -9.0, 6.0], [0.0, 0.0, 0.8])

    def pre_render(self):
        self.orbit_angle = (
            self.orbit_angle + math.radians(120.0) * self.get_delta_time()
        ) % (2.0 * math.pi)
        self.box.set_local_translation(
            ke.Vec3(
                math.cos(self.orbit_angle),
                0.5,
                math.sin(self.orbit_angle),
            )
        )

        box_pos = self.box.get_world_translation()
        box_quat = self.box.get_world_quat()
        # Reusing this path updates the arrow; overlay keeps its buried shaft visible.
        yellow = ke.ColorLibrary.get(ke.ColorType.YELLOW)
        self.debug.overlay.arrows(
            path="/overlay/box_direction",
            starts=np.array([[box_pos.x, box_pos.y, box_pos.z]]),
            ends=np.array([[box_pos.x, box_pos.y + 0.9, box_pos.z]]),
            colors=np.array([[yellow.r, yellow.g, yellow.b, yellow.a]]),
            width=3.0,
            overlay=True,
        )

        self.debug.world_text.set_position(
            "/labels/box",
            box_pos + box_quat * ke.Vec3(0.0, 1.2, 0.0),
        )

        sphere_centers = self.debug_sphere_centers.copy()
        sphere_centers[:, 1] += 0.1 * np.sin(
            self.orbit_angle + np.arange(len(sphere_centers))
        )
        self.debug_spheres.update_spheres(
            sphere_centers,
            self.debug_sphere_radii,
            self.debug_sphere_colors,
        )

        self.debug.screen_text.set_text(
            "/screen/title",
            "Debug Visualization {}".format(self.count),
        )
        self.count += 1


if __name__ == "__main__":
    args = render_example_parser(description=__doc__).parse_args()
    app = DebugVisualizationApp()
    app.initialize(1920, 1080, False, ke.UpAxis.Y, **app_options(args))
    app.start()
