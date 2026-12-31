"""
Render Prim Scene — Python equivalent of test_prim_scene.cpp.
Demonstrates the material-first Prim scene graph.
"""

import numpy as np

import kangengine as ke
from kangengine.utils._example_args import app_options, render_example_parser


class MyApp(ke.App):
    def setup(self):
        self.standard_materials = self.create_standard_materials()

        self.axes_origin = np.array([0.0, 1.0, 0.0])
        self.axes_length = 1.0
        self.axes_width = 5.0
        self.debug.overlay.axes(
            "/debug/box_axes",  # is not shown in the scene graph.
            origin=self.axes_origin,
            rotation=np.eye(3),
            length=self.axes_length,
            width=self.axes_width,
        )

        # Ground plane (Y-up)
        self.scene.add_ground("/ground", scale=30.0)

        # Box
        box = self.scene.add_mesh(
            "/box",
            ke.geometry.create_cube_data(1.0),
            self.standard_materials.common,
            color=ke.Vec4(0.8, 0.3, 0.02, 1.0),
        )
        box.set_local_translation(ke.Vec3(0.0, 2.0, 0.0))
        box.set_local_rotation_axis_angle(ke.Vec3(0.0, 1.0, 0.0), np.deg2rad(25.0))

        # Box2
        box2 = self.scene.add_mesh(
            "/box/box2",
            ke.geometry.create_cube_data(1.0),
            self.standard_materials.common,
            color=ke.Vec4(0.3, 0.3, 0.02, 1.0),
        )
        box2.set_local_translation(ke.Vec3(0.0, 1.5, 0.0))
        box2.set_local_quat_wxyz(np.array([0.924, 0, 0, 0.383]))
        box2.set_local_scale(ke.Vec3(0.5, 0.5, 0.5))

        w_trans = box2.get_world_translation()
        w_ori = box2.get_world_quat()
        self.child_axes_length = 0.8
        self.debug.geometry.add_axes(
            "/debug/box2_axes",
            w_trans,
            w_ori,
            length=self.child_axes_length,
            radius=0.01,
            segments=8,
        )
        # self.scene.remove_prim("/debug/box2_axes")

        print(box2.get_local_translation())
        print(box2.get_local_quat())
        print(box2.get_local_quat().to_wxyz())
        print(box2.get_local_quat().to_xyzw())
        print(box2.get_world_translation())
        print(np.array(w_ori))
        # box2.remove()

        # Sphere
        sphere = self.scene.add_mesh(
            "/sphere",
            ke.geometry.create_sphere_data(0.5, 16, 12),
            self.standard_materials.common,
            color=ke.Vec4(0.2, 0.4, 0.9, 1.0),
        )
        sphere.set_local_translation(ke.Vec3(2.5, 0.5, 0.0))

        self.check_error()

    def pre_render(self):
        self.check_error()

    def render(self):
        pass

    def post_render(self):
        pass


if __name__ == "__main__":
    args = render_example_parser(description=__doc__).parse_args()
    app = MyApp()
    app.initialize(1920, 1080, False, ke.UpAxis.Y, **app_options(args))
    app.start()
