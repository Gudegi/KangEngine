import imageio.v3 as iio
import kangengine as ke
import numpy as np


class MyApp(ke.App):
    def setup(self):
        material: ke.material.PBRMaterial = self.create_pbr_material()
        self.scene.add_ground(path="/ground", scale=30.0, material=material)

        box: ke.RenderablePrimView = self.scene.add_mesh(
            path="/box",
            mesh_data=ke.geometry.create_cube_data(scale=1.0),
            material=material,
            color=ke.Vec4(0.8, 0.3, 0.02, 1.0),
        )
        box.set_local_translation(translation=ke.Vec3(0.0, 2.0, 0.0))
        box.set_local_rotation_axis_angle(
            axis=ke.Vec3(0.0, 1.0, 0.0),
            angle_radians=np.deg2rad(25.0),
        )

        box2: ke.RenderablePrimView = self.scene.add_mesh(
            path="/box/box2",
            mesh_data=ke.geometry.create_cube_data(scale=1.0),
            material=material,
        )
        box2.set_local_translation(translation=ke.Vec3(0.0, 1.5, 0.0))
        box2.set_local_scale(scale=ke.Vec3(0.5, 0.5, 0.5))

        before: ke.Vec3 = box2.get_world_translation()
        box.set_local_translation(translation=ke.Vec3(1.0, 2.0, 0.0))
        local: ke.Vec3 = box2.get_local_translation()
        after: ke.Vec3 = box2.get_world_translation()
        np.testing.assert_allclose([local.x, local.y, local.z], [0, 1.5, 0])
        np.testing.assert_allclose([before.x, before.y, before.z], [0, 3.5, 0])
        np.testing.assert_allclose([after.x, after.y, after.z], [1, 3.5, 0])
        self.set_camera_view(position=[5, 5, 7], target=[1, 2, 0])
        return box


if __name__ == "__main__":
    app = MyApp()
    app.initialize(width=960, height=640, up_axis=ke.UpAxis.Y, hide_ui=True)
    try:
        app.setup()
        app.draw_frame()
        iio.imwrite("hierarchy.png", app.read_rgb_pixels())
    finally:
        app.close()
