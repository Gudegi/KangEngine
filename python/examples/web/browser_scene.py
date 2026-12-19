"""Move shared PBR cubes in a local window or the browser scene viewer."""

import math
import time

import kangengine as ke
from kangengine.utils._example_args import app_options, render_example_parser


class BrowserSceneApp(ke.App):
    def setup(self):
        mesh: ke.scene.MeshData = ke.geometry.create_cube_data(scale=1)
        material: ke.material.PBRMaterial = self.create_pbr_material(
            base_color=[1, 1, 1, 1]
        )
        self.cubes = []
        for i, preset in enumerate((ke.ColorType.DARK_GREEN, ke.ColorType.PASTEL_PINK)):
            color = ke.ColorLibrary.get(preset)
            cube: ke.RenderablePrimView = self.scene.add_mesh(
                path=f"/cube{i}",
                mesh_data=mesh,
                material=material,
                color=ke.Vec4(color.r, color.g, color.b, color.a),
            )
            self.cubes.append(cube)
        self.started = time.monotonic()
        self.set_camera_view(position=[3.5, 2.5, 5], target=[0, 0, 0])

    def pre_render(self):
        elapsed = time.monotonic() - self.started
        for i, cube in enumerate(self.cubes):
            cube.set_local_translation(
                ke.Vec3((i - 0.5) * 1.4, math.sin(elapsed + i) * 0.3, 0)
            )


def main():
    parser = render_example_parser(description=__doc__)
    args = parser.parse_args()
    app = BrowserSceneApp()
    try:
        app.initialize(**app_options(args))
        app.start()
    finally:
        app.close()


if __name__ == "__main__":
    main()
