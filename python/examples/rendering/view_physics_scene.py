"""Preview a ball drop or open a .kscene or USD file in the physics editor."""

from pathlib import Path

import kangengine as ke
from kangengine.utils._example_args import app_options, render_example_parser


class PhysicsSceneViewer(ke.App):
    def __init__(self, path: Path | None = None):
        super().__init__()
        self.path = path

    def setup(self):
        self.set_ui_layout_mode(mode=ke.UILayoutMode.EDITOR)
        if self.path is not None:
            self.load_scene(path=self.path)
            return

        # Author the starting poses. Play creates the temporary physics world.
        self.set_camera_view(position=[3, -6, 3], target=[0, 0, 1.1])
        floor_size = (8, 8, 0.2)
        floor = self.scene.add_mesh(
            path="/Floor",
            mesh_data=ke.geometry.create_box_data(*floor_size),
            material=self.create_pbr_material(),
        ).prim
        floor.set_local_translation(ke.Vec3(0, 0, -floor_size[2] / 2))
        floor.set_rigid_body(box_body(*floor_size), dynamic=False)

        side = 0.5
        cube = ke.geometry.create_cube_data(scale=side)
        block = box_body(side, side, side)
        colors = (ke.ColorType.ROYAL_BLUE, ke.ColorType.PASTEL_BLUE, ke.ColorType.SEA_GREEN)
        for i, color in enumerate(colors):
            prim = self.scene.add_mesh(
                path=f"/Block_{i}",
                mesh_data=cube,
                material=self.create_pbr_material(base_color=rgba(color)),
            ).prim
            prim.set_local_translation(ke.Vec3(0, 0, (i + 0.5) * side))
            prim.set_rigid_body(block, dynamic=True)

        # Drop the ball just past the top edge so it hits the stack off center.
        radius = 0.3
        ball = self.scene.add_mesh(
            path="/Ball",
            mesh_data=ke.geometry.create_sphere_data(radius, 32, 16),
            material=self.create_pbr_material(base_color=rgba(ke.ColorType.ORANGE)),
        ).prim
        ball.set_local_translation(ke.Vec3(0.4, 0, 2.6))
        sphere = ke.asset.CollisionGeomDesc(
            type=ke.asset.CollisionGeomDescType.SPHERE,
            size=(radius, 0, 0),
            position=(0, 0, 0),
            quat_xyzw=(0, 0, 0, 1),
        )
        ball.set_rigid_body(ke.asset.RigidDesc(collision_geoms=[sphere]), dynamic=True)
        self.select_prim(ball)


def rgba(preset):
    color = ke.ColorLibrary.get(preset)
    return color.r, color.g, color.b, color.a


def box_body(x: float, y: float, z: float) -> ke.asset.RigidDesc:
    # Mesh dimensions are full lengths, box colliders use half-extents.
    box = ke.asset.CollisionGeomDesc(
        type=ke.asset.CollisionGeomDescType.BOX,
        size=(x / 2, y / 2, z / 2),
        position=(0, 0, 0),
        quat_xyzw=(0, 0, 0, 1),
    )
    return ke.asset.RigidDesc(collision_geoms=[box])


def main():
    parser = render_example_parser(description=__doc__)
    parser.add_argument(
        "path", type=Path, nargs="?", help="Scene to open instead of the demo."
    )
    args = parser.parse_args()
    if args.renderer != "native" or args.viewer == "scene":
        parser.error("Physics preview requires the Native renderer and local or web UI")

    app = PhysicsSceneViewer(args.path)
    app.initialize(width=1280, height=800, up_axis=ke.UpAxis.Z, **app_options(args))
    app.start()


if __name__ == "__main__":
    main()
