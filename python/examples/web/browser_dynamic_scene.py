"""Animate CPU instances, a skinned surface, and a deformable mesh in the browser."""

import math

import numpy as np
import kangengine as ke
from kangengine.utils._example_args import app_options, render_example_parser


class DynamicSceneApp(ke.App):
    def setup(self):
        mesh: ke.scene.MeshData = ke.geometry.create_cube_data(scale=0.6)
        color = ke.ColorLibrary.get(ke.ColorType.PASTEL_GREEN)
        material: ke.material.PBRMaterial = self.create_pbr_material(
            base_color=[color.r, color.g, color.b, color.a],
        )
        self.instances: ke.RenderablePrimView = self.scene.add_mesh(
            path="/instances",
            mesh_data=mesh,
            material=material,
            transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
        )
        self.transforms = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
        self.transforms[:, 3, 0] = [-0.9, 0.9]
        self.transforms[:, 3, 1] = -0.6
        self.deformable: ke.RenderablePrimView = self.scene.add_mesh(
            path="/deformable",
            mesh_data=mesh,
            material=material,
        )
        self.deformable.set_local_translation(ke.Vec3(0.9, 0.8, 0))
        self.rest_positions = np.asarray(mesh.vertices, dtype=np.float32)
        tree: ke.animation.SkeletonTree = ke.animation.SkeletonTree(
            ["root"],
            [-1],
            [[0, 0, 0]],
            [[1, 0, 0, 0]],
        )
        count = len(self.rest_positions)
        asset: ke.visual.SkinnedSurfaceAsset = ke.visual.SkinnedSurfaceAsset(
            tree,
            self.rest_positions,
            np.asarray(mesh.normals, np.float32),
            np.asarray(mesh.indices, np.int32),
            np.zeros((count, 4), np.int32),
            np.tile([1, 0, 0, 0], (count, 1)),
            np.array([0], np.int32),
            np.eye(4, dtype=np.float32)[None],
        )
        self.skin: ke.visual.SkinnedSurface = ke.visual.SkinnedSurface.create(
            self,
            "/skin",
            asset,
            material=material,
        )
        self.skin.prims[0].set_local_translation(ke.Vec3(-0.9, 0.8, 0))
        self.joints = np.eye(4, dtype=np.float32)[None]
        self.elapsed = 0
        self.set_fixed_update_hz(60)

    def fixed_update(self, fixed_dt):
        self.elapsed += fixed_dt

    def reset_animation(self):
        self.elapsed = 0

    def pre_render(self):
        elapsed = self.elapsed
        offset = math.sin(elapsed) * 0.35
        # Instance uploads use GLM storage; joint updates use [row, column] matrices.
        self.transforms[:, 3, 1] = [-0.6 + offset, -0.6 - offset]
        self.get_scene_render_system().update_instances(
            self.instances.component, self.transforms
        )
        self.joints[0, 1, 3] = offset
        self.skin.update_joint_matrices(self.joints)
        positions = self.rest_positions.copy()
        positions[:, 0] += positions[:, 1] * math.sin(elapsed)
        self.deformable.update_geometry(positions)


def main():
    parser = render_example_parser(description=__doc__)
    args = parser.parse_args()
    app: ke.App = DynamicSceneApp()
    try:
        app.initialize(**app_options(args))
        if args.viewer == "scene":
            app.enable_scene_controls(reset=app.reset_animation)
        app.start()
    finally:
        app.close()


if __name__ == "__main__":
    main()
