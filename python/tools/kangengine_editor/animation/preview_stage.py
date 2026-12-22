"""Display editor data in the scene without changing the document's coordinate frame."""

import numpy as np
import torch

import kangengine as ke
from kangengine.utils.batched_rotations import matrix_to_quat_wxyz, quat_wxyz_multiply


class PreviewStage:
    def __init__(self, app, name, up_axis):
        self.app = app
        self.path = f"{app._motion_preview_root()}/{name}"
        self.root = app.scene.define_prim(self.path, ke.scene.PrimType.XFORM)
        self.basis = np.eye(4, dtype=np.float32)
        self.rotation = None
        if up_axis != app.up_axis:
            # Keep side-by-side placement on X when changing the vertical axis.
            sign = 1 if up_axis == ke.UpAxis.Y else -1
            self.basis[1:3, 1:3] = [[0, -sign], [sign, 0]]
            self.rotation = matrix_to_quat_wxyz(torch.from_numpy(self.basis[:3, :3]))
            self.root.set_local_matrix(self.basis.T.copy())

    def points(self, points):
        points = np.asarray(points, dtype=np.float32)
        if self.rotation is None:
            return points
        return points @ self.basis[:3, :3].T

    def orientation(self, wxyz):
        quat = torch.as_tensor(np.asarray(wxyz, dtype=np.float32))
        return quat_wxyz_multiply(self.rotation, quat).numpy()

    def display_state(self, state):
        # SkeletalVisual uploads world-space instances outside the scene graph.
        if self.rotation is not None:
            state.set_root_translation(self.points(state.root_translation()))
            state.set_joint_quat_wxyz(0, self.orientation(state.get_joint_quat(0)))
        return state

    def set_camera(self, position, target):
        self.app.set_camera_view(
            position=self.points(position), target=self.points(target)
        )
