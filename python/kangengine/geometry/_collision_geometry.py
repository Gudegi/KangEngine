"""Triangle data shared by terrain, collision inspection and ray queries."""

import numpy as np

from ..utils.math import quat_wxyz_to_matrix_numpy, quat_xyzw_to_wxyz


def validate_triangle_mesh(vertices, indices):
    """Reject unsafe mesh input before native cooking or BVH construction."""
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("vertices must be finite [N, 3]")
    if indices.dtype.kind not in "iu" or indices.size % 3:
        raise ValueError("indices must contain integer triangles")
    if indices.size == 0 or indices.min() < 0 or indices.max() >= len(vertices):
        raise ValueError("triangle index out of range or empty mesh")


def mesh_data(shape):
    vertices = np.asarray(shape["vertices"], dtype=np.float32)
    triangles = np.asarray(shape["triangles"]).reshape(-1, 3)
    if shape["type"] != "heightfield":
        axes = shape["mesh_scale_rotation_xyzw"]
        scale = shape["mesh_scale"]
        if tuple(axes) == (0., 0., 0., 1.):
            if tuple(scale) != (1., 1., 1.):
                vertices = vertices * np.asarray(scale, np.float32)
            return vertices, triangles
        rotation = quat_wxyz_to_matrix_numpy(quat_xyzw_to_wxyz(axes))
        # PhysX applies the scale in the rotated mesh axes.
        vertices = ((vertices @ rotation.T) * scale) @ rotation
    return vertices, triangles
