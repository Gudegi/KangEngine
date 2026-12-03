"""Batched torch quaternion helpers."""

import torch


def quat_wxyz_to_xyzw(quat: torch.Tensor) -> torch.Tensor:
    """Reorder [..., 4] quaternions, preserving device, dtype, and gradients."""
    return torch.cat((quat[..., 1:], quat[..., :1]), dim=-1)


def quat_xyzw_to_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """Reorder [..., 4] quaternions, preserving device, dtype, and gradients."""
    return torch.cat((quat[..., 3:4], quat[..., :3]), dim=-1)


def _require_last_dim(value: torch.Tensor, width: int, name: str) -> None:
    if value.ndim == 0 or value.shape[-1] != width:
        raise ValueError(f"{name} must have shape [..., {width}]")


def quat_wxyz_normalize(quat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize wxyz quaternions, falling back to identity for near-zero inputs."""
    _require_last_dim(quat, 4, "quat")
    norm = torch.linalg.vector_norm(quat, dim=-1, keepdim=True)
    normalized = quat / norm.clamp_min(eps)
    identity = torch.zeros_like(quat)
    identity[..., 0].fill_(1.0)
    return torch.where(norm >= eps, normalized, identity)


def quat_wxyz_slerp(
    first: torch.Tensor,
    second: torch.Tensor,
    blend: torch.Tensor,
) -> torch.Tensor:
    """Slerp broadcast-compatible wxyz quaternion batches."""
    _require_last_dim(first, 4, "first")
    _require_last_dim(second, 4, "second")
    first, second = torch.broadcast_tensors(first, second)
    blend = torch.as_tensor(blend, dtype=first.dtype, device=first.device)
    blend = torch.broadcast_to(blend, first.shape[:-1]).unsqueeze(-1)
    dot = torch.sum(first * second, dim=-1, keepdim=True)
    second = torch.where(dot < 0.0, -second, second)
    dot = dot.abs().clamp(0.0, 1.0)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    denominator = sin_theta.clamp_min(1e-8)
    first_weight = torch.sin((1.0 - blend) * theta) / denominator
    second_weight = torch.sin(blend * theta) / denominator
    close = sin_theta < 1e-6
    first_weight = torch.where(close, 1.0 - blend, first_weight)
    second_weight = torch.where(close, blend, second_weight)
    return quat_wxyz_normalize(first_weight * first + second_weight * second)


def quat_wxyz_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply broadcast-compatible wxyz quaternion batches."""
    _require_last_dim(a, 4, "a")
    _require_last_dim(b, 4, "b")
    a, b = torch.broadcast_tensors(a, b)
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def quat_wxyz_conjugate(quat: torch.Tensor) -> torch.Tensor:
    """Return the conjugate of wxyz quaternion batches."""
    _require_last_dim(quat, 4, "quat")
    return torch.cat((quat[..., :1], -quat[..., 1:]), dim=-1)


def quat_wxyz_to_rotation_vector(quat: torch.Tensor) -> torch.Tensor:
    """Convert normalized WXYZ quaternion batches to exponential-map vectors."""

    quat = quat_wxyz_normalize(quat)
    quat = torch.where(quat[..., :1] < 0.0, -quat, quat)
    sin_half = torch.linalg.vector_norm(quat[..., 1:], dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half, quat[..., :1])
    scale = torch.where(sin_half > 1e-8, angle / sin_half, torch.full_like(angle, 2.0))
    return quat[..., 1:] * scale


def quat_wxyz_rotate(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by normalized wxyz quaternions using a cross-product formula."""
    _require_last_dim(quat, 4, "quat")
    _require_last_dim(vector, 3, "vector")
    xyz, vector = torch.broadcast_tensors(quat[..., 1:], vector)
    w = torch.broadcast_to(quat[..., :1], xyz.shape[:-1] + (1,))
    t = 2.0 * torch.cross(xyz, vector, dim=-1)
    return vector + w * t + torch.cross(xyz, t, dim=-1)


def quat_wxyz_rotate_inverse(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by the inverse of normalized wxyz quaternions."""
    return quat_wxyz_rotate(quat_wxyz_conjugate(quat), vector)


def quat_wxyz_from_angle_axis(angle: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Build normalized wxyz quaternions from broadcast-compatible angles and axes."""
    _require_last_dim(axis, 3, "axis")
    norm = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
    normalized_axis = axis / norm.clamp_min(1e-8)
    fallback_axis = torch.zeros_like(axis)
    fallback_axis[..., 0] = 1.0
    normalized_axis = torch.where(norm >= 1e-8, normalized_axis, fallback_axis)
    half_angle = angle.unsqueeze(-1) * 0.5
    xyz = normalized_axis * torch.sin(half_angle)
    w = torch.ones_like(xyz[..., :1]) * torch.cos(half_angle)
    return quat_wxyz_normalize(torch.cat((w, xyz), dim=-1))


def quat_wxyz_heading_xy(quat: torch.Tensor) -> torch.Tensor:
    """Angle of local +X projected onto XY, measured from world +X."""
    reference = torch.zeros_like(quat[..., 1:])
    reference[..., 0] = 1.0
    direction = quat_wxyz_rotate(quat, reference)
    return torch.atan2(direction[..., 1], direction[..., 0])


def quat_wxyz_heading_yz(quat: torch.Tensor) -> torch.Tensor:
    """Angle of local +Y projected onto YZ, measured from world +Y."""
    reference = torch.zeros_like(quat[..., 1:])
    reference[..., 1] = 1.0
    direction = quat_wxyz_rotate(quat, reference)
    return torch.atan2(direction[..., 2], direction[..., 1])


def quat_wxyz_heading_xz(quat: torch.Tensor) -> torch.Tensor:
    """Angle of local +X projected onto XZ, measured from world +X."""
    reference = torch.zeros_like(quat[..., 1:])
    reference[..., 0] = 1.0
    direction = quat_wxyz_rotate(quat, reference)
    return torch.atan2(direction[..., 2], direction[..., 0])


def _heading_quat_wxyz(quat: torch.Tensor, plane: str, inverse: bool) -> torch.Tensor:
    if plane == "xy":
        angle = quat_wxyz_heading_xy(quat)
        axis_index = 2
    elif plane == "yz":
        angle = quat_wxyz_heading_yz(quat)
        axis_index = 0
    elif plane == "xz":
        angle = quat_wxyz_heading_xz(quat)
        axis_index = 1
    else:
        raise ValueError("plane must be 'xy', 'yz', or 'xz'")
    axis = torch.zeros_like(quat[..., 1:])
    axis[..., axis_index] = 1.0
    return quat_wxyz_from_angle_axis(-angle if inverse else angle, axis)


def quat_wxyz_heading_quat(quat: torch.Tensor, plane: str = "xy") -> torch.Tensor:
    """Encode one projected heading as a WXYZ axis-angle quaternion."""
    return _heading_quat_wxyz(quat, plane, False)


def quat_wxyz_heading_quat_inverse(
    quat: torch.Tensor, plane: str = "xy"
) -> torch.Tensor:
    """Return the inverse projected-heading quaternion for a plane."""
    return _heading_quat_wxyz(quat, plane, True)


def quat_wxyz_to_tangent_normal(quat: torch.Tensor) -> torch.Tensor:
    """Encode rotation by its rotated local +X and +Z basis vectors."""
    tangent = torch.zeros_like(quat[..., 1:])
    tangent[..., 0] = 1.0
    normal = torch.zeros_like(tangent)
    normal[..., 2] = 1.0
    return torch.cat(
        (quat_wxyz_rotate(quat, tangent), quat_wxyz_rotate(quat, normal)),
        dim=-1,
    )


def quat_wxyz_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Convert normalized WXYZ quaternion batches to 3x3 matrices."""
    quat = quat_wxyz_normalize(quat)
    w, x, y, z = quat.unbind(dim=-1)
    two = 2.0
    values = (
        1.0 - two * (y * y + z * z),
        two * (x * y - z * w),
        two * (x * z + y * w),
        two * (x * y + z * w),
        1.0 - two * (x * x + z * z),
        two * (y * z - x * w),
        two * (x * z - y * w),
        two * (y * z + x * w),
        1.0 - two * (x * x + y * y),
    )
    return torch.stack(values, dim=-1).reshape(quat.shape[:-1] + (3, 3))


def matrix_to_quat_wxyz(matrix: torch.Tensor) -> torch.Tensor:
    """Convert proper rotation matrices ``[..., 3, 3]`` to WXYZ quaternions."""
    if matrix.shape[-2:] != (3, 3):
        raise ValueError("matrix must have shape [..., 3, 3]")
    m00, m01, m02 = matrix[..., 0, :].unbind(dim=-1)
    m10, m11, m12 = matrix[..., 1, :].unbind(dim=-1)
    m20, m21, m22 = matrix[..., 2, :].unbind(dim=-1)
    trace = m00 + m11 + m22

    # Each row is proportional to one branch of the normalized quaternion.
    candidates = torch.stack(
        (
            torch.stack((1 + trace, m21 - m12, m02 - m20, m10 - m01), dim=-1),
            torch.stack((m21 - m12, 1 + m00 - m11 - m22, m01 + m10, m02 + m20), dim=-1),
            torch.stack((m02 - m20, m01 + m10, 1 - m00 + m11 - m22, m12 + m21), dim=-1),
            torch.stack((m10 - m01, m02 + m20, m12 + m21, 1 - m00 - m11 + m22), dim=-1),
        ),
        dim=-2,
    )
    largest = matrix.diagonal(dim1=-2, dim2=-1).argmax(dim=-1) + 1
    branch = torch.where(trace > 0, 0, largest)
    index = branch[..., None, None].expand(*branch.shape, 1, 4)
    quaternion = candidates.gather(-2, index).squeeze(-2)
    return quat_wxyz_normalize(quaternion)


# KangEngine/PhysX-facing XYZW helpers. Keep the convention in every public
# name because this module also contains WXYZ utilities used by import paths.
def quat_xyzw_normalize(quat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize XYZW quaternion batches, using identity for zero inputs."""
    _require_last_dim(quat, 4, "quat")
    norm = torch.linalg.vector_norm(quat, dim=-1, keepdim=True)
    normalized = quat / norm.clamp_min(eps)
    identity = torch.zeros_like(quat)
    identity[..., 3] = 1.0
    return torch.where(norm >= eps, normalized, identity)


def quat_xyzw_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply broadcast-compatible XYZW quaternion batches."""
    _require_last_dim(a, 4, "a")
    _require_last_dim(b, 4, "b")
    a, b = torch.broadcast_tensors(a, b)
    ax, ay, az, aw = a.unbind(dim=-1)
    bx, by, bz, bw = b.unbind(dim=-1)
    return torch.stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        dim=-1,
    )


def quat_xyzw_conjugate(quat: torch.Tensor) -> torch.Tensor:
    """Return the conjugate of XYZW quaternion batches."""
    _require_last_dim(quat, 4, "quat")
    return torch.cat((-quat[..., :3], quat[..., 3:]), dim=-1)


def quat_xyzw_rotate(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by normalized XYZW quaternion batches."""
    _require_last_dim(quat, 4, "quat")
    _require_last_dim(vector, 3, "vector")
    xyz, vector = torch.broadcast_tensors(quat[..., :3], vector)
    w = torch.broadcast_to(quat[..., 3:], xyz.shape[:-1] + (1,))
    t = 2.0 * torch.cross(xyz, vector, dim=-1)
    return vector + w * t + torch.cross(xyz, t, dim=-1)


def quat_xyzw_rotate_inverse(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by the inverse of normalized XYZW quaternions."""
    return quat_xyzw_rotate(quat_xyzw_conjugate(quat), vector)


def quat_xyzw_from_angle_axis(angle: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Build normalized XYZW quaternions from angles and axes."""
    _require_last_dim(axis, 3, "axis")
    norm = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
    normalized_axis = axis / norm.clamp_min(1e-8)
    fallback_axis = torch.zeros_like(axis)
    fallback_axis[..., 0] = 1.0
    normalized_axis = torch.where(norm >= 1e-8, normalized_axis, fallback_axis)
    half_angle = angle.unsqueeze(-1) * 0.5
    xyz = normalized_axis * torch.sin(half_angle)
    w = torch.cos(half_angle)
    return quat_xyzw_normalize(torch.cat((xyz, w), dim=-1))


def quat_xyzw_from_rotation_vector(rotation: torch.Tensor) -> torch.Tensor:
    """Convert exponential-map rotation vectors to XYZW quaternions."""
    _require_last_dim(rotation, 3, "rotation")
    angle = torch.linalg.vector_norm(rotation, dim=-1, keepdim=True)
    half_angle = 0.5 * angle
    scale = torch.where(
        angle > 1.0e-5,
        torch.sin(half_angle) / angle,
        0.5 - angle.square() / 48.0,
    )
    return torch.cat((rotation * scale, torch.cos(half_angle)), dim=-1)


def quat_xyzw_heading_xy(quat: torch.Tensor) -> torch.Tensor:
    """Angle of local +X projected onto XY, measured from world +X."""
    reference = torch.zeros_like(quat[..., :3])
    reference[..., 0] = 1.0
    direction = quat_xyzw_rotate(quat, reference)
    return torch.atan2(direction[..., 1], direction[..., 0])


def quat_xyzw_heading_yz(quat: torch.Tensor) -> torch.Tensor:
    """Angle of local +Y projected onto YZ, measured from world +Y."""
    reference = torch.zeros_like(quat[..., :3])
    reference[..., 1] = 1.0
    direction = quat_xyzw_rotate(quat, reference)
    return torch.atan2(direction[..., 2], direction[..., 1])


def quat_xyzw_heading_xz(quat: torch.Tensor) -> torch.Tensor:
    """Angle of local +X projected onto XZ, measured from world +X."""
    reference = torch.zeros_like(quat[..., :3])
    reference[..., 0] = 1.0
    direction = quat_xyzw_rotate(quat, reference)
    return torch.atan2(direction[..., 2], direction[..., 0])


def _heading_quat_xyzw(quat: torch.Tensor, plane: str, inverse: bool) -> torch.Tensor:
    if plane == "xy":
        angle = quat_xyzw_heading_xy(quat)
        axis_index = 2
    elif plane == "yz":
        angle = quat_xyzw_heading_yz(quat)
        axis_index = 0
    elif plane == "xz":
        angle = quat_xyzw_heading_xz(quat)
        axis_index = 1
    else:
        raise ValueError("plane must be 'xy', 'yz', or 'xz'")
    axis = torch.zeros_like(quat[..., :3])
    axis[..., axis_index] = 1.0
    return quat_xyzw_from_angle_axis(-angle if inverse else angle, axis)


def quat_xyzw_heading_quat(quat: torch.Tensor, plane: str = "xy") -> torch.Tensor:
    """Encode one projected heading as an XYZW axis-angle quaternion."""
    return _heading_quat_xyzw(quat, plane, False)


def quat_xyzw_heading_quat_inverse(
    quat: torch.Tensor, plane: str = "xy"
) -> torch.Tensor:
    """Return the inverse projected-heading quaternion for a plane."""
    return _heading_quat_xyzw(quat, plane, True)


def quat_xyzw_to_tangent_normal(quat: torch.Tensor) -> torch.Tensor:
    """Encode rotation by its rotated local +X and +Z basis vectors."""
    tangent = torch.zeros_like(quat[..., :3])
    tangent[..., 0] = 1.0
    normal = torch.zeros_like(tangent)
    normal[..., 2] = 1.0
    return torch.cat(
        (quat_xyzw_rotate(quat, tangent), quat_xyzw_rotate(quat, normal)),
        dim=-1,
    )


def quat_xyzw_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Convert normalized XYZW quaternion batches to 3x3 matrices."""
    quat = quat_xyzw_normalize(quat)
    x, y, z, w = quat.unbind(dim=-1)
    two = 2.0
    values = (
        1.0 - two * (y * y + z * z),
        two * (x * y - z * w),
        two * (x * z + y * w),
        two * (x * y + z * w),
        1.0 - two * (x * x + z * z),
        two * (y * z - x * w),
        two * (x * z - y * w),
        two * (y * z + x * w),
        1.0 - two * (x * x + y * y),
    )
    return torch.stack(values, dim=-1).reshape(quat.shape[:-1] + (3, 3))


def _quat_components_to_rotation_6d(w, x, y, z, axes):
    # Select the six components before stacking; no 3x3 matrix is allocated.
    if axes == "xy":
        values = (
            1 - 2 * (y * y + z * z), 2 * (x * y + w * z),
            2 * (x * z - w * y), 2 * (x * y - w * z),
            1 - 2 * (x * x + z * z), 2 * (y * z + w * x),
        )
    elif axes == "xz":
        values = (
            1 - 2 * (y * y + z * z), 2 * (x * y + w * z),
            2 * (x * z - w * y), 2 * (x * z + w * y),
            2 * (y * z - w * x), 1 - 2 * (x * x + y * y),
        )
    elif axes == "yz":
        values = (
            2 * (x * y - w * z), 1 - 2 * (x * x + z * z),
            2 * (y * z + w * x), 2 * (x * z + w * y),
            2 * (y * z - w * x), 1 - 2 * (x * x + y * y),
        )
    else:
        raise ValueError("axes must be 'xy', 'xz', or 'yz'")
    return torch.stack(values, dim=-1)


def quat_wxyz_to_rotation_6d(
    quat: torch.Tensor, *, axes: str = "xy"
) -> torch.Tensor:
    """Encode WXYZ quaternions directly as two rotation-matrix columns.

    Args:
        quat: Quaternions shaped [..., 4]. Normalized internally; norms below
            1e-8 use identity, matching quat_wxyz_to_matrix().
        axes: "xy", "xz", or "yz". Output stores the first axis's three
            components followed by the second's; "xz" is tangent + normal.

    Returns:
        Tensor shaped [..., 6], preserving device, dtype, and gradients.
    """
    w, x, y, z = quat_wxyz_normalize(quat).unbind(dim=-1)
    return _quat_components_to_rotation_6d(w, x, y, z, axes)


def quat_xyzw_to_rotation_6d(
    quat: torch.Tensor, *, axes: str = "xy"
) -> torch.Tensor:
    """Encode XYZW quaternions directly as two rotation-matrix columns.

    Args:
        quat: Quaternions shaped [..., 4]. Normalized internally; norms below
            1e-8 use identity, matching quat_xyzw_to_matrix().
        axes: "xy", "xz", or "yz". Output stores the first axis's three
            components followed by the second's; "xz" is tangent + normal.

    Returns:
        Tensor shaped [..., 6], preserving device, dtype, and gradients.
    """
    x, y, z, w = quat_xyzw_normalize(quat).unbind(dim=-1)
    return _quat_components_to_rotation_6d(w, x, y, z, axes)


def matrix_to_rotation_6d(
    matrix: torch.Tensor, *, axes: str = "xy"
) -> torch.Tensor:
    """Concatenate two columns of [..., 3, 3] rotation matrices into [..., 6].

    ``axes`` selects "xy", "xz", or "yz", in that order. The default retains
    the original X-then-Y column layout. Pass the same axes when decoding.
    """
    if matrix.ndim < 2 or matrix.shape[-2:] != (3, 3):
        raise ValueError("matrix must have shape [..., 3, 3]")
    if axes == "xy":
        first, second = matrix[..., :, 0], matrix[..., :, 1]
    elif axes == "xz":
        first, second = matrix[..., :, 0], matrix[..., :, 2]
    elif axes == "yz":
        first, second = matrix[..., :, 1], matrix[..., :, 2]
    else:
        raise ValueError("axes must be 'xy', 'xz', or 'yz'")
    return torch.cat((first, second), dim=-1)


def rotation_6d_to_matrix(
    rotation: torch.Tensor, *, axes: str = "xy"
) -> torch.Tensor:
    """Decode [..., 6] into [..., 3, 3] matrices with columns ordered X, Y, Z.

    ``axes`` selects "xy", "xz", or "yz", matching the encoder. The two
    vectors are Gram-Schmidt orthogonalized before reconstructing the missing
    axis. Inputs must contain two nonzero, linearly independent vectors.
    """
    _require_last_dim(rotation, 6, "rotation")
    a1, a2 = rotation[..., :3], rotation[..., 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(
        a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1, dim=-1
    )
    b3 = torch.cross(b1, b2, dim=-1)
    if axes == "xy":
        columns = (b1, b2, b3)
    elif axes == "xz":
        columns = (b1, -b3, b2)
    elif axes == "yz":
        columns = (b3, b1, b2)
    else:
        raise ValueError("axes must be 'xy', 'xz', or 'yz'")
    return torch.stack(columns, dim=-1)
