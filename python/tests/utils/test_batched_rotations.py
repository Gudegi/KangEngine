"""Batched rotation conversion on CPU and CUDA."""

import pytest
import torch

from kangengine import utils
from kangengine.utils.batched_rotations import (
    matrix_to_quat_wxyz,
    matrix_to_rotation_6d,
    quat_wxyz_to_matrix,
    quat_wxyz_to_rotation_6d,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_rotation_6d,
    rotation_6d_to_matrix,
)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matrix_quaternion_batch_preserves_rotation_and_branch_sign(device, dtype):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    generator = torch.Generator().manual_seed(29)
    quaternions = torch.cat(
        (
            torch.eye(4, dtype=dtype),
            torch.tensor([[0.5, 0.5, 0.5, 0.5], [1e-7, -1, 0, 0]], dtype=dtype),
            torch.randn(250, 4, generator=generator, dtype=dtype),
        )
    ).to(device)
    quaternions = torch.nn.functional.normalize(quaternions, dim=-1)
    # Transposition also checks noncontiguous batches and inverse rotations.
    matrices = quat_wxyz_to_matrix(quaternions).reshape(16, 16, 3, 3).transpose(-2, -1)
    expected = quaternions.reshape(16, 16, 4).clone()
    expected[..., 1:] *= -1

    if device.startswith("cuda"):
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            actual = matrix_to_quat_wxyz(matrices)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
    else:
        actual = matrix_to_quat_wxyz(matrices)

    diagonal = matrices.diagonal(dim1=-2, dim2=-1)
    branch = torch.where(diagonal.sum(-1) > 0, 0, diagonal.argmax(-1) + 1)
    sign = expected.gather(-1, branch.unsqueeze(-1)).sign()
    expected = expected * sign
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        quat_wxyz_to_matrix(actual), matrices, atol=1e-6, rtol=1e-6
    )
    assert actual.dtype == dtype and actual.device == matrices.device
    torch.testing.assert_close(matrix_to_quat_wxyz(matrices[0, 0]), actual[0, 0])
    assert matrix_to_quat_wxyz(matrices[:0]).shape == (0, 16, 4)


def test_matrix_quaternion_batch_gradients():
    quaternions = torch.tensor(
        [
            [0.9, 0.2, 0.1, 0.0],
            [0.1, 0.9, 0.2, 0.0],
            [0.1, 0.2, 0.9, 0.0],
            [0.1, 0.2, 0.0, 0.9],
        ],
        dtype=torch.float64,
    )
    matrices = quat_wxyz_to_matrix(quaternions).requires_grad_()
    assert torch.autograd.gradcheck(matrix_to_quat_wxyz, (matrices,), fast_mode=True)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("axes,columns", [("xy", (0, 1)), ("xz", (0, 2)), ("yz", (1, 2))])
def test_rotation_6d_axes_and_quaternion_orders(device, dtype, axes, columns):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    generator = torch.Generator().manual_seed(61)
    # Scaled, negative, zero and near-zero inputs share the matrix converter's contract.
    quaternions = torch.cat((
        torch.eye(4, dtype=dtype), -torch.eye(4, dtype=dtype),
        torch.zeros(1, 4, dtype=dtype), torch.full((1, 4), 1e-10, dtype=dtype),
        torch.randn(22, 4, generator=generator, dtype=dtype) * 3,
    )).reshape(4, 8, 4).transpose(0, 1).to(device)
    matrices = quat_wxyz_to_matrix(quaternions)
    expected = torch.cat([matrices[..., :, col] for col in columns], dim=-1)
    encoded = quat_wxyz_to_rotation_6d(quaternions, axes=axes)
    torch.testing.assert_close(encoded, expected)
    torch.testing.assert_close(matrix_to_rotation_6d(matrices, axes=axes), expected)
    torch.testing.assert_close(
        quat_xyzw_to_rotation_6d(quat_wxyz_to_xyzw(quaternions), axes=axes), expected,
    )
    torch.testing.assert_close(rotation_6d_to_matrix(encoded, axes=axes), matrices)
    assert encoded.device == quaternions.device and encoded.dtype == dtype
    assert quat_wxyz_to_rotation_6d(quaternions[:0], axes=axes).shape == (0, 4, 6)
    torch.testing.assert_close(
        quat_wxyz_to_rotation_6d(quaternions[0, 0], axes=axes), expected[0, 0],
    )
    if axes == "xy":
        torch.testing.assert_close(
            matrix_to_rotation_6d(matrices),
            matrices[..., :, :2].transpose(-2, -1).reshape(8, 4, 6),
            rtol=0, atol=0,
        )


@pytest.mark.parametrize("axes", ["xy", "xz", "yz"])
def test_rotation_6d_gradients_and_orthogonalization(axes):
    q = torch.tensor([[1., .2, -.3, .4], [-.2, .8, .1, .3]], dtype=torch.float64, requires_grad=True)
    for encode in (quat_wxyz_to_rotation_6d, quat_xyzw_to_rotation_6d):
        assert torch.autograd.gradcheck(lambda value: encode(value, axes=axes), (q,), fast_mode=True)
    matrix = quat_wxyz_to_matrix(q.detach())
    encoded = matrix_to_rotation_6d(matrix, axes=axes)
    # Scaling and adding a component parallel to the first vector must not change rotation.
    skewed = torch.cat((3 * encoded[..., :3], 2 * encoded[..., 3:] + encoded[..., :3]), dim=-1)
    skewed.requires_grad_()
    decoded = rotation_6d_to_matrix(skewed, axes=axes)
    torch.testing.assert_close(decoded, matrix)
    torch.testing.assert_close(torch.linalg.det(decoded), torch.ones(2, dtype=q.dtype))
    assert torch.autograd.gradcheck(
        lambda value: rotation_6d_to_matrix(value, axes=axes), (skewed,), fast_mode=True,
    )


def test_rotation_6d_public_exports_and_invalid_axes():
    assert utils.quat_wxyz_to_rotation_6d is quat_wxyz_to_rotation_6d
    assert utils.quat_xyzw_to_rotation_6d is quat_xyzw_to_rotation_6d
    for function, value in (
        (quat_wxyz_to_rotation_6d, torch.tensor([1., 0, 0, 0])),
        (quat_xyzw_to_rotation_6d, torch.tensor([0., 0, 0, 1])),
        (matrix_to_rotation_6d, torch.eye(3)),
        (rotation_6d_to_matrix, torch.tensor([1., 0, 0, 0, 1, 0])),
    ):
        with pytest.raises(ValueError, match="axes must be"):
            function(value, axes="zx")


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("axes", ["xy", "xz", "yz"])
def test_rotation_6d_fullgraph_and_cuda_replay(device, axes):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    def convert(q):
        wxyz = quat_wxyz_to_rotation_6d(q, axes=axes)
        xyzw = quat_xyzw_to_rotation_6d(quat_wxyz_to_xyzw(q), axes=axes)
        matrix = rotation_6d_to_matrix(wxyz, axes=axes)
        return wxyz, xyzw, matrix_to_rotation_6d(matrix, axes=axes)

    q = torch.randn(32, 4, device=device)
    compiled = torch.compile(convert, fullgraph=True)
    for _ in range(3):
        actual = compiled(q)
    torch.testing.assert_close(actual, convert(q))
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = compiled(q)
        for _ in range(3):
            q.copy_(torch.randn_like(q))
            graph.replay()
            torch.testing.assert_close(captured, convert(q))
