"""CPU and CUDA buffer conversion helpers for the Newton adapter."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch

from ._dependency import load_warp

wp = load_warp()


@wp.func
def _write_glm_matrix(
    transform: wp.transform,
    scale: wp.vec3,
    matrices: wp.array2d(dtype=float),
    idx: int,
):
    position = wp.transform_get_translation(transform)
    rotation = wp.normalize(wp.transform_get_rotation(transform))
    x = rotation[0]
    y = rotation[1]
    z = rotation[2]
    w = rotation[3]
    sx = scale[0]
    sy = scale[1]
    sz = scale[2]

    matrices[idx, 0] = (1.0 - 2.0 * (y * y + z * z)) * sx
    matrices[idx, 1] = (2.0 * (x * y + z * w)) * sx
    matrices[idx, 2] = (2.0 * (x * z - y * w)) * sx
    matrices[idx, 3] = 0.0
    matrices[idx, 4] = (2.0 * (x * y - z * w)) * sy
    matrices[idx, 5] = (1.0 - 2.0 * (x * x + z * z)) * sy
    matrices[idx, 6] = (2.0 * (y * z + x * w)) * sy
    matrices[idx, 7] = 0.0
    matrices[idx, 8] = (2.0 * (x * z + y * w)) * sz
    matrices[idx, 9] = (2.0 * (y * z - x * w)) * sz
    matrices[idx, 10] = (1.0 - 2.0 * (x * x + y * y)) * sz
    matrices[idx, 11] = 0.0
    matrices[idx, 12] = position[0]
    matrices[idx, 13] = position[1]
    matrices[idx, 14] = position[2]
    matrices[idx, 15] = 1.0


@wp.kernel
def _transform_to_glm_kernel(
    xforms: wp.array(dtype=wp.transform),
    scales: wp.array(dtype=wp.vec3),
    scale_count: int,
    matrices: wp.array2d(dtype=float),
):
    idx = wp.tid()
    _write_glm_matrix(xforms[idx], scales[0] if scale_count == 1 else scales[idx], matrices, idx)


def to_numpy(value, *, name: str, allow_cuda_readback: bool = False) -> np.ndarray:
    """Convert a NumPy or Warp-like array to a host NumPy array.

    CUDA readback is opt-in to prevent implicit device-to-host copies per frame.
    """

    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value

    device = getattr(value, "device", None)
    is_cuda = bool(getattr(device, "is_cuda", False)) or str(device).startswith(
        "cuda"
    )
    if is_cuda and not allow_cuda_readback:
        raise RuntimeError(
            f"{name} is stored on CUDA. Newton visualization refuses "
            "implicit readback; pass allow_cuda_readback=True for debugging "
            "or use a device-resident adapter path."
        )

    numpy_method = getattr(value, "numpy", None)
    if numpy_method is None:
        return np.asarray(value)
    return np.asarray(numpy_method())


def _color_rows(colors, count: int, *, allow_cuda_readback: bool) -> np.ndarray:
    values = np.asarray(
        to_numpy(
            colors,
            name="colors",
            allow_cuda_readback=allow_cuda_readback,
        ),
        dtype=np.float32,
    )
    if values.ndim == 1:
        if values.size in (3, 4):
            channels = values.size
        elif values.size == count * 3:
            channels = 3
        elif values.size == count * 4:
            channels = 4
        else:
            raise ValueError(
                "colors must contain RGB or RGBA entries; "
                f"received {values.size} scalar values for {count} colors"
            )
    elif values.shape[-1] in (3, 4):
        channels = values.shape[-1]
    else:
        raise ValueError(
            "colors must have a final dimension of 3 (RGB) or 4 (RGBA); "
            f"received shape {values.shape}"
        )
    values = values.reshape(-1, channels)
    if len(values) not in (1, count):
        raise ValueError(f"colors has {len(values)} entries; expected 1 or {count}")
    return values


def rgba_array(colors, count: int, *, allow_cuda_readback: bool) -> np.ndarray:
    if count == 0:
        return np.empty((0, 4), dtype=np.float32)
    if colors is None:
        return np.ones((count, 4), dtype=np.float32)
    values = _color_rows(colors, count, allow_cuda_readback=allow_cuda_readback)
    if len(values) == 1 and count > 1:
        values = np.repeat(values, count, axis=0)
    if values.shape[1] == 4:
        return values
    alpha = np.ones((count, 1), dtype=np.float32)
    return np.concatenate((values, alpha), axis=1)


def instance_rgba(
    colors, opacities, count, *, previous=None, allow_cuda_readback=False
):
    """Merge appearance updates, returning previous itself when values match.

    Inputs may be modified in place by Newton, so compare values rather than
    producer identities. Omitted channels retain their prior values.
    """
    rgb = None
    if colors is not None:
        rows = _color_rows(colors, count, allow_cuda_readback=allow_cuda_readback)
        rgb = np.broadcast_to(rows[:, :3], (count, 3))
    alpha = None
    if opacities is not None:
        alpha = np.asarray(
            to_numpy(
                opacities, name="opacities", allow_cuda_readback=allow_cuda_readback
            ),
            dtype=np.float32,
        ).reshape(-1)
        if len(alpha) not in (1, count):
            raise ValueError(f"opacities has {len(alpha)} entries; expected 1 or {count}")
        alpha = np.broadcast_to(alpha, (count,))
    if previous is not None and previous.shape == (count, 4):
        if (
            (rgb is None or np.array_equal(rgb, previous[:, :3]))
            and (alpha is None or np.array_equal(alpha, previous[:, 3]))
        ):
            return previous
    values = (
        np.ones((count, 4), dtype=np.float32)
        if previous is None
        else np.broadcast_to(previous, (count, 4)).copy()
    )
    if rgb is not None:
        values[:, :3] = rgb
    if alpha is not None:
        np.clip(alpha, 0.0, 1.0, out=values[:, 3])
    if previous is not None and np.array_equal(values, previous):
        return previous
    return values


def transform_array_to_torch_matrices(xforms, scales=None, out=None):
    """Convert Warp transforms to GLM-storage matrices without a host copy.

    ``wp.to_torch`` aliases the Warp allocation on both CPU and CUDA. When the
    input is CUDA, conversion runs on Warp's active stream and returns that
    Torch stream so the renderer descriptor can retain producer ordering.
    """

    transforms = wp.to_torch(xforms).reshape(-1, 7)
    count = int(transforms.shape[0])
    if scales is None:
        scale_values = None
    else:
        scale_values = wp.to_torch(scales).reshape(-1, 3)
        if len(scale_values) not in (1, count):
            raise ValueError(
                f"scales has {len(scale_values)} entries; expected 1 or {count}"
            )

    if (
        out is None
        or tuple(out.shape) != (count, 4, 4)
        or out.device != transforms.device
    ):
        out = torch.empty(
            (count, 4, 4), dtype=torch.float32, device=transforms.device
        )

    is_cuda = transforms.device.type == "cuda"
    torch_stream = (
        wp.stream_to_torch(wp.get_stream(xforms.device)) if is_cuda else None
    )
    context = torch.cuda.stream(torch_stream) if is_cuda else nullcontext()
    with context:
        q = transforms[:, 3:7]
        q = q / torch.linalg.vector_norm(q, dim=1, keepdim=True).clamp_min(1.0e-12)
        x, y, z, w = q.unbind(dim=1)
        if scale_values is None:
            sx = sy = sz = torch.ones_like(x)
        else:
            if len(scale_values) == 1 and count > 1:
                scale_values = scale_values.expand(count, 3)
            sx, sy, sz = scale_values.unbind(dim=1)

        # GLM column-major storage: each first matrix index is one basis column.
        out.zero_()
        out[:, 0, 0] = (1.0 - 2.0 * (y * y + z * z)) * sx
        out[:, 0, 1] = (2.0 * (x * y + z * w)) * sx
        out[:, 0, 2] = (2.0 * (x * z - y * w)) * sx
        out[:, 1, 0] = (2.0 * (x * y - z * w)) * sy
        out[:, 1, 1] = (1.0 - 2.0 * (x * x + z * z)) * sy
        out[:, 1, 2] = (2.0 * (y * z + x * w)) * sy
        out[:, 2, 0] = (2.0 * (x * z + y * w)) * sz
        out[:, 2, 1] = (2.0 * (y * z - x * w)) * sz
        out[:, 2, 2] = (1.0 - 2.0 * (x * x + y * y)) * sz
        out[:, 3, :3] = transforms[:, :3]
        out[:, 3, 3] = 1.0

    return out, torch_stream


def _write_transform_matrices(xforms, scales, output):
    if scales is None:
        raise ValueError("fused Warp transform conversion requires scales")
    count = len(xforms)
    scale_count = len(scales)
    if scale_count not in (1, count):
        raise ValueError(
            f"scales has {scale_count} entries; expected 1 or {count}"
        )
    wp.launch(
        kernel=_transform_to_glm_kernel,
        dim=count,
        inputs=[xforms, scales, scale_count],
        outputs=[output],
        device=xforms.device,
        record_tape=False,
    )


class TransformReadback:
    """Reuse the Warp conversion and both sides of a WebGPU transform upload."""

    def __init__(self, xforms):
        shape = (len(xforms), 16)
        self.device_rows = wp.empty(shape, dtype=wp.float32, device=xforms.device)
        self.host_rows = wp.empty(shape, dtype=wp.float32, device="cpu", pinned=True)
        self.matrices = self.host_rows.numpy().reshape(-1, 4, 4)

    def update(self, xforms, scales):
        _write_transform_matrices(xforms, scales, self.device_rows)
        stream = wp.get_stream(xforms.device)
        wp.copy(self.host_rows, self.device_rows, stream=stream)
        wp.synchronize_stream(stream)
        return self.matrices


def transform_array_to_warp_matrices(xforms, scales, out=None):
    """Convert Warp transforms to a reused Torch matrix buffer in one kernel."""

    count = len(xforms)
    device = wp.to_torch(xforms).device
    if out is None or out.shape != (count, 4, 4) or out.device != device:
        out = torch.empty((count, 4, 4), dtype=torch.float32, device=device)

    output = wp.from_torch(out.reshape(count, 16), dtype=wp.float32)
    _write_transform_matrices(xforms, scales, output)
    torch_stream = (
        wp.stream_to_torch(wp.get_stream(xforms.device))
        if device.type == "cuda"
        else None
    )
    return out, torch_stream
