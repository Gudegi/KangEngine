"""Shared CUDA stream ownership for optional Torch/Warp interoperability."""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

if TYPE_CHECKING:
    import torch
    import warp

_streams = WeakValueDictionary()
_stream_lock = Lock()


def stream_from_torch(stream: torch.cuda.Stream) -> warp.Stream:
    """Reuse one live Warp wrapper per device and native CUDA stream.

    Retain the returned wrapper while using it. It retains the Torch stream;
    the weak cache does not keep unused streams alive. All cooperating callers
    must use this helper: Warp does not reference-count external registrations,
    so destroying a separately created wrapper unregisters the surviving one.
    Torch and Warp are optional until this function is called.
    """
    key = (stream.device.index, stream.cuda_stream)
    with _stream_lock:
        result = _streams.get(key)
        if result is None:
            import warp as wp

            wp.init()
            result = wp.stream_from_torch(stream)
            _streams[key] = result
        return result
