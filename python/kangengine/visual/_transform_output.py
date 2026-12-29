"""Persistent transform storage shared by native GPU simulation visualizers."""

from .. import render as render_api
from ..utils import to_external_transform_desc


def transform_stream(handle, device_id):
    """Wrap a borrowed producer stream while the caller retains its owner."""
    import torch

    # ExternalStream(0) can allocate a different stream instead of wrapping the default.
    if not handle:
        return torch.cuda.default_stream(device_id)
    return torch.cuda.ExternalStream(handle, device=device_id)


class TransformOutput:
    """Keep per-part buffers and their owners alive across visual syncs."""

    def __init__(self, app, handles, count, device_id):
        import torch

        # PhysX writes a rectangular array. Newton groups different numbers
        # of instances per mesh in one flat array, in renderer row order.
        uniform = isinstance(count, int)
        shape = (len(handles), count) if uniform else (sum(count),)
        self.transforms = torch.empty((*shape, 4, 4), dtype=torch.float32, device=device_id)
        # WebGPU cannot import CUDA poses. Stage only the final display matrices.
        self.host = None
        if app.graphics_backend_type == render_api.BackendType.WEBGPU:
            # The same staging tensor is written inside and outside PPO inference.
            with torch.inference_mode(False):
                self.host = torch.empty_like(self.transforms, device="cpu", pin_memory=True)
        source = self.host if self.host is not None else self.transforms
        self.parts = source.unbind() if uniform else source.split(count)
        self.descriptors = [to_external_transform_desc(part)[0] for part in self.parts]
        # Keep the pybind references to each descriptor's mutable view.
        self._submissions = [(h, desc, desc.view) for h, desc in zip(handles, self.descriptors)]

    def submit(self, renderer, stream, ready, version):
        if self.host is not None:
            import torch

            # Complete the copy on the producer stream before publishing CPU views.
            with torch.cuda.stream(stream):
                self.host.copy_(self.transforms)
        event = ready.cuda_event if self.host is None and ready is not None else 0
        for handle, desc, view in self._submissions:
            view.version = version
            if self.host is None:
                if ready is None:
                    view.stream_handle = stream.cuda_stream
                else:
                    view.ready_event_handle = event
            renderer.set_renderable_external_buffer(handle, desc)
