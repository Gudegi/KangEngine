"""Persistent transform storage shared by native GPU simulation visualizers."""

from contextlib import contextmanager

from .. import render as render_api
from ..utils import to_external_transform_desc


# Favor staging on small batches to avoid the fixed CUDA/GL mapping cost.
_DIRECT_MIN_ENVS = 512


def use_mapped_transforms(app, num_envs):
    """Choose the transport once per visual batch, independent of mesh count."""
    return (
        num_envs >= _DIRECT_MIN_ENVS
        and app.render_backend == "native"
        and app.graphics_backend_type == render_api.BackendType.OPENGL
    )


def transform_stream(handle, device_id):
    """Wrap a borrowed producer stream while the caller retains its owner."""
    import torch

    # ExternalStream(0) can allocate a different stream instead of wrapping the default.
    if not handle:
        return torch.cuda.default_stream(device_id)
    return torch.cuda.ExternalStream(handle, device=device_id)


@contextmanager
def mapped_transform_buffers(renderer, handles, count, device_id, stream_handle):
    """Borrow transform buffers with one common row count or one count per handle."""
    views = renderer.map_renderable_cuda_transform_buffers(handles, count, device_id, stream_handle)
    try:
        yield views
    finally:
        renderer.unmap_renderable_cuda_transform_buffers(handles, device_id, stream_handle)


class TransformOutput:
    """Keep per-part buffers and their owners alive across visual syncs."""

    def __init__(self, app, handles, count, device_id, *, stage_on_host=False):
        import torch

        # PhysX writes a rectangular array. Newton groups different numbers
        # of instances per mesh in one flat array, in renderer row order.
        uniform = isinstance(count, int)
        shape = (len(handles), count) if uniform else (sum(count),)
        # Viewer toggles and PPO may write the same buffers inside and outside inference mode.
        with torch.inference_mode(False):
            self.transforms = torch.empty((*shape, 4, 4), dtype=torch.float32, device=device_id)
            self.host = None
            # Small GL batches and WebGPU share one pinned copy of the final matrices.
            if stage_on_host or app.graphics_backend_type == render_api.BackendType.WEBGPU:
                self.host = torch.empty_like(self.transforms, device="cpu", pin_memory=True)
        source = self.host if self.host is not None else self.transforms
        self.parts = source.unbind() if uniform else source.split(count)
        self.descriptors = [to_external_transform_desc(part)[0] for part in self.parts]
        # Keep the pybind references to each descriptor's mutable view.
        self._submissions = [(h, desc, desc.view) for h, desc in zip(handles, self.descriptors)]

    def submit(self, set_buffer, stream, ready, version):
        """Submit to renderer handles or scene components through their bound setter."""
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
            set_buffer(handle, desc)
