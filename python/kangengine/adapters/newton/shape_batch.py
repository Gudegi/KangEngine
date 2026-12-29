"""Submit Newton model shapes in one CUDA batch to the native renderer."""

from __future__ import annotations

import numpy as np

from ...visual._transform_output import TransformOutput, transform_stream
from ._dependency import load_shape_transform_kernel, load_warp
from .buffers import _write_transform_matrices

wp = load_warp()


@wp.kernel(enable_backward=False)
def _sync_appearance(
    colors: wp.array[wp.vec3],
    opacity: wp.array[float],
    shape_ids: wp.array[int],
    packed_colors: wp.array[wp.vec3],
    packed_opacity: wp.array[float],
    changed: wp.array[int],
):
    # Model arrays can change in place. Compare in Newton's packed slot order.
    slot = wp.tid()
    shape = shape_ids[slot]
    if colors:
        rgb = colors[shape]
        old = packed_colors[slot]
        if rgb[0] != old[0] or rgb[1] != old[1] or rgb[2] != old[2]:
            packed_colors[slot] = rgb
            wp.atomic_or(changed, 0, 1)
    if opacity:
        alpha = wp.clamp(opacity[shape], 0.0, 1.0)
        if alpha != packed_opacity[slot]:
            packed_opacity[slot] = alpha
            wp.atomic_or(changed, 0, 2)


class ShapeBatch:
    """Cache visible mesh layout, while binding current state and offsets each frame."""

    def __init__(self, viewer, visibility):
        self.visibility = visibility
        self._batches = []
        self._stream = None
        self._kernel = load_shape_transform_kernel()
        self._renderer = viewer.app.get_renderer()
        self._live_appearance = viewer.allow_cuda_readback

        layer_hidden = visibility[-1]
        handles = []
        counts = []
        offset = 0
        for shapes in viewer._shape_instances.values():
            count = len(shapes.xforms)
            rows = slice(offset, offset + count)
            offset += count
            if layer_hidden or not viewer._should_show_shape(shapes.flags, shapes.static, shapes.geo_type):
                viewer.log_instances(shapes.name, shapes.mesh, None, None, None, None, hidden=True)
                continue
            batch = viewer._instances.get(shapes.name)
            if batch is None:
                batch = viewer._register_cuda_instances(shapes.name, shapes.mesh, count)
            handles.append(batch.view._render_system._handle(batch.view.component))
            counts.append(count)
            self._batches.append((shapes, rows))

        if not self._batches:
            return

        # Newton has already baked the geometry-specific scales. Retain the
        # original model shape IDs for its body, world and layer transform kernel.
        device = viewer.device
        self._shape_ids = viewer._slot_to_shape_wp
        if len(self._batches) != len(viewer._shape_instances):
            ids = np.concatenate([viewer._slot_to_shape[rows] for _, rows in self._batches])
            self._shape_ids = wp.array(ids, dtype=wp.int32, device=device)
        total = len(self._shape_ids)
        self._world = wp.empty(total, dtype=wp.transform, device=device)
        self._scales = wp.empty(total, dtype=wp.vec3, device=device)
        self.output = TransformOutput(viewer.app, handles, counts, device.ordinal)
        self._matrices = wp.from_torch(self.output.transforms.view(total, 16), dtype=wp.float32)
        start = 0
        for (shapes, _), part in zip(self._batches, self.output.parts):
            stop = start + len(part)
            wp.copy(self._scales, shapes.scales, dest_offset=start)
            shapes.world_xforms = self._world[start:stop]
            shapes.scales = self._scales[start:stop]
            viewer._instances[shapes.name].transform_buffer = part
            start = stop

        # Appearance is setup metadata unless the viewer opts into CUDA readback.
        if self._live_appearance:
            self._colors = wp.empty_like(viewer.model_shape_color, device="cpu", pinned=True)
            self._opacity = wp.empty_like(viewer.model_shape_opacity, device="cpu", pinned=True)
            self._colors_host = self._colors.numpy()
            self._opacity_host = self._opacity.numpy()
            self._changed = wp.empty(1, dtype=wp.int32, device=device)
            self._flag = wp.empty(1, dtype=wp.int32, device="cpu", pinned=True)
            self._flag_host = self._flag.numpy()
            # Bits 0 and 1 identify RGB and opacity respectively.
            self._changed.fill_(3)
        else:
            viewer._sync_shape_colors_from_model()
            viewer._sync_shape_opacities_from_model()
            self._publish_appearance(viewer, viewer.model_shape_color.numpy(), viewer.model_shape_opacity.numpy())

    def _publish_appearance(self, viewer, colors, opacity):
        # Keep registration and visibility callbacks independent of the transform upload.
        for shapes, rows in self._batches:
            viewer.log_instances(
                shapes.name, shapes.mesh, None, None, colors[rows] if colors is not None else None,
                None, opacities=opacity[rows] if opacity is not None else None,
            )
            shapes.colors_changed = shapes.opacities_changed = False

    def update(self, viewer, state, stream):
        if not self._batches:
            return
        if self._stream is not stream:
            producer = transform_stream(stream.cuda_stream, stream.device.ordinal)
            if self._stream is not None:
                producer.wait_stream(self._producer)
            self._stream = stream
            self._producer = producer

        model = viewer.model
        if self._live_appearance:
            wp.launch(
                _sync_appearance, dim=len(viewer._slot_to_shape_wp),
                inputs=[model.shape_color, model.shape_opacity, viewer._slot_to_shape_wp],
                outputs=[viewer.model_shape_color, viewer.model_shape_opacity, self._changed],
                device=model.device,
            )
            wp.copy(self._flag, self._changed, stream=stream)

        wp.launch(
            self._kernel, dim=len(self._shape_ids),
            inputs=[model.shape_transform, model.shape_body, state.body_q, model.shape_world,
                    viewer.world_offsets, viewer.layer.xform, self._shape_ids],
            outputs=[self._world], device=model.device, record_tape=False,
        )
        _write_transform_matrices(self._world, self._scales, self._matrices)
        self.output.submit(self._renderer, self._producer, None, viewer._frame_version)

        if self._live_appearance:
            # WebGPU has already completed the flag copy with the matrix download.
            if self.output.host is None:
                wp.synchronize_stream(stream)
            changed = self._flag_host[0]
            if changed:
                if changed & 1:
                    wp.copy(self._colors, viewer.model_shape_color, stream=stream)
                if changed & 2:
                    wp.copy(self._opacity, viewer.model_shape_opacity, stream=stream)
                wp.synchronize_stream(stream)
                self._publish_appearance(
                    viewer, self._colors_host if changed & 1 else None,
                    self._opacity_host if changed & 2 else None,
                )
                self._changed.zero_()
