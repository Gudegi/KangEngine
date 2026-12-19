"""Share Newton picking and drag forces between the viewer and scene editor."""

from ._dependency import load_picking
from .conventions import camera_ray


class ForceDrag:
    def __init__(self, model, *, world_offsets=None):
        self.picking = load_picking()(model, world_offsets=world_offsets)

    @property
    def active(self) -> bool:
        return self.picking.is_picking()

    def begin(self, state, origin, point) -> bool:
        ray = camera_ray(origin, point)
        if ray is None:
            return False
        self.picking.pick(state, *ray)
        return self.active

    def update(self, origin, target) -> None:
        if not self.active:
            return
        ray = camera_ray(origin, target)
        if ray is not None:
            self.picking.update(*ray)

    def end(self) -> None:
        if self.active:
            self.picking.release()

    def apply(self, state) -> None:
        # CUDA graph capture needs the kernel even when no body is picked.
        self.picking._apply_picking_force(state)
