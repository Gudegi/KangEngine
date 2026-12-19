"""Verify KangEngine force dragging writes into Newton-owned body forces."""

from types import SimpleNamespace

import numpy as np

import kangengine as ke
from kangengine.adapters.newton import NewtonViewer


def main():
    import newton
    import warp as wp

    newton.use_coord_layout_targets = True
    builder = newton.ModelBuilder()
    # Identical simulation poses must still be picked in separate display worlds.
    for _ in range(2):
        builder.begin_world()
        body = builder.add_body(
            xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity())
        )
        builder.add_shape_sphere(body, radius=0.5)
        builder.end_world()
    model = builder.finalize(device="cpu")
    state = model.state()

    viewer = NewtonViewer(width=320, height=240, headless=True)
    try:
        viewer.set_model(model)
        if not viewer.app.get_external_force_drag_enabled():
            raise RuntimeError("Newton CPU viewer did not opt into force drag")
        viewer.set_world_offsets((4.0, 0.0, 0.0))
        x = float(viewer.world_offsets.numpy()[1, 0])
        viewer.set_camera(wp.vec3(x, -5.0, 1.0), pitch=0.0, yaw=90.0)
        viewer.log_state(state)

        pick = SimpleNamespace(hit=True, position=ke.Vec3(x, 0.0, 1.0))
        viewer._select_from_ray_pick(pick)
        if viewer._drag.active or viewer._selection_info["world_idx"] != 1:
            raise RuntimeError("Selection started a drag or picked the wrong world")

        viewer._begin_force_drag(pick, pick.position)
        viewer._select_from_ray_pick(pick)
        if not viewer._drag.active:
            raise RuntimeError("Newton Picking did not acquire the rigid body")

        viewer._update_force_drag(pick, ke.Vec3(x + 0.5, 0.0, 1.0))
        state.clear_forces()
        viewer.apply_forces(state)
        forces = np.asarray(state.body_f.numpy(), dtype=np.float32)
        if np.any(forces[0]) or not np.any(np.abs(forces[1]) > 1.0e-6):
            raise RuntimeError("Expected a force only on the second world's body")
        viewer.log_state(state)
        if "/model/picking_line" not in viewer._lines:
            raise RuntimeError("force dragging did not create its debug line")

        viewer._end_force_drag()
        state.clear_forces()
        viewer.apply_forces(state)
        if viewer._drag.active or np.any(state.body_f.numpy()):
            raise RuntimeError("Newton Picking did not release the rigid body")
        print("PASS: KangEngine force drag writes Newton body_f")
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
