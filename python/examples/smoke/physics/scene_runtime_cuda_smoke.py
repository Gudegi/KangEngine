"""Check Newton CUDA stepping and reset after a scene round trip."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import kangengine as ke
from scene_physics_system_smoke import reject
from scene_runtime_smoke import roundtrip


def check_cuda(app):
    root = app.scene.get_root_prim()
    box = app.scene.get_prim_at_path("/Group/Box")
    runtime = ke.physics.create_scene_runtime(root, backend="newton", device="cuda:0")
    try:
        model = runtime.model
        assert model.device.is_cuda
        reject(runtime.sync_after_simulation, "implicit readback")
        reject(lambda: runtime.get_state(box), "implicit readback")

        # Read back only at checkpoints, outside the stepping loop.
        fields = ("body_q", "body_qd", "joint_q", "joint_qd")
        initial = {name: getattr(runtime.state, name).numpy() for name in fields}
        box_idx = model.body_label.index("/Group/Box")
        np.testing.assert_allclose(initial["body_q"][box_idx, :3], (0, 0, 2))

        joint_ids = [i for i, name in enumerate(model.joint_label) if name.endswith("/0")]
        q_ids = model.joint_q_start.numpy()[joint_ids]
        qd_ids = model.joint_qd_start.numpy()[joint_ids]
        np.testing.assert_allclose(initial["joint_q"][q_ids], (-0.25, 0.1))
        np.testing.assert_allclose(initial["joint_qd"][qd_ids], (-0.5, 0.7))

        # End on an odd step so reset must handle swapped buffers.
        first = runtime.state
        for _ in range(48):
            runtime.step()
        assert 1.7 < runtime.state.body_q.numpy()[box_idx, 2] < 1.9
        for _ in range(433):
            runtime.step()
        assert runtime.next_state is first
        assert 0.09 < runtime.state.body_q.numpy()[box_idx, 2] < 0.4
        hinge, slide = runtime.state.joint_q.numpy()[q_ids]
        assert -np.pi / 2 - 0.02 <= hinge <= np.pi / 4 + 0.02
        assert -0.22 <= slide <= 0.32
        assert box.get_world_translation().z == 2

        runtime.reset()
        for state in (runtime.state, runtime.next_state):
            for name, values in initial.items():
                np.testing.assert_allclose(
                    getattr(state, name).numpy(), values, atol=1e-5, err_msg=name
                )
    finally:
        runtime.release()


def main():
    with TemporaryDirectory() as tmp:
        app = ke.App()
        try:
            app.initialize(
                width=256, height=192, headless=True, hide_ui=True, up_axis=ke.UpAxis.Z
            )
            roundtrip(app, Path(tmp))
            check_cuda(app)
        finally:
            app.close()
    print("PASS: Newton CUDA scene state, contact, joint limits and reset")


if __name__ == "__main__":
    main()
