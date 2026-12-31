# Getting Started

Check [platform support](SUPPORT.md) before installing.

1. [Installation](INSTALLATION.md)
2. [Verify Installation](VERIFY_INSTALLATION.md)
3. [Hello App](HELLO_APP.md)
4. [First Scene](FIRST_SCENE.md)
5. [First Simulation](FIRST_SIMULATION.md)

## Practice with known results

Use the source checkout for the batch and robot exercises.

| Exercise | Setup | What to check |
| --- | --- | --- |
| [1. Verify the package](VERIFY_INSTALLATION.md) | Clean wheel environment | Version, import path and USD flag agree |
| [2. Render a cube](HELLO_APP.md) | Desktop with WebGPU or OpenGL | Orange cube touching the floor |
| [3. Move a parent](FIRST_SCENE.md) | Same desktop | Child X moves by 1 m in the saved frame, local X stays zero |
| [4. Reset the ball](FIRST_SIMULATION.md) | CPU PhysX and desktop | Center Z goes from 1.8 m to 0.12 m and back |
| [5. Read a batch](../simulation/MULTI_ENV.md) | CPU PhysX | All 16 rows match. [Reset](../simulation/STATE_AND_RESET.md) changes one row |
| [6. Drive a robot](../simulation/DOF_CONTROL.md) | Repository URDF | Cart approaches a 0.25 m target |
| [7. Reuse a motion mapping](../animation/LOAD_MOTION.md) | NumPy, optional Pyroki | Both files reopen with 12 frames |
| [8. Reopen a walk](../tools/editor/TIMELINE.md) | Desktop editor | Pose key remains at frame 29 |
| [9. Play both demos](../scene_rendering/BROWSER_SCENE.md) | WebGPU browser | Recording advances and the separate simulation resets |
| [10. Read a CUDA view](../advanced/PHYSX_GPU.md) | Linux, NVIDIA, CUDA PhysX | Joint row updates on the simulation device |

If a result differs, [find a fix by symptom](../troubleshooting/INDEX.md).
