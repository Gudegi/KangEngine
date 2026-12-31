# KangEngine

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/branding/logo-dark.svg">
  <img src="docs/images/branding/logo.svg" alt="KangEngine logo" width="400">
</picture>

**Character animation and GPU-parallel physics simulation in C++ and Python.**<br>
Built for robot learning, motion workflows, and interactive visualization.

[![Official Documentation](https://img.shields.io/badge/Docs-Official%20Documentation-blue)](https://gudegi.github.io/KangEngine/)
[![PyPI](https://img.shields.io/pypi/v/kangengine)](https://pypi.org/project/kangengine/)
![Python](https://img.shields.io/badge/Python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

![Parallel robotics simulation in KELab](docs/images/KELAB/demo2.png)

| Task | Framework | Environments | Environment Step FPS | Step + Inference FPS | Step + Inference + Train FPS |
| --- | --- | ---: | ---: | ---: | ---: |
| Cartpole | KELab (KangEngine) | 4096 | 1,153,317 | 914,046 | 527,070 |
| Cartpole | IsaacLab v2.3.2 (local) | 4096 | 978,112 | 794,296 | 491,239 |
| G1 Rough | KELab (KangEngine) | 4096 | 104,009 | 95,889 | 84,954 |
| G1 Rough | IsaacLab v2.3.2 (local) | 4096 | 85,039 | 85,122 | 76,552 |

GPU-parallel simulation and training performance benchmarks.<br>
Headless, RTX 4090 + i7-13700K; FPS counts environment control steps.
Single runs with differing software stacks and simulation implementations.
[Benchmark details](https://gudegi.github.io/KangEngine/guide/KELAB_BENCHMARKS.html).

## Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture/overview-readme-dark.svg">
  <img src="docs/images/architecture/overview-readme-light.svg" alt="KELab, motion tools, custom apps, and AI clients via MCP use KangEngine. Assets, animation, and simulation share scene resources, viewers, integrations, and rendering.">
</picture>

## Features

- **GPU-parallel simulation:** PhysX rigid bodies and articulated robots across
  thousands of environments on Linux/NVIDIA.
- **Robot learning:** Train policies with [KELab](https://gudegi.github.io/KangEngine/guide/KELAB.html),
  a reinforcement-learning framework built on KangEngine with RL-Games and RSL-RL
  support, or use KangEngine as a simulation backend for
  [MimicKit](https://gudegi.github.io/KangEngine/guide/MIMICKIT.html).
- **Character motion:** BVH/FBX motion visualization, SMPL/AMASS workflows,
  skeletal animation, and retargeting.
- **Visualization:** Interactive WebGPU and OpenGL rendering for KangEngine and
  [Newton](https://gudegi.github.io/KangEngine/guide/NEWTON.html) simulation workflows.

## Quick Start

- Python 3.12
- macOS 26+ (Apple Silicon)
- Ubuntu 24.04 (x86-64, NVIDIA GPU, driver 580+)
- **Graphics defaults:** WebGPU (Metal) on macOS, OpenGL 4.1 on Linux

If your version is missing from [PyPI](https://pypi.org/project/kangengine/#files),
[install from source](docs/getting_started/INSTALLATION.md#development-installation).

```bash
python -m pip install kangengine==0.5.0
```

Save as `hello_app.py` and run `python hello_app.py` to see an orange cube.

```python
import kangengine as ke


class HelloApp(ke.App):
    def setup(self):
        self.standard_materials = self.create_standard_materials()
        self.scene.add_ground(path="/ground", scale=10.0)
        box: ke.RenderablePrimView = self.scene.add_mesh(
            path="/box",
            mesh_data=ke.geometry.create_cube_data(scale=1.0),
            material=self.standard_materials.common,
            color=ke.Vec4(0.8, 0.3, 0.02, 1.0),
        )
        box.set_local_translation(translation=ke.Vec3(0.0, 0.5, 0.0))
        self.set_camera_view(position=[3.0, 2.5, 4.0], target=[0.0, 0.5, 0.0])


app = HelloApp()
app.initialize(width=1280, height=720, hide_ui=False, up_axis=ke.UpAxis.Y)
app.start()
```

See [Hello App](https://gudegi.github.io/KangEngine/guide/getting_started/HELLO_APP.html) for lifecycle callbacks.

## Examples

| Workflow | Start here |
| --- | --- |
| Create a scene and manipulate objects | [Hello App](https://gudegi.github.io/KangEngine/guide/getting_started/HELLO_APP.html) / [First Scene](https://gudegi.github.io/KangEngine/guide/getting_started/FIRST_SCENE.html) |
| Drop a ball with physics | [First Simulation](https://gudegi.github.io/KangEngine/guide/getting_started/FIRST_SIMULATION.html) |
| Load and simulate articulated robots | [Articulation](https://gudegi.github.io/KangEngine/guide/simulation/ARTICULATION.html) |
| Load and play character motion | [Load Motion](https://gudegi.github.io/KangEngine/guide/animation/LOAD_MOTION.html) |
| Train RL policies with KELab | [KELab](https://gudegi.github.io/KangEngine/guide/KELAB.html) / [Benchmarks](https://gudegi.github.io/KangEngine/guide/KELAB_BENCHMARKS.html) |
| Train RL policies with Mimickit  | [MimicKit](https://gudegi.github.io/KangEngine/guide/MIMICKIT.html) |
| Visualize Newton simulations | [Newton integration](https://gudegi.github.io/KangEngine/guide/NEWTON.html) |

Complete scripts are in [python/examples](python/examples). Clone the repository
to run those files; they are separate from the installed Python package.

## License

KangEngine is licensed under the [MIT License](LICENSE).
Bundled third-party components retain their own licenses.

## Acknowledgments

Built with [NVIDIA PhysX](https://github.com/NVIDIA-Omniverse/PhysX) and
[OpenUSD](https://github.com/PixarAnimationStudios/OpenUSD), with inspiration from
[MimicKit](https://github.com/xbpeng/MimicKit),
[Isaac Lab](https://github.com/isaac-sim/IsaacLab),
[Newton](https://github.com/newton-physics/newton),
[SAPIEN](https://github.com/haosulab/SAPIEN),
[GenoViewPython](https://github.com/orangeduck/GenoViewPython), and
[AI4AnimationPy](https://github.com/facebookresearch/ai4animationpy).
