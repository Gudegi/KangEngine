# KangEngine — Character animation and GPU-parallel physics simulation

KangEngine is a C++17/Python engine for character animation, GPU-parallel physics
simulation, and interactive visualization, with NVIDIA PhysX integration.

```bash
pip install kangengine
```

- **Graphics defaults:** WebGPU (Metal) on macOS, OpenGL 4.1 on Linux

Start with [Installation](guide/getting_started/INSTALLATION.md) for supported
platforms, then run [Hello App](guide/getting_started/HELLO_APP.md).
Explore [KELab benchmarks](guide/KELAB_BENCHMARKS.md) for GPU simulation
throughput and measurement details.

| Character Animation | Simulation | Rendering |
|:---:|:---:|:---:|
| ![Character animation](../images/Character_animation.png) | ![Parallel simulation](../images/KELAB/demo2.png) | ![KangEngine rendering](../images/Rendering.webp) |

## Overview

Use motion processing, physics simulation, and rendering independently, or
combine them in an application. KELab builds robot-learning tasks on KangEngine.

```{raw} html
:file: ../images/architecture/overview-light.svg
```

```{raw} html
:file: ../images/architecture/overview-dark.svg
```

```{toctree}
:maxdepth: 2
:caption: Documentation

guide/index
guide/integrations/INDEX
guide/tools/INDEX
```

```{toctree}
:maxdepth: 2
:caption: API Reference

api/index
```

```{toctree}
:maxdepth: 2
:caption: Examples

examples/index
```
