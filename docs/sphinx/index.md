# KangEngine

**Character animation and GPU-parallel physics simulation in C++ and Python.**

Process motion data, simulate robots, and visualize results in one engine.
Scale from interactive 3D scenes to thousands of parallel environments for robot learning.

:::{container} home-links

- [Getting Started](guide/getting_started/index.md)
- [Installation](guide/getting_started/INSTALLATION.md)
- [API Reference](api/index.md)

:::

## Examples

```{raw} html
<div data-ke-example></div>
```

```bash
pip install kangengine
```

- **Graphics defaults:** WebGPU (Metal) on macOS, OpenGL 4.1 on Linux

Start with [Installation](guide/getting_started/INSTALLATION.md) for supported
platforms, then run [Hello App](guide/getting_started/HELLO_APP.md).
Explore [KELab benchmarks](guide/KELAB_BENCHMARKS.md) for GPU simulation
throughput and measurement details.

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
