# KangEngine

**Character animation and GPU-parallel physics simulation in C++ and Python.**

Process motion data, simulate robots, and visualize results in one engine.
Scale from interactive 3D scenes to thousands of parallel environments for robot learning.

:::{container} home-links

- [Quickstart](guide/getting_started/index.md)
- [Installation](guide/getting_started/INSTALLATION.md)
- [API Reference](api/index.md)

:::

## Examples

```{raw} html
<div data-ke-example></div>
```

## Install and run

- Python 3.12
- macOS 26+ (Apple Silicon)
- Ubuntu 24.04 (x86-64, NVIDIA GPU, driver 580+)
- **Graphics:** WebGPU (default), OpenGL

If your version is missing from [PyPI](https://pypi.org/project/kangengine/#files),
[install from source](guide/getting_started/INSTALLATION.md#development-installation).

```bash
python -m pip install kangengine==0.5.0
```

Run [Hello App](guide/getting_started/HELLO_APP.md) with `python hello_app.py`.

[Platform support](guide/getting_started/SUPPORT.md) ·
[Verify installation](guide/getting_started/VERIFY_INSTALLATION.md)

## Overview

Use motion processing, physics simulation, and rendering together or independently.
See [KELab benchmarks](guide/KELAB_BENCHMARKS.md) for GPU simulation throughput.

```{raw} html
:file: ../images/architecture/overview-light.svg
```

```{raw} html
:file: ../images/architecture/overview-dark.svg
```

```{toctree}
:maxdepth: 1
:caption: Getting Started

guide/getting_started/INSTALLATION
guide/getting_started/index
examples/index
```

```{toctree}
:maxdepth: 2

guide/index
guide/tools/INDEX
guide/integrations/INDEX
```

```{toctree}
:maxdepth: 1
:caption: Reference

guide/API_OVERVIEW
api/index
guide/troubleshooting/INDEX
guide/CHANGELOG
```
