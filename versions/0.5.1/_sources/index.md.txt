# KangEngine

**Character animation, GPU physics, and 3D rendering in C++ and Python.**

Process motion data, simulate robots, and visualize results. Start with CPU
physics or run parallel simulations on a compatible NVIDIA GPU.

:::{container} home-links

- [Installation](guide/getting_started/INSTALLATION.md)
- [Quickstart](guide/getting_started/index.md)
- [API Reference](api/index.md)

:::

## Examples

```{raw} html
<div data-ke-example></div>
```

If the gallery stays blank, see [Browser demo does not start](guide/troubleshooting/BROWSER_DEMO.md).

## Install and run

- Python 3.12
- macOS 26+ (Apple Silicon)
- Ubuntu 24.04 x86-64 wheel requires an NVIDIA GPU and driver 580+.
  Without an NVIDIA GPU, [build from source for CPU physics](guide/advanced/BUILD_FROM_SOURCE.md).
- CPU PhysX runs on both platforms. [GPU PhysX](guide/advanced/PHYSX_GPU.md) runs on Linux with NVIDIA CUDA.
- WebGPU is the default renderer. OpenGL is also available.

[Install uv](https://docs.astral.sh/uv/getting-started/installation/) and run this command
in a Python 3.12 virtual environment. If
[PyPI](https://pypi.org/project/kangengine/#files) has no wheel for your platform,
[install from source](guide/getting_started/INSTALLATION.md#development-installation).

```bash
uv pip install kangengine
```

Run [Hello App](guide/getting_started/HELLO_APP.md) with `python hello_app.py`.

[Platform support](guide/getting_started/SUPPORT.md) ·
[Verify installation](guide/getting_started/VERIFY_INSTALLATION.md) ·
[MIT License](https://github.com/Gudegi/KangEngine/blob/main/LICENSE)

## Overview

Use motion processing, physics simulation, and rendering together or independently.
Open the [Scene Editor](guide/tools/SCENE_EDITOR.md) to build scenes, preview physics, and edit motion.
For robot learning, see [KELab](guide/KELAB.md).

```{image} ../images/architecture/overview-light.svg
:class: only-light
:alt: KELab, Scene Editor, custom apps, and AI clients use the C++ and Python APIs. Assets, animation, and simulation share scene resources, viewers, and rendering.
```

```{image} ../images/architecture/overview-dark.svg
:class: only-dark
:alt: KELab, Scene Editor, custom apps, and AI clients use the C++ and Python APIs. Assets, animation, and simulation share scene resources, viewers, and rendering.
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
