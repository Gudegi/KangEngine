# Installation

## Requirements

- Python 3.12
- macOS 26+ (Apple Silicon)
- Ubuntu 24.04 x86-64 wheel requires an NVIDIA GPU and driver 580+.
  For Linux without NVIDIA, use a [CPU source build](../advanced/BUILD_FROM_SOURCE.md).
- WebGPU (default) or OpenGL

[Platform support](SUPPORT.md)

## Install from PyPI

[Install uv](https://docs.astral.sh/uv/getting-started/installation/) and activate a Python 3.12
virtual environment. If
[PyPI](https://pypi.org/project/kangengine/#files) has no wheel for your platform,
[install from source](#development-installation).

<details>
<summary>Create a virtual environment (optional)</summary>

```bash
uv venv --python 3.12 venv
source venv/bin/activate
```

</details>

```bash
uv pip install kangengine
```

The wheel includes OpenUSD and the sample assets. On Linux, uv also
installs the CUDA runtime and PhysX GPU dependencies.

## Verify installation

```bash
python -c "import kangengine as ke; print(ke.__file__); print('USD:', ke.scene.has_usd_support())"
```

Expect `USD: True`. [Run Hello App](HELLO_APP.md) or [troubleshoot installation](VERIFY_INSTALLATION.md).

## Install the editor

The wheel includes the [Scene Editor](../tools/SCENE_EDITOR.md).
Run `python -m kangengine_editor` in a desktop session.
From a source checkout, run `python python/tools/kangengine_editor` instead.

## Development installation

Use the [build guide](../advanced/BUILD_FROM_SOURCE.md) in a separate
environment. Run `python/examples/` and `python/tools/` from
the same checkout.
