# Installation

## Requirements

- Python 3.12
- macOS 26+ (Apple Silicon)
- Ubuntu 24.04 (x86-64, NVIDIA GPU, driver 580+)
- **Graphics defaults:** WebGPU (Metal) on macOS, OpenGL 4.1 on Linux

[Platform support](SUPPORT.md)

## Install from PyPI

If your version is missing from [PyPI](https://pypi.org/project/kangengine/#files),
[install from source](#development-installation).

<details>
<summary>Create a virtual environment (optional)</summary>

```bash
python3.12 -m venv venv
source venv/bin/activate
```

</details>

```bash
python -m pip install kangengine==0.5.0
```

The wheel includes OpenUSD and the sample assets. On Linux, pip also
installs the CUDA runtime and PhysX GPU dependencies.

## Verify installation

```bash
python -c "import kangengine as ke; print(ke.__file__); print('USD:', ke.scene.has_usd_support())"
```

Expect `USD: True`. [Run Hello App](HELLO_APP.md) or [troubleshoot installation](VERIFY_INSTALLATION.md).

## Install the editor

The 0.5.0 wheel includes the [Scene Editor](../tools/SCENE_EDITOR.md).
Run `python -m kangengine_editor` in a desktop session.
From a source checkout, run `python python/tools/kangengine_editor` instead.

## Development installation

Use the [build guide](../advanced/BUILD_FROM_SOURCE.md) in a separate
environment. Run `python/examples/` and `python/tools/` from
the same checkout. KELab training requires the KELab repository.
