# Platform and feature support

- [0.5.0 installation](INSTALLATION.md) for the Python API and editor
- [Source build](../advanced/BUILD_FROM_SOURCE.md) for unreleased versions and repository examples

| Installation | Python | PhysX CPU / GPU | OpenUSD | OpenGL / WebGPU / OVRTX | Editor | Display |
|---|---|---|---|---|---|---|
| macOS 26+ arm64, wheel 0.5.0 | CPython 3.12 | Supported / unavailable | Included | Supported / supported with Metal / unavailable | Included | Desktop for OpenGL, optional for WebGPU |
| Ubuntu 24.04 x86-64, wheel 0.5.0 | CPython 3.12 | Supported / experimental NVIDIA | Included | Supported / unverified / unverified | Included | Desktop for OpenGL |
| macOS arm64, development source | 3.12 | Supported / unavailable | Optional | Supported / supported with Metal / unavailable | Source with USD for scene files | Desktop for OpenGL, optional for WebGPU |
| Ubuntu 24.04 x86-64, development source | 3.12 | Supported / experimental NVIDIA | Optional | Supported / supported with Vulkan / optional NVIDIA | Unverified here | Desktop for OpenGL, optional for WebGPU |
| Windows or other architectures | No matching wheel | Unverified | Unverified | Unverified | Unverified | Unverified |

“Unverified” means no test result is available for that combination.

The Linux wheel requires glibc 2.39+, an NVIDIA GPU and driver 580+ for CUDA 13.
The CUDA Toolkit is only needed to compile CUDA code.

## Display requirements

- **CPU physics** runs without a window.
- **OpenGL 4.1** requires a desktop, even for a hidden window.
- **Native WebGPU** supports headless rendering on compatible adapters.
- **[Browser demos](../scene_rendering/BROWSER_SCENE.md)** require a WebGPU browser on HTTPS or localhost.
- **[OVRTX](../OVRTX.md)** requires a separate setup.

[Verify installation](VERIFY_INSTALLATION.md) · [Changelog](../CHANGELOG.md)
