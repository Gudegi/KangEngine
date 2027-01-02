# Platform and feature support

## Python wheel 0.5.1

[Install KangEngine](INSTALLATION.md) with CPython 3.12. The Linux wheel
requires an NVIDIA GPU even for CPU physics. Without one, use a
[CPU source build](../advanced/BUILD_FROM_SOURCE.md).

| Feature | macOS 26+ on Apple Silicon | Ubuntu 24.04 x86-64 |
| --- | --- | --- |
| Runtime | arm64 | glibc 2.39+, NVIDIA driver 580+ for CUDA 13 |
| CPU PhysX | Supported | Supported |
| GPU PhysX | Unavailable | Supported on NVIDIA |
| WebGPU (default) | Supported with Metal | Supported with Vulkan |
| OpenGL 4.1 | Supported | Supported |
| [OVRTX](../OVRTX.md) | Unavailable | Supported on RTX with separate setup |
| OpenUSD | Included | Included |
| Scene Editor | Included | Included |

There are no wheels for Windows or other architectures. Source builds on
those platforms are unverified.

## Source build

Follow [Build from Source](../advanced/BUILD_FROM_SOURCE.md) for the Python 3.12
extension. Choose the CPU build for CPU-only simulation. The CUDA Toolkit
is needed when compiling CUDA code.

| Feature | macOS on Apple Silicon | Ubuntu 24.04 x86-64 |
| --- | --- | --- |
| CPU PhysX | Supported | Supported |
| GPU PhysX | Unavailable | Supported with the NVIDIA CUDA build |
| WebGPU (default) | Supported with Metal | Supported with Vulkan |
| OpenGL 4.1 | Supported | Supported |
| OVRTX | Unavailable | Supported on RTX with separate setup |
| OpenUSD | Optional | Optional |
| Scene Editor | Supported | Supported |

Enable OpenUSD in source builds to open or export USD files in the editor.

**Unverified** means no test result is available for that combination.
**Unavailable** means the feature is not provided on that platform.

## GPU features

- **PhysX** supports CPU and CUDA simulation on Linux with the NVIDIA GPU
  build. Create objects before initializing the GPU system and follow
  the [buffer lifetime and synchronization rules](../advanced/PHYSX_GPU.md).
- **OVRTX** supports scene rendering and simulation visualization on Linux
  with an NVIDIA RTX GPU and the [OVRTX packages](../OVRTX.md).
  For batched camera images, use native WebGPU or OpenGL.

## Display requirements

- **CPU physics** runs without a window.
- **OpenGL 4.1** requires a desktop, even for a hidden window.
- **Native WebGPU** supports headless rendering on compatible adapters.
- **[Browser demos](../scene_rendering/BROWSER_SCENE.md)** require a WebGPU browser on HTTPS or localhost.
- **[OVRTX](../OVRTX.md)** requires a separate setup.

[Verify installation](VERIFY_INSTALLATION.md) · [Changelog](../CHANGELOG.md)
