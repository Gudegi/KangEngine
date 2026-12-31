# Troubleshooting

Check [0.5.0 platform support](../getting_started/SUPPORT.md) for your installation.

- [No matching distribution](NO_MATCHING_DISTRIBUTION.md)
- [Linux import fails](NO_MATCHING_DISTRIBUTION.md#linux-import-fails)
- [Blank viewport](BLANK_VIEWPORT.md)
- [No window opens](BLANK_VIEWPORT.md#no-window-opens)
- [No WebGPU adapter](BLANK_VIEWPORT.md#no-webgpu-adapter)
- [FBX scale](FBX_SCALE.md)
- [Axis or rotation is wrong](FBX_SCALE.md#axis-or-rotation-is-wrong)
- [Export BVH](FBX_SCALE.md#export-bvh)
- [Reset position](RESET_POSITION.md)
- [GPU gains have the wrong shape](RESET_POSITION.md#gpu-gains-have-the-wrong-shape)
- [Gizmo is disabled](EDITOR_RECOVERY.md)
- [Linked USD source moved](EDITOR_RECOVERY.md#linked-usd-source-moved)
- [Browser demo does not start](BROWSER_DEMO.md)

## Frequently asked questions

**Wheel or source?** Use the 0.5.0 wheel for Python and the editor.
Use the [source workflow](../advanced/BUILD_FROM_SOURCE.md) for unreleased
versions, custom C++ builds and repository scripts.

**Which state should I read?** Use the direct rigid pose for an immediate
check. Use refreshed batch state for repeated tensor reads. Keep a clone
when comparing frames.

## Known issues by version

The 0.3.0 wheel predates the development editor. In the wheel, assigning
a preset namespace to `self.materials` replaces the App's resource list.
The next material creation can fail. Use `self.standard_materials` as
in [Hello App](../getting_started/HELLO_APP.md).
