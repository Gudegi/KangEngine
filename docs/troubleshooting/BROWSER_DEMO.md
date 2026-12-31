# Browser demo does not start
Open the [browser guide](../scene_rendering/BROWSER_SCENE.md) on HTTPS or
localhost. Try the standalone viewer. The HTML-only preview has no bundled
demos. From a checkout, run `make docs` and serve
`build/docs`. Check WebGPU and hardware acceleration in a desktop Chrome
session. If loading stalls, check that WebAssembly, data and recording
requests all succeed under the same version prefix. Repackage missing files
using the matching viewer build.

**Check the fix** by scrubbing the recording, then starting and resetting
the physics demo. Without WebGPU try the [local CPU simulation](../getting_started/FIRST_SIMULATION.md).

[All symptoms](INDEX.md)
