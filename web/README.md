# Browser scene viewer

View a KangEngine scene in a WebGPU browser. The viewer runs without a native
KangEngine build.

## Try it

On macOS or Linux, install Make, CMake 3.24 or newer, Ninja, Git, Python 3,
curl, unzip and tar. Run this command from the repository root.

```bash
make run2_web
```

The first build downloads the web toolchain and dependencies into `build/web/`.
Open the printed URL in a WebGPU browser. You should see two cubes.

- **Drag** to orbit and **scroll** to zoom.
- **Ctrl+C** stops the server. `make run_web` restarts it without rebuilding.
- The server uses port 8000 or a free port if 8000 is taken.
  Set `WEB_PORT=9000` to request another port.

## Use it with your own scene

```bash
make build_web
```

This builds the viewer in `build/web/viewer` without starting a server.

- **Live Python scene** — The Python `App` serves the viewer itself.
- **Static hosting** — Run `make pack_web`, then serve the contents of
  `build/web/dist` over HTTPS or localhost. Set `WEB_OUTPUT_DIR` to an empty
  folder if the default destination is in use.

The [browser guide](../docs/scene_rendering/BROWSER_SCENE.md) covers model
editing, live connections, and sharing a recording.

## Try physics (optional)

The CPU PhysX build lets you apply forces to objects in the browser.

```bash
make run2_web_physx
```

Open the printed URL, hold **Shift** and drag a box with the left mouse button.
In the Editor layout, select **Apply Force** first.

- `make run_web_physx` restarts the server without rebuilding.
- The default port is 8001. Set `WEB_PHYSX_PORT` to change it.
- `make build_web_physx` builds into `build/web/physx` without starting a server.
- The first build downloads the PhysX 5.8 sources if they are unavailable
  locally. Your native build is unaffected.

## Documentation examples

| Command | Output under `build/web/` | Examples |
| --- | --- | --- |
| `make build_web` | `viewer/` | None |
| `make build_web_physx` | `physx/` | None |
| `make build_web_demos` | `demos/viewer/`, `demos/physx/`, `gallery/` | Five scene and animation examples, three PhysX examples |

Each configuration compiles `viewer_core` once. Only the `gallery_viewer` target
links [example code](examples/). To rebuild a single gallery viewer after a C++
edit, run `cmake --build build/web/viewer --target gallery_viewer` or use
`build/web/physx` for physics.

`make docs` updates both gallery viewers, exports changed Python examples,
refreshes thumbnails and packages the site in `build/docs/`.
[The loader](examples/loader.js) fetches data on demand. The viewers share
fonts, shaders and scripts in `build/docs/demos/shared/`.
Serve the whole site so both viewers can reach these files.

Run `make validate_web` to check build isolation and browser behavior.
`make docs_full` regenerates the data, compares Python and WASM views,
and tests all eight examples in the packaged site.

## Clean up

`make clean_web` removes the web builds, default static package and guide
recording. Save any recordings in the build directories first. The downloaded
toolchain, PhysX source cache and packaged documentation are kept.
