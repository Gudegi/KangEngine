# Documentation checks

Run these commands from the repository root with the project's Python 3.12
environment. The Make targets select the `docs` extra.

Use `make docs` for day-to-day edits. Run `make docs_full` for a complete
gallery comparison and browser checks. Once the stable release is selected,
`make deploy_docs` assembles and tests a local candidate for manual publication.

| Command | What it checks | Requirements |
| --- | --- | --- |
| `make docs_source` | Repository example paths, selected guide sections and included Python files | No native extension |
| `make docs` | Incremental demo update, HTML checks and packaging in `build/docs/` | Configured Python build, desktop and WebGPU Chrome for fresh thumbnails |
| `make docs_html` | CPU examples, fresh Sphinx build, API and site checks | Python extension with CPU PhysX |
| `make test_docs` | Sidebar coverage and hierarchy, Quickstart links and bookmarks, fault injection on temporary copies of the guides and generated site | Run `make docs` first |
| `make docs_graphics` | CPU examples and one frame per selected viewer | Native WebGPU |
| `make docs_gpu` | GPU model and driver, Python and C++ PhysX suites, KW5 control and the contact sensor example | Linux, NVIDIA, CUDA PhysX and CUDA-enabled Torch |
| `make docs_full` | Regenerate all data and thumbnails, compare all eight live examples, test the packaged site and navigation | Python build, desktop OpenGL and WebGPU Chrome |
| `make validate_web` | Shared object files, standalone and gallery exports, browser smoke tests | Python build and WebGPU Chrome |
| `make pack_docs` | Matching shared assets, demo manifests and local links | HTML and `make build_web_demos` outputs |
| `make docs_first_run` | Orange cube, hierarchy PNG, collision and reset | Active desktop with WebGPU or OpenGL |
| `make docs_editor` | Starter projects, key edits, project reload, curves, rendering, BVH playback and optional Mixamo to KW5 export | Windowless WebGPU and editor dependencies |
| `make docs_navigation` | Mobile keyboard focus, sidebar state across visits and browser history, short viewports, 13 searches, six responsive pages, copy, eight home examples, reset table and WebGPU fallback | Packaged site and WebGPU Chrome |
| `make docs_candidate DOCS_STABLE=0.3.0` | Assemble verified releases and development docs in `build/docs-candidate` | Tagged build below and packaged site |
| `make docs_editions` | Version switching, 26 legacy bookmarks, permalinks, missing destinations, search and packaged viewers | Local candidate and WebGPU Chrome |
| `make deploy_docs` | Assemble and verify the current stable release, archives and development preview | Packaged site, verified release and WebGPU Chrome |
| `make docs_published` | Compare the published manifest and key files with the local candidate, then repeat browser checks over HTTPS | Same local candidate, published site and WebGPU Chrome |
| `make validate_docs` | Packaged site, scene playback, rigid-body demo, eight gallery scenes and their guides | WebGPU Chrome |

To refresh editor screenshots, run `python docs/tests/editor_walkthrough.py --capture`
with `PYTHONPATH=python`. The viewer and editing checks use the bundled
`kw.xml` and `Walking.npy`. Only the Mixamo captures and KW5 retargeting
require a local skinned `assets/external/Capoeira.fbx` (104 frames at 30 fps).
Without it, the script leaves the existing Mixamo captures in place.

Ninja checks dependencies for both gallery viewers. The exporter compares
content hashes in `build/web/docs-demos.json` to refresh individual examples.
A shared native or Python dependency can invalidate all examples. Changes to
a WASM viewer refresh thumbnails for its entire group. Text-only edits reuse
the web outputs. The previous `make docs_gallery` command still runs `make docs_full`.

After `make docs_full`, open `build/web/gallery-parity/index.html` to compare the native and WASM
viewports at 800 × 450. Serve `build/docs` to try the controls and view the
Python sources. The package check rejects stale source listings or exports.
The gallery smoke test opens all eight examples in one browser profile and
checks that the common `demos/shared/scene_viewer.data` payload transfers once.

The exporter runs each example's setup. It saves scenes, camera and rendering
settings, initial PhysX states, joint controls, KW motion and G1 search data.
Both motion matching runs use the same generated library. The browser runs
the engine in WASM. Adding a new interaction or changing an algorithm beyond
the exported settings also requires runtime support. The parity test compares
the initial viewports, fixed steps for the three simulations and a second KW
pose. The matching test compares selections and root motion during movement.

## Example coverage

`check_examples.py` only executes reviewed Python from the working tree.
Shell fences are never executed. Use a trusted checkout. Each case runs
in a separate process and temporary directory with a 60-second timeout.
Failing guide code retains its Markdown filename and source line.

| Kind | Selection | Expected result |
| --- | --- | --- |
| Standalone | `STAIRS`, by path and heading | Three kinematic poses match the three environment origins |
| Standalone | `Reset and read all 16 positions` | Before refresh the cache reads 1.8 m. Both updated read paths return all 16 XYZ rows at a Z offset of 0.8 m. |
| Sequential | `Prepare a rigid description`, then `Reset selected poses` in a fresh 16-environment world | Only environment 1 moves to the specified position and 45° yaw. |
| Sequential | `Drive the repository cartpole` | The cart moves toward its position target after 24 physics steps |
| Standalone | `Reset the ten boxes` | Ten boxes settle on a Y-up floor and reset to 2 m |
| Excerpt | Other inline Python | Counted separately and excluded from execution |
| Environment dependent | `GRAPHICS` and `OPTIONAL`, by original `literalinclude` path | Viewer entry points run with headless WebGPU and produce one nonuniform 640 × 480 RGB image. The BVH viewer uses the generated 12-frame example. Newton and CUDA use their own bounded headless commands. |

Position and quaternion checks use absolute tolerance `1e-6` with zero relative
tolerance. Add a named section or an original source path with a measurable
outcome when promoting an excerpt. For example, with Newton and Warp installed,
run `python docs/tests/check_examples.py --include adapters/newton/newton_basic_shapes.py`.
The latest successful run records cases, source lines and skipped environments
in `docs/sphinx/_build/examples-report.json`.

## Reviewing API changes

Inspect `docs/sphinx/_build/api-report.json` for the full list of rendered
callables, skipped dependencies and gaps. The report compares the previous
run with the current one. Every detected gap fails the
build. A missing CUDA or USD build is recorded separately. Exercise the
corresponding configuration before reporting these paths as verified.
Review the units, axis order, array shapes, release semantics and error
recovery with the owner of each API. A passing inventory only proves that
the description and destination exist.

The inventory follows `__all__`, public `imgui` and `keys` members, package
stubs and public stub signatures. It records aliases, inherited methods and
native methods forwarded by physics wrappers. Guide matching covers explicit
`ke.*` paths, receivers annotated in the same Python block and `app.scene`
calls. It does not infer every dynamic Python expression. Empty descriptions
and descriptions containing only a return type are counted separately for
functions and methods. Summary checks also cover blank cells, missing links
and links that lead to the wrong symbol.

## Preview and package

The sitemap extension collects pages written during each Sphinx invocation.
`make docs` builds into an empty directory and replaces the local preview
only after validation. Search covers source pages. The sitemap adds
`genindex`, `py-modindex` and `search`. Add new public API pages to
`REQUIRED_PAGES` as well as the Sphinx table of contents.

Local link checks include fragments and images. The two demo directories
are checked after packaging. External URLs and interactions inside the
viewers are outside the static link check.

## Release rehearsal

Run `make docs_full`, `make docs_graphics`, `make docs_first_run`,
`make docs_editor` and the two public API smoke scripts. For macOS Cocoa
event checks, install PyObjC Cocoa in the test environment and run
`python docs/tests/first_run.py --cocoa` with the checkout on `PYTHONPATH`.
The default first-run test drives the reset callback only. On macOS keep the
display active during window and web tests. Some browser checks also open
a native OpenGL context to write a scene file. Follow
[the two conversions](../animation/RETARGETING.md#check-two-conversions)
with the Pyroki group for the optional solver.

On a Linux NVIDIA host, run `make docs_gpu` in a dedicated checkout.
It runs the [GPU exercise](../advanced/PHYSX_GPU.md#check-one-gpu-row)
in the Python suite, then checks contact and joint sensors, motion, ray
queries and GPU property updates. The final C++ suite reconfigures
`build/release` without Python or USD. Keep the driver output and both
`build/smoke-logs/` summaries. Skipped smoke cases fail the check.
Review any pytest skips before signing off. Run `make wheel` separately
to test the Linux wheel with CUDA.

Run `make validate_web` on the clean tag. The web suite records the tested viewer and clip
hashes in `build/web/validated.json`. The individual tests write their
reports and screenshots under `build/web/`.

1. Select an existing release tag and an isolated Python 3.12 environment
   **outside the checkout**. Install that version's published wheel and
   matching documentation dependencies. Use a desktop with an active display.
   From the repository root, with that environment active, run
   `python -I docs/tests/tagged_docs.py 0.3.0`. The tag, wheel, Python sources,
   stubs and native extension location must agree. For releases with the KW
   walk, the check also compares the editor sources, XML and motion data.
   The script verifies the first examples, builds the tagged guide and saves the checks next to its
   site in `build/docs-releases/0.3.0/`. A tag with web demos requires a
   successful `make validate_web` from that same clean revision.
2. Return to the development environment. Run `make docs` and then
   `make deploy_docs DOCS_STABLE=0.3.0` to select the first stable release.
   Subsequent runs of `make deploy_docs` keep that selection.
   Only `build/docs-candidate/` is intended for manual publication.
   Check the version menu at the bottom of the left sidebar. On the stable
   site, **Permalink to v0.3.0** opens the same page under `versions/0.3.0/`.
   **Development** opens the matching page under `dev/` if it exists.
   Serve locally over HTTP for WebGPU. The packaged preview in `build/docs`
   is a single development edition. Keep it separate from the candidate.
3. After a second successful assembly, run
   `python web/scripts/docs_candidate.py --restore` to exchange the candidate
   and its predecessor. Check `editions.json` and rerun `make docs_editions`.
   Repeat the exchange to return to the latest candidate. None of these
   checks deploys a site.
4. Before promoting 0.5.0, verify the wheel pins, support matrix, release
   headings and examples against the final package. Repeat the tagged build
   with `kangengine[docs]==0.5.0` and the matching clean web build. Keep the
   0.3.0 archive and run `make deploy_docs DOCS_STABLE=0.5.0`.
   After manual publication, run `make docs_published` from the same checkout.
   It checks the install commands, an editor bookmark, a shared API link,
   search and both demos against the public site. It never uploads files.

## First-use study

Use five new participants and one candidate per round. Keep anonymized
observations outside the website. Give only the task goal. Record navigation,
query, first error, download time and outcome separately. Use a CSV with
the following columns and one row per participant per task.

```text
participant,task,seconds,result,stuck_at,pages,query,first_error,download_seconds
```

- `cube` begins after installation. Confirm the orange cube within 600 seconds.
- `reset` requires a correct 16-row read, an explanation of the cached values
  and the GridCloner reference within 900 seconds.
- `walk` requires moving a key, undoing, reapplying and reopening it within
  900 seconds.

Use `unaided`, `assisted` or `failed` for the result. Record the same
`stuck_at` label for a repeated obstacle. Leave it empty if none occurred.
Run `python docs/tests/first_user.py observations.csv`. Revise and retest
with new participants when fewer than four succeed unaided on any task or two
people encounter the same obstacle. This small sample does not estimate the
success rate of all users.
