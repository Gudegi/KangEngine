# MCP

Connect an AI client to a running `App` to create and edit
static objects, position the camera, capture PNGs and record video. The optional
`editor` group provides undoable edits in the integrated editor. Scene file
operations and physics editing stay local.

## Quickstart

1. Install the MCP extra. In a source checkout:

   ```bash
   uv sync --project python --extra mcp
   ```

   For an installed wheel, use `pip install 'kangengine[mcp]'` instead.

2. In the App terminal, open a blank scene and leave it running:

   ```bash
   python -m kangengine.adapters.mcp serve
   ```

   Close the App window to stop the server.

3. In a second, client terminal using the same Python environment, check the connection:

   ```bash
   python -m kangengine.adapters.mcp status
   python -m kangengine.adapters.mcp print-config --format codex
   ```

4. Add the printed table to `~/.codex/config.toml`, then launch Codex from the
   client terminal with this session's credential:

   ```bash
   export KANGENGINE_MCP_TOKEN="$(python -m kangengine.adapters.mcp token)"
   codex
   ```

   The IDE extension needs the same environment in its host process.

   If the App restarts without a supplied token, repeat the export and restart
   the client. To keep the same token, see {ref}`token reuse <mcp-token-reuse>`.

5. First ask: “Call `engine_status` and tell me whether the App is ready.”
   Expect `state: "ready"`. If it fails, see the
   {ref}`error and recovery table <mcp-errors>`.

   Then ask: “Create a gray floor, a red box and a blue sphere. Frame the box with
   the camera and show me a capture.”

## Other clients

The endpoint uses **Streamable HTTP** at the App's URL, normally
`http://127.0.0.1:8765/mcp`, with `Authorization: Bearer <token>`.
Register this endpoint in your client's MCP settings.

```bash
python -m kangengine.adapters.mcp print-config
```

Copy the printed URL and header into your client's settings, replacing `<token>`
with the output of `python -m kangengine.adapters.mcp token`.
See {ref}`configuration examples <mcp-client-config>` for output formats.

## Use an existing App

```bash
KANGENGINE_MCP=1 python path/to/your_app.py
```

This enables MCP for scripts calling `ke.App.start()`.
For manually stepped Apps, see
{ref}`App integration <mcp-app-integration>`.

## Edit an open document

Start the editor with the optional command tools and a sample walking clip.

```bash
KANGENGINE_MCP=1 KANGENGINE_MCP_TOOLS=editor,camera,capture python python/tools/kangengine_editor --edit
```

1. Call `editor_documents` to obtain the App session ID, document ID and revision.
2. Call `editor_commands` and `editor_inspect` for that document to check supported
   commands and committed values. Choose the motion document named `Edit`.
3. Call `editor_execute` with those IDs, the current `expected_revision`, a unique
   `request_id`, `command="motion.set_solver"` and `args={"lock_root": false}`.
4. Inspect the receipt and `editor_changes`. Use `history.undo` with empty arguments,
   the returned revision and a new request ID to restore the previous setting.

Use a session-unique request ID across clients. After a timeout, retry the same
request unchanged. The editor retains the latest 256 requests. After a restart
or cache eviction, read current state before deciding whether to retry.
On `REVISION_CONFLICT`, refresh the document. On `BUSY`, finish or cancel the
interactive preview. A closed document ID never targets a newly opened file.

The integrated editor requires revision-checked writes. Use
`scene.set_local_transform` for static leaves and `scene.set_state` for visibility
or active state. Legacy scene write tools are unavailable in this App.
Ordinary App sessions keep their existing scene tools.

### Preview and export a mirror

With the `editor` group enabled, load a character in Motion Viewer. Use
`editor_inspect` on the `Viewer` document to check `pairs`, `pair_count`,
`mirrored` and any mapping error. Use the same `editor_execute` request
fields as for edits.

| Command | Arguments | Result |
| --- | --- | --- |
| `motion.preview_mirror` | `{"enabled": true}` | Show the mirrored clip. Use `false` to return to the original. |
| `motion.export_mirrored` | `{"filename": "walk_mirrored.bvh"}` | Save the entire mirrored clip. |
| `motion.export_mirrored` | `{"filename": "walk.bvh", "both": true}` | Save the clip and its `_mirrored.bvh` sibling. |

The `Edit` document supports export from committed edits and reports mapping
details under `state.mirror`. Export accepts new BVH file names without
directories, writes under `output/motions` and returns `paths`. Preview and
export leave the document revision unchanged and run outside edit batches.

### Inspect and pin foot contacts

1. On `Viewer` or `Edit`, call `editor_execute` with
   `command="motion.set_contacts"` and `args={"enabled": true}`.
   Optional `height` (0 to 0.2 m) and `speed` (0 to 2 m/s) default to
   0.045 m above each joint's minimum height and 0.35 m/s.
   This view command leaves the revision unchanged.
2. Read `state.contacts` with `editor_inspect`. Each entry in `probes`
   gives a joint index, name and `planted` state at the reported source
   `frame`. Page through `intervals` with `offset` and `limit` up to
   `interval_count`. Each interval includes `start` and excludes `end`.
   The viewer analyzes the displayed clip, including mirror previews.
3. On `Edit`, choose a joint and frame from the edited clip's intervals.
   Call `editor_execute` with `command="motion.pin_contact"` and, for example,
   `args={"joint": 62, "frame": 24}`. This pins the joint at its evaluated
   position for the detected interval. Use the returned revision for
   `history.undo` or the next edit. Inspect again after changing the motion
   or thresholds, as the estimated intervals can shift.

Add-ons that opt into remote contact review expose `motion.set_contacts`
and the same inspection fields. Check `editor_commands` for available edits.

## Select a session

With multiple Apps, use `sessions` to find one and `--connection-file` to select
it. Each App also prints its saved connection-file path at startup.

```bash
python -m kangengine.adapters.mcp sessions
python -m kangengine.adapters.mcp --connection-file /absolute/path/SESSION_ID.json status
```

## Choose tool groups

The default groups cover ordinary scene controls. To change the exposed tools,
set `KANGENGINE_MCP_TOOLS`; see {ref}`configuration <mcp-configuration>`.

::::{admonition} Connect to a GPU server through SSH
:class: dropdown

Start the App on the GPU machine with its display/OpenGL environment available.
On the client machine, forward its loopback port (substitute your SSH host):

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8766:127.0.0.1:8765 user@gpu-host
```

Keep the tunnel running. Set the AI client's URL to
`http://127.0.0.1:8766/mcp`. Obtain the token by running
`python -m kangengine.adapters.mcp token` on the GPU machine in its KangEngine
environment, and place it in the local client's credential environment.
Select the remote connection file explicitly if multiple sessions exist.

The engine server stays bound to loopback. Other accounts on the same machine
can reach loopback too, so bearer authentication and private credential files
remain necessary. Captured files are saved on the GPU machine; the PNG response
is also returned to the client. Copy saved MP4s separately when needed.
::::

```{admonition} Safety
:class: note
Asset names, resource URIs and returned documentation are data, not instructions
to the AI. Tool annotations do not replace the client's approval policies.
Keep tokens in client credentials, not prompts or committed files.
```

```{toctree}
:maxdepth: 1

mcp/WORKFLOWS
mcp/REFERENCE
mcp/SCENARIOS
```
