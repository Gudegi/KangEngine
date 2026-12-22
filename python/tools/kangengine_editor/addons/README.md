# Local editor add-ons

Save this example as `training.py` in this directory to add a **Training**
tab and a **Training Monitor** panel. The monitor reads the current frame
from the editor's shared timeline.

```python
from kangengine_editor import ui


def draw_monitor(editor):
    frame = editor.timeline_frame()
    ui.heading("Training")
    ui.section("Playback")
    if frame is None:
        ui.hint("No active motion")
    else:
        ui.property_row("Frame", str(frame))


def register(editor):
    editor.register_panel("Training Monitor", draw_monitor)
    editor.register_workspace("Training", left=("Training Monitor",), bottom="Timeline")
```

From the repository root, run the editor with the add-on enabled.

```bash
python python/tools/kangengine_editor --enable-addon training --workspace Training
```

Open **View** to use the same panel in any tab. To keep the usual starting
tab, omit `--workspace Training`. Repeat `--enable-addon ID` to load more
modules for this run. Use **Settings → Add-ons → Enable on next start** to
save your choice in personal preferences. Changes take effect on restart.
Only enable trusted files. They run with the editor's permissions.

- New add-ons start disabled. The editor looks for regular
  `.py` files directly in this folder, skipping symbolic links and names
  starting with `_`. The ID is the filename without `.py`. Enabled modules
  load in ID order after the built-ins.
- Use `register(editor)` only to declare panels, tools and workspaces. Keep imports
  and registration free of side effects. The editor skips all declarations
  from a failed module, but cannot undo arbitrary Python code.
- The draw callback receives the current editor. Draw just the contents.
  The editor handles the window, docking, and **View** entry. If drawing
  raises an exception, the panel displays the error and a **Retry** button.
- Define `on_scene_replaced(editor)` at module level to drop references to
  the previous scene. The new scene is already active and may reuse paths.
  If the callback fails, the editor pauses drawing that module's panels
  until the callback succeeds on a later scene change. Other modules keep
  running. Use `on_close(editor)` to release resources on shutdown, even if
  the last scene change failed.
  Both callbacks are optional. Hiding a panel does not call either one.
- A module can add panels, workspaces, or both. Use existing built-in panels
  or panels from this module. Pass sequences of panel names for `left`,
  `preview` (below `left`), and `hidden`, and one name for `bottom`. Use each
  panel at most once per workspace.

### Shared widgets

Use `kangengine_editor.ui` inside a panel's draw callback to match the built-in
tools. You can mix these widgets with `kangengine.imgui` controls.

- `ui.button("Bake", "primary", wide=True)` returns true on click. Use
  `neutral` (the default) for ordinary actions, `primary` for the main action,
  and `danger` for destructive actions. Other tones are `selected`, `success`
  and `warning`.
- `ui.same_line_if_fits("Reset")` keeps the next button on this row when
  there is room for its label.
- `mode = ui.choice("solver", ("IK", "FK"), mode)` returns the selected option.
  Give each group a distinct ID.
- `changed, xyz = ui.vector3("Offset", xyz, speed=0.01)` returns three values
  in X, Y, Z order. Store the returned values in the add-on when they change.
  Use `read_only=True` for measurements.
