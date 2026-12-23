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
  `preview` (below `left`), `right` (alongside Scene), `inspector` (alongside
  Inspector), and `hidden`. Pass one name for `bottom`. The first open tool in
  each group is selected on a fresh layout. Use each panel once per workspace.

### Shared widgets

Use `kangengine_editor.ui` inside a panel's draw callback to match the built-in
tools. These widgets and standard `kangengine.imgui` controls follow Preferences
automatically, including changes made while the panel is open. For custom drawing,
call `ui.color("primary")` inside the draw callback to get the current `ke.Vec4`
for a button tone. Keep explicit colors for data such as a heatmap.

- `ui.button("Bake", "primary", wide=True)` returns true on click. Use
  `neutral` (the default) for ordinary actions, `primary` for the main action,
  `quiet` for secondary tools and `danger` for destructive actions.
  Other tones are `selected`, `success`
  and `warning`. Use `tooltip="Apply preview (Enter)"` to explain a shortcut
  your tool handles.
- `ui.icon_button("Undo", "undo")` shows a quiet toolbar action. The label
  identifies the action and supplies its default tooltip. Use keys from
  `ui.icons` such as `previous`, `next`, `undo`, `redo`, `copy`, `paste` and
  `duplicate`. Pass `tooltip` to describe the specific action.
- `ui.same_line_if_fits("Reset")` keeps the next button on this row when
  there is room for its label. Pass `checkbox=True` before a checkbox.
- `name = ui.text_input("Name", name)` places a full-width field below its label.
- `mode = ui.choice("solver", ("IK", "FK"), mode)` returns the selected option.
  The active choice is underlined. Give each group a distinct ID.
  Pass `caption="Mode"` to share the property grid or `stretch=True` to fill
  the available width.
- `ui.field_label("Joint")` positions the next input on the same grid.
  A long label moves above its field.
- `ui.actions("Reset", "Apply", primary="Apply")` returns a clicked label or
  `None`. For individual controls create `row = ui.ButtonRow(("Path", "Ghosts"))`
  during drawing. Call `row.toggle("Path", path)` and `row.toggle("Ghosts", ghosts)`
  in order and keep the returned states. Use `row.button` for momentary actions.
- `ui.align_end(("Undo", "Redo"))` positions a trailing toolbar group after
  the previous item. Draw its buttons with `ui.button` and separate them
  with `ui.same_line_if_fits("Redo")`.
- `changed, xyz = ui.vector3("Offset", xyz, speed=0.01)` returns three values
  in X, Y, Z order. Store the returned values in the add-on when they change.
  Use `read_only=True` for measurements.
- `ui.rotation("Local rotation (degrees)", motion.local_rotation(frame, joint))`
  displays a `ke.Quat` as read-only XYZ Euler angles in degrees, like the
  Inspector. The motion provides a rotation relative to the parent joint, or
  relative to motion space for the root. Pass `relative_to=original` to show
  the change in the original rotation's local axes.

- `ui.steps(("Source", "Map", "Save"), current=1)` marks the second step
  active. Pass the number of steps to mark the workflow complete.
- `ui.status("Saved", "success")` adds an icon and wraps long messages.
  Pass `single_line=True` for a fixed-height row with the full text on hover.
  Use `ui.row_height()` to reserve one control row including spacing.
  For a scrollable ImGui child, `imgui.WindowFlags_AlwaysVerticalScrollbar`
  keeps the content width stable as controls expand.
  Use `"warning"` for recoverable issues and `"danger"` for errors.
- `ui.progress(0.75)` displays a fraction from zero to one. Call
  `ui.progress()` while waiting for the first progress report.
- `ui.mapping_row("hip", "Hips", "Pelvis", selected=True)` returns true
  when clicked. Set `conflict=True` to flag an invalid assignment.

For a searchable list, keep one `ui.MappingList()` per panel so the search
and filter persist. Each row holds a source name, a target name (empty for
unmapped), and an issue flag. A click returns the original row index even
when the list is filtered.

```python
def draw_links(self):
    rows = [("Hips", "Pelvis", False), ("Spine", "", False)]
    clicked = self.links.draw("joints", rows, self.selected)
    if clicked is not None:
        self.selected = clicked
```

### Viewport interaction

The active `EditorTool` can implement `draw_viewport_header(self)` for controls
above the image and `draw_viewport_overlay(self)` for annotations. In the
overlay, call `ui.viewport_pair(self.editor, "Source", "Target", a, b)` to show
labels and connect two world-space `ke.Vec3` points. Omit either point to hide
its marker and the line. These annotations are excluded from motion exports.

An active `EditorTool` can override `hover_label(self, result)` to name a
picked instance. Return an empty string for the default scene name. Hover
does not select anything. Keep selection changes in `on_ray_picked`.

Return `True` from `owns_input(self)` during a pending edit to block playback
shortcuts and disable the shared timeline controls. Keep Apply and Cancel
available in your tool. Check `self.editor.keyboard_input_captured` before
handling keys so a text field or popup can consume them first.
