# Editor add-ons

**Related API** · {py:obj}`asset.BVHLoader.load_motion_async <kangengine.asset.BVHLoader.load_motion_async>`

Build a Python panel for the [Scene Editor](SCENE_EDITOR.md) that displays
the current frame, then add motion data, tools, or a workspace.

## Use editor add-ons

Open **Settings → Add-ons** to manage extra panels and workspaces. Only
enable add-ons you trust. They run with your permissions. Opening a project
never enables an add-on.

### Add a folder or install a package

- **Folder** — Choose **Add Folder** and select the project folder that
  contains `addon.py` or `pyproject.toml`. Registration reads the folder
  without running the code. Install any dependencies in the editor's Python
  environment. You can keep the add-on itself in its folder.
- **Wheel** — In the same Python environment as the editor, run
  `uv pip install path/to/addon.whl`. Check the package name,
  version and location in **Settings → Add-ons**.

Review the source path, check **Enable on next start** and restart the
editor. Select the new workspace at the top of the window or open its
panels from **View**. In a narrow KE window, open the workspace selector
to see all workspaces. Other themes may show **More**.

To enable an add-on for one session, pass `--enable-addon ID` when
starting the editor. Repeat the option for each additional add-on.

### Disable or remove an add-on

Uncheck **Enable on next start** and restart the editor. **Open Folder**
shows the source files. **Remove** forgets a registered folder and its
permission without deleting files or interrupting the current session.
Use **Forget source** for a missing local file.

If two sources use the same ID, remove the duplicate and enable the one
you want. Registering the same folder as an editable installation keeps
its enabled setting.

## Build a timeline monitor

Save this module as `monitor/addon.py`. Choose **Settings → Add-ons →
Add Folder**, select `monitor`, enable it and restart. The folder name
is the add-on ID. Use relative imports for neighboring files.

```python
from kangengine import imgui
from kangengine_editor import Editor, Registration


def draw(editor: Editor):
    frame = editor.timeline_frame()
    imgui.text("No active motion" if frame is None else f"Frame {frame}")


def register(editor: Registration):
    editor.register_panel("Monitor", draw)
    editor.register_workspace("Review", left=("Monitor",), bottom="Timeline")
```

Open **Review** to see **Monitor** and the shared timeline. The panel
shows the current zero-based frame or **No active motion**. Close the panel
to suspend drawing. Restart the editor after changing the module.

### Package the monitor

To distribute the same panel, move `addon.py` to `src/monitor.py` and
put this `pyproject.toml` in the project folder. Declare one
`kangengine.editor_addons` entry. The module can also live directly in
the project folder. For a package, include an `__init__.py` file.

```toml
[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"

[project]
name = "timeline-monitor"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["kangengine"]

[project.entry-points."kangengine.editor_addons"]
monitor = "monitor"
```

From that folder, install the project and open **Review**.

```bash
uv pip install -e .
python -m kangengine_editor --enable-addon monitor --workspace Review
```

Reinstall after changing entry points.

For a local module, save `python/tools/kangengine_editor/addons/training.py`
and launch the editor from the repository root with `--enable-addon training`.
The filename stem is the ID. The editor loads enabled modules in ID order
after built-in tools, skipping symlinks and names starting with `_`.

## Register panels and workspaces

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
  `preview` (below `left`), `right` (alongside Scene Graph), `inspector` (alongside
  Inspector), and `hidden`. Pass one name for `bottom`. The first open tool in
  each group is selected on a fresh layout. Use each panel once per workspace.

## Draw controls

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
  The active choice is highlighted. Give each group a distinct ID.
  Pass `caption="Mode"` to share the property grid or `stretch=True` to fill
  the available width.
- `ui.field_label("Joint")` positions the next input on the same grid.
  A long label moves above its field.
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

For a searchable list, create `self.links = ui.MappingList()` once per panel
so the search and filter persist. Each row holds a source name, a target
name (empty for unmapped joints) and an issue flag. A click returns the
original row index even when the list is filtered.

```python
def draw_links(self):
    rows = [("Hips", "Pelvis", False), ("Spine", "", False)]
    clicked = self.links.draw("joints", rows, self.selected)
    if clicked is not None:
        self.selected = clicked
```

### Search and group controls

Create a `SearchPicker` once per list of names. Recreate it when the names
change. Its `draw` method takes and returns a zero-based selection index.

```python
from kangengine_editor import ui

names = ["Pelvis", "LeftHand", "RightHand"]
picker = ui.SearchPicker(names)


def draw_joint(joint_idx: int) -> int:
    ui.summary("Walk", names[joint_idx], badge="Preview", tone="warning")
    ui.field_label("Joint")
    return picker.draw("Search joints", joint_idx)
```

Use a caption to align a choice with the value column of `ui.property_row`.
For an unlabeled group, pass `stretch=True` to fill the panel. The default
is a compact toolbar group. Build rows inside the draw callback so they
respond to docking, font size and UI scale.

```python
def draw_preview(mode: str, path: bool, ghosts: bool):
    ui.section("Preview")
    mode = ui.choice("mode", ("IK", "FK", "Root"), mode, caption="Mode")
    row = ui.ButtonRow(("Path", "Ghosts"))
    path = row.toggle("Path", path)
    ghosts = row.toggle("Ghosts", ghosts)
    action = ui.actions("Reset", "Apply", primary="Apply")
    return mode, path, ghosts, action
```

`ui.actions` returns the clicked label or `None`. For independent tooltips
or disabled states, call `row.button(...)` for each item in order.
Use `ui.toggle("Foot contacts", enabled, action="Thresholds")` for a checkbox
with a related action. It returns the new state and whether the action
was clicked.

## Connect a preview or an editing tool

For a view-only clip, call
`visual = editor.preview_motion(source, motion, create_visual, slot="articulation")`.
Pass a source filename, a `SkeletonMotion` in the current scene coordinates
and a callable taking a scene path. It creates a `SkeletalVisual`,
`SkinnedSurface` or `ArticulatedSurface` at that path. Start in Motion
Viewer. Each call adds a separate clip. The `slot` argument selects the
viewer controls, so multiple clips can use the same value. Use
`editor.preview_frame(visual)` for the clip's local frame at its own FPS.
It returns `None` when hidden, inactive or removed. Use
`editor.has_preview(visual)` to check whether the clip is still loaded and
`editor.release_preview(visual)` to remove only that clip.

For an editable document, subclass `kangengine_editor.EditorTool`.

1. In `register`, call `editor.register_tool("Review", ReviewTool)`.
2. From a panel, call `editor.open_tool("Review", filename)`. The factory receives the editor, an exclusive scene path, and your arguments. Call `super().__init__(editor, path)`.
3. In `setup()`, create objects under `self.path` and call `self.sequencer.set_motion(name, count, fps)`. The editor advances playback.

| Callback | Use |
| --- | --- |
| `pre_render()` | Apply poses |
| `draw_timeline()` | Add controls |
| `on_ray_picked(result)` | Handle picks |
| `draw_inspector(prim)` | Show properties |
| `poll()` | Check workers even while another tool is active |
| `clear_debug()` | Clear transient overlays |

Switch back with `editor.activate("Viewer")`. Calling
`editor.open_tool("Review")` resumes the existing document. Report pending
changes with `has_unsaved_edits()`. Call `editor.close_tool("Review")` to close
it. Unsaved work raises `RuntimeError` unless you pass `discard=True` after
confirmation. Stop physics and recording before changing documents.
Release workers in `close()`, including on failed setup or scene replacement.
The editor owns removal of the preview root.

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

## Load a motion

Call `editor.open_motion_async(path)` to open a BVH, FBX or saved NPZ clip in Motion Editor.
It returns a job ID. For scripts that need the document immediately, use
`editor.open_motion(path)`.

To load an add-on's own preview, yield a native task from a generator.
The editor resumes the generator on the App thread when the result is ready.

```python
from pathlib import Path

import kangengine as ke


def load_preview(editor, path: Path, install) -> str:
    def steps():
        motion: ke.animation.SkeletonMotion = yield ke.asset.BVHLoader.load_motion_async(
            tasks=editor.loading.tasks, bvh_path=str(path)
        )
        install(motion)

    return editor.loading.start(path.name, steps())
```

The editor owns the shared task session and runs one file request at a time.
Pass `document=self.command_doc` to `start` in an editable tool to discard
the result if the user closes or edits the document. Keep scene changes
after the last yield so cancellation leaves the previous preview intact.

## Use the shared timeline

Every `EditorTool` has `self.key_tracks` connected to its sequencer. Set the
motion first, then install markers in `setup()` or when your document changes.
Use inclusive frame pairs with a unique start frame on each track.

```python
self.sequencer.set_motion("Take", 120, 30.0)
self.key_tracks.set_tracks({
    "Notes": [(12, 12), (60, 60)],
    "Contacts": [(24, 36), (72, 84)],
})
```

For editable tracks, pass callbacks to `set_tracks()`. Each selected marker
is a `(track_label, start_frame)` pair. The editor handles selection, zoom,
drag feedback and cancellation.

- `validate(selection, delta)` checks a proposed frame offset without changing
  the document. Raise `ValueError` with a short reason to block the move.
- Optional `preview(selection, delta)` displays a temporary result when the
  offset changes. Restore the committed display on zero offset. The widget
  sends zero on cancellation, a rejected move or a return to the start.
- `move(selection, delta)` runs once on release. Submit a command with
  `self.command_doc.ui(...)` and refresh the markers in your install callback
  so Undo and Redo also update the timeline.
- `remove(selection)` handles **Delete** while the timeline has focus.
  Use the same removal command in this callback and your context menu.
- `menu(track, frame, selection)` draws right-click actions with
  `ui.menu_item(label, enabled=True)`. Empty space gives an empty selection.

Use `self.key_tracks.set_edit_range(first, last)` to display an edit range.
Use `self.key_tracks.frame_range(first, last)` to zoom to an inclusive
range without changing the selection or playback. The tool owns the rules
for what can move inside it.

To display a scalar curve, supply one evaluated sample per frame and the
indices of the editable keys. Refresh the curve when the evaluation changes.
This example uses the same 120-frame clip and a constant starting value.

```python
self.key_tracks.set_curve(
    "Weight", [1.0] * 120, [12, 60, 90], unit="kg", min_span=0.5,
    move=self.move_weight, validate=self.validate_weight,
)
```

Curve callbacks for validation, preview and moving receive
`(selection, frame_delta, value_delta)`. A curve preview returns one finite
sample per frame for nonzero offsets. Keep committed data unchanged until
release. Reuse the same `view_id` when refreshing a curve to retain its
vertical scale. Change it when switching between sources with identical
labels, units and axes. For numeric entry, pass `reveal_frame` to refit
the scale if that frame's new value falls outside the visible range.
Validate the proposed change without modifying the document, then submit
both offsets together in the move callback. Omit the move callback for a
read-only plot. Use `axis=0`, `1` or `2` for the theme's X, Y or Z color.
The optional `unit="deg"` breaks the line at jumps over 180 degrees.
The track and curve views share box selection, cancellation, deletion and
context menus. For exact input, `ui.curve_value(label, value)` returns
`(committed, value)` when drawn. Apply the result only on **Enter**.

### Add a channel browser and comparison curves

Create a `ui.ChannelTree` once in `setup()`. Map stable IDs to unique display
paths. The last name is the leaf. Supply a new counts mapping when keys change.

```python
self.channels = ui.ChannelTree({
    "weight": ("Body", "Weight"),
    "balance": ("Body", "Balance"),
})
self.active = "weight"
self.counts = {"weight": 3, "balance": 1}
```

Draw it in a panel. Use the returned ID to select the active channel.

```python
focus = (self.active,)
clicked = self.channels.draw("channels", self.active, focus, self.counts, height=220)
if clicked is not None:
    self.active = clicked
```

`leaves(focus, counts)` returns filtered IDs. To build summary tracks,
use `folded_groups()` after `leaves()` to group IDs by collapsed path.
When refreshing `set_tracks()`, pass `activate` for row clicks and `locked`
with the **track labels** to exclude from editing. Translate channel IDs to
labels if they differ. The tree exposes `pinned` and `locked` as sets of IDs.

For a curve, pass a mapping from legend labels to `ui.CurveOverlay` objects.
Each needs one sample per frame. In this example, `self.activate_curve(label)`
switches the active component and refreshes the plot.

```python
self.key_tracks.set_curve(
    "Weight", self.weight, [12, 60, 90], unit="kg", move=self.move_weight,
    overlays={
        "Balance": ui.CurveOverlay(self.balance, frames=[24], unit="m"),
        "Source": ui.CurveOverlay(self.original_weight, unit="kg", reference=True),
    },
    activate=self.activate_curve, locked="weight" in self.channels.locked,
)
```

Reference curves never trigger activation. Pass `normalized=True` for
independent comparison scales. During a drag, call
`self.key_tracks.preview_overlay("Balance", samples)` from your preview
callback if the comparison also changes. Committing still uses the active
curve's move callback.

### Use the Graph Editor

Call `self.key_tracks.graph.button()` in an add-on panel to offer **Maximize**.
An `EditorTool` can implement `draw_graph_channels()` and
`draw_graph_inspector()` for the side panels. The editor draws the same
timeline in the center and manages restoration. Draw widgets inside the
callbacks without opening another window.

To edit several curves, give each a unique label and mark the additional
editable curves with `editable=True`. Keep reference data read-only.

```python
self.key_tracks.set_curve(
    "Wrist X", self.x, self.x_keys, unit="deg", axis=0,
    overlays={
        "Wrist Y": ui.CurveOverlay(self.y, self.y_keys, unit="deg", axis=1, editable=True),
        "Reference": ui.CurveOverlay(self.original_x, unit="deg", reference=True),
    },
    move=self.move_keys, preview=self.preview_keys, remove=self.remove_keys,
)
```

Each callback receives one selection of `(label, frame)` pairs. Preview the
additional curve with `self.key_tracks.preview_overlay("Wrist Y", samples)`
and return the active curve's samples. Commit the group in one command.
Use `select_curves()` for all editable keys or `select_curves({"Wrist Y"})`
for one curve. Use `selection_unit()` for numeric transforms. It returns
`None` for a mixed-unit selection. Exclude locked channels from editing by
leaving their overlays at the default `editable=False`.

### Edit sparse channels

Use a separate `ui.ScalarCurve` for each component. Keep the source samples
and authored keys separate. This example splits a cubic span on a 120-frame
clip, then evaluates it over a copy of the source.

```python
keys = {
    18: ui.CurveKey(18, -5.0, "cubic"),
    46: ui.CurveKey(46, 23.0, "cubic"),
}
curve = ui.ScalarCurve(keys.values(), angular=True)
for key in curve.insert(27, source_value=float(self.source_x[27])):
    keys[key.frame] = key

curve = ui.ScalarCurve(keys.values(), angular=True)
samples = self.source_x.copy()
covered = curve.apply(samples)
self.key_tracks.set_curve(
    "Wrist X", samples, keys, unit="deg", tangents=curve.spline.tangents(),
    tangent=self.commit_slope, preview_tangent=self.preview_slope,
)
```

Use `angular=True` for angles that wrap at ±180 degrees. The default is
ordinary scalar interpolation. `apply` updates a floating-point array in
place. For a motion generator, use `curve.keys` as sparse conditions and
`covered` as a per-frame mask of keys and interpolated intervals. A
`single` key covers only its own frame. Keep unmarked samples available as
reference context. Use `curve.covers(frame)` to test an individual frame.

### Use tangents and precise transforms

Create `self.tangents = ui.TangentControls()` and
`self.transform = ui.KeyTransformEditor()` once. For a 120-frame scalar
track, supply the slope at either end in units per frame. Use `None` for
automatic slopes. Refresh the curve when its data or link setting changes.

```python
import numpy as np

curve = ui.CubicCurve(
    [0, 119], [0.0, 1.0], incoming=[None, 0.01], outgoing=[0.02, None],
)
self.key_tracks.set_curve(
    "Weight", curve.segment(0, np.arange(120)), curve.frames, unit="kg",
    tangents=curve.tangents(), linked=self.tangents.linked,
    tangent=self.commit_slope, preview_tangent=self.preview_slope,
)
```

Both callbacks receive `(frame, side, slope)`. Side 0 is incoming and 1 is
outgoing. Return the updated samples from the preview callback. Restore the
original when it receives `slope=None`. Commit once on release. When linked,
update both slopes in your data so the evaluation matches the handles.

Draw `self.tangents.draw(curve.tangents()[frame], "kg", apply_slope)` for
a keyed frame. The callback receives `(side, slope)` with `side=None` for
both sides and `slope=None` for **Auto**. Call
`self.transform.draw(self.key_tracks.selection, apply_transform, unit="kg")`
to receive a `ui.KeyTransform` and the pivot name. Resolve the pivot in your
track, then use `transform.frame(frame, pivot_frame)` and
`transform.value(value, pivot_value)` to compute the new keys.

### Add clipboard and snapping

Attach `ui.KeyTools` once per document. The editor supplies the menu,
shortcuts, drag snapping and maximized toolbar. For scalar curves with
stable labels, store frozen `ui.CurveKey` records by `(label, frame)`.

```python
def read_keys(self, selection):
    return {address: self.keys[address] for address in selection}

def commit_keys(self, action, before, after, overwrite):
    self.command_doc.ui(
        "weights.edit", remove=list(before),
        keys=[dict(track=name, **vars(key)) for (name, _), key in after.items()],
        overwrite=overwrite,
    )
    return after.keys()

# During setup, after binding the add-on's weights.edit command.
self.key_tracks.tools = ui.KeyTools(self.read_keys, self.commit_keys)
```

The command receives the original addresses to remove and the complete
destination records. Validate locks and collisions on the candidate state
and install refreshed tracks in one transaction. Return the visible
`(label, frame)` pairs to select after installation. For changing labels,
use stable channel IDs in the clipboard and translate back on return.
Pass `flip(channel, key)` to return a reflected channel and key for **Paste L/R**.
For interval records, supply `duration(key)` in frames and
`place(key, first, reverse)` to reposition the entire interval.

### Automate motion key operations

For motion automation, pass `frame`, `channel` (-1 for root, otherwise a
joint index) and `axis` (0, 1 or 2) to `motion.insert_key` to preserve shape.
With `motion.put_keys`, include `axis` for a scalar value and scalar slopes,
or omit it for a full pose value and XYZ slopes. Use `null` for automatic
`in_slope` or `out_slope` components. An axis key reference contains
`kind="axis"`, `frame`, `channel` and `axis`.
`motion.transform_keys` takes key references, `pivot_frame`, an integer
`frame_offset` and a positive `time_scale`. For value changes, select one
pose channel and pass `axis` (0, 1 or 2), `pivot_value`, `value_offset`
and `value_scale`. Offsets default to zero and scales to one.

Use `motion.paste_keys` for one transaction containing `keys` in the
`motion.put_keys` format and `targets` in the `motion.put_target` format.
Supply destination frames explicitly. Set `overwrite=true` to replace
occupied keys. For swaps or a nonuniform retime, use `motion.remap_keys`
and include the original `from_frame` in each destination record. For pins
this is the original target's `frame` inside the interval. These commands
operate independently of the UI clipboard.

### Mirror a motion

Use `editor.preview_motion(..., slot="skeletal")` to get the viewer controls
for a clip in stage coordinates. For a custom tool, create
`self.mirror = ui.MotionMirror(motion, preview=self.show_motion)` during
setup. The callback receives the full clip to display. Omit it for export
only. Set `remote=True` on the component to expose the mirror commands to MCP.

Pass `mirror=self.mirror` to `self.bind_commands(...)`. Draw
`self.mirror.draw(self.command_doc)` in the panel and call
`self.mirror.process_dialog(self.command_doc)` each UI frame to handle saving.
After installing a committed change on the same rig, call
`self.mirror.update(motion)` to invalidate the cached mirror.

### Show foot contacts

Use `editor.preview_motion(..., slot="skeletal")` for the viewer controls.
For a custom tool, create the component on the same motion and clock as
the preview. Set `up_axis=2` for Z-up motion. Set `remote=True` only if
MCP clients should be able to inspect and configure contacts.

```python
self.contacts = ui.MotionContacts(motion, self.sequencer, up_axis=1, remote=True)
self.bind_commands(state, install=self.install, contacts=self.contacts)
```

Draw `self.contacts.draw(self.command_doc)` in your panel. The shared
timeline adds read-only rows automatically. Use
`self.contacts.clicked_joint()` in `draw_timeline()` to handle a bar click.
Call `self.contacts.draw_overlay(self.editor)` in `draw_viewport_overlay()`.
For a placed character, pass `to_world=` with a function that transforms
the array of joint positions from clip to scene coordinates.

Call `self.contacts.update(motion)` when replacing samples on the same rig,
including inside a mirror preview callback. An add-on can use
`self.contacts.interval(joint, frame)` to get a source range with an
exclusive end, or `None` when the joint is free.

### Compare two motions

Use `ui.MotionReview` with matching skeletons and frame rates. Supply
parent indices in joint order, with a negative index for the root. The
following methods assume the tool has loaded two arrays of world positions
shaped `[frames, joints, 3]` and a selected joint index.

```python
def setup(self):
    self.sequencer.set_motion("Take", len(self.edited), self.fps)
    self.review = ui.MotionReview(self.parents, self.fps)

def draw_viewport_header(self):
    self.review.draw_controls()

def pre_render(self):
    clip = self.source if self.review.original else self.edited
    self.display_pose(clip[self.sequencer.current_frame()])

def draw_viewport_overlay(self):
    self.review.draw_overlay(
        self.editor, self.sequencer.current_frame(), self.source, self.edited,
        self.joint_idx, playing=self.sequencer.is_playing(),
    )
```

Implement `display_pose` using your visual. If positions are in motion space,
pass `to_world` to `draw_overlay` to convert the displayed points. Use
`self.review.clean_playback` and `self.sequencer.is_playing()` to hide your
own edit handles. **Play Selected** is built into the shared key timeline.

## Add undoable commands

Register a command after its tool in the same add-on. Use the add-on ID as the
name prefix. The following example assumes the ID `review`.

```python
from kangengine_editor import EditorTool


class ReviewTool(EditorTool):
    def setup(self):
        self.score = 0
        self.bind_commands(self.score, install=self.show_score)

    def show_score(self, value):
        self.score = value


def set_score(previous, *, value):
    if type(value) is not int or not 0 <= value <= 5:
        raise ValueError("Score must be an integer from 0 to 5")
    return value


def register(editor):
    editor.register_tool("Review", ReviewTool)
    editor.register_command(
        "Review", "review.set_score", set_score,
        label="Set score", schema={"value": "integer from 0 to 5"},
    )
```

From a panel, use `tool = editor.open_tool("Review")` and
`tool.command_doc.ui("review.set_score", value=4)`. Scripts running on the
editor thread can call `editor.execute(tool.command_doc.id, "review.set_score", {"value": 4})`.
Return a new immutable value from the command. Perform any fallible work in
the optional `prepare` callback before `install` updates the display.
Call `tool.command_doc.saved()` after a successful save. Register change
listeners with `tool.on_change(callback)` so closing the tool detaches them.

Commands are local by default. Pass `remote=True` only for operations that
validate plain arguments and are safe to expose through the editor MCP group.
Remote history queries and navigation require all edits on that document to
be exposed. For mixed documents, only MCP requests appear in the remote change log.

For settings and annotations that should travel with a project, see
[Save add-on data in an editor project](EDITOR_PROJECT_DATA.md).
