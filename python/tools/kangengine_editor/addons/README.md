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

For registration, shared controls, viewport interaction and timeline
examples, see [Editor add-ons](../../../../docs/tools/EDITOR_ADDONS.md).
See the [Scene Editor guide](../../../../docs/tools/SCENE_EDITOR.md) to
enable or disable add-ons. Only enable trusted code.
