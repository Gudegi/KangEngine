# Save add-on data in an editor project

**Related API** · {py:obj}`imgui.button <kangengine.imgui.button>` for the review panel

Use **Save Project** to keep annotations or other small tool settings with
the scene in a `.kproj` file. The editor tracks unsaved changes and restores
the tool's last saved state with an empty undo history.

## Register a tool's state

Save the following [editor add-on](EDITOR_ADDONS.md) as
`python/tools/kangengine_editor/addons/review.py`.

```python
from kangengine import imgui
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


def decode_score(version, data):
    return set_score(0, value=data["score"])


def draw(editor):
    if imgui.button("Open review"):
        editor.open_tool("Review")
    tool = editor.tools.get("Review")
    if tool:
        imgui.text(f"Score {tool.score}/5")
        if imgui.button("Next score"):
            tool.command_doc.ui("review.set_score", value=(tool.score + 1) % 6)


def register(editor):
    editor.register_panel("Review score", draw)
    editor.register_tool("Review", ReviewTool)
    editor.register_command(
        "Review", "review.set_score", set_score,
        label="Set score", schema={"value": "integer from 0 to 5"},
    )
    editor.register_project_data(
        "Review", key="score", version=1,
        encode=lambda score: {"score": score}, decode=decode_score,
    )
```

Start the editor with the add-on enabled for this session.

```bash
python python/tools/kangengine_editor --enable-addon review
```

Choose **View → Review score** and click **Open review**. Click **Next score**,
save the project and reopen it. Click **Open review** again to see the saved
score. To load the add-on automatically, enable it in **Settings → Add-ons**.

## Choose what to save

- Register one record per tool after `register_tool`. Keep the add-on ID and
  key stable across tool renames. Use letters, digits, underscores, periods
  and hyphens. Empty names, `.` and `..` are invalid.
- `encode(state)` receives the committed, immutable command state. Return
  self-contained JSON values with string object keys and finite numbers.
  Keep paths that need rebasing, external datasets and running processes
  outside the record.
- `decode(version, data)` receives the stored version and the JSON value.
  Return the immutable state expected by `bind_commands`. Handle older
  versions here. Leave the scene untouched until the tool opens and the
  editor runs the tool's `prepare` and `install` callbacks.
- Use a positive integer version. An unchanged record keeps its original
  bytes. Editing it and saving writes the registered version. If encoding
  fails, the previous file stays intact and the edits remain unsaved.

The editor marks the captured state as saved after the file is written.
Leave `command_doc.saved()` to tools with independent files. Edits made
during a project save remain unsaved.

By default, unsaved add-on edits block MCP project saves. Pass
`remote_save=True` to `register_project_data` only if the tool permits
automation to save its committed data. This does not expose the tool's
commands or state. The user must also choose **File → Allow MCP Project Save**
for the current project. Local saves always include edited records.

## Open a project with a missing add-on

Opening a project never enables an add-on. **Settings → Add-ons** lists
records with no enabled owner, newer versions and data the add-on could
not read. **Save Project** and **Save Project As** preserve these records
byte for byte. To recover one, enable a compatible, trusted add-on and
restart the editor with the project.

If you edit a tool with an unreadable record, saving stops to protect the
original. To discard a record, choose **Remove saved data...** and then
**Remove and save**. This writes all current project edits to the current
file. Unsaved edits for that tool replace the old record. To keep a backup,
use **Save Project As** before editing the tool or removing data.
