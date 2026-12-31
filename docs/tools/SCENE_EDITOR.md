# Scene Editor

With the [0.5.0 wheel](../getting_started/INSTALLATION.md#install-the-editor),
run `python -m kangengine_editor` in a desktop session.
From the source checkout, run

```bash
python python/tools/kangengine_editor
```

Omit file and workspace arguments to see the start screen.

- [Ball Drop → Play → Stop](editor/PHYSICS_PREVIEW.md) restores a falling ball to 2.6 m.
- **Edit a Walk** opens the bundled **KW Walking** clip (211 frames at 30 fps). [Move a pose key and reopen the project](editor/TIMELINE.md).

![KE start screen with New Project, Open Project, Edit a Walk and Ball Drop](../images/editor/welcome.png)

**1. Choose a sample in Explore.** Both include their own data.

## Choose a task

- [Projects and exports](editor/PROJECTS.md)
- [Scene editing](editor/SCENE_EDITING.md)
- [Physics preview](editor/PHYSICS_PREVIEW.md)
- [Motion viewer](editor/MOTION_VIEWER.md)
- [Timeline keys](editor/TIMELINE.md)
- [Graph Editor](editor/GRAPH_EDITOR.md)
- [Motion editing](editor/MOTION_EDITING.md)
- [Retarget a Mixamo clip to KW5](editor/MOTION_EDITING.md#retarget-a-motion)
- [Render output](editor/OUTPUT.md)
- [Workspaces and shortcuts](editor/SHORTCUTS.md)

## Open a file

Pass a file or workspace to skip the start screen. USD requires a build with USD support.

```bash
python python/tools/kangengine_editor robot.kscene
python python/tools/kangengine_editor layout.kproj
```

| Start screen | Result |
| --- | --- |
| **New Project** or **Esc** | Empty grid |
| **Open Project** | Resume a `.kproj` |
| **Open Scene** | Start an untitled project from a `.kscene` or USD file |
| **Open Motion** | Preview BVH or FBX, or import an older NPZ motion project for editing |

**Recent files** lists the last four scenes, motions opened for editing,
and projects. Hover for a path. **Clear** removes only the list.

In the editor, **Esc** opens the exit confirmation unless a tool or dialog
handles it. Press **Esc** again to cancel.

Click the default **KE** logo for **File**, **Edit**, **Add**, **Settings**,
**View**, and **Help**. Hover over icons for their actions.

On macOS, drag empty toolbar space to move the window or double-click it
to maximize or restore. The green button toggles full screen. The system
menu includes file, history, layout, and help commands.

Projects, native scenes, and USD files load in the background.
Choose **Cancel**, press **Esc**, or edit the current scene to stop the
replacement and keep your work. Headless runs and scripted captures load
before the first frame.

![KE application menu above the viewport and panel layout](../images/editor/menu.png)

**2. Open the KE menu.** Look for File here when saving or reopening a project.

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
  `python -m pip install path/to/addon.whl`. Check the package name,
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

See [Editor add-ons](EDITOR_ADDONS.md) to build your own tools or
[Add-on project data](EDITOR_PROJECT_DATA.md) to recover a project that
uses an unavailable add-on.

## Find a section

| Section | Guide |
| --- | --- |
| <span id="save-a-project-or-export-a-scene"></span>[Save a project or export a scene](editor/PROJECTS.md#save-a-project-or-export-a-scene) | Projects and exports |
| <span id="undo-and-save-status"></span>[Undo and save status](editor/PROJECTS.md#undo-and-save-status) | Projects and exports |
| <span id="select-and-edit-objects"></span>[Select and edit objects](editor/SCENE_EDITING.md#select-and-edit-objects) | Scene editing |
| <span id="animate-a-scene-object"></span>[Animate a scene object](editor/SCENE_EDITING.md#animate-a-scene-object) | Scene editing |
| <span id="frame-a-scene-and-preview-lighting"></span>[Frame a scene and preview lighting](editor/SCENE_EDITING.md#frame-a-scene-and-preview-lighting) | Scene editing |
| <span id="build-a-physics-test-scene"></span>[Build a physics test scene](editor/PHYSICS_PREVIEW.md#build-a-physics-test-scene) | Physics preview |
| <span id="resize-a-collider"></span>[Resize a collider](editor/PHYSICS_PREVIEW.md#resize-a-collider) | Physics preview |
| <span id="preview-physics"></span>[Preview physics](editor/PHYSICS_PREVIEW.md#preview-physics) | Physics preview |
| <span id="preview-and-compare-motions"></span>[Preview and compare motions](editor/MOTION_VIEWER.md#preview-and-compare-motions) | Motion viewer |
| <span id="mirror-a-whole-motion"></span>[Mirror a whole motion](editor/MOTION_VIEWER.md#mirror-a-whole-motion) | Motion viewer |
| <span id="review-foot-contacts"></span>[Review foot contacts](editor/MOTION_VIEWER.md#review-foot-contacts) | Motion viewer |
| <span id="navigate-the-timeline"></span>[Navigate the timeline](editor/TIMELINE.md#navigate-the-timeline) | Timeline keys |
| <span id="edit-individual-channels-and-curves"></span>[Edit individual channels and curves](editor/GRAPH_EDITOR.md#edit-individual-channels-and-curves) | Graph Editor |
| <span id="work-in-the-graph-editor"></span>[Work in the Graph Editor](editor/GRAPH_EDITOR.md#work-in-the-graph-editor) | Graph Editor |
| <span id="reuse-and-align-keys"></span>[Reuse and align keys](editor/GRAPH_EDITOR.md#reuse-and-align-keys) | Graph Editor |
| <span id="find-and-compare-channels"></span>[Find and compare channels](editor/GRAPH_EDITOR.md#find-and-compare-channels) | Graph Editor |
| <span id="choose-what-to-preserve"></span>[Choose what to preserve](editor/GRAPH_EDITOR.md#choose-what-to-preserve) | Graph Editor |
| <span id="shape-a-curve"></span>[Shape a curve](editor/GRAPH_EDITOR.md#shape-a-curve) | Graph Editor |
| <span id="transform-selected-keys"></span>[Transform selected keys](editor/GRAPH_EDITOR.md#transform-selected-keys) | Graph Editor |
| <span id="edit-or-retarget-a-motion"></span>[Edit or retarget a motion](editor/MOTION_EDITING.md#edit-or-retarget-a-motion) | Motion editing |
| <span id="review-a-change"></span>[Review a change](editor/MOTION_EDITING.md#review-a-change) | Motion editing |
| <span id="save-and-resume"></span>[Save and resume](editor/MOTION_EDITING.md#save-and-resume) | Motion editing |
| <span id="retarget-a-motion"></span>[Retarget a motion](editor/MOTION_EDITING.md#retarget-a-motion) | Motion editing |
| <span id="preview-in-a-y-up-studio"></span>[Preview in a Y-up studio](editor/MOTION_EDITING.md#preview-in-a-y-up-studio) | Motion editing |
| <span id="frame-and-save-a-render"></span>[Frame and save a render](editor/OUTPUT.md#frame-and-save-a-render) | Render output |
| <span id="render-a-motion"></span>[Render a motion](editor/OUTPUT.md#render-a-motion) | Render output |
| <span id="compare-saved-renders"></span>[Compare saved renders](editor/OUTPUT.md#compare-saved-renders) | Render output |
| <span id="record-live-video"></span>[Record live video](editor/OUTPUT.md#record-live-video) | Render output |
| <span id="switch-workspaces"></span>[Switch workspaces](editor/SHORTCUTS.md#switch-workspaces) | Workspaces and shortcuts |
| <span id="set-personal-preferences"></span>[Set personal preferences](editor/SHORTCUTS.md#set-personal-preferences) | Workspaces and shortcuts |
