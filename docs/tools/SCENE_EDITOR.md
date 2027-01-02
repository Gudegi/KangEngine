# Scene Editor

[Install KangEngine](../getting_started/INSTALLATION.md#install-the-editor)
and start the editor in a desktop session.

```bash
python -m kangengine_editor
```

Choose a sample on the start screen. Both include their own data.

- [Ball Drop → Play → Stop](editor/PHYSICS_PREVIEW.md) restores a falling ball to 2.6 m.
- **Edit a Walk** opens the bundled **KW Walking** clip (211 frames at 30 fps). [Move a pose key and reopen the project](editor/TIMELINE.md).

![KE start screen with New Project, Open Project, Edit a Walk and Ball Drop](../images/editor/welcome.png)

## Open a file

Pass a [scene](../scene_rendering/KSCENE.md) or [project](editor/PROJECTS.md)
to skip the start screen. The wheel includes OpenUSD. For USD files in a
source build, enable OpenUSD when building KangEngine.

```bash
python -m kangengine_editor robot.kscene
python -m kangengine_editor layout.kproj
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

Projects, native scenes, and USD files load in the background.
Choose **Cancel**, press **Esc**, or edit the current scene to stop the
replacement and keep your work. Headless runs and scripted captures load
before the first frame.

![KE application menu above the viewport and panel layout](../images/editor/menu.png)

## Use editor add-ons

Open **Settings → Add-ons** to [install or disable an add-on](EDITOR_ADDONS.md#use-editor-add-ons).
If a project needs an unavailable add-on, see [Add-on project data](EDITOR_PROJECT_DATA.md#open-a-project-with-a-missing-add-on).
