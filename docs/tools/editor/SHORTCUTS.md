# Workspaces and shortcuts

| Task | Windows and Linux | macOS | Focus |
| --- | --- | --- | --- |
| Save project | Ctrl+S | Command+S | Finish a drag and stop physics first |
| Save a copy | Ctrl+Shift+S | Command+Shift+S | Editor |
| Extend a key selection | Ctrl+click | Command+click | Timeline marker |
| Cancel a drag | Esc | Esc | Active viewport or timeline |
| Delete selected keys | Delete | Delete | Timeline |

Hover over a tool to read its shortcut. Press **Enter** to commit a number before using a viewport shortcut. On the start screen, press **?** for keyboard and mouse help.

## Switch workspaces

Choose **Layout** (default), **Animation**, **Retarget**, **Simulation**,
or **Rendering** at the top. In narrow windows, open the workspace selector.
All share the scene, camera, selection, unsaved edits, and playback state.

- **Panels** — Open a panel from **View** (e.g., **View → Profiler**) and drag its title bar to dock it. In **KE**, tools sit on the left. **Scene Graph** and **Profiler** sit above **Inspector** and **Renderer Debug** on the right.
- **Docks** — The three **KE** buttons beside the layout selector toggle left, bottom, and right docks. Floating panels stay visible. **Camera View** leaves other docks in place.
- **Layouts** — Switching workspaces restores open tabs. Each workspace remembers panels and the last mode across projects and restarts. **Editor**, **Viewer**, and **Overlay** keep separate panel positions and sizes.
- **Add-ons** — The add-on supplies the initial layout. Disabling it preserves your layout for next time.

Theme changes preserve dock positions. **View → Reset Dock Layout** applies
the new proportions, resets all three modes in the current workspace, and
returns to **Editor**. Other workspaces keep their layouts.

## Set personal preferences

Open **Settings → Preferences** with **Ctrl+,** (**Cmd+,** on macOS).
Under **Interface**, choose **KE**, **Dracula**, **Dark**, or **Light** and
adjust UI scale, font size, and tooltips. The editor and standalone C++
and Python apps all default to **KE** at 14 px. A saved theme or font size
takes precedence. **Restore Defaults** returns the theme to **KE**.

- **Navigation** — Camera speed, sensitivity, and mouse direction
- **Display** — VSync, FPS counter, and editor **FPS limit** (30, 60, 90, 120, 144, or **Unlimit**). VSync still applies. The physics timestep stays unchanged.
- **Viewport** — Selection outlines, transform gizmo size, and view axes

Changes made in **Settings** are saved automatically. Settings supplied
by a running app and changes in debug panels last only for that session.
**Restore Defaults** asks for confirmation and leaves scene and motion
data intact.

Preferences are stored in `$XDG_CONFIG_HOME/kangengine/preferences.yaml`
(default `~/.config/kangengine/preferences.yaml`) or
`%APPDATA%\KangEngine\preferences.yaml` on Windows. Workspace layouts are
stored in `layout.ini` in the same directory. **Restore Defaults** leaves
these layouts intact.
