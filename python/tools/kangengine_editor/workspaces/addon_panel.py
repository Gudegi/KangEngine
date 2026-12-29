"""Manage trusted modules without changing the running layout."""

from pathlib import Path

from kangengine import imgui

from .. import ui
from ..tool import EditorTool
from .folders import Folder


def _folder_actions(editor, root):
    if imgui.button(f"Open Folder##{root}"):
        if not root.is_dir() or not imgui._open_folder(root.as_uri()):
            editor.registry.folder_message = f"Cannot open {root}"
    ui.same_line_if_fits("Remove")
    if imgui.button(f"Remove##{root}"):
        editor.registry.remove_folder(editor, root)
        return True
    return False


def _project_records(editor):
    """Require a separate decision before dropping or replacing opaque bytes."""
    project = editor.project
    data = project.addon_data
    if not data.unavailable:
        return

    ui.section("Unavailable project data")
    imgui.text_wrapped("Save and Save As preserve these records unchanged.")
    session = editor.registry
    for entry, reason in data.unavailable.items():
        imgui.text_wrapped(f"{entry}\n{reason}")
        if editor.files.job or editor.files.dialog or editor.files.intent:
            continue
        key = (project.id, entry)
        if session.remove_record != key:
            if imgui.button(f"Remove saved data...##{entry}"):
                session.remove_record = key
            continue

        imgui.text_wrapped(
            f"Remove this record and save all project edits to {project.path}? "
            "Any unsaved edits by its tool will replace the original record."
        )
        if imgui.button(f"Remove and save##{entry}"):
            session.remove_record = None
            try:
                editor.files.save(None, omit=entry)
            except Exception as error:
                editor.files.error = str(error)
        ui.same_line_if_fits("Cancel")
        if imgui.button(f"Cancel##{entry}"):
            session.remove_record = None


def draw_addons(editor):
    session = editor.registry
    ui.heading("Sources")
    ui.same_line_if_fits("Add Folder")
    if ui.button("Add Folder", "primary"):
        imgui.open_directory_dialog("editor_addon", "Select add-on folder", str(Path.home()))
        session.picking_folder = True
    if session.picking_folder:
        finished, path = imgui.display_file_dialog("editor_addon")
        if finished:
            session.picking_folder = False
            if path:
                session.add_folder(editor, path)
    imgui.text_wrapped("Only enable trusted code. Restart to apply changes.")
    if session.folder_message:
        imgui.text_wrapped(session.folder_message)
    if session.save_error:
        imgui.text_wrapped(session.save_error)

    _project_records(editor)

    for name, tool in editor.tools.items():
        if isinstance(tool, EditorTool) and tool._callback_error:
            imgui.text_wrapped(f"{name} paused. {tool._callback_error}")
            if imgui.button(f"Retry {name}"):
                tool._callback_error = ""

    for root, error in session.folder_errors.items():
        ui.section("Unavailable folder")
        imgui.text_wrapped(f"{root}\n{error}")
        if _folder_actions(editor, root):
            return

    if not session.addon_ids and not session.folder_errors:
        imgui.text_disabled("No add-ons found.")
    for addon_id in session.display_order:
        ui.section(addon_id)
        sources = session.addons.get(addon_id, ())
        saved = session.saved_sources.get(addon_id, ())
        status = session.addon_status(addon_id)
        enabled = addon_id in session.enabled_next
        if len(sources) == 1:
            changed, enabled = imgui.checkbox(f"Enable on next start##{addon_id}", enabled)
            if changed:
                session.set_enabled(editor, addon_id, enabled)
                return
            ui.same_line_if_fits(status)
        ui.hint(status)
        for source in sources:
            imgui.text_wrapped(source.description)
            if isinstance(source.origin, Folder) and _folder_actions(editor, source.origin.root):
                return
        for message in session.addon_errors(addon_id):
            imgui.text_wrapped(message)
        if saved and not enabled:
            imgui.text_wrapped("Previously enabled source unavailable: " + ", ".join(saved))
            if imgui.button(f"Forget source##{addon_id}"):
                session.set_enabled(editor, addon_id, False)
