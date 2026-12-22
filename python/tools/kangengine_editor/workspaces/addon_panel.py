"""Manage trusted modules without changing the running layout."""

from kangengine import imgui

from ..tool import EditorTool
from . import registry


def draw_addons(editor):
    session = editor.registry
    imgui.text_heading("Add-ons")
    imgui.text_wrapped("Only enable trusted code. Changes apply after restarting the editor.")
    imgui.text_wrapped(str(registry.ADDON_DIR))
    if session.save_error:
        imgui.text_wrapped(session.save_error)

    for name, tool in editor.tools.items():
        if isinstance(tool, EditorTool) and tool._callback_error:
            imgui.text_wrapped(f"{name} paused. {tool._callback_error}")
            if imgui.button(f"Retry {name}"):
                tool._callback_error = ""

    if not session.addon_ids:
        imgui.text_disabled("No add-ons found.")
    for addon_id in session.addon_ids:
        imgui._section(addon_id)
        sources = session.addons.get(addon_id, ())
        imgui.text(f"This session    {session.addon_status(addon_id)}")
        for source in sources:
            imgui.text_wrapped(source.description)
        for message in session.addon_errors(addon_id):
            imgui.text_wrapped(message)
        saved = [key for key in session.saved if key.split(":")[-1] == addon_id]
        if saved and (len(sources) != 1 or sources[0].key not in saved):
            imgui.text_wrapped("Previously enabled source unavailable: " + ", ".join(saved))
            if imgui.button(f"Forget source##{addon_id}"):
                session.set_enabled(editor, addon_id, False)
        if len(sources) == 1:
            changed, enabled = imgui.checkbox(
                f"Enable on next start##{addon_id}", sources[0].key in saved
            )
            if changed:
                session.set_enabled(editor, addon_id, enabled)
