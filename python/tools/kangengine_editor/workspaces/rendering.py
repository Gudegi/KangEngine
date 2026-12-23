"""Use one RenderOutput for recording, camera output and results."""


def register(editor):
    editor.register_panel("Recording", lambda app: app.output.draw_recording(app), menu_order=6)
    editor.register_panel("Render Result", lambda app: app.output.results.draw(app), menu_order=7)
    editor.register_panel("Render Settings", lambda app: app._draw_render_settings(), menu_order=8)
    editor.register_panel("Render Output", lambda app: app.output.draw(app), menu_order=9)
    editor.register_workspace(
        "Rendering",
        left=("Render Output", "Render Settings"),
        bottom="Timeline",
        preview=("Camera View", "Render Result"),
    )
