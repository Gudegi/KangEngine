"""Exercise the Motion Editor's shared timeline using windowless ImGui input."""

from pathlib import Path
import sys
from unittest.mock import patch

import kangengine as ke
import numpy as np
from remote_ui_smoke import click, click_button, isolated_preferences, pointer, press, widget_position

from kangengine.animation._editing.motion_document import MotionDocument, Target, pose_keys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
from kangengine_editor.editor import Editor, parse_args


def drag(app, x, y, dx):
    before = app.tools["Edit"].edits
    pointer(app, x, y, 0)
    pointer(app, x, y, 1)
    pointer(app, x + dx // 2, y, 1)
    pointer(app, x + dx, y, 1)
    assert app.tools["Edit"].edits is before
    pointer(app, x + dx, y, 0)


def main():
    with isolated_preferences() as folder:
        check_timeline(folder)


def check_timeline(directory):
    app = Editor(parse_args(["--edit"]))
    try:
        # Fixed viewport and default docks keep the ruler hit positions stable.
        app.initialize(
            width=1280, height=900, headless=True, up_axis=ke.UpAxis.Y,
            graphics_backend_type=ke.render.BackendType.WEBGPU,
        )
        app.setup()
        edit = app.tools["Edit"]
        doc = edit.document
        joint = edit.joint_idx
        positions = doc.source.global_positions()[:, joint]
        edits = doc.edits.put_keys(pose_keys(doc.source, 24))
        edits = edits.put_target(Target(40, joint, tuple(positions[40].tolist()), 0, 61))
        pin = Target(65, joint, tuple(positions[65].tolist()), 65, 73, pinned=True)
        edit._commit(edits.put_target(pin))
        for _ in range(8):
            app.update_and_draw()

        for key, frame in ((ke.keys.END, 89), (ke.keys.HOME, 0), (ke.keys.RIGHT, 1)):
            press(app, key)
            assert edit.frame == frame and app.is_simulation_paused()

        # Anchor the native ruler and tracks to the docked timeline toolbar.
        _, toolbar_y = widget_position(app, "Undo")
        ruler_y = toolbar_y + 59
        pose_y = ruler_y + 30
        path_y = pose_y + 22

        # One drag moves the complete pose in one undo step.
        before = doc.edits
        drag(app, 335, pose_y, 47)
        assert {key.frame for key in doc.edits.keys} == {29}
        click_button(app, "Undo")
        assert doc.edits == before
        click_button(app, "Redo")
        assert {key.frame for key in doc.edits.keys} == {29}

        drag(app, 487, path_y, 57)
        assert doc.edits.target(46, joint) is not None
        drag(app, 735, path_y, 38)
        moved = doc.edits.target(69, joint)
        assert (moved.start, moved.end) == (69, 77)

        click(app, 443, toolbar_y + 34)  # Play
        assert not app.is_simulation_paused()
        click(app, 335, ruler_y)
        assert edit.frame == 24 and app.is_simulation_paused()
        click_button(app, "Add target")
        assert doc.edits.target(24, joint) is not None
        click_button(app, "Delete target")
        assert doc.edits.target(24, joint) is None

        saved = doc.edits
        click_button(app, "Back to Viewer", colored=True)
        assert app.active == "Viewer" and not app.playback_controller.has_targets
        click_button(app, "Resume Editing", colored=True)
        assert app.active == "Edit" and app.timeline_frame() == 24
        assert app.tools["Edit"].document is doc and doc.edits is saved

        # Drawing the timeline must not be necessary to wrap, seek, or stop.
        panel = edit.timeline.panel
        for visible in (False, True):
            app._panel_layout.set_panel_open("Timeline", visible)
            panel.set_loop(True)
            panel.set_loop_range(10, 62)
            panel.set_current_frame(0)
            app.playback_controller.set_playing(True)
            with patch.object(app, "get_delta_time", return_value=float(np.float32(2.1))):
                app.update_and_draw()
            assert app.timeline_frame() == panel.current_frame() == edit.frame == 10
            panel.set_loop(False)
            panel.set_current_frame(88)
            app.playback_controller.set_playing(True)
            with patch.object(app, "get_delta_time", return_value=1 / 30):
                app.update_and_draw()
            assert app.timeline_frame() == panel.current_frame() == edit.frame == 89
            assert app.is_simulation_paused() and not app.playback_controller.playing

        # Keep saving independent of Timeline visibility and the host file picker.
        path = directory / "timeline.npz"
        with (
            patch.object(ke.imgui, "open_save_dialog"),
            patch.object(ke.imgui, "display_file_dialog", return_value=(False, None)) as dialog,
        ):
            app.update_and_draw()
            dialog.assert_not_called()
            click_button(app, "Save project")
            app._panel_layout.set_panel_open("Timeline", False)
            dialog.reset_mock()
            dialog.return_value = (True, str(path))
            app.update_and_draw()
            dialog.assert_called_once_with("npz")

            with patch.object(ke.imgui, "text_wrapped", wraps=ke.imgui.text_wrapped) as text:
                app.update_and_draw()
                text.assert_any_call(f"Saved {path}")
            dialog.assert_called_once()

        reopened = MotionDocument.load(path)
        reopened.undo()
        assert reopened.edits == doc.edits
        np.testing.assert_array_equal(
            reopened.source.local_rotations_wxyz(), doc.source.local_rotations_wxyz()
        )
    finally:
        app.close()
    print("motion_timeline_smoke: PASS")


if __name__ == "__main__":
    main()
